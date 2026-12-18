"""CHB-MIT source annotations and deterministic manifests."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, order=True)
class SeizureInterval:
    start_sec: float
    end_sec: float

    def __post_init__(self) -> None:
        if self.start_sec < 0 or self.end_sec <= self.start_sec:
            raise ValueError(f"Invalid seizure interval [{self.start_sec}, {self.end_sec}]")


def parse_case_summary(text: str, case: str) -> dict[str, list[SeizureInterval]]:
    """Parse file-relative seizure intervals from one official summary."""
    result: dict[str, list[SeizureInterval]] = {}
    current_file: str | None = None
    starts: dict[int, float] = {}
    ends: dict[int, float] = {}
    expected_events: int | None = None

    def finish() -> None:
        if current_file is None:
            return
        events = [
            SeizureInterval(starts[index], ends[index])
            for index in sorted(starts.keys() & ends.keys())
        ]
        if expected_events is not None and len(events) != expected_events:
            raise ValueError(
                f"{case}/{current_file}: summary declares {expected_events} seizures, parsed {len(events)}"
            )
        result[f"{case}/{current_file}"] = events

    for line in text.splitlines():
        match = re.search(r"File Name:\s*(\S+)", line)
        if match:
            finish()
            current_file = match.group(1).replace("\\", "/")
            starts, ends = {}, {}
            expected_events = None
            continue
        match = re.search(r"Number of Seizures in File:\s*(\d+)", line)
        if match:
            expected_events = int(match.group(1))
            continue
        match = re.search(r"Seizure(?:\s+(\d+))?\s+Start Time:\s*([\d.]+)", line)
        if match and current_file:
            index = int(match.group(1)) if match.group(1) else len(starts) + 1
            starts[index] = float(match.group(2))
            continue
        match = re.search(r"Seizure(?:\s+(\d+))?\s+End Time:\s*([\d.]+)", line)
        if match and current_file:
            index = int(match.group(1)) if match.group(1) else len(ends) + 1
            ends[index] = float(match.group(2))
    finish()
    return result


def parse_summary_file(path: Path, case: str | None = None) -> dict[str, list[SeizureInterval]]:
    case = case or path.parent.name
    return parse_case_summary(path.read_text(encoding="utf-8", errors="replace"), case)


def decode_mit_seizures(path: Path) -> tuple[list[SeizureInterval], int]:
    """Decode the CHB-MIT compact MIT/WFDB onset and duration annotation sidecar.

    The file includes a 4-byte signature, a resolution header, an 8-byte
    control block, and paired start/duration delta blocks. The 256 Hz marker
    is retained in the returned metadata; encoded deltas reconstruct the
    second-based intervals reported by the official summaries.
    """
    raw = path.read_bytes()
    magic = bytes.fromhex("00 58 17 fc")
    prefix = magic + b"## time resolution: "
    if not raw.startswith(prefix):
        raise ValueError(f"Unknown MIT annotation signature: {path.name}")
    header_end = raw.find(b"\x00\x00", len(prefix))
    if header_end < 0:
        raise ValueError(f"Unterminated MIT annotation header: {path.name}")
    header = raw[len(magic):header_end].decode("ascii", errors="strict")
    match = re.fullmatch(r"## time resolution:\s*(\d+)", header)
    if not match:
        raise ValueError(f"Unrecognized MIT annotation header: {header!r}")
    resolution = int(match.group(1))
    body = raw[header_end + 2:]
    if not body or body[-1] != 0:
        raise ValueError(f"Missing MIT annotation terminator: {path.name}")
    body = body[:-1]
    if len(body) < 8 or (len(body) - 8) % 16:
        raise ValueError(f"Invalid MIT annotation block length: {path.name}")
    control, event_blocks = body[:8], body[8:]
    if control != bytes.fromhex("ec ff ff ff ff 01 00 00"):
        raise ValueError(f"Unknown MIT annotation control block: {path.name}")

    def delta(block: bytes) -> int:
        if len(block) != 8 or block[0] != 0xEC or block[3] != 0 or block[7] != 0:
            raise ValueError(f"Invalid MIT annotation event block: {path.name}")
        return int.from_bytes(block[1:3], "little") * 256 + int.from_bytes(block[4:6], "little")

    events: list[SeizureInterval] = []
    cursor = 0.0
    for offset in range(0, len(event_blocks), 16):
        start_block = event_blocks[offset:offset + 8]
        duration_block = event_blocks[offset + 8:offset + 16]
        if start_block[6] != 0x80 or duration_block[6] != 0x84:
            raise ValueError(f"Unexpected MIT annotation marker pair: {path.name}")
        cursor += delta(start_block)
        start = cursor
        cursor += delta(duration_block)
        events.append(SeizureInterval(start, cursor))
    return events, resolution


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != "CHB-MIT Scalp EEG Database":
        raise ValueError(f"Not a CHB-MIT manifest: {path}")
    return manifest


def intervals_for_record(manifest: dict[str, Any], relative_path: str) -> list[SeizureInterval]:
    for item in manifest["files"]:
        if item["path"] == relative_path and item["kind"] == "edf":
            return [SeizureInterval(float(e["start"]), float(e["end"]))
                    for e in item.get("annotated_seizures_sec", [])]
    raise KeyError(f"EDF not in manifest: {relative_path}")


def validate_case_splits(manifest: dict[str, Any]) -> None:
    # CHB-MIT case 21 is a continuation of the same person's recordings as
    # case 01. Keep this alias explicit so future cohort expansions cannot put
    # that subject on both sides of a patient-disjoint split.
    patient_group_by_case = {"chb01": "chb01_chb21", "chb21": "chb01_chb21"}
    seen: dict[str, str] = {}
    for item in manifest["files"]:
        if item.get("kind") != "edf":
            continue
        case, split = item["case"], item["split"]
        patient_group = patient_group_by_case.get(case, case)
        previous = seen.setdefault(patient_group, split)
        if previous != split:
            raise ValueError(f"Patient group {patient_group} leaks across {previous} and {split} splits")


def intervals_as_dicts(events: list[SeizureInterval]) -> list[dict[str, float]]:
    return [{"start": event.start_sec, "end": event.end_sec} for event in events]
