"""Generate the deterministic, pre-download CHB-MIT subset manifest.

The choices below were transcribed from the official PhysioNet case summaries
and checked against the version 1.0.0 file index and SHA256SUMS.txt. Run this
script again after downloading the small metadata bundle to revalidate every
choice against the local source files.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_BASE = "https://physionet.org/files/chbmit/1.0.0"
DATA_ROOT = "data/raw/chbmit_subset"
HARD_CAP_BYTES = 2 * 1024**3
TARGET_CAP_BYTES = int(1.8 * 1024**3)

# case, seizure recording, exact official size, SHA-256, summary times,
# comparison recording, exact official size, SHA-256, split
CASE_SELECTIONS = [
    ("chb02", "chb02_16.edf", 11299328,
     "b50345b4b7d35d2735e3d2fc5f7df3e39a60916a881a11f2cd40337e529ea3fa",
     [(130, 212)], "chb02_01.edf", 42399744,
     "0a04cd84c2e1ea5d656a77ec5b3700001c03737f74c5b78c47147e365a27b5f0", "train"),
    ("chb03", "chb03_01.edf", 42399744,
     "74f1ebc1334c4d52a132513c8ecab03d15d5b8ecbd91c7fdc71346bf69797d02",
     [(362, 414)], "chb03_05.edf", 42399744,
     "6e400cf6457c5045d5783b188b9dd4362e267967f74d356f4f43923ccd7248ec", "train"),
    ("chb05", "chb05_06.edf", 42399744,
     "8a15d8871289ff5947136c2bbd4482af9a9ac30d402efd3357993b064e86a2fd",
     [(417, 532)], "chb05_07.edf", 42399744,
     "dc0040a9a29465102dc0319f001921183fec65ded41dd321518ffe3bef4f1a60", "train"),
    ("chb08", "chb08_02.edf", 42399744,
     "f01c6435d6eed409cd25d3a590ee4d69b6c778adb48b9a7b50eae887ed50c9c7",
     [(2670, 2841)], "chb08_03.edf", 42399744,
     "b8301e9e3f3cdf4b87547f8a08c0ac8650f52f79cf54d0434074a44ac09293fa", "train"),
    ("chb10", "chb10_12.edf", 84793344,
     "1ef27c219149ded4633a5ee1e8468d300a84f5f6881cd3a45cf2152e8b15c62d",
     [(6313, 6348)], "chb10_01.edf", 85028864,
     "217360eee85a7e6dc7ade9d7309c8cf09ae9314195c6cdeeafb5b95dcdf4ce14", "train"),
    ("chb12", "chb12_08.edf", 51617024,
     "55c5cb511181d3ea565dcd1d8fc3ed35ee3cdd8b7ee0c5be9e60f12d075abc1e",
     [(1426, 1439), (1591, 1614), (1957, 1977), (2798, 2824)],
     "chb12_19.edf", 51617024,
     "3bd9a92196eb6ab6305de9029d53c48049a9ba2c5939327683f7e57919c03173", "train"),
    ("chb13", "chb13_40.edf", 40556288,
     "9a99becb775c72a3dd8057388778fbd674c9864596356c02f5e22f7973db33f0",
     [(142, 173), (530, 594)], "chb13_02.edf", 51617024,
     "cc52f4838ce27aa0080e3d2e959761744a9746451c0c65b9f6cd2ab0a83b2735", "validation"),
    ("chb14", "chb14_04.edf", 51617024,
     "2a807aa7da452ceaa05c6dd23a98457ae3c236f3809c692e2354546e0e193fcb",
     [(1372, 1392), (2817, 2839)], "chb14_01.edf", 51617024,
     "4eaea9cbab221cc7d30d3c475f9950be3e3e89005b25ab1980b3932fbf5ad127", "validation"),
    ("chb16", "chb16_17.edf", 51617024,
     "56de1e72a17d1e027ad2bec3a921dd83d3f3b25932ca00725ee1305cfb737d95",
     [(227, 236), (1694, 1700), (2162, 2170), (3290, 3298)],
     "chb16_01.edf", 51617024,
     "e28c0399a018f609cb4baeb0d1f73c105f23af2743610abfb074f68db4e9a95e", "test"),
    ("chb18", "chb18_29.edf", 51617024,
     "b1930f2d956d7c67a66b26410c87d7dde49bbfca1167758d60f348b69975dd82",
     [(3477, 3527)], "chb18_01.edf", 40680192,
     "bf2c85d1c803fb70e1d891dd9c3e7ea062d02c80f4c1bce9285660fea31fa033", "test"),
]

ROOT_METADATA = [
    ("RECORDS", 13056, "official EDF index"),
    ("RECORDS-WITH-SEIZURES", 2684, "official seizure-file index"),
    ("SUBJECT-INFO", 284, "official subject/case metadata"),
    ("ANNOTATORS", 43, "annotation provenance"),
    ("SHA256SUMS.txt", 73298, "official file checksum index"),
]

SUMMARY_SIZES = {
    1: 5355, 2: 4471, 3: 4935, 4: 5645, 5: 4911, 6: 3083,
    7: 2711, 8: 2946, 9: 3245, 10: 3605, 11: 4900, 12: 7384,
    13: 7174, 14: 3849, 15: 6890, 16: 3659, 17: 3417, 18: 5163,
    19: 4334, 20: 4160, 21: 4309, 22: 4028, 23: 1932, 24: 2192,
}

SIDECAR_SIZES = {
    "chb02/chb02_16.edf.seizures": 54,
    "chb03/chb03_01.edf.seizures": 54,
    "chb05/chb05_06.edf.seizures": 54,
    "chb08/chb08_02.edf.seizures": 54,
    "chb10/chb10_12.edf.seizures": 54,
    "chb12/chb12_08.edf.seizures": 102,
    "chb13/chb13_40.edf.seizures": 70,
    "chb14/chb14_04.edf.seizures": 70,
    "chb16/chb16_17.edf.seizures": 102,
    "chb18/chb18_29.edf.seizures": 54,
}


def record_metadata(path: str, size_bytes: int, kind: str, **extra: Any) -> dict[str, Any]:
    return {
        "path": path,
        "local_path": f"{DATA_ROOT}/{path}",
        "source_url": f"{DATASET_BASE}/{path}",
        "size_bytes": size_bytes,
        "expected_sha256": extra.pop("expected_sha256", None),
        "kind": kind,
        **extra,
    }


def build_manifest() -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path, size, reason in ROOT_METADATA:
        files.append(record_metadata(path, size, "metadata", selection_rationale=reason))
    for case_num, size in SUMMARY_SIZES.items():
        case = f"chb{case_num:02d}"
        path = f"{case}/{case}-summary.txt"
        files.append(record_metadata(path, size, "case_summary", case=case,
                                     selection_rationale="Audit complete case annotations and montage metadata."))
    for path, size in SIDECAR_SIZES.items():
        files.append(record_metadata(path, size, "seizure_sidecar", case=path[:5],
                                     selection_rationale="Preserve and verify the selected EDF seizure annotations."))

    edf_files: list[dict[str, Any]] = []
    for (case, seizure_name, seizure_size, seizure_hash, intervals,
         control_name, control_size, control_hash, split) in CASE_SELECTIONS:
        pair = [
            (seizure_name, seizure_size, seizure_hash, "seizure_positive", intervals),
            (control_name, control_size, control_hash, "no_seizure_annotation", []),
        ]
        for name, size, sha, role, events in pair:
            path = f"{case}/{name}"
            rationale = (
                "One seizure-bearing EDF from this case; retain all official summary intervals."
                if events else
                "One separate EDF with zero seizures in the official case summary, for monitoring background."
            )
            edf_files.append(record_metadata(
                path, size, "edf", case=case, role=role, split=split,
                sampling_rate_hz=256, channel_names=None,
                annotated_seizures_sec=[{"start": a, "end": b} for a, b in events],
                expected_sha256=sha, header_verified=False, selection_rationale=rationale,
            ))

    all_files = files + edf_files
    total = sum(item["size_bytes"] for item in all_files)
    if total > TARGET_CAP_BYTES:
        raise SystemExit(f"Planned subset {total} bytes exceeds the 1.8 GiB target.")
    if total >= HARD_CAP_BYTES:
        raise SystemExit(f"Planned subset {total} bytes reaches the 2 GiB hard cap.")
    return {
        "manifest_version": 1,
        "dataset": "CHB-MIT Scalp EEG Database",
        "dataset_version": "1.0.0",
        "doi": "10.13026/C2K01R",
        "license": "Open Data Commons Attribution License v1.0",
        "official_page": "https://physionet.org/content/chbmit/1.0.0/",
        "dataset_base_url": DATASET_BASE,
        "local_root": DATA_ROOT,
        "hard_cap_bytes": HARD_CAP_BYTES,
        "target_cap_bytes": TARGET_CAP_BYTES,
        "planned_total_bytes": total,
        "planned_total_gib": round(total / 1024**3, 9),
        "edf_count": len(edf_files),
        "case_count": len(CASE_SELECTIONS),
        "annotated_event_count": sum(len(row[4]) for row in CASE_SELECTIONS),
        "split_by_case": {
            "train": [row[0] for row in CASE_SELECTIONS if row[-1] == "train"],
            "validation": [row[0] for row in CASE_SELECTIONS if row[-1] == "validation"],
            "test": [row[0] for row in CASE_SELECTIONS if row[-1] == "test"],
        },
        "files": all_files,
    }


def validate_local_source(manifest: dict[str, Any], data_root: Path) -> list[str]:
    """Validate selected choices against the downloaded official index/summaries."""
    records_file = data_root / "RECORDS"
    seizure_records_file = data_root / "RECORDS-WITH-SEIZURES"
    checksums_file = data_root / "SHA256SUMS.txt"
    if not all(path.is_file() for path in (records_file, seizure_records_file, checksums_file)):
        raise SystemExit("Source metadata not present. Download the metadata bundle before source validation.")

    records = {line.strip().replace("\\", "/") for line in records_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    seizure_records = {line.strip().replace("\\", "/") for line in seizure_records_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    checksum_map: dict[str, str] = {}
    for line in checksums_file.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([0-9a-f]{64})\s+\*?(\S+)$", line.strip(), re.IGNORECASE)
        if match:
            checksum_map[match.group(2)] = match.group(1).lower()

    summary_events: dict[str, list[dict[str, int]]] = {}
    for case_num in SUMMARY_SIZES:
        case = f"chb{case_num:02d}"
        path = data_root / case / f"{case}-summary.txt"
        if not path.is_file():
            raise SystemExit(f"Missing official summary: {path}")
        current_file: str | None = None
        starts: dict[int, int] = {}
        ends: dict[int, int] = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.search(r"File Name:\s*(\S+)", line)
            if m:
                if current_file and current_file.endswith(".edf"):
                    key = f"{case}/{current_file}"
                    summary_events[key] = [
                        {"start": starts[n], "end": ends[n]}
                        for n in sorted(starts.keys() & ends.keys())
                    ]
                current_file, starts, ends = m.group(1), {}, {}
                continue
            m = re.search(r"Seizure(?:\s+(\d+))?\s+Start Time:\s*(\d+)", line)
            if m:
                number = int(m.group(1)) if m.group(1) else len(starts) + 1
                starts[number] = int(m.group(2))
            m = re.search(r"Seizure(?:\s+(\d+))?\s+End Time:\s*(\d+)", line)
            if m:
                number = int(m.group(1)) if m.group(1) else len(ends) + 1
                ends[number] = int(m.group(2))
        if current_file and current_file.endswith(".edf"):
            key = f"{case}/{current_file}"
            summary_events[key] = [
                {"start": starts[n], "end": ends[n]}
                for n in sorted(starts.keys() & ends.keys())
            ]

    errors: list[str] = []
    for item in manifest["files"]:
        rel = item["path"]
        if item["kind"] == "edf":
            if rel not in records:
                errors.append(f"Selected EDF absent from RECORDS: {rel}")
            listed_as_seizure = rel in seizure_records
            if bool(item["annotated_seizures_sec"]) != listed_as_seizure:
                errors.append(f"RECORDS-WITH-SEIZURES role mismatch: {rel}")
            observed = summary_events.get(rel)
            expected = item["annotated_seizures_sec"]
            if observed != expected:
                errors.append(f"Summary intervals differ for {rel}: {observed!r} != {expected!r}")
        if item["kind"] != "metadata":
            official_hash = checksum_map.get(rel)
            if official_hash and item.get("expected_sha256") and official_hash != item["expected_sha256"]:
                errors.append(f"Official checksum differs for {rel}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-source", action="store_true",
                        help="check the choices against downloaded official indexes and summaries")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "manifests")
    args = parser.parse_args()
    manifest = build_manifest()
    if args.validate_source:
        errors = validate_local_source(manifest, PROJECT_ROOT / DATA_ROOT)
        if errors:
            raise SystemExit("Source validation failed:\n- " + "\n- ".join(errors))
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "chbmit_subset_manifest.json"
    csv_path = args.out / "chbmit_subset_manifest.csv"
    json_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    fields = ["path", "local_path", "kind", "case", "role", "split", "size_bytes",
              "sampling_rate_hz", "channel_names", "annotated_seizures_sec",
              "expected_sha256", "source_url", "header_verified", "selection_rationale"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for item in manifest["files"]:
            row = dict(item)
            row["channel_names"] = json.dumps(row.get("channel_names"), ensure_ascii=False)
            row["annotated_seizures_sec"] = json.dumps(row.get("annotated_seizures_sec", []), separators=(",", ":"))
            writer.writerow(row)
    print(f"Wrote {len(manifest['files'])} planned files: {json_path} and {csv_path}")
    print(f"Planned total: {manifest['planned_total_bytes']:,} bytes ({manifest['planned_total_gib']:.6f} GiB)")
    print(f"Cases: {manifest['case_count']}; EDFs: {manifest['edf_count']}; annotated events: {manifest['annotated_event_count']}")
    if args.validate_source:
        print("Selected records match downloaded RECORDS, RECORDS-WITH-SEIZURES, summaries, and SHA index.")


if __name__ == "__main__":
    main()
