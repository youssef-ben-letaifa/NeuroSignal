"""Parse the official CHB-MIT indexes and all downloaded case summaries."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "chbmit_subset"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "reports" / "chbmit_index_audit.json"


def parse_summary(path: Path, case: str) -> dict[str, list[dict[str, int]]]:
    result: dict[str, list[dict[str, int]]] = {}
    current: str | None = None
    starts: dict[int, int] = {}
    ends: dict[int, int] = {}

    def finish() -> None:
        if current:
            result[f"{case}/{current}"] = [
                {"start": starts[number], "end": ends[number]}
                for number in sorted(starts.keys() & ends.keys())
            ]

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(r"File Name:\s*(\S+)", line)
        if match:
            finish()
            current = match.group(1).replace("\\", "/")
            starts, ends = {}, {}
            continue
        match = re.search(r"Seizure(?:\s+(\d+))?\s+Start Time:\s*(\d+)", line)
        if match:
            number = int(match.group(1)) if match.group(1) else len(starts) + 1
            starts[number] = int(match.group(2))
        match = re.search(r"Seizure(?:\s+(\d+))?\s+End Time:\s*(\d+)", line)
        if match:
            number = int(match.group(1)) if match.group(1) else len(ends) + 1
            ends[number] = int(match.group(2))
    finish()
    return result


def read_index(path: Path) -> set[str]:
    return {
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--strict", action="store_true",
                        help="exit nonzero if counts or index relationships disagree")
    args = parser.parse_args()
    root = args.data_root

    records = read_index(root / "RECORDS")
    seizure_records = read_index(root / "RECORDS-WITH-SEIZURES")
    summary_events: dict[str, list[dict[str, int]]] = {}
    summary_files: list[str] = []
    missing_summaries: list[str] = []
    for number in range(1, 25):
        case = f"chb{number:02d}"
        path = root / case / f"{case}-summary.txt"
        if not path.is_file():
            missing_summaries.append(str(path))
            continue
        summary_files.append(f"{case}/{case}-summary.txt")
        summary_events.update(parse_summary(path, case))

    summary_record_set = set(summary_events)
    summary_seizure_set = {path for path, events in summary_events.items() if events}
    summary_event_count = sum(len(events) for events in summary_events.values())
    warnings: list[str] = []
    if missing_summaries:
        warnings.append(f"Missing case summaries: {', '.join(missing_summaries)}")
    if records != summary_record_set:
        warnings.append(
            f"RECORDS vs summary file mismatch: {len(records - summary_record_set)} index-only, "
            f"{len(summary_record_set - records)} summary-only"
        )
    if seizure_records != summary_seizure_set:
        warnings.append(
            f"Seizure index vs summary mismatch: {len(seizure_records - summary_seizure_set)} index-only, "
            f"{len(summary_seizure_set - seizure_records)} summary-only"
        )
    if len(records) != 664:
        warnings.append(f"Expected 664 RECORDS entries per PhysioNet description, found {len(records)}")
    if len(seizure_records) != 129:
        warnings.append(f"Expected 129 seizure EDFs per PhysioNet description, found {len(seizure_records)}")
    if summary_event_count != 198:
        warnings.append(f"Expected 198 intervals per current PhysioNet description, found {summary_event_count}")

    subject_info = root / "SUBJECT-INFO"
    subject_info_lines = (
        [line for line in subject_info.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        if subject_info.is_file() else []
    )
    result: dict[str, Any] = {
        "dataset_version": "1.0.0",
        "case_summaries_expected": 24,
        "case_summaries_found": len(summary_files),
        "records_count": len(records),
        "records_with_seizures_count": len(seizure_records),
        "summary_record_count": len(summary_record_set),
        "summary_event_file_count": len(summary_seizure_set),
        "summary_event_count": summary_event_count,
        "records_not_in_case_summaries": sorted(records - summary_record_set),
        "seizure_index_only": sorted(seizure_records - summary_seizure_set),
        "summary_seizure_only": sorted(summary_seizure_set - seizure_records),
        "subject_info_nonempty_lines": len(subject_info_lines),
        "case_summaries": summary_files,
        "seizure_events_by_file": {
            key: events for key, events in sorted(summary_events.items()) if events
        },
        "warnings": warnings,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"Parsed {len(summary_files)} summaries; {len(records)} EDF index entries; "
        f"{len(seizure_records)} seizure EDFs; {summary_event_count} summary intervals."
    )
    print(f"Wrote {args.report}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    if args.strict and warnings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
