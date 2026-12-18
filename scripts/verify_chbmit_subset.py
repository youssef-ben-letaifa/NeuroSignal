"""Verify downloaded CHB-MIT files, annotation sidecars, and EDF headers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

try:
    from .select_chbmit_subset import validate_local_source
except ImportError:  # Support direct `python scripts/verify_chbmit_subset.py` invocation.
    from select_chbmit_subset import validate_local_source

from neurosignal.data.chbmit import decode_mit_seizures, intervals_as_dicts
from neurosignal.data.edf import read_edf_metadata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "chbmit_subset_manifest.json"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "reports" / "chbmit_subset_validation.json"
CHUNK_SIZE = 1024 * 1024


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_hashes(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^([0-9a-f]{64})\s+\*?(\S+)$", line.strip(), re.IGNORECASE)
        if match:
            values[match.group(2).replace("\\", "/")] = match.group(1).lower()
    return values


def update_manifest_outputs(manifest: dict[str, Any], json_path: Path, csv_path: Path) -> None:
    json_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    columns = ["path", "local_path", "kind", "case", "role", "split", "size_bytes",
               "sampling_rate_hz", "channel_names", "annotated_seizures_sec",
               "expected_sha256", "source_url", "header_verified", "selection_rationale"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for item in manifest["files"]:
            row = dict(item)
            row["channel_names"] = json.dumps(row.get("channel_names"), ensure_ascii=False)
            row["annotated_seizures_sec"] = json.dumps(row.get("annotated_seizures_sec", []), separators=(",", ":"))
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--require-edf", action="store_true",
                        help="fail unless every planned EDF is present and its header is parsed")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    root = PROJECT_ROOT / manifest["local_root"]
    hashes = load_hashes(root / "SHA256SUMS.txt")
    failures: list[str] = []
    verified_files: list[dict[str, Any]] = []
    edf_metadata: dict[str, dict[str, Any]] = {}
    sidecar_audit: list[dict[str, Any]] = []

    source_errors = validate_local_source(manifest, root)
    failures.extend(source_errors)
    for item in manifest["files"]:
        local = root / item["path"]
        if not local.is_file():
            if item["kind"] == "edf" and not args.require_edf:
                continue
            failures.append(f"Missing planned file: {item['path']}")
            continue
        size = local.stat().st_size
        if size != int(item["size_bytes"]):
            failures.append(f"Size mismatch: {item['path']}: {size} != {item['size_bytes']}")
            continue
        expected_hash = item.get("expected_sha256") or hashes.get(item["path"])
        actual_hash = digest_file(local)
        if expected_hash and actual_hash != expected_hash:
            failures.append(f"SHA-256 mismatch: {item['path']}")
            continue
        verified_files.append({"path": item["path"], "size_bytes": size, "sha256": actual_hash})

        if item["kind"] == "edf":
            header = read_edf_metadata(local)
            metadata = {
                "file_size_bytes": header.file_size_bytes,
                "header_bytes": header.header_bytes,
                "data_record_count": header.data_records,
                "data_record_duration_sec": header.record_duration_sec,
                "duration_sec": header.duration_sec,
                "signal_count": len(header.channels),
                "channel_names": header.channel_names,
                "physical_units": [channel.physical_unit for channel in header.channels],
                "samples_per_record": [channel.samples_per_record for channel in header.channels],
                "channel_sample_rates_hz": [channel.sample_rate_hz for channel in header.channels],
                "unique_sample_rates_hz": header.sample_rates_hz,
            }
            edf_metadata[item["path"]] = metadata
            item["channel_names"] = metadata["channel_names"]
            item["sampling_rate_hz"] = metadata["unique_sample_rates_hz"]
            item["header_verified"] = True
            if any(rate != 256 for rate in metadata["unique_sample_rates_hz"]):
                failures.append(f"Unexpected sample rate in {item['path']}: {metadata['unique_sample_rates_hz']}")

        if item["kind"] == "seizure_sidecar":
            observed_intervals, resolution = decode_mit_seizures(local)
            observed = intervals_as_dicts(observed_intervals)
            edf_rel = item["path"].removesuffix(".seizures")
            edf_item = next(x for x in manifest["files"] if x["path"] == edf_rel)
            expected = edf_item["annotated_seizures_sec"]
            matches = observed == expected
            sidecar_audit.append({
                "sidecar": item["path"],
                "time_resolution_hz": resolution,
                "decoded_intervals_sec": observed,
                "summary_intervals_sec": expected,
                "matches_summary": matches,
            })
            if not matches:
                failures.append(f"Sidecar and summary intervals differ: {item['path']}")

    if args.require_edf:
        missing = [x["path"] for x in manifest["files"]
                   if x["kind"] == "edf" and x["path"] not in edf_metadata]
        if missing:
            failures.append("EDFs not validated: " + ", ".join(missing))
    root_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if root_bytes >= int(manifest["hard_cap_bytes"]):
        failures.append(f"Dataset tree reaches/exceeds hard cap: {root_bytes}")

    report: dict[str, Any] = {
        "dataset_version": manifest["dataset_version"],
        "data_root": root.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
        "planned_files": len(manifest["files"]),
        "verified_files": len(verified_files),
        "verified_bytes": root_bytes,
        "verified_bytes_gib": round(root_bytes / 1024**3, 9),
        "case_count": manifest["case_count"],
        "annotated_event_count": manifest["annotated_event_count"],
        "edf_metadata": edf_metadata,
        "sidecar_audit": sidecar_audit,
        "verified_file_hashes": verified_files,
        "failures": failures,
        "complete": not failures and (not args.require_edf or len(edf_metadata) == manifest["edf_count"]),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if edf_metadata:
        update_manifest_outputs(manifest, args.manifest,
                                args.manifest.with_suffix(".csv"))
    print(f"Verified {len(verified_files)} files; data tree {root_bytes:,} bytes ({root_bytes / 1024**3:.6f} GiB).")
    print(f"Decoded {len(sidecar_audit)} selected annotation sidecars; all match summaries: "
          f"{all(x['matches_summary'] for x in sidecar_audit)}")
    if edf_metadata:
        print(f"Parsed {len(edf_metadata)} EDF headers; channel metadata written to the manifest and {args.report}.")
    print(f"Wrote {args.report}")
    for failure in failures:
        print(f"ERROR: {failure}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
