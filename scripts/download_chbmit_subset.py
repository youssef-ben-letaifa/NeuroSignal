"""Download only the explicit CHB-MIT manifest, with a project-wide byte cap."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from .select_chbmit_subset import validate_local_source
    from .verify_chbmit_subset import decode_mit_seizures, digest_file
except ImportError:  # Support direct `python scripts/download_chbmit_subset.py` invocation.
    from select_chbmit_subset import validate_local_source
    from verify_chbmit_subset import decode_mit_seizures, digest_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "chbmit_subset_manifest.json"
CHUNK_SIZE = 1024 * 1024


def safe_relative_path(raw: str) -> Path:
    normalized = raw.replace("\\", "/")
    path = Path(normalized)
    if path.is_absolute() or any(part in ("", ".", "..") for part in normalized.split("/")):
        raise ValueError(f"Unsafe manifest path: {raw!r}")
    return path


def tree_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def enforce_byte_cap(current_bytes: int, additional_bytes: int, hard_cap: int) -> int:
    """Return projected bytes or fail before a chunk would cross the cap."""
    if min(current_bytes, additional_bytes) < 0 or hard_cap <= 0:
        raise ValueError("byte counts must be nonnegative and hard_cap must be positive")
    projected = current_bytes + additional_bytes
    if projected > hard_cap:
        raise RuntimeError(f"Hard cap reached: {projected} > {hard_cap} bytes")
    return projected


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remote_size(item: dict[str, Any]) -> int:
    request = Request(item["source_url"], method="HEAD", headers={"User-Agent": "NeuroSignal/0.1"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=45) as response:
                value = response.headers.get("Content-Length")
                if value is None:
                    raise RuntimeError(f"No Content-Length in HEAD response for {item['path']}")
                return int(value)
        except HTTPError as exc:
            if exc.code not in (408, 425, 429, 500, 502, 503, 504) or attempt == 4:
                raise
        except URLError:
            if attempt == 4:
                raise
        time.sleep(min(2**attempt, 16))
    raise RuntimeError(f"Size preflight failed after retries for {item['path']}")


def load_official_hashes(index_path: Path) -> dict[str, str]:
    if not index_path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in index_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^([0-9a-f]{64})\s+\*?(\S+)$", line.strip(), re.IGNORECASE)
        if match:
            values[match.group(2).replace("\\", "/")] = match.group(1).lower()
    return values


def preflight(files: list[dict[str, Any]], workers: int) -> dict[str, int]:
    sizes: dict[str, int] = {}
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(remote_size, item): item for item in files}
        for future in as_completed(futures):
            item = futures[future]
            try:
                actual = future.result()
                expected = int(item["size_bytes"])
                sizes[item["path"]] = actual
                if actual != expected:
                    errors.append(f"{item['path']}: manifest={expected}, remote={actual}")
            except Exception as exc:  # noqa: BLE001 - aggregate independent preflight failures
                errors.append(f"{item['path']}: {type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("Remote size preflight failed:\n- " + "\n- ".join(errors))
    return sizes


def download_one(
    item: dict[str, Any], root: Path, hard_cap: int, official_hashes: dict[str, str],
    byte_state: dict[str, int], byte_lock: Lock,
) -> tuple[int, str]:
    relative = safe_relative_path(item["path"])
    final_path = root / relative
    part_path = final_path.with_name(final_path.name + ".part")
    expected_size = int(item["size_bytes"])
    expected_hash = item.get("expected_sha256") or official_hashes.get(item["path"])

    if final_path.exists():
        actual_size = final_path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(f"Refusing to overwrite {final_path}: {actual_size} != {expected_size} bytes")
        if expected_hash and sha256(final_path) != expected_hash:
            raise RuntimeError(f"Refusing to overwrite checksum-mismatched file: {final_path}")
        return 0, "already complete"

    final_path.parent.mkdir(parents=True, exist_ok=True)
    partial = part_path.stat().st_size if part_path.exists() else 0
    if partial > expected_size:
        raise RuntimeError(f"Partial file is larger than expected; preserving it for inspection: {part_path}")
    headers = {"User-Agent": "NeuroSignal/0.1"}
    if partial:
        headers["Range"] = f"bytes={partial}-"
    request = Request(item["source_url"], headers=headers)
    response = None
    for attempt in range(5):
        try:
            response = urlopen(request, timeout=90)
            break
        except HTTPError as exc:
            if exc.code not in (408, 425, 429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f"Download failed for {item['path']}: {exc}") from exc
        except URLError as exc:
            if attempt == 4:
                raise RuntimeError(f"Download failed for {item['path']}: {exc}") from exc
        delay = min(2**attempt, 16)
        print(f"Transient network error for {item['path']}; retrying in {delay}s ({attempt + 1}/4).")
        time.sleep(delay)
    if response is None:
        raise RuntimeError(f"Download failed for {item['path']}: retry loop ended without a response")

    with response:
        append = partial > 0 and response.status == 206
        if partial and not append:
            # A server that ignored Range returned the full object. Account for
            # truncating the existing partial before replacing its bytes.
            with byte_lock:
                byte_state["total"] -= partial
                part_path.unlink()
            partial = 0
        mode = "ab" if append else "wb"
        written_this_call = 0
        with part_path.open(mode) as output:
            for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
                with byte_lock:
                    current = byte_state["total"]
                    current_partial = part_path.stat().st_size
                    projected = enforce_byte_cap(current, len(chunk), hard_cap)
                    if current_partial + len(chunk) > expected_size:
                        raise RuntimeError(f"Remote body exceeds expected size for {item['path']}")
                    output.write(chunk)
                    byte_state["total"] = projected
                written_this_call += len(chunk)
                if written_this_call and written_this_call % (16 * CHUNK_SIZE) < CHUNK_SIZE:
                    output.flush()
                    print(
                        f"progress: {item['path']} {min(expected_size, partial + written_this_call):,}/"
                        f"{expected_size:,} bytes; tree {byte_state['total']:,}/{hard_cap:,}"
                    )
        actual_size = part_path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(f"Size mismatch for {item['path']}: {actual_size} != {expected_size} bytes")
        if expected_hash:
            actual_hash = sha256(part_path)
            if actual_hash != expected_hash:
                raise RuntimeError(f"SHA-256 mismatch for {item['path']}: {actual_hash} != {expected_hash}")
        os.replace(part_path, final_path)
        return written_this_call, "downloaded"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--preflight-only", action="store_true",
                        help="verify every remote Content-Length without downloading")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--metadata-only", action="store_true",
                       help="download only indexes, summaries, checksums, and selected sidecars")
    phase.add_argument("--only-edf", action="store_true",
                       help="download only the manifest-selected EDF recordings")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--download-workers", type=int, default=4,
                        help="number of simultaneous file transfers (1-8)")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.metadata_only:
        files = [item for item in manifest["files"] if item["kind"] != "edf"]
    elif args.only_edf:
        files = [item for item in manifest["files"] if item["kind"] == "edf"]
        root_for_gate = PROJECT_ROOT / manifest["local_root"]
        metadata = [item for item in manifest["files"] if item["kind"] != "edf"]
        missing = [item["path"] for item in metadata
                   if not (root_for_gate / safe_relative_path(item["path"])).is_file()]
        if missing:
            raise SystemExit("Download metadata before EDFs; missing: " + ", ".join(missing))
        for item in metadata:
            local = root_for_gate / safe_relative_path(item["path"])
            if local.stat().st_size != int(item["size_bytes"]):
                raise SystemExit(f"Metadata size mismatch; do not start EDF download: {item['path']}")
        source_hashes = load_official_hashes(root_for_gate / "SHA256SUMS.txt")
        for item in metadata:
            local = root_for_gate / safe_relative_path(item["path"])
            expected_hash = item.get("expected_sha256") or source_hashes.get(item["path"])
            if expected_hash and digest_file(local) != expected_hash:
                raise SystemExit(f"Metadata checksum mismatch; do not start EDF download: {item['path']}")
            if item["kind"] == "seizure_sidecar":
                observed, _resolution = decode_mit_seizures(local)
                edf_rel = item["path"].removesuffix(".seizures")
                edf_item = next(x for x in manifest["files"] if x["path"] == edf_rel)
                if observed != edf_item["annotated_seizures_sec"]:
                    raise SystemExit(f"Sidecar/summary mismatch; do not start EDF download: {item['path']}")
        source_errors = validate_local_source(manifest, root_for_gate)
        if source_errors:
            raise SystemExit("Metadata source validation failed; no EDFs downloaded:\n- " + "\n- ".join(source_errors))
    else:
        files = manifest["files"]
    root = PROJECT_ROOT / manifest["local_root"]
    cap = int(manifest["hard_cap_bytes"])
    planned = sum(int(item["size_bytes"]) for item in files)
    if planned >= cap:
        raise SystemExit(f"Manifest itself reaches hard cap: {planned:,} >= {cap:,}")

    print(f"Preflighting {len(files)} explicit files against remote Content-Length...")
    preflight(files, args.workers)
    print(f"Remote sizes match. Planned content: {planned:,} bytes ({planned / 1024**3:.6f} GiB).")
    if args.preflight_only:
        return
    if not 1 <= args.download_workers <= 8:
        raise SystemExit("--download-workers must be between 1 and 8")

    root.mkdir(parents=True, exist_ok=True)
    current = tree_bytes(root)
    projected = current
    for item in files:
        target = root / safe_relative_path(item["path"])
        if target.is_file() and target.stat().st_size == int(item["size_bytes"]):
            continue
        part = target.with_name(target.name + ".part")
        existing_partial = part.stat().st_size if part.exists() else 0
        projected += max(0, int(item["size_bytes"]) - existing_partial)
    if projected > cap:
        raise SystemExit(f"Projected bytes {projected:,} exceed hard cap {cap:,}; no download started.")

    print(f"Current data-tree bytes: {current:,}; projected after this run: {projected:,}.")
    downloaded = 0
    hashes = load_official_hashes(root / "SHA256SUMS.txt")
    byte_state = {"total": current}
    byte_lock = Lock()
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
        futures = {
            pool.submit(download_one, item, root, cap, hashes, byte_state, byte_lock): (i, item)
            for i, item in enumerate(files, start=1)
        }
        for future in as_completed(futures):
            index, item = futures[future]
            try:
                count, status = future.result()
                downloaded += count
                print(f"[{index:02d}/{len(files):02d}] {status}: {item['path']} ({item['size_bytes']:,} bytes)")
            except Exception as exc:  # noqa: BLE001 - keep all per-file transfer failures visible
                failures.append(f"{item['path']}: {type(exc).__name__}: {exc}")
                print(f"[{index:02d}/{len(files):02d}] FAILED: {failures[-1]}", file=sys.stderr)
    if failures:
        raise SystemExit("Some transfers failed; partial files are retained for resume:\n- " + "\n- ".join(failures))

    final_total = tree_bytes(root)
    print(f"Run transferred: {downloaded:,} bytes.")
    print(f"Data tree total: {final_total:,} bytes ({final_total / 1024**3:.6f} GiB).")
    print("Next: run scripts/verify_chbmit_subset.py to audit source hashes, annotations, and EDF headers.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted; partial .part files are retained for resume.", file=sys.stderr)
        raise SystemExit(130)
