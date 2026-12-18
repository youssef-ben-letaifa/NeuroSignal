"""Size-gated download of the official EpiNT checkpoint into local storage."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "braindecode/epint-pretrained"
ALLOW_PATTERNS = ["config.json", "README.md", "LICENSE", "model.safetensors", "*.safetensors"]
DEFAULT_MAX_BYTES = 512 * 1024 * 1024


def _size(sibling) -> int | None:
    size = getattr(sibling, "size", None)
    if size is None:
        size = getattr(getattr(sibling, "lfs", None), "size", None)
    return int(size) if size is not None else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "checkpoints" / "epint-pretrained")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES,
                        help="Refuse to download if selected files exceed this size (default: 512 MiB)")
    parser.add_argument("--dry-run", action="store_true", help="Check file sizes and revision without downloading")
    args = parser.parse_args()
    if args.max_bytes <= 0:
        parser.error("--max-bytes must be positive")

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise SystemExit("Install the [pretrained] extra before downloading EpiNT") from exc

    info = HfApi().model_info(args.repo_id, revision=args.revision, files_metadata=True)
    selected = [sibling for sibling in info.siblings if any(
        sibling.rfilename == pattern or (pattern.startswith("*") and sibling.rfilename.endswith(pattern[1:]))
        for pattern in ALLOW_PATTERNS
    )]
    entries = [{"path": sibling.rfilename, "size_bytes": _size(sibling)} for sibling in selected]
    if not any(entry["path"].endswith(".safetensors") for entry in entries):
        raise SystemExit("No safetensors checkpoint found in the official model repository")
    unknown = [entry["path"] for entry in entries if entry["size_bytes"] is None]
    if unknown:
        raise SystemExit(f"Remote size unavailable; refusing unsafe download: {unknown}")
    total = sum(entry["size_bytes"] for entry in entries)
    print(json.dumps({"repo_id": args.repo_id, "revision": info.sha,
                      "output": str(args.output.resolve()), "files": entries,
                      "estimated_bytes": total, "max_bytes": args.max_bytes,
                      "dry_run": args.dry_run}, indent=2))
    if total > args.max_bytes:
        raise SystemExit(f"Checkpoint files exceed --max-bytes ({total} > {args.max_bytes})")
    if args.dry_run:
        return 0
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output directory is not empty; preserving existing files: {args.output}")

    resolved = snapshot_download(
        repo_id=args.repo_id,
        revision=info.sha,
        local_dir=args.output,
        allow_patterns=ALLOW_PATTERNS,
    )
    downloaded = []
    for entry in entries:
        path = Path(resolved) / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["size_bytes"]:
            raise SystemExit(f"Downloaded checkpoint file failed size validation: {entry['path']}")
        downloaded.append({**entry, "sha256": _sha256(path)})
    report = {
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "repo_id": args.repo_id,
        "revision": info.sha,
        "local_dir": str(Path(resolved).resolve()),
        "files": downloaded,
        "total_bytes": sum(item["size_bytes"] for item in downloaded),
        "license": "MIT per official model card",
    }
    report_path = Path(resolved) / "model_download_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified checkpoint files; report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
