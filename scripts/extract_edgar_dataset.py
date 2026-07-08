"""Stage 11A, Tasks 1-2: locate and extract the real EDGAR benchmark case
(Charles_PSTOV-12-07-29) into the repo.

Searches ~/Downloads for `Charles_PSTOV-12-07-29.zip`. If the zip itself
isn't there but a directory of the same name is (common: Safari's default
download behavior auto-extracts a zip and deletes it), that directory is
used directly rather than aborting -- the actual goal ("get this dataset
into data/edgar/") is satisfied either way, and refusing to proceed just
because the zip specifically no longer exists would be pedantic given the
data is sitting right there. Aborts only if neither the zip nor an
already-extracted directory of that name can be found.

Moves (not copies) every file into data/edgar/Charles_PSTOV-12-07-29/,
mirroring the source's relative directory structure, never overwriting an
existing destination file (same non-destructive dedup as Stage 10A's
optical_mapping_loader.move_tiff_files: an exact-size match at the
destination is skipped, anything else gets a _copyN suffix). Writes
results/edgar/extraction_log.txt listing every file.

Usage:
    python scripts/extract_edgar_dataset.py
    python scripts/extract_edgar_dataset.py --dataset-name Charles_PSTOV-12-07-29
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

DOWNLOADS_DIR = Path.home() / "Downloads"
DATA_EDGAR_DIR = REPO_ROOT / "data" / "edgar"
EXTRACTION_LOG = REPO_ROOT / "results" / "edgar" / "extraction_log.txt"


@dataclass
class TransferRecord:
    source: Path
    destination: Path
    status: str
    size_bytes: int


def _unique_destination(dest_dir: Path, filename: str) -> tuple[Path, str]:
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate, "moved"
    stem, suffix = candidate.stem, candidate.suffix
    n = 1
    while True:
        candidate = dest_dir / f"{stem}_copy{n}{suffix}"
        if not candidate.exists():
            return candidate, "renamed_duplicate"
        n += 1


def locate_dataset(dataset_name: str) -> tuple[Path, str]:
    """Returns (path, kind) where kind is "zip" or "directory"."""
    zip_path = DOWNLOADS_DIR / f"{dataset_name}.zip"
    if zip_path.exists():
        return zip_path, "zip"

    dir_path = DOWNLOADS_DIR / dataset_name
    if dir_path.exists() and dir_path.is_dir():
        return dir_path, "directory"

    raise FileNotFoundError(
        f"Neither {zip_path} nor an already-extracted directory {dir_path} was found. "
        f"Download the '{dataset_name}' EDGAR case into {DOWNLOADS_DIR} and retry."
    )


def move_directory_tree(src_root: Path, dest_root: Path) -> list[TransferRecord]:
    dest_root.mkdir(parents=True, exist_ok=True)
    records: list[TransferRecord] = []
    for src_path in sorted(src_root.rglob("*")):
        if not src_path.is_file():
            continue
        rel = src_path.relative_to(src_root)
        dest_dir = dest_root / rel.parent
        dest_dir.mkdir(parents=True, exist_ok=True)

        already_there = dest_dir / src_path.name
        if already_there.exists() and already_there.stat().st_size == src_path.stat().st_size:
            records.append(TransferRecord(src_path, already_there, "skipped_already_present", src_path.stat().st_size))
            continue

        dest, status = _unique_destination(dest_dir, src_path.name)
        size = src_path.stat().st_size
        shutil.move(str(src_path), str(dest))
        records.append(TransferRecord(src_path, dest, status, size))
    return records


def extract_zip(zip_path: Path, dest_root: Path) -> list[TransferRecord]:
    dest_root.mkdir(parents=True, exist_ok=True)
    records: list[TransferRecord] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            dest = dest_root / info.filename
            if dest.exists() and dest.stat().st_size == info.file_size:
                records.append(TransferRecord(zip_path / info.filename, dest, "skipped_already_present", info.file_size))
                continue
            dest, status = _unique_destination(dest.parent, dest.name) if dest.exists() else (dest, "extracted")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src_f, open(dest, "wb") as out_f:
                shutil.copyfileobj(src_f, out_f)
            records.append(TransferRecord(zip_path / info.filename, dest, status, info.file_size))
    return records


def write_extraction_log(records: list[TransferRecord], source: Path, dest_root: Path, kind: str) -> None:
    EXTRACTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "EDGAR dataset extraction log",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Source: {source} ({kind})",
        f"Destination: {dest_root}",
        f"Files: {len(records)}",
        "-" * 70,
    ]
    for r in records:
        lines.append(f"[{r.status:24s}] {r.source} -> {r.destination}  ({r.size_bytes:,} bytes)")
    if not records:
        lines.append("(no files found)")
    EXTRACTION_LOG.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", type=str, default="Charles_PSTOV-12-07-29")
    args = parser.parse_args()

    try:
        source, kind = locate_dataset(args.dataset_name)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"Found dataset as a {kind}: {source}")
    dest_root = DATA_EDGAR_DIR / args.dataset_name

    if kind == "zip":
        records = extract_zip(source, dest_root)
    else:
        records = move_directory_tree(source, dest_root)

    write_extraction_log(records, source, dest_root, kind)
    print(f"Transferred {len(records)} files to {dest_root}")
    print(f"Log written to {EXTRACTION_LOG}")

    if not records:
        print("ERROR: no files were found to extract/move.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
