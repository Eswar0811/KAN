"""Stage 10A, Tasks 1-6: ingest Sham optical-mapping TIFF recordings from
~/Downloads into the repo, then inspect and visually verify every file.

Steps:
    1. Create the destination dataset dir if missing (default:
       data/optical_mapping/sham/2Hz/).
    2. Move every file matching --pattern in ~/Downloads into it (never
       overwriting; exact duplicate names get a _copy1/_copy2 suffix),
       logging every transfer.
    3. Verify at least one TIFF is present (abort otherwise).
    4-5. Inspect every TIFF's header (frames, dims, dtype, compression,
       metadata, ...) -> <inspection-dir>/{inspection.json,
       dataset_summary.txt, directory_tree.txt}.
    6. Save first/middle/last frame PNGs + a subsampled movie.gif per
       recording -> <inspection-dir>/<recording>/.

Does not touch preprocessing, activation time, or conduction velocity -- see
scripts/run_optical_mapping_pipeline.py for that (Stage 10A, Tasks 7-14).

`--dest-dir`/`--transfer-log`/`--inspection-dir` default to Stage 10A's
original Sham 2Hz locations (unchanged, backward-compatible), so
`python scripts/inspect_optical_dataset.py` with no arguments behaves exactly
as before -- pass a `--pattern`/`--dest-dir`/... triple to target a different
pacing frequency (e.g. Stage 10D's Sham 4Hz) without touching the 2Hz output.

Usage:
    python scripts/inspect_optical_dataset.py
    python scripts/inspect_optical_dataset.py --downloads-dir /path/to/dir
    python scripts/inspect_optical_dataset.py --pattern "*4Hz*.tif" \\
        --dest-dir data/optical_mapping/sham/4Hz \\
        --transfer-log results/optical_mapping/4Hz/file_transfer_log.txt \\
        --inspection-dir results/optical_mapping/4Hz/inspection
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.optical_mapping_loader import DEFAULT_PATTERN, copy_tiff_files, discover_tiff_files, move_tiff_files, recording_id
from src.diagnostics.inspect_tiff import inspect_dataset, save_visual_verification

DEFAULT_DEST_DIR = REPO_ROOT / "data" / "optical_mapping" / "sham" / "2Hz"
DEFAULT_TRANSFER_LOG = REPO_ROOT / "results" / "optical_mapping" / "file_transfer_log.txt"
DEFAULT_INSPECTION_DIR = REPO_ROOT / "results" / "optical_mapping" / "inspection"


def write_directory_tree(root: Path, out_path: Path) -> None:
    lines = [str(root)]
    if root.exists():
        for path in sorted(root.rglob("*")):
            depth = len(path.relative_to(root).parts) - 1
            marker = "  " * depth + "├── "
            suffix = "/" if path.is_dir() else f"  ({path.stat().st_size:,} bytes)"
            lines.append(f"{marker}{path.name}{suffix}")
    else:
        lines.append("  (does not exist)")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--downloads-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--pattern", type=str, default=DEFAULT_PATTERN)
    parser.add_argument("--dest-dir", type=Path, default=DEFAULT_DEST_DIR)
    parser.add_argument("--transfer-log", type=Path, default=DEFAULT_TRANSFER_LOG)
    parser.add_argument("--inspection-dir", type=Path, default=DEFAULT_INSPECTION_DIR)
    parser.add_argument(
        "--copy", action="store_true",
        help="Copy source TIFFs into --dest-dir instead of moving them (source files are left in "
             "place in --downloads-dir). Default (unset) preserves Stage 10A's original move "
             "behavior; pass this for datasets where the raw files must not be removed from source.",
    )
    args = parser.parse_args()

    dest_dir, transfer_log, inspection_dir = args.dest_dir, args.transfer_log, args.inspection_dir

    # Tasks 1-2: create destination dir, move/copy matching TIFFs, log transfers.
    dest_dir.mkdir(parents=True, exist_ok=True)
    transfer_fn = copy_tiff_files if args.copy else move_tiff_files
    records = transfer_fn(args.downloads_dir, dest_dir, args.pattern, log_path=transfer_log)
    print(f"Transfer log written to {transfer_log}")
    for r in records:
        print(f"  [{r.status}] {r.source.name} -> {r.destination}")

    # Task 3: verify. Files may already have been present from a prior run,
    # so re-discover in the destination rather than trusting `records` alone.
    dataset_files = discover_tiff_files(dest_dir, args.pattern)
    print(f"Found: {len(dataset_files)} TIFF files")
    if len(dataset_files) == 0:
        print(f"ERROR: no TIFF files matching '{args.pattern}' found in {dest_dir}. Aborting.", file=sys.stderr)
        return 1
    freq_match = re.search(r"\d+Hz", args.pattern)
    freq_label = freq_match.group(0) if freq_match else args.pattern
    print(f"Found {len(dataset_files)} Sham {freq_label} recordings")

    # Tasks 4-5: header-only inspection.
    print(f"Inspecting {len(dataset_files)} recordings...")
    results = inspect_dataset(dataset_files, inspection_dir)
    n_warnings = sum(1 for r in results if not r.consistency_ok)
    print(f"Inspection written to {inspection_dir}/inspection.json and dataset_summary.txt "
          f"({n_warnings} file(s) with consistency warnings)")
    write_directory_tree(dest_dir, inspection_dir / "directory_tree.txt")
    print(f"Directory tree written to {inspection_dir}/directory_tree.txt")

    # Task 6: visual verification per recording.
    for path in dataset_files:
        rid = recording_id(path)
        out_dir = inspection_dir / rid
        print(f"  Visual verification: {rid} -> {out_dir}")
        save_visual_verification(path, out_dir)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
