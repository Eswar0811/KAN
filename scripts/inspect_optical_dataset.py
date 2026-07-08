"""Stage 10A, Tasks 1-6: ingest the Sham 2Hz optical-mapping TIFF recordings
from ~/Downloads into the repo, then inspect and visually verify every file.

Steps:
    1. Create data/optical_mapping/sham/2Hz/ if missing.
    2. Move every *2Hz*.tif in ~/Downloads into it (never overwriting; exact
       duplicate names get a _copy1/_copy2 suffix), logging every transfer.
    3. Verify at least one TIFF is present (abort otherwise).
    4-5. Inspect every TIFF's header (frames, dims, dtype, compression,
       metadata, ...) -> results/optical_mapping/inspection/{inspection.json,
       dataset_summary.txt}.
    6. Save first/middle/last frame PNGs + a subsampled movie.gif per
       recording -> results/optical_mapping/inspection/<recording>/.

Does not touch preprocessing, activation time, or conduction velocity -- see
scripts/run_optical_mapping_pipeline.py for that (Stage 10A, Tasks 7-14).

Usage:
    python scripts/inspect_optical_dataset.py
    python scripts/inspect_optical_dataset.py --downloads-dir /path/to/dir
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.optical_mapping_loader import DEFAULT_PATTERN, discover_tiff_files, move_tiff_files, recording_id
from src.diagnostics.inspect_tiff import inspect_dataset, save_visual_verification

DEST_DIR = REPO_ROOT / "data" / "optical_mapping" / "sham" / "2Hz"
TRANSFER_LOG = REPO_ROOT / "results" / "optical_mapping" / "file_transfer_log.txt"
INSPECTION_DIR = REPO_ROOT / "results" / "optical_mapping" / "inspection"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--pattern", type=str, default=DEFAULT_PATTERN)
    args = parser.parse_args()

    # Tasks 1-2: create destination dir, move matching TIFFs, log transfers.
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    records = move_tiff_files(args.downloads_dir, DEST_DIR, args.pattern, log_path=TRANSFER_LOG)
    print(f"Transfer log written to {TRANSFER_LOG}")
    for r in records:
        print(f"  [{r.status}] {r.source.name} -> {r.destination}")

    # Task 3: verify. Files may already have been present from a prior run,
    # so re-discover in the destination rather than trusting `records` alone.
    dataset_files = discover_tiff_files(DEST_DIR, args.pattern)
    print(f"Found: {len(dataset_files)} TIFF files")
    if len(dataset_files) == 0:
        print(f"ERROR: no TIFF files matching '{args.pattern}' found in {DEST_DIR}. Aborting.", file=sys.stderr)
        return 1

    # Tasks 4-5: header-only inspection.
    print(f"Inspecting {len(dataset_files)} recordings...")
    results = inspect_dataset(dataset_files, INSPECTION_DIR)
    n_warnings = sum(1 for r in results if not r.consistency_ok)
    print(f"Inspection written to {INSPECTION_DIR}/inspection.json and dataset_summary.txt "
          f"({n_warnings} file(s) with consistency warnings)")

    # Task 6: visual verification per recording.
    for path in dataset_files:
        rid = recording_id(path)
        out_dir = INSPECTION_DIR / rid
        print(f"  Visual verification: {rid} -> {out_dir}")
        save_visual_verification(path, out_dir)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
