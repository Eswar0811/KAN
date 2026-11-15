"""Task 9: independent validation pass over an exported optical-mapping
processed directory (Stage 10D's Sham 4Hz by default, but generic over
`--processed-dir` -- the same check applies unmodified to Stage 10A's Sham
2Hz export).

`scripts/run_optical_mapping_pipeline.py` already validates each recording
inline (`validate_recording`, embedded in `metadata.json`); this script is a
second, independent pass reading only the exported
`{movie,activation_map,mask,cv_map}.npy` + `metadata.json` files directly off
disk -- it does not reuse `validate_recording`'s in-memory checks, so a bug
in the export step itself (wrong dtype, truncated write, ...) would still be
caught. Read-only: never modifies a processed recording.

Usage:
    python scripts/validate_optical_mapping_export.py --processed-dir data/processed/optical_mapping/sham/4Hz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

REQUIRED_FILES = ("movie.npy", "activation_map.npy", "mask.npy", "cv_map.npy", "metadata.json")


def validate_one(rec_dir: Path) -> list[str]:
    issues: list[str] = []
    missing = [f for f in REQUIRED_FILES if not (rec_dir / f).exists()]
    if missing:
        return [f"missing file(s): {missing}"]

    movie = np.load(rec_dir / "movie.npy")
    activation_map = np.load(rec_dir / "activation_map.npy")
    mask = np.load(rec_dir / "mask.npy")
    cv_map = np.load(rec_dir / "cv_map.npy")
    metadata = json.loads((rec_dir / "metadata.json").read_text())

    if np.isnan(movie).any():
        issues.append(f"movie.npy contains {int(np.isnan(movie).sum())} NaN value(s)")
    if np.isinf(movie).any():
        issues.append(f"movie.npy contains {int(np.isinf(movie).sum())} Inf value(s)")
    if np.isinf(activation_map).any():
        issues.append("activation_map.npy contains Inf values (expected finite or NaN only)")
    if np.isinf(cv_map).any():
        issues.append("cv_map.npy contains Inf values (expected finite or NaN only)")

    expected_shape = (metadata["frames_used"], metadata["height"], metadata["width"])
    if movie.shape[:3] != expected_shape:
        issues.append(f"movie.npy shape {movie.shape} != expected {expected_shape} (from metadata frames_used/height/width)")
    if mask.shape != (metadata["height"], metadata["width"]):
        issues.append(f"mask.npy shape {mask.shape} != expected {(metadata['height'], metadata['width'])}")
    if activation_map.shape != mask.shape:
        issues.append(f"activation_map.npy shape {activation_map.shape} != mask.npy shape {mask.shape}")
    if cv_map.shape != mask.shape:
        issues.append(f"cv_map.npy shape {cv_map.shape} != mask.npy shape {mask.shape}")

    if mask.dtype != np.bool_:
        issues.append(f"mask.npy dtype {mask.dtype} != expected bool")

    activated_fraction = float(np.isfinite(activation_map[mask]).mean()) if mask.any() else 0.0
    if activated_fraction < 0.01:
        issues.append(f"activation_map.npy has almost no activated pixels within the ROI ({activated_fraction:.2%})")

    valid_cv = np.isfinite(cv_map)
    if valid_cv.any() and (cv_map[valid_cv] <= 0).any():
        issues.append("cv_map.npy contains non-positive finite values")

    required_meta_keys = ("recording_id", "n_frames", "height", "width", "dt_seconds", "conduction_velocity", "validation_ok")
    missing_meta = [k for k in required_meta_keys if k not in metadata]
    if missing_meta:
        issues.append(f"metadata.json missing expected key(s): {missing_meta}")
    elif not metadata["validation_ok"]:
        issues.append(f"metadata.json reports validation_ok=False: {metadata.get('validation_issues')}")

    return issues


def write_validation_report(results: dict, path: Path, processed_dir: Path) -> None:
    n = len(results)
    n_failed = sum(1 for issues in results.values() if issues)
    lines = [
        "# Optical Mapping Export -- Independent Validation Report", "",
        f"Processed directory: `{processed_dir}`",
        f"Recordings checked: {n}",
        f"Passed: {n - n_failed}/{n}", "",
        "Checks performed per recording: no NaNs, no Infs, correct array dimensions "
        "(movie/mask/activation_map/cv_map consistent with metadata), correct/complete "
        "metadata, non-trivial activation coverage, physically valid (positive) CV values. "
        "Independent of (does not reuse) `run_optical_mapping_pipeline.py`'s inline "
        "`validate_recording` check.", "",
        "| recording | status | issues |", "|---|---|---|",
    ]
    for rid, issues in sorted(results.items()):
        status = "PASS" if not issues else "FAIL"
        detail = "; ".join(issues) if issues else "-"
        lines.append(f"| {rid} | {status} | {detail} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "optical_mapping" / "sham" / "4Hz")
    parser.add_argument("--out", type=Path, default=None, help="Defaults to results/optical_mapping/<freq>/validation_report.md based on --processed-dir's name.")
    args = parser.parse_args()

    if not args.processed_dir.exists():
        print(f"ERROR: {args.processed_dir} does not exist. Run scripts/run_optical_mapping_pipeline.py first.", file=sys.stderr)
        return 1

    rec_dirs = sorted(d for d in args.processed_dir.iterdir() if d.is_dir())
    if not rec_dirs:
        print(f"ERROR: no processed recordings found under {args.processed_dir}.", file=sys.stderr)
        return 1

    results = {}
    for rec_dir in rec_dirs:
        issues = validate_one(rec_dir)
        results[rec_dir.name] = issues
        print(f"  [{'PASS' if not issues else 'FAIL'}] {rec_dir.name}" + (f": {issues}" if issues else ""))

    out_path = args.out or (REPO_ROOT / "results" / "optical_mapping" / args.processed_dir.name / "validation_report.md")
    write_validation_report(results, out_path, args.processed_dir)
    print(f"\nValidation report written to {out_path}")

    n_failed = sum(1 for issues in results.values() if issues)
    if n_failed:
        print(f"WARNING: {n_failed}/{len(results)} recording(s) failed validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
