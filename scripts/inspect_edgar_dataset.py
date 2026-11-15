"""Stage 11: discover and inspect one EDGAR/ECGI benchmark case.

Scans a case directory (see src/data/edgar_loader.py for the discovery/
classification logic and the EDGAR User's Guide's documented file
conventions), assembles the most plausible heart/torso geometry + electrode
positions + signal recording, and writes a dataset summary plus quick
visual-verification figures -- mirroring Stage 10A's
scripts/inspect_optical_dataset.py, adapted for EDGAR's mesh/signal formats
instead of TIFF movies.

Does not evaluate any model -- see scripts/run_edgar_validation.py for that.

Usage:
    python scripts/inspect_edgar_dataset.py --case-dir data/edgar/<case_name>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ecgi_geometry import mesh_statistics, plot_mesh_surface
from src.data.edgar_loader import dataset_summary, load_edgar_case

DEFAULT_CASE_DIR = REPO_ROOT / "data" / "edgar"
DISCOVERY_DIR = REPO_ROOT / "results" / "edgar" / "discovery"


def write_directory_tree(case_dir: Path, out_path: Path) -> None:
    lines = [str(case_dir)]
    for path in sorted(case_dir.rglob("*")):
        depth = len(path.relative_to(case_dir).parts) - 1
        marker = "  " * depth + ("├── " if depth >= 0 else "")
        suffix = "/" if path.is_dir() else f"  ({path.stat().st_size:,} bytes)"
        lines.append(f"{marker}{path.name}{suffix}")
    out_path.write_text("\n".join(lines) + "\n")


def write_dataset_summary_txt(summary: dict, case: object, out_path: Path) -> None:
    lines = [
        "EDGAR Dataset -- Discovery Summary",
        f"Case root: {summary['root']}",
        f"Total files: {summary['n_files_total']}",
        "",
        "Files by category:",
    ]
    for category, count in sorted(summary["counts_by_category"].items()):
        lines.append(f"  {category}: {count}")
    lines += [
        "",
        f"Heart mesh loaded: {case.heart_mesh is not None}"
        + (f" ({case.heart_mesh.n_points} points, {case.heart_mesh.n_faces} faces, index convention: {case.heart_mesh.index_convention_detected})" if case.heart_mesh else ""),
        f"Torso mesh loaded: {case.torso_mesh is not None}"
        + (f" ({case.torso_mesh.n_points} points, {case.torso_mesh.n_faces} faces, index convention: {case.torso_mesh.index_convention_detected})" if case.torso_mesh else ""),
        f"Electrode positions: {case.electrode_positions.shape[0] if case.electrode_positions is not None else 0}",
        f"Signal: {f'{case.signal.n_channels} channels x {case.signal.n_samples} samples (units={case.signal.units})' if case.signal is not None else 'none found'}",
        f"Reference activation map directly provided: {case.activation_map is not None}",
    ]
    out_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE_DIR)
    args = parser.parse_args()

    case_dir = args.case_dir
    if not case_dir.exists():
        print(f"ERROR: {case_dir} does not exist. Place one EDGAR benchmark case's files there "
              f"(e.g. after extracting its zip download).", file=sys.stderr)
        return 1

    print(f"Discovering files under {case_dir} ...")
    summary = dataset_summary(case_dir)
    print(f"Found {summary['n_files_total']} files:")
    for category, count in sorted(summary["counts_by_category"].items()):
        print(f"  {category}: {count}")

    DISCOVERY_DIR.mkdir(parents=True, exist_ok=True)

    print("\nAssembling case (heart/torso mesh, electrodes, signal) ...")
    case = load_edgar_case(case_dir)
    print("Assumptions made:")
    for a in case.assumptions:
        print(f"  - {a}")

    inspection = {"dataset_summary": summary, "case_summary": case.to_summary_dict()}
    (DISCOVERY_DIR / "inspection.json").write_text(json.dumps(inspection, indent=2, default=str))
    write_dataset_summary_txt(summary, case, DISCOVERY_DIR / "dataset_summary.txt")
    write_directory_tree(case_dir, DISCOVERY_DIR / "directory_tree.txt")
    (DISCOVERY_DIR / "assumptions.log").write_text("\n".join(case.assumptions) + "\n" if case.assumptions else "(no heuristic assumptions were needed)\n")
    print(f"\nWrote {DISCOVERY_DIR}/{{inspection.json, dataset_summary.txt, directory_tree.txt, assumptions.log}}")

    if case.heart_mesh is not None:
        stats = mesh_statistics(case.heart_mesh)
        print(f"\nHeart mesh: {stats['n_points']} points, {stats['n_faces']} faces, "
              f"surface_area={stats.get('surface_area', float('nan')):.2f}, "
              f"index_convention={case.heart_mesh.index_convention_detected}")
        plot_mesh_surface(case.heart_mesh, DISCOVERY_DIR / "heart_mesh_preview.png", title="Heart mesh")
        print(f"  Saved {DISCOVERY_DIR / 'heart_mesh_preview.png'}")
    else:
        print("\nWARNING: no heart mesh could be loaded -- check assumptions.log.", file=sys.stderr)

    if case.torso_mesh is not None:
        plot_mesh_surface(case.torso_mesh, DISCOVERY_DIR / "torso_mesh_preview.png", title="Torso mesh")
        print(f"  Saved {DISCOVERY_DIR / 'torso_mesh_preview.png'}")

    if case.signal is not None:
        print(f"\nSignal: {case.signal.n_channels} channels x {case.signal.n_samples} samples "
              f"(units={case.signal.units}, label={case.signal.label})")

    if case.electrode_positions is not None:
        print(f"Electrodes: {case.electrode_positions.shape[0]} positions")

    if case.heart_mesh is None and case.signal is None:
        print("\nERROR: neither a heart mesh nor a signal recording could be found/loaded -- "
              "nothing to validate against. Aborting.", file=sys.stderr)
        return 1

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
