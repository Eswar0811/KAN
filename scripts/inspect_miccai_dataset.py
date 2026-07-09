"""Task 1: automatically locate and inspect one MICCAI Left Atrium dataset.

Mirrors scripts/inspect_edgar_dataset.py's pattern: discover files under a
set of candidate roots (see src/data/miccai_loader.py -- classification is by
file extension and, for surface meshes, actual scalar-field contents, never
by filename convention alone), determine mesh type / surface vs volumetric /
segmentation / labels / coordinate system, and write a dataset summary plus a
quick visual-verification figure.

Does not evaluate any model -- see scripts/run_miccai_validation.py for that.
Honestly reports "no dataset found" (exit code 0, not an error) when nothing
has been placed under any search path yet -- that is the correct behavior of
automatic discovery, not a bug.

Usage:
    python scripts/inspect_miccai_dataset.py [--search-path PATH ...] [--config configs/miccai_preprocessing.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ecgi_geometry import plot_mesh_surface
from src.data.miccai_geometry import (
    la_mesh_statistics,
    load_la_mesh,
    load_scar_labels,
    load_segmentation_volume,
    segmentation_to_surface_mesh,
    write_mesh_vtk,
)
from src.data.miccai_loader import DiscoveredFile, dataset_summary, discover_miccai_dataset

DISCOVERY_DIR = REPO_ROOT / "results" / "miccai" / "discovery"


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


def write_dataset_summary_txt(discovery, out_path: Path) -> None:
    lines = [
        "MICCAI Left Atrium Dataset -- Discovery Summary", "",
        "Searched paths:",
    ]
    for p in discovery.searched_paths:
        lines.append(f"  {p} (exists: {p.exists()})")
    lines += ["", f"Dataset found: {discovery.found}"]
    if discovery.found:
        lines += [
            f"Dataset root: {discovery.dataset_root}",
            f"Total files discovered: {len(discovery.files)}",
            f"LA surface mesh: {discovery.la_mesh_candidate}",
            f"Scar-label candidate: {discovery.scar_label_candidate}",
            f"Segmentation candidate: {discovery.segmentation_candidate}",
            f"Coordinate system (guessed): {discovery.coordinate_system} -- {discovery.coordinate_system_reasoning}",
        ]
    lines += ["", "Assumptions made:"]
    for a in discovery.assumptions:
        lines.append(f"  - {a}")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-path", type=Path, action="append", default=None, help="Additional dataset root to search (repeatable); overrides config's search_paths if given.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "miccai_preprocessing.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text()) if args.config.exists() else {}
    if args.search_path:
        search_paths = args.search_path
    else:
        search_paths = [(Path(p).expanduser() if str(p).startswith("~") else REPO_ROOT / p) for p in cfg.get("search_paths", ["data/miccai/raw", "data/miccai", "data/raw/miccai"])]

    print("Searching for a MICCAI Left Atrium dataset at:")
    for p in search_paths:
        print(f"  {p} (exists: {p.exists()})")

    discovery = discover_miccai_dataset(search_paths)
    DISCOVERY_DIR.mkdir(parents=True, exist_ok=True)

    summaries = {str(p): dataset_summary(p) for p in search_paths if p.exists()}
    inspection = {"discovery": discovery.to_summary_dict(), "per_path_summary": summaries}
    (DISCOVERY_DIR / "inspection.json").write_text(json.dumps(inspection, indent=2, default=str))
    write_dataset_summary_txt(discovery, DISCOVERY_DIR / "dataset_summary.txt")

    tree_root = discovery.dataset_root if discovery.found else (search_paths[0] if search_paths else REPO_ROOT)
    write_directory_tree(tree_root, DISCOVERY_DIR / "directory_tree.txt")

    print(f"\nWrote {DISCOVERY_DIR}/{{inspection.json, dataset_summary.txt, directory_tree.txt}}")

    if not discovery.found:
        print(
            "\nNo MICCAI Left Atrium dataset found at any configured search path. This is expected "
            "and not an error -- place a case's mesh file(s) under one of the paths above (e.g. "
            f"{search_paths[0]}) and re-run this script.\nAssumptions logged:"
        )
        for a in discovery.assumptions:
            print(f"  - {a}")
        return 0

    print(f"\nDataset found at: {discovery.dataset_root}")
    print(f"  LA surface mesh: {discovery.la_mesh_candidate}")
    print(f"  Segmentation volume: {discovery.segmentation_candidate}")
    print(f"  Coordinate system: {discovery.coordinate_system} ({discovery.coordinate_system_reasoning})")

    # Task 2 (Case A vs Case B): a real MICCAI download is frequently
    # volume-only (no surface mesh at all) -- convert via Marching Cubes
    # rather than crash. This mirrors exactly the branch
    # src.data.miccai_dataset.load_miccai_dataset takes for the full
    # preprocess/evaluate pipeline; done here too so this discovery-stage
    # script can still report mesh statistics and a preview even before
    # scripts/preprocess_miccai.py runs.
    if discovery.la_mesh_candidate is not None:
        mesh = load_la_mesh(discovery.la_mesh_candidate)
        print("  Mesh availability: shipped directly (Case A) -- no conversion needed.")
    else:
        print("  Mesh availability: NOT shipped (Case B) -- converting segmentation volume via Marching Cubes ...")
        segmentation = load_segmentation_volume(discovery.segmentation_candidate)
        mesh, conversion = segmentation_to_surface_mesh(segmentation)
        write_mesh_vtk(mesh, DISCOVERY_DIR / "processed_mesh.vtk")
        print(f"  Converted: {conversion['n_vertices']} vertices, {conversion['n_triangles']} triangles "
              f"(level={conversion['level']}, step_size={conversion['step_size']}, no smoothing applied).")
        print(f"  Saved {DISCOVERY_DIR / 'processed_mesh.vtk'}")
        (DISCOVERY_DIR / "mesh_conversion.json").write_text(json.dumps(conversion, indent=2, default=str))

    scar_labels = load_scar_labels(mesh)
    stats = la_mesh_statistics(mesh, scar_labels)
    print(f"  Points: {stats['n_points']}, faces: {stats['n_faces']}, scar labels present: {stats['scar_labels_present']}")

    plot_mesh_surface(mesh, DISCOVERY_DIR / "la_mesh_preview.png", title="Left Atrium Mesh (discovery preview)")
    print(f"  Saved {DISCOVERY_DIR / 'la_mesh_preview.png'}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
