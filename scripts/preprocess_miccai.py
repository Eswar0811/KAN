"""Tasks 2-4: MICCAI Left Atrium geometry processing, normalization, and
coordinate representation.

Loads the LA mesh (+ optional scar labels / segmentation) discovered by
scripts/inspect_miccai_dataset.py's underlying discovery logic, computes
mesh statistics (node/triangle counts, adjacency-derived quality, normals,
bounding box, centroid), runs the full normalization pipeline (duplicate-node
removal, topology validation, orientation correction, mm normalization,
optional smoothing/remeshing -- all logged, topology never altered unless
necessary), and writes both the human-readable outputs
(results/miccai/geometry/{heart_mesh.png, mesh_statistics.json}) and the
processed artifacts scripts/run_miccai_validation.py consumes
(data/processed/miccai/<case>/{la_mesh.npz, points_2d.npy,
points_2d_normalized.npy, surface_collocation_points.npy, metadata.json}) --
mirroring scripts/preprocess_edgar.py's separation between preprocessing and
evaluation.

Usage:
    python scripts/preprocess_miccai.py [--config configs/miccai_preprocessing.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ecgi_geometry import plot_mesh_surface
from src.data.miccai_dataset import DEFAULT_SEARCH_PATHS, load_miccai_dataset, sample_surface_points
from src.data.miccai_geometry import project_segmentation_to_mesh
from src.utils.seed import set_seed

GEOMETRY_DIR = REPO_ROOT / "results" / "miccai" / "geometry"
PROCESSED_ROOT = REPO_ROOT / "data" / "processed" / "miccai"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "miccai_preprocessing.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text()) if args.config.exists() else {}
    search_paths = [(Path(p).expanduser() if str(p).startswith("~") else REPO_ROOT / p) for p in cfg.get("search_paths", DEFAULT_SEARCH_PATHS)]
    pp_cfg = cfg.get("preprocessing", {})
    coord_cfg = cfg.get("coordinate_representation", {})
    set_seed(int(coord_cfg.get("collocation_seed", 0)))

    print("Loading + preprocessing MICCAI LA dataset ...")
    dataset = load_miccai_dataset(
        search_paths=search_paths, dedup_tolerance=float(pp_cfg.get("dedup_tolerance", 1e-6)),
        smoothing_iterations=int(pp_cfg.get("smoothing_iterations", 0)), smoothing_lambda=float(pp_cfg.get("smoothing_lambda", 0.5)),
        remesh_target_fraction=pp_cfg.get("remesh_target_fraction"), force_unit_scale=cfg.get("force_unit_scale"),
        normalization_2d_method=coord_cfg.get("normalization_2d_method", "center_unit_sphere"),
    )

    if dataset is None:
        print(
            "No MICCAI Left Atrium dataset found -- nothing to preprocess. Run "
            "scripts/inspect_miccai_dataset.py first for the full discovery report, or place a "
            f"dataset under one of: {search_paths}", file=sys.stderr,
        )
        return 0

    stats = dataset.statistics()
    print(f"Mesh: {stats['n_points']} points, {stats['n_faces']} faces (after preprocessing).")
    for line in dataset.preprocessing_report.log:
        print(f"  - {line}")

    GEOMETRY_DIR.mkdir(parents=True, exist_ok=True)
    plot_mesh_surface(dataset.mesh, GEOMETRY_DIR / "heart_mesh.png", title="Left Atrium Mesh (preprocessed)")
    (GEOMETRY_DIR / "mesh_statistics.json").write_text(json.dumps(stats, indent=2, default=str))
    print(f"Wrote {GEOMETRY_DIR / 'heart_mesh.png'}, {GEOMETRY_DIR / 'mesh_statistics.json'}")

    n_colloc = int(coord_cfg.get("n_surface_collocation_points", 2000))
    collocation_xyz = sample_surface_points(dataset.mesh, n_colloc, seed=int(coord_cfg.get("collocation_seed", 0)))

    case_name = dataset.discovery.dataset_root.name
    case_dir = PROCESSED_ROOT / case_name
    case_dir.mkdir(parents=True, exist_ok=True)

    np.savez(case_dir / "la_mesh.npz", points=dataset.mesh.points, faces=dataset.mesh.faces)
    np.save(case_dir / "points_2d.npy", dataset.points_2d)
    np.save(case_dir / "points_2d_normalized.npy", dataset.points_2d_normalized)
    np.save(case_dir / "surface_collocation_points_xyz.npy", collocation_xyz)
    if dataset.scar_labels is not None:
        np.save(case_dir / "scar_labels.npy", dataset.scar_labels)
    if dataset.segmentation is not None:
        segmentation_on_mesh = project_segmentation_to_mesh(dataset.segmentation, dataset.mesh.points)
        np.save(case_dir / "segmentation_labels_on_mesh.npy", segmentation_on_mesh)

    metadata = {
        "case_name": case_name, "dataset_root": str(dataset.discovery.dataset_root),
        "mesh_statistics": stats, "preprocessing_report": dataset.preprocessing_report.to_dict(),
        "discovery_assumptions": dataset.discovery.assumptions,
        "coordinate_system": dataset.discovery.coordinate_system,
        "projection_discarded_variance_ratio": dataset.projection.discarded_variance_ratio,
        "projection_explained_variance_ratio": dataset.projection.explained_variance_ratio.tolist(),
        "has_scar_labels": dataset.scar_labels is not None,
        "has_segmentation": dataset.segmentation is not None,
        "n_surface_collocation_points": n_colloc,
    }
    (case_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    print(f"\nWrote processed artifacts to {case_dir}")
    print(f"  Out-of-plane (discarded) PCA variance ratio: {dataset.projection.discarded_variance_ratio:.4f}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
