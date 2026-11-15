"""Stage 12A, Task 11: regression smoke test for the generic MICCAI pipeline's
Case A (native surface mesh) path.

Uses a small synthetic ellipsoid mesh in a temporary directory -- never
written into the repository's data/ tree -- purely to confirm the Case A
code path (a dataset that already ships a surface mesh) still behaves
identically after the Stage 12A loader changes (NRRD support, content-based
segmentation classification, multi-case directory scanning, Case B Marching
Cubes conversion). This is a regression check on the *loader*, not a
validation dataset -- see scripts/run_miccai_validation.py and
results/miccai/ for the real MICCAI Left Atrium validation.

Run with `pytest tests/test_miccai_smoke.py` or
`python tests/test_miccai_smoke.py`.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np


def _write_synthetic_ellipsoid_mesh(out_path: Path) -> None:
    import meshio
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(0)
    n = 300
    phi = rng.uniform(0, np.pi, n)
    theta = rng.uniform(0, 2 * np.pi, n)
    points = np.stack([
        25 * np.sin(phi) * np.cos(theta),
        20 * np.sin(phi) * np.sin(theta),
        30 * np.cos(phi),
    ], axis=1)
    hull = ConvexHull(points)
    mesh = meshio.Mesh(points=points, cells=[("triangle", hull.simplices)])
    meshio.write(str(out_path), mesh)


def test_case_a_discovery_finds_native_mesh():
    from src.data.miccai_loader import discover_miccai_dataset

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _write_synthetic_ellipsoid_mesh(tmp_path / "synthetic_la.vtk")

        discovery = discover_miccai_dataset([tmp_path])
        assert discovery.found is True
        assert discovery.la_mesh_candidate is not None
        assert discovery.segmentation_candidate is None


def test_case_a_full_pipeline_produces_valid_dataset():
    from src.data.miccai_dataset import load_miccai_dataset

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _write_synthetic_ellipsoid_mesh(tmp_path / "synthetic_la.vtk")

        dataset = load_miccai_dataset(search_paths=[tmp_path])
        assert dataset is not None
        assert dataset.mesh.n_points > 0
        assert dataset.mesh.n_faces > 0
        # Case A: no Marching Cubes conversion should have run.
        assert dataset.mesh_conversion is None
        assert np.isfinite(dataset.mesh.points).all()
        assert dataset.points_2d.shape == (dataset.mesh.n_points, 2)


def test_no_dataset_found_returns_none_not_exception():
    from src.data.miccai_dataset import load_miccai_dataset

    with tempfile.TemporaryDirectory() as tmp:
        # Empty directory -- no mesh, no volume.
        dataset = load_miccai_dataset(search_paths=[Path(tmp)])
        assert dataset is None


if __name__ == "__main__":
    from tests._runner import run_module_tests
    import sys as _sys

    run_module_tests(_sys.modules[__name__])
