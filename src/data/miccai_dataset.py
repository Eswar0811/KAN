"""MICCAI Left Atrium (LA) dataset assembly.

Single entry point (`load_miccai_dataset`) that chains discovery
(`miccai_loader`) -> mesh/scar/segmentation loading (`miccai_geometry`) ->
normalization (`miccai_preprocessing`) -> the same 3D-surface-point and
2D-projection bridging EDGAR uses (`ecgi_geometry.normalize_coordinates`,
`ecgi_geometry.project_to_2d`) into one `MICCAIDataset`, so
`scripts/preprocess_miccai.py` and `scripts/run_miccai_validation.py` don't
each re-implement the pipeline.

CLM-KAN's MLP-PINN/ChebyKAN take `(x, y, t)` only -- see
`ecgi_geometry.project_to_2d`'s docstring for why the PCA bridge exists and
what it loses. This module supports genuine `(x, y, z)` surface collocation
points (Task 4) *before* that bridge is applied, so the discarded third
dimension and its variance ratio are always available to report, even though
the trained models themselves cannot consume it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from src.data.ecgi_geometry import (
    MeshData,
    NormalizationTransform,
    Projection2D,
    normalize_coordinates,
    project_to_2d,
    triangle_areas,
)
from src.data.miccai_geometry import (
    SegmentationVolume,
    la_mesh_statistics,
    load_la_mesh,
    load_scar_labels,
    load_segmentation_volume,
    segmentation_to_surface_mesh,
)
from src.data.miccai_loader import MICCAIDiscovery, discover_miccai_dataset, guess_coordinate_system
from src.data.miccai_preprocessing import PreprocessingReport, preprocess_la_mesh

DEFAULT_SEARCH_PATHS = [
    Path("data/miccai/raw"),
    Path("data/miccai"),
    Path("data/raw/miccai"),
]


@dataclass
class MICCAIDataset:
    discovery: MICCAIDiscovery
    raw_mesh: MeshData
    mesh: MeshData  # after preprocess_la_mesh
    preprocessing_report: PreprocessingReport
    scar_labels: Optional[np.ndarray]
    segmentation: Optional[SegmentationVolume]
    points_2d: np.ndarray  # PCA-projected (N, 2), in the same physical units as `mesh.points`
    projection: Projection2D
    points_2d_normalized: np.ndarray  # centered + unit-scaled 2D points, ready for model-domain rescaling
    normalization_2d: NormalizationTransform
    mesh_conversion: Optional[dict] = None  # Task 2 provenance, set only for a Case-B (Marching-Cubes-converted) mesh

    def statistics(self) -> dict:
        return la_mesh_statistics(self.mesh, self.scar_labels)


def sample_surface_points(mesh: MeshData, n_points: int, seed: int = 0) -> np.ndarray:
    """Genuine (x, y, z) surface collocation points (Task 4), sampled with
    probability proportional to triangle area (the standard uniform-on-mesh-
    surface sampling scheme) and placed at a uniformly-random barycentric
    position within the chosen triangle -- so points cover the LA shell
    faithfully rather than clustering wherever triangulation happens to be
    denser.
    """
    if mesh.n_faces == 0:
        rng = np.random.default_rng(seed)
        idx = rng.choice(mesh.n_points, size=min(n_points, mesh.n_points), replace=mesh.n_points < n_points)
        return mesh.points[idx]

    areas = triangle_areas(mesh.points, mesh.faces)
    probs = areas / areas.sum() if areas.sum() > 0 else np.full(len(areas), 1.0 / len(areas))

    rng = np.random.default_rng(seed)
    face_idx = rng.choice(len(areas), size=n_points, p=probs)
    r1, r2 = rng.random(n_points), rng.random(n_points)
    sqrt_r1 = np.sqrt(r1)
    bary_a = 1 - sqrt_r1
    bary_b = sqrt_r1 * (1 - r2)
    bary_c = sqrt_r1 * r2

    tri = mesh.faces[face_idx]
    a, b, c = mesh.points[tri[:, 0]], mesh.points[tri[:, 1]], mesh.points[tri[:, 2]]
    return bary_a[:, None] * a + bary_b[:, None] * b + bary_c[:, None] * c


def load_miccai_dataset(
    search_paths: Optional[list[Path]] = None, dedup_tolerance: float = 1e-6,
    smoothing_iterations: int = 0, smoothing_lambda: float = 0.5,
    remesh_target_fraction: Optional[float] = None, force_unit_scale: Optional[float] = None,
    normalization_2d_method: str = "center_unit_sphere",
) -> Optional[MICCAIDataset]:
    """Runs discovery, then (only if a dataset was actually found) the full
    load/preprocess/bridge pipeline. Returns `None` -- not an exception --
    when no MICCAI LA dataset exists at any search path yet; callers should
    check for `None` and report that state honestly (see
    `scripts/run_miccai_validation.py`) rather than crash.
    """
    paths = search_paths if search_paths is not None else DEFAULT_SEARCH_PATHS
    discovery = discover_miccai_dataset(paths)
    if not discovery.found:
        return None

    segmentation = None
    if discovery.segmentation_candidate is not None:
        try:
            segmentation = load_segmentation_volume(discovery.segmentation_candidate)
        except ImportError:
            segmentation = None  # reader (pynrrd/nibabel) not installed -- optional feature, not fatal

    mesh_conversion = None
    coordinate_system = discovery.coordinate_system
    if discovery.la_mesh_candidate is not None:
        # Case A: the dataset already ships a surface mesh.
        raw_mesh = load_la_mesh(discovery.la_mesh_candidate)
        scar_labels = load_scar_labels(raw_mesh)
    elif segmentation is not None:
        # Case B (Task 2): no surface mesh shipped -- convert the
        # segmentation volume via Marching Cubes. No model in this
        # framework predicts scar, and a freshly-extracted isosurface has
        # no mesh-native scalar field of its own, so scar_labels stays None
        # here (not fabricated) unless a distinct mesh-native field is
        # added upstream some other way.
        raw_mesh, mesh_conversion = segmentation_to_surface_mesh(segmentation)
        scar_labels = None
        # Re-derive the coordinate-system guess from the actual converted
        # mesh's bounding box (the same check Case A uses) rather than
        # relying only on the pre-mesh volume-header guess -- this is the
        # first point a real point cloud exists to measure.
        coordinate_system, reasoning = guess_coordinate_system(raw_mesh.points)
        mesh_conversion["coordinate_system_guess"] = coordinate_system
        mesh_conversion["coordinate_system_reasoning"] = reasoning
    else:
        raise RuntimeError(
            "MICCAIDiscovery.found was True but neither a mesh nor a segmentation candidate is set -- "
            "this indicates a bug in discover_miccai_dataset's completeness check."
        )

    mesh, report = preprocess_la_mesh(
        raw_mesh, coordinate_system=coordinate_system, dedup_tolerance=dedup_tolerance,
        smoothing_iterations=smoothing_iterations, smoothing_lambda=smoothing_lambda,
        remesh_target_fraction=remesh_target_fraction, force_unit_scale=force_unit_scale,
    )

    points_2d, projection = project_to_2d(mesh.points)
    points_2d_normalized, normalization_2d = normalize_coordinates(points_2d, method=normalization_2d_method)

    return MICCAIDataset(
        discovery=discovery, raw_mesh=raw_mesh, mesh=mesh, preprocessing_report=report,
        scar_labels=scar_labels, segmentation=segmentation, points_2d=points_2d, projection=projection,
        points_2d_normalized=points_2d_normalized, normalization_2d=normalization_2d,
        mesh_conversion=mesh_conversion,
    )
