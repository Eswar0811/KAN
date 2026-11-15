"""Phase 2 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md, Step 2.2): patient LA
segmentation -> clean, uniform, simulation-ready surface mesh.

Pipeline: marching cubes (reused: miccai_geometry.segmentation_to_surface_mesh)
-> largest connected component -> Taubin smoothing (does not shrink volume)
-> pyacvd uniform remeshing to a target mean edge (FiberNet: 1.09 mm)
-> quality checks (miccai_geometry/ecgi_geometry.triangle_quality, non-manifold
and boundary edges) -> surface.vtk.

Data source: the 2018 Atrial Segmentation Challenge training set (100 LGE-MRI
cases) as redistributed, cropped and intensity-normalised, in the UA-MT
repository (github.com/yulequan/UA-MT, data/2018LA_Seg_Training Set/<case>/
mri_norm2.h5, datasets `image` and `label`). Those files carry no voxel
spacing; the challenge documents 0.625 mm isotropic (Xiong et al. 2021, MedIA
67:101832), which is used here and recorded as `spacing_source` in every
output -- not read from a header, unlike the guide's .nrrd path.

Not implemented yet (guide Step 2.2.4 / 2.3): pulmonary-vein and mitral-valve
clipping with labelled boundary loops, and landmark-based pacing sites. The
surfaces produced here are closed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.ecgi_geometry import MeshData, triangle_areas, triangle_quality
from src.data.miccai_geometry import SegmentationVolume, segmentation_to_surface_mesh

LA2018_SPACING_MM = 0.625
LA2018_SPACING_SOURCE = "documented challenge spacing (Xiong et al. 2021); UA-MT h5 files store none"


def load_la2018_h5(path: Path, spacing_mm: float = LA2018_SPACING_MM) -> SegmentationVolume:
    import h5py

    with h5py.File(path, "r") as f:
        label = np.asarray(f["label"]).astype(np.uint8)
    return SegmentationVolume(data=label, affine=np.diag([spacing_mm] * 3 + [1.0]),
                              voxel_sizes=(spacing_mm,) * 3, n_labels=int(len(np.unique(label))),
                              source_path=Path(path))


def _to_pv(points: np.ndarray, faces: np.ndarray):
    import pyvista as pv

    return pv.PolyData(points, np.hstack([np.full((len(faces), 1), 3), faces]).ravel())


def _from_pv(poly) -> tuple[np.ndarray, np.ndarray]:
    poly = poly.extract_surface(algorithm="dataset_surface").triangulate()
    return np.asarray(poly.points, dtype=np.float64), poly.faces.reshape(-1, 4)[:, 1:].astype(np.int64)


def edge_counts(faces: np.ndarray) -> tuple[int, int]:
    """(non-manifold edges shared by >2 triangles, boundary edges used once)."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts > 2).sum()), int((counts == 1).sum())


def mean_edge(points: np.ndarray, faces: np.ndarray) -> float:
    e = np.concatenate([points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 1]],
                        points[faces[:, 0]] - points[faces[:, 2]]])
    return float(np.linalg.norm(e, axis=1).mean())


def clean_la_surface(seg: SegmentationVolume, target_edge_mm: float = 1.0,
                     taubin_iter: int = 30, taubin_pass_band: float = 0.05) -> tuple[MeshData, dict]:
    import pyacvd

    import time

    timing = {}
    t0 = time.time()
    raw, prov = segmentation_to_surface_mesh(seg, level=0.5, step_size=1)
    poly = _to_pv(raw.points, raw.faces).extract_largest().extract_surface(algorithm="dataset_surface")
    n_raw_largest = int(poly.n_points)
    timing["marching_cubes_largest_s"] = time.time() - t0
    # Smooth before remeshing (guide pitfall: staircase artefacts from binary labels).
    t0 = time.time()
    poly = poly.smooth_taubin(n_iter=taubin_iter, pass_band=taubin_pass_band)
    timing["taubin_s"] = time.time() - t0
    area_mm2 = float(poly.area)
    # Near-equilateral triangulation: n_vertices ~ 2A / (sqrt(3) h^2).
    n_clusters = max(500, int(round(2.0 * area_mm2 / (np.sqrt(3.0) * target_edge_mm ** 2))))
    # No subdivision: marching cubes at 0.625 mm already gives several input
    # points per 1 mm cluster (subdivide(1) made one case take > 2 min).
    t0 = time.time()
    clus = pyacvd.Clustering(poly)
    clus.cluster(n_clusters)
    points, faces = _from_pv(clus.create_mesh())
    timing["pyacvd_s"] = time.time() - t0

    q = triangle_quality(points, faces)
    non_manifold, boundary = edge_counts(faces)
    remeshed = _to_pv(points, faces)
    stats = {
        "n_points": int(len(points)), "n_triangles": int(len(faces)),
        "mean_edge_mm": mean_edge(points, faces), "target_edge_mm": target_edge_mm,
        "area_cm2": float(triangle_areas(points, faces).sum() / 100.0),
        "volume_ml": float(abs(remeshed.volume) / 1000.0) if boundary == 0 else None,
        "quality_min": float(q.min()), "quality_p01": float(np.percentile(q, 1)), "quality_median": float(np.median(q)),
        "n_quality_below_0p3": int((q < 0.3).sum()),
        "non_manifold_edges": non_manifold, "boundary_edges": boundary,
        "raw_marching_cubes_points": int(raw.n_points), "largest_component_points": n_raw_largest,
        "taubin": {"n_iter": taubin_iter, "pass_band": taubin_pass_band}, "n_clusters": n_clusters,
        "points_per_cluster": n_raw_largest / n_clusters, "timing": timing,
        "voxel_spacing_mm": list(seg.voxel_sizes), "marching_cubes": prov,
    }
    return MeshData(points=points, faces=faces, source_path=seg.source_path), stats


def passes_quality(stats: dict, min_quality: float = 0.3) -> dict:
    """Guide Step 2.2.5 checks, as Python bools (H6-incident lesson). Minimum
    quality is applied to the 1st percentile as well as the strict minimum so
    a handful of slivers is visible separately from a bad mesh."""
    return {
        "min_quality_gt_0p3": bool(stats["quality_min"] > min_quality),
        "p01_quality_gt_0p3": bool(stats["quality_p01"] > min_quality),
        "no_non_manifold_edges": bool(stats["non_manifold_edges"] == 0),
        "closed_surface": bool(stats["boundary_edges"] == 0),
        "mean_edge_0p8_to_1p2mm": bool(0.8 <= stats["mean_edge_mm"] <= 1.2),
    }
