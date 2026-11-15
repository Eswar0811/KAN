"""Stage 11: EDGAR/ECGI evaluation metrics.

Reuses src/evaluation/optical_metrics.py's generic array metrics (relative
L2, RMSE, Pearson correlation, MAE, max error) rather than reimplementing
them -- those are pure numpy formulas with no optical-mapping-specific
assumptions baked in, so they apply equally to a per-mesh-node field. Adds
two metrics genuinely new to this stage:

- `spatial_correlation`: an explicit, distinctly-named wrapper around
  `pearson_correlation` for *per-node* (spatial) fields, so a report can
  tell it apart from a per-time-sample correlation without a second
  implementation of the same formula.
- `geometry_aware_error`: mesh-Voronoi-area-weighted error statistics,
  using `ecgi_geometry.triangle_areas` -- irrelevant for the synthetic
  pipeline's regular grid (every cell has equal area there) but necessary
  for EDGAR's irregularly-triangulated meshes, where a naive unweighted
  mean over-represents densely-sampled regions.

Correlation length / physical certificate are reused completely unmodified
from src/diagnostics/{correlation_length,certificate}.py -- see
`certificate_statistics`, which mirrors Stage 10B's
`optical_evaluator.run_correlation_and_certificate` pattern (collocation
points restricted to real geometry, model's own trained D/k).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.data.ecgi_geometry import MeshData, triangle_areas
from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length import compute_correlation_length
from src.evaluation.optical_metrics import mean_absolute_error, max_error, pearson_correlation, relative_l2, rmse

__all__ = [
    "relative_l2", "rmse", "pearson_correlation", "mean_absolute_error", "max_error",
    "spatial_correlation", "activation_time_error", "geometry_aware_error",
    "run_correlation_and_certificate",
]


def spatial_correlation(pred: np.ndarray, true: np.ndarray) -> float:
    """Pearson correlation across mesh nodes (a static per-node field --
    e.g. activation time, or potential at one fixed instant). Same formula
    as `optical_metrics.pearson_correlation`; kept as a separate name so
    reports read unambiguously.
    """
    return pearson_correlation(pred, true)


@dataclass
class ActivationErrorStats:
    mae: float
    max_error: float
    n_valid_nodes: int

    def to_dict(self) -> dict:
        return {"mae": self.mae, "max_error": self.max_error, "n_valid_nodes": self.n_valid_nodes}


def activation_time_error(pred: np.ndarray, true: np.ndarray) -> ActivationErrorStats:
    both_finite = np.isfinite(pred) & np.isfinite(true)
    return ActivationErrorStats(
        mae=mean_absolute_error(pred, true), max_error=max_error(pred, true), n_valid_nodes=int(both_finite.sum()),
    )


# ---------------------------------------------------------------------------
# Geometry-aware error
# ---------------------------------------------------------------------------

def vertex_areas(mesh: MeshData) -> np.ndarray:
    """Lumped (Voronoi-like) per-vertex area: 1/3 the area of every incident
    triangle, summed -- the standard FEM mass-lumping weight. Falls back to
    uniform weights (all 1s) for a face-less point cloud, so callers don't
    need to special-case that.
    """
    if mesh.n_faces == 0:
        return np.ones(mesh.n_points)
    tri_areas = triangle_areas(mesh.points, mesh.faces)
    areas = np.zeros(mesh.n_points)
    np.add.at(areas, mesh.faces[:, 0], tri_areas / 3.0)
    np.add.at(areas, mesh.faces[:, 1], tri_areas / 3.0)
    np.add.at(areas, mesh.faces[:, 2], tri_areas / 3.0)
    return areas


@dataclass
class GeometryAwareError:
    weighted_rmse: float
    weighted_relative_l2: float
    unweighted_rmse: float  # for reference, to show the effect of the weighting
    n_valid_nodes: int

    def to_dict(self) -> dict:
        return {
            "weighted_rmse": self.weighted_rmse, "weighted_relative_l2": self.weighted_relative_l2,
            "unweighted_rmse": self.unweighted_rmse, "n_valid_nodes": self.n_valid_nodes,
        }


def geometry_aware_error(pred: np.ndarray, true: np.ndarray, mesh: MeshData) -> GeometryAwareError:
    """Area-weighted RMSE / relative L2 over mesh nodes -- weights each
    node's squared error by its lumped Voronoi area so error isn't
    dominated by whichever region of the (generally non-uniformly
    triangulated) mesh happens to have the most vertices.
    """
    both_finite = np.isfinite(pred) & np.isfinite(true)
    if not both_finite.any():
        return GeometryAwareError(weighted_rmse=float("nan"), weighted_relative_l2=float("nan"), unweighted_rmse=float("nan"), n_valid_nodes=0)

    w = vertex_areas(mesh)[both_finite]
    w = w / w.sum() if w.sum() > 0 else np.full_like(w, 1.0 / len(w))
    p, t = pred[both_finite], true[both_finite]
    err = p - t

    weighted_mse = float(np.sum(w * err**2))
    weighted_rmse = float(np.sqrt(weighted_mse))
    true_weighted_norm = float(np.sqrt(np.sum(w * t**2)))
    weighted_relative_l2 = weighted_rmse / (true_weighted_norm + 1e-8) if true_weighted_norm > 0 else float("nan")
    unweighted_rmse = float(np.sqrt(np.mean(err**2)))

    return GeometryAwareError(
        weighted_rmse=weighted_rmse, weighted_relative_l2=weighted_relative_l2,
        unweighted_rmse=unweighted_rmse, n_valid_nodes=int(both_finite.sum()),
    )


# ---------------------------------------------------------------------------
# Certificate statistics (reuses Stage 4/5 infrastructure unmodified)
# ---------------------------------------------------------------------------

def sample_spatial_points_on_mesh(
    domain, mesh: MeshData, mesh_points_2d: np.ndarray, D_value: float, n_points: int, t_fixed: float, seed: int = 0,
) -> dict:
    """Collocation points for `compute_correlation_length`, sampled from
    the heart mesh's own (already 2D-projected -- see
    ecgi_geometry.project_to_2d) vertex positions rather than a synthetic
    random raster, mapped into the model's trained `[0,Lx] x [0,Ly]` domain
    the same way Stage 10B maps a real recording's pixel grid: per-axis
    linear rescale of the projected mesh's own bounding box. D is fixed at
    the model's own trained value (see edgar_evaluator.py) since the real
    heart's true diffusion coefficient is unknown -- same caveat as Stage
    10B's certificate analysis on real optical-mapping data.
    """
    n = mesh_points_2d.shape[0]
    rng = np.random.default_rng(seed)
    replace = n < n_points
    idx = rng.choice(n, size=n_points, replace=replace)

    lo = mesh_points_2d.min(axis=0)
    span = mesh_points_2d.max(axis=0) - lo
    span = np.where(span > 1e-12, span, 1.0)
    normalized = (mesh_points_2d[idx] - lo) / span

    x = normalized[:, 0] * domain.Lx
    y = normalized[:, 1] * domain.Ly
    t = np.full(n_points, t_fixed)
    D = np.full(n_points, D_value)
    return {"x": x, "y": y, "t": t, "D": D}


def run_correlation_and_certificate(
    model, domain, params, stim, D_value: float, mesh: MeshData, mesh_points_2d: np.ndarray,
    n_points: int = 100, seed: int = 0, n_bins: int = 15, method: str = "threshold",
    batch_size: int = 32, device: str = "cpu",
) -> dict:
    points = sample_spatial_points_on_mesh(domain, mesh, mesh_points_2d, D_value, n_points, t_fixed=0.5 * domain.T, seed=seed)
    corr = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=n_bins, method=method, batch_size=batch_size, device=device)
    cert = certificate(corr["ell_c"], D_value, params.k)
    return {
        "ell_c": corr["ell_c"], "method_used": corr["method_used"],
        "bin_centers": corr["bin_centers"], "mean_correlation": corr["mean_correlation"],
        "front_width": cert["front_width"], "certificate_ratio": cert["ratio"],
        "certificate_pass": cert["pass"], "certificate_margin": cert["margin"],
        "D_value": D_value, "k": params.k,
    }
