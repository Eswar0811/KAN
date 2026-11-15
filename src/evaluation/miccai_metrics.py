"""MICCAI Left Atrium (LA) evaluation metrics.

Reuses the generic array metrics from `optical_metrics.py` and the
mesh-aware wrappers from `edgar_metrics.py` directly -- relative L2, RMSE,
Pearson correlation, activation-time error, geometry-aware (Voronoi-area-
weighted) error, and the correlation-length/certificate pipeline
(`edgar_metrics.run_correlation_and_certificate`, which itself calls
`src.diagnostics.{correlation_length,certificate}` unmodified) all apply
identically to an LA mesh's per-node fields; nothing LA-specific is needed
for those.

Two genuinely new pieces this stage needs:
- `conduction_velocity_surface_error`: mesh nodes have no regular grid
  spacing, but `cardiac_metrics.conduction_velocity_map` (reused unmodified)
  needs one -- so predicted/true activation are first rasterized onto a
  shared regular grid over the mesh's own 2D-projected footprint
  (`rasterize_to_grid`), then `optical_metrics.cv_metrics` (also reused
  unmodified) compares the two resulting CV fields.
- `scar_overlap_metrics`: Dice / IoU / region accuracy between predicted and
  reference scar labels, for the optional case where scar annotations exist
  (`optical_metrics.iou` reused directly for the IoU term).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.ecgi_geometry import MeshData
from src.diagnostics.cardiac_metrics import conduction_velocity_map
from src.evaluation.edgar_metrics import (  # noqa: F401 -- re-exported for convenience
    activation_time_error,
    geometry_aware_error,
    run_correlation_and_certificate,
    sample_spatial_points_on_mesh,
    spatial_correlation,
    vertex_areas,
)
from src.evaluation.optical_metrics import cv_metrics, iou, mean_absolute_error, max_error, pearson_correlation, relative_l2, rmse

__all__ = [
    "relative_l2", "rmse", "pearson_correlation", "mean_absolute_error", "max_error",
    "spatial_correlation", "activation_time_error", "geometry_aware_error",
    "run_correlation_and_certificate", "sample_spatial_points_on_mesh", "vertex_areas",
    "rasterize_to_grid", "conduction_velocity_surface_error", "scar_overlap_metrics",
]


# ---------------------------------------------------------------------------
# Conduction-velocity surface error
# ---------------------------------------------------------------------------

def rasterize_to_grid(points_2d: np.ndarray, values: np.ndarray, resolution: int = 64) -> tuple[np.ndarray, float]:
    """Bilinear-interpolates a per-mesh-point scalar field onto a regular
    `resolution x resolution` grid spanning the points' own bounding box
    (`scipy.griddata`, linear method; NaN outside the convex hull -- the
    same "undefined outside the real footprint" convention
    `activation_time_map`/`conduction_velocity_map` already use for NaN).
    Returns (grid (resolution, resolution), grid spacing `dx` -- square
    cells, needed by `conduction_velocity_map`'s eikonal gradient).
    """
    from scipy.interpolate import griddata

    lo = points_2d.min(axis=0)
    hi = points_2d.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    dx = float(max(span) / (resolution - 1))

    xs = np.linspace(lo[0], hi[0], resolution)
    ys = np.linspace(lo[1], hi[1], resolution)
    grid_x, grid_y = np.meshgrid(xs, ys)

    grid = griddata(points_2d, values, (grid_x, grid_y), method="linear")
    return grid, dx


def conduction_velocity_surface_error(
    act_pred: np.ndarray, act_true: np.ndarray, points_2d: np.ndarray, resolution: int = 64,
):
    """CV computed on the LA surface via rasterization + reused
    `cardiac_metrics.conduction_velocity_map`, then compared with
    `optical_metrics.cv_metrics` -- both steps unmodified from their
    existing implementations.
    """
    pred_grid, dx_pred = rasterize_to_grid(points_2d, act_pred, resolution=resolution)
    true_grid, dx_true = rasterize_to_grid(points_2d, act_true, resolution=resolution)

    cv_pred = conduction_velocity_map(pred_grid, dx_pred, dx_pred)
    cv_true = conduction_velocity_map(true_grid, dx_true, dx_true)
    return cv_metrics(cv_pred, cv_true)


# ---------------------------------------------------------------------------
# Optional scar-label overlap
# ---------------------------------------------------------------------------

@dataclass
class ScarOverlapMetrics:
    dice: float
    iou: float
    region_accuracy: float
    n_valid_nodes: int

    def to_dict(self) -> dict:
        return {"dice": self.dice, "iou": self.iou, "region_accuracy": self.region_accuracy, "n_valid_nodes": self.n_valid_nodes}


def scar_overlap_metrics(pred_labels: np.ndarray, true_labels: np.ndarray, positive_threshold: float = 0.5) -> ScarOverlapMetrics:
    """Dice / IoU / node-wise region accuracy between predicted and
    reference scar-label fields, both binarized at `positive_threshold`
    (labels are typically 0/1 already; the threshold also tolerates a
    continuous predicted-probability field). Only meaningful when the
    dataset actually carries scar annotations -- callers should skip this
    entirely otherwise (see `miccai_report.py`), not call it with all-None
    data.
    """
    both_finite = np.isfinite(pred_labels) & np.isfinite(true_labels)
    if not both_finite.any():
        return ScarOverlapMetrics(dice=float("nan"), iou=float("nan"), region_accuracy=float("nan"), n_valid_nodes=0)

    pred_bin = (pred_labels[both_finite] >= positive_threshold)
    true_bin = (true_labels[both_finite] >= positive_threshold)

    intersection = int((pred_bin & true_bin).sum())
    denom = int(pred_bin.sum() + true_bin.sum())
    dice = float(2 * intersection / denom) if denom > 0 else float("nan")

    return ScarOverlapMetrics(
        dice=dice, iou=iou(pred_bin, true_bin),
        region_accuracy=float((pred_bin == true_bin).mean()), n_valid_nodes=int(both_finite.sum()),
    )
