"""Stage 4: gradient correlation engine orchestration -- sample collocation
points, compute per-point parameter gradients, build the correlation and
distance matrices, bin by distance, and estimate the correlation length
ell_c. Deliberately independent of the physical certificate (Stage 5): this
module never compares ell_c against a physical length scale.
"""
from __future__ import annotations

import numpy as np
import torch.nn as nn

from src.diagnostics.correlation_utils import bin_by_distance, cosine_similarity_matrix, distance_matrix, estimate_correlation_length
from src.diagnostics.gradient_engine import compute_gradient_matrix
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.sampler import Domain


def sample_spatial_points(domain: Domain, D_grid: np.ndarray, dx: float, n_points: int, t_fixed: float, seed: int = 0) -> dict:
    """Random spatial collocation points at a single fixed time.

    ell_c is a spatial length scale, so probing at one instant (rather than
    across the whole spacetime domain) keeps the distance metric physically
    meaningful -- see correlation_utils.distance_matrix.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, domain.Lx, size=n_points)
    y = rng.uniform(0, domain.Ly, size=n_points)
    t = np.full(n_points, t_fixed)

    ny, nx = D_grid.shape
    ix = np.clip(np.round(x / dx).astype(int), 0, nx - 1)
    iy = np.clip(np.round(y / dx).astype(int), 0, ny - 1)
    D = D_grid[iy, ix]

    return {"x": x, "y": y, "t": t, "D": D}


def compute_correlation_length(
    model: nn.Module,
    points: dict,
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    Lx: float,
    n_bins: int = 20,
    method: str = "threshold",
    batch_size: int = 32,
    device: str = "cpu",
    mixed_precision: bool = False,
) -> dict:
    """Run the full gradient-correlation pipeline for one model at one
    (spatial, fixed-time) point cloud.

    points: dict with 'x', 'y', 't', 'D' arrays (see sample_spatial_points).

    Returns a dict with everything needed to reproduce the figures:
    gradient_matrix, gradient_norms, correlation_matrix, distance_matrix,
    bin_centers, mean_correlation, std_correlation, counts, ell_c,
    method_used, points, n_points, n_parameters.
    """
    n_points = len(points["x"])
    if n_points < 4:
        raise ValueError(f"Need at least 4 collocation points for a meaningful correlation analysis, got {n_points}")

    gradient_matrix, gradient_norms = compute_gradient_matrix(
        model,
        points["x"],
        points["y"],
        points["t"],
        points["D"],
        params,
        stim,
        Lx,
        batch_size=batch_size,
        device=device,
        mixed_precision=mixed_precision,
    )

    if not np.isfinite(gradient_matrix).all():
        raise FloatingPointError("Non-finite values in gradient_matrix -- check the model/points for instability.")

    corr_mat = cosine_similarity_matrix(gradient_matrix)
    dist_mat = distance_matrix(points["x"], points["y"])

    n_pairs = n_points * (n_points - 1) // 2
    n_bins_eff = max(1, min(n_bins, n_pairs))
    if n_bins_eff < n_bins:
        print(f"WARNING: only {n_pairs} point pairs for {n_points} points -- reducing n_bins from {n_bins} to {n_bins_eff}")

    binned = bin_by_distance(dist_mat, corr_mat, n_bins=n_bins_eff)
    ell_c_result = estimate_correlation_length(binned["bin_centers"], binned["mean_correlation"], method=method)

    return {
        "gradient_matrix": gradient_matrix,
        "gradient_norms": gradient_norms,
        "correlation_matrix": corr_mat,
        "distance_matrix": dist_mat,
        "bin_centers": binned["bin_centers"],
        "mean_correlation": binned["mean_correlation"],
        "std_correlation": binned["std_correlation"],
        "counts": binned["counts"],
        "ell_c": ell_c_result["ell_c"],
        "method_used": ell_c_result["method_used"],
        "points": points,
        "n_points": n_points,
        "n_parameters": gradient_matrix.shape[1],
    }
