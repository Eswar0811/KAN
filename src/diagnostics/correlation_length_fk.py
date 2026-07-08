"""Fenton-Karma counterpart of src/diagnostics/correlation_length.py: same
gradient-correlation-engine orchestration (sample points, compute per-point
parameter gradients, build correlation/distance matrices, bin by distance,
estimate ell_c), pointed at the Fenton-Karma physics residual via
gradient_engine_fk.compute_gradient_matrix instead of the Aliev-Panfilov one.

sample_spatial_points itself is PDE-agnostic (no reaction-kinetics
dependency at all -- see the original module) and is reused unmodified,
re-exported here so FK call sites only need to import from this module.
"""
from __future__ import annotations

import numpy as np
import torch.nn as nn

from src.diagnostics.correlation_length import sample_spatial_points  # re-exported, PDE-agnostic
from src.diagnostics.correlation_utils import bin_by_distance, cosine_similarity_matrix, distance_matrix, estimate_correlation_length
from src.diagnostics.gradient_engine_fk import compute_gradient_matrix
from src.solvers.aliev_panfilov_fd import StimulusProtocol
from src.solvers.fenton_karma_fd import FentonKarmaParams

__all__ = ["sample_spatial_points", "compute_correlation_length"]


def compute_correlation_length(
    model: nn.Module,
    points: dict,
    params: FentonKarmaParams,
    stim: StimulusProtocol,
    Lx: float,
    n_bins: int = 20,
    method: str = "threshold",
    batch_size: int = 32,
    device: str = "cpu",
    mixed_precision: bool = False,
) -> dict:
    """Run the full gradient-correlation pipeline for one Fenton-Karma model
    at one (spatial, fixed-time) point cloud. Identical contract/return dict
    to src/diagnostics/correlation_length.py's compute_correlation_length.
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
