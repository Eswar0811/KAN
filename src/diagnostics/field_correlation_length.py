"""Phase 2C, Task 4: field-based correlation length -- the diagnostic
`docs/SCALING_LAW_THEORY.md` Section 6.3 (Mechanism C) specifies but flags
as not yet built: "define ell_c^field from spatial correlation of
dV(x,t)/dV(x',t) sensitivity... alongside the existing ell_c^param."

`ell_c^param` (`src/diagnostics/correlation_length.py`) correlates each
point's PARAMETER gradient (`d(residual^2)/d(theta)`, one row per point, one
column per trainable parameter). `ell_c^field` here instead correlates each
point's OUTPUT-FIELD spatial gradient (`dV/dx`, `dV/dy` at that point, a
2-vector) -- a property of the trained function itself, independent of how
many parameters the network has or how they're organized into a basis.

Reuses `correlation_utils.py`'s cosine_similarity_matrix / distance_matrix
/ bin_by_distance / estimate_correlation_length UNCHANGED -- those
functions only need a (N, k)-shaped "gradient matrix" and don't care what
the k columns represent, which is exactly what makes this diagnostic a
fair, like-for-like alternative to the parameter-based one.

If `ell_c^field` tracks the physical front width (roughly G-independent)
while `ell_c^param` keeps shrinking with G, that separates Mechanism C
(output-field/reaction-nonlinearity) from Mechanism A (training-driven
parameter sharpening) -- per the theory doc's own falsifiable prediction.
If the two move together, C folds into A, as the theory doc anticipated as
the more likely outcome absent this diagnostic.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.diagnostics.correlation_length import sample_spatial_points
from src.diagnostics.correlation_utils import bin_by_distance, cosine_similarity_matrix, distance_matrix, estimate_correlation_length


def compute_field_gradient_matrix(model: nn.Module, x: np.ndarray, y: np.ndarray, t: np.ndarray, batch_size: int = 32, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Per-point (dV/dx, dV/dy) -- the field-based analogue of
    `gradient_engine.compute_gradient_matrix`'s per-point parameter
    gradient. Returns (gradient_matrix (N, 2), gradient_norms (N,)).
    """
    n = len(x)
    x_t = torch.as_tensor(np.asarray(x).reshape(-1, 1), dtype=torch.float32, device=device)
    y_t = torch.as_tensor(np.asarray(y).reshape(-1, 1), dtype=torch.float32, device=device)
    t_t = torch.as_tensor(np.asarray(t).reshape(-1, 1), dtype=torch.float32, device=device)

    grad_rows = np.empty((n, 2), dtype=np.float32)
    model.eval()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = x_t[start:end].clone().requires_grad_(True)
        yb = y_t[start:end].clone().requires_grad_(True)
        tb = t_t[start:end]

        out = model(xb, yb, tb)
        V = out[:, 0:1]
        dV_dx = torch.autograd.grad(V, xb, grad_outputs=torch.ones_like(V), retain_graph=True, create_graph=False)[0]
        dV_dy = torch.autograd.grad(V, yb, grad_outputs=torch.ones_like(V), retain_graph=False, create_graph=False)[0]

        grad_rows[start:end, 0] = dV_dx.detach().cpu().numpy().ravel()
        grad_rows[start:end, 1] = dV_dy.detach().cpu().numpy().ravel()
    model.train()

    gradient_norms = np.linalg.norm(grad_rows, axis=1).astype(np.float32)
    return grad_rows, gradient_norms


def compute_field_correlation_length(model: nn.Module, points: dict, n_bins: int = 15, method: str = "threshold", batch_size: int = 32, device: str = "cpu") -> dict:
    """Field-based analogue of `correlation_length.compute_correlation_length`.
    `points`: dict with 'x', 'y', 't' arrays (same convention as
    `sample_spatial_points`, `D` is unused here -- the field gradient
    doesn't need a diffusion lookup)."""
    n_points = len(points["x"])
    if n_points < 4:
        raise ValueError(f"Need at least 4 collocation points, got {n_points}")

    gradient_matrix, gradient_norms = compute_field_gradient_matrix(
        model, points["x"], points["y"], points["t"], batch_size=batch_size, device=device,
    )
    if not np.isfinite(gradient_matrix).all():
        raise FloatingPointError("Non-finite values in field gradient_matrix.")

    corr_mat = cosine_similarity_matrix(gradient_matrix)
    dist_mat = distance_matrix(points["x"], points["y"])

    n_pairs = n_points * (n_points - 1) // 2
    n_bins_eff = max(1, min(n_bins, n_pairs))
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
        "ell_c_field": ell_c_result["ell_c"],
        "method_used": ell_c_result["method_used"],
        "n_points": n_points,
    }
