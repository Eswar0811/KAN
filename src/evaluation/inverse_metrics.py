"""Stage 14 (Experiment C) evaluation: how good is the recovered D(x,y)?

Reuses `src.evaluation.optical_metrics` (relative_l2, mean_absolute_error,
iou), `src.diagnostics.cardiac_metrics.activation_time_map`, and
`src.diagnostics.{correlation_length,certificate}` completely unmodified --
this module computes nothing new about any of those; it only assembles them
against the *recovered* D(x,y) field instead of a known one.
"""
from __future__ import annotations

import numpy as np
import torch

from src.diagnostics.cardiac_metrics import activation_time_map
from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.evaluation.optical_metrics import iou, mean_absolute_error, relative_l2
from src.models.inverse_pinn import InverseRecoveryModel
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.sampler import Domain

__all__ = ["predict_V_grid", "evaluate_recovery"]


def predict_V_grid(model: InverseRecoveryModel, ny: int, nx: int, dx: float, t_values: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Predicted V at every real grid point (x=j*dx, y=i*dx -- this stage
    fits the model directly against its own instance's true domain, so no
    domain-rescaling bridge is needed here, unlike the cross-dataset EDGAR/
    optical-mapping/MICCAI evaluations) for each of `t_values`.
    """
    xs = np.arange(nx, dtype=np.float32) * dx
    ys = np.arange(ny, dtype=np.float32) * dx
    X, Y = np.meshgrid(xs, ys)
    x_flat = torch.as_tensor(X.reshape(-1, 1), dtype=torch.float32, device=device)
    y_flat = torch.as_tensor(Y.reshape(-1, 1), dtype=torch.float32, device=device)

    V_pred = np.empty((len(t_values), ny, nx), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i, tv in enumerate(t_values):
            t_flat = torch.full_like(x_flat, float(tv))
            out = model.state_net(x_flat, y_flat, t_flat)
            V_pred[i] = out[:, 0].cpu().numpy().reshape(ny, nx)
    return V_pred


def evaluate_recovery(
    model: InverseRecoveryModel, ref: dict, domain: Domain, params: AlievPanfilovParams, stim: StimulusProtocol,
    ischemic_threshold_frac: float = 0.5, activation_threshold: float = 0.5,
    n_eval_frames: int = 40, n_correlation_points: int = 100, correlation_seed: int = 0,
) -> dict:
    ny, nx = ref["D"].shape
    dx = float(ref["dx"])
    D_true = ref["D"]

    D_pred_grid = model.predict_D_grid(nx, ny, domain.Lx, domain.Ly).cpu().numpy()

    d_relative_error = relative_l2(D_pred_grid.flatten(), D_true.flatten())

    threshold = ischemic_threshold_frac * float(D_true.max())
    pred_ischemic_mask = D_pred_grid < threshold
    true_ischemic_mask = D_true < threshold
    ischemic_patch_iou = iou(pred_ischemic_mask, true_ischemic_mask)

    eval_frame_idx = np.unique(np.linspace(0, len(ref["t"]) - 1, min(n_eval_frames, len(ref["t"])), dtype=int))
    t_values = ref["t"][eval_frame_idx]
    V_pred = predict_V_grid(model, ny, nx, dx, t_values)
    activation_pred = activation_time_map(V_pred, t_values, activation_threshold)
    activation_true = ref["activation_time_map"]
    activation_time_mae = mean_absolute_error(activation_pred, activation_true)

    points = sample_spatial_points(domain, D_pred_grid, dx, n_correlation_points, t_fixed=0.5 * domain.T, seed=correlation_seed)
    corr = compute_correlation_length(model.state_net, points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device="cpu")
    cert = certificate(corr["ell_c"], D_pred_grid, params.k)

    return {
        "d_relative_error": d_relative_error,
        "ischemic_patch_iou": ischemic_patch_iou,
        "ischemic_threshold": threshold,
        "activation_time_mae": activation_time_mae,
        "ell_c_recovered": corr["ell_c"],
        "certificate_ratio_recovered": cert["ratio"],
        "certificate_pass_recovered": cert["pass"],
        "D_pred_grid": D_pred_grid,
        "activation_pred": activation_pred,
    }
