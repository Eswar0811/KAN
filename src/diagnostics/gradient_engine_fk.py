"""Fenton-Karma counterpart of src/diagnostics/gradient_engine.py -- per-
collocation-point parameter-gradient computation for the gradient
correlation engine (Stage 4/9). Identical bookkeeping and chunking strategy
(see that module's docstring for the vmap-vs-chunked-autograd design note,
unchanged here); the only difference is which physics_residual and reaction-
parameter dataclass it calls, since the residual is now (r_u, r_v, r_w)
instead of (r_V, r_W).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.models.fk_losses import physics_residual
from src.solvers.aliev_panfilov_fd import StimulusProtocol
from src.solvers.fenton_karma_fd import FentonKarmaParams


def _flatten_grads(grads: tuple) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def compute_gradient_matrix(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    D: np.ndarray,
    params: FentonKarmaParams,
    stim: StimulusProtocol,
    Lx: float,
    batch_size: int = 32,
    device: str = "cpu",
    mixed_precision: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-point d(r_u_i^2 + r_v_i^2 + r_w_i^2)/d(theta) for every trainable
    parameter theta. See src/diagnostics/gradient_engine.py for the full
    design rationale (chunked autograd instead of vmap, memory handling) --
    identical here except for the 3-term residual.

    Returns:
        gradient_matrix: (N, n_parameters) float32.
        gradient_norms: (N,) float32, L2 norm of each row.
    """
    n = len(x)
    x = np.asarray(x).reshape(-1, 1).astype(np.float32)
    y = np.asarray(y).reshape(-1, 1).astype(np.float32)
    t = np.asarray(t).reshape(-1, 1).astype(np.float32)
    D = np.asarray(D).reshape(-1, 1).astype(np.float32)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable_params)
    if n_params == 0:
        raise ValueError("model has no trainable parameters")

    grad_rows = np.empty((n, n_params), dtype=np.float32)
    use_amp = mixed_precision and device == "cuda"

    model.eval()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.as_tensor(x[start:end], device=device)
        yb = torch.as_tensor(y[start:end], device=device)
        tb = torch.as_tensor(t[start:end], device=device)
        Db = torch.as_tensor(D[start:end], device=device)

        with torch.autocast(device_type=device, enabled=use_amp):
            r_u, r_v, r_w = physics_residual(model, xb, yb, tb, Db, params, stim, Lx)
            per_point_loss = (r_u**2 + r_v**2 + r_w**2).squeeze(-1)  # (chunk_n,)

        chunk_n = end - start
        for i in range(chunk_n):
            is_last = i == chunk_n - 1
            grads = torch.autograd.grad(
                per_point_loss[i],
                trainable_params,
                retain_graph=not is_last,
                create_graph=False,
                allow_unused=True,
            )
            grads = tuple(g if g is not None else torch.zeros_like(p) for g, p in zip(grads, trainable_params))
            grad_rows[start + i] = _flatten_grads(grads).detach().cpu().numpy()

    model.train()

    gradient_norms = np.linalg.norm(grad_rows, axis=1).astype(np.float32)
    return grad_rows, gradient_norms
