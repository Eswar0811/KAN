"""Per-collocation-point parameter-gradient computation for the gradient
correlation engine (Stage 4). Reuses the existing physics residual
(src/models/losses.py) rather than reimplementing it -- this module only adds
the "gradient w.r.t. every trainable parameter, one row per point" bookkeeping
around it. Works identically for MLPPINN and ChebyKAN (or any future model)
since it only depends on the generic `model(x, y, t) -> (N, 2)` contract that
physics_residual itself is written against.

Design note on torch.func: per-sample parameter gradients are the textbook
vmap(grad(...)) use case, but physics_residual already needs a double backward
(through x, y for V_xx/V_yy) -- stacking vmap on top of that is a documented
rough edge in PyTorch (buffer/graph interactions), and this module is a
post-training analysis tool, not a hot training-loop component, so correctness
was prioritized over that extra speedup. Instead, one forward pass (and its
double-backward-ready graph) is shared per chunk of `batch_size` points, and a
separate torch.autograd.grad call per point extracts that point's own
parameter gradient via retain_graph=True -- safe because neither model has any
cross-point coupling (no batchnorm/attention), so each point's scalar loss
only actually depends on its own slice of the shared graph.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.models.losses import physics_residual
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol


def _flatten_grads(grads: tuple) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def compute_gradient_matrix(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    D: np.ndarray,
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    Lx: float,
    batch_size: int = 32,
    device: str = "cpu",
    mixed_precision: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-point d(r_V_i^2 + r_W_i^2)/d(theta) for every trainable parameter theta.

    x, y, t, D: (N,) arrays -- the collocation points to probe (D is each
    point's local diffusion coefficient, as used by physics_residual).

    Numerical stability note: the Aliev-Panfilov reaction kinetics has a
    genuine mathematical singularity at V = -mu2 (eps = eps0 + mu1*W/(V+mu2)).
    A well-trained model keeps V in [0, 1], far from -mu2 (default 0.3), so
    this isn't an issue in normal use. An untrained/randomly-initialized model
    (e.g. in a quick smoke test) can output V anywhere, including near -mu2,
    which blows individual gradient rows up to very large but still finite
    magnitudes -- not a bug, just something to expect if you probe an
    untrained model.

    Returns:
        gradient_matrix: (N, n_parameters) float32. Row i is point i's
            flattened gradient, concatenated in model.parameters() order --
            consistent across calls for the same architecture, so rows/columns
            are directly comparable.
        gradient_norms: (N,) float32, L2 norm of each row.

    Large N is handled via `batch_size`-sized chunks (the "gradient
    accumulation" requirement): each chunk's rows are written directly into a
    preallocated array and the chunk's graph is dropped before the next chunk
    is built, so peak memory doesn't grow with N.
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

    model.eval()  # neither MLPPINN nor ChebyKAN has dropout/batchnorm, but this documents intent
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.as_tensor(x[start:end], device=device)
        yb = torch.as_tensor(y[start:end], device=device)
        tb = torch.as_tensor(t[start:end], device=device)
        Db = torch.as_tensor(D[start:end], device=device)

        with torch.autocast(device_type=device, enabled=use_amp):
            r_V, r_W = physics_residual(model, xb, yb, tb, Db, params, stim, Lx)
            per_point_loss = (r_V**2 + r_W**2).squeeze(-1)  # (chunk_n,)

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
            # allow_unused: a point could in principle have zero gradient w.r.t.
            # some parameter -- treat as zero rather than crashing.
            grads = tuple(g if g is not None else torch.zeros_like(p) for g, p in zip(grads, trainable_params))
            grad_rows[start + i] = _flatten_grads(grads).detach().cpu().numpy()

    model.train()

    gradient_norms = np.linalg.norm(grad_rows, axis=1).astype(np.float32)
    return grad_rows, gradient_norms
