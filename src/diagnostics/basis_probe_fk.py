"""Phase 2 (E2.4): basis-family-agnostic instrumented training harness for
Fenton-Karma -- the Fenton-Karma counterpart of `src/diagnostics/
basis_probe.py`, exactly as `stability_probe_fk.py` is the FK counterpart of
`stability_probe.py`. Only the loss module (`fk_losses`, not `losses`),
reaction-kinetics dataclass (`FentonKarmaParams`), sampler
(`CollocationSamplerFK`), and output width (`n_outputs=3`, u/v/w not V/W)
differ; the basis-agnostic duck-typing on `hasattr(m, "coeffs")` is
identical.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from src.models.fk_losses import LossWeights, total_loss
from src.models.generic_kan import GenericKAN
from src.models.generic_kan_layer import GenericKANLayer
from src.solvers.aliev_panfilov_fd import StimulusProtocol
from src.solvers.fenton_karma_fd import FentonKarmaParams
from src.utils.sampler_fk import CollocationSamplerFK, Domain


class BoundedOutputWrapper(nn.Module):
    def __init__(self, inner: nn.Module, scale: float = 1.2, shift: float = -0.1):
        super().__init__()
        self.inner = inner
        self.scale = scale
        self.shift = shift

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raw = self.inner(x, y, t)
        return torch.sigmoid(raw) * self.scale + self.shift


def apply_init_scheme(model: nn.Module, scheme: str, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    layers = [m for m in model.modules() if isinstance(m, GenericKANLayer)]
    if scheme == "xavier":
        return
    for layer in layers:
        in_f, out_f, n_basis = layer.coeffs.shape
        if scheme == "small":
            std = 1.0 / (in_f * n_basis) ** 0.5 / 5.0
            with torch.no_grad():
                layer.coeffs.normal_(mean=0.0, std=std, generator=gen)
        else:
            raise ValueError(f"Unknown init scheme: {scheme!r} (basis_probe_fk.py supports 'xavier'/'small' only)")


def build_generic_kan(
    basis: str,
    hidden_dims: tuple,
    degree: int,
    domain: Domain,
    init_scheme: str = "small",
    output_bound: Optional[tuple] = None,
    seed: int = 0,
) -> nn.Module:
    torch.manual_seed(seed)
    model = GenericKAN(basis=basis, hidden_dims=hidden_dims, degree=degree, Lx=domain.Lx, Ly=domain.Ly, T=domain.T, n_outputs=3)
    apply_init_scheme(model, init_scheme, seed)
    if output_bound is not None:
        scale, shift = output_bound
        model = BoundedOutputWrapper(model, scale=scale, shift=shift)
    return model


@dataclass
class BasisProbeConfigFK:
    name: str
    basis: str
    hidden_dims: tuple = (32, 32)
    degree: int = 8
    init_scheme: str = "small"
    output_bound: Optional[tuple] = (1.2, -0.1)
    lr: float = 1e-3
    grad_clip: Optional[float] = 5.0
    n_adam_steps: int = 500
    n_interior: int = 512
    n_ic: int = 64
    n_bc: int = 64
    n_data: int = 128
    seed: int = 0
    divergence_multiple: float = 50.0
    divergence_warmup: int = 20


def run_instrumented_training(
    cfg: BasisProbeConfigFK,
    ref: dict,
    domain: Domain,
    params: FentonKarmaParams,
    stim: StimulusProtocol,
    device: str = "cpu",
) -> dict:
    model = build_generic_kan(cfg.basis, cfg.hidden_dims, cfg.degree, domain, cfg.init_scheme, cfg.output_bound, cfg.seed)
    model.to(device)

    weights = LossWeights()
    sampler = CollocationSamplerFK(domain, ref["D"], ref["dx"], device=device, seed=cfg.seed)

    running_min_loss = float("inf")
    divergence_step: Optional[int] = None
    final_loss = float("nan")
    t0 = time.time()

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    step_idx = 0
    for step_idx in range(cfg.n_adam_steps):
        batch = sampler.sample_batch(cfg.n_interior, cfg.n_ic, cfg.n_bc, cfg.n_data, data_ref=ref)

        optimizer.zero_grad()
        losses = total_loss(model, batch, params, stim, domain.Lx, weights)
        losses["total"].backward()
        if cfg.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        loss_val = float(losses["total"].detach())
        final_loss = loss_val
        del losses
        gc.collect()

        if np.isfinite(loss_val):
            running_min_loss = min(running_min_loss, loss_val)
        if step_idx >= cfg.divergence_warmup and (not np.isfinite(loss_val) or loss_val > cfg.divergence_multiple * max(running_min_loss, 1e-12)):
            divergence_step = step_idx
            break

    from dataclasses import asdict

    return {
        "divergence_step": divergence_step,
        "wall_time_s": time.time() - t0,
        "final_loss": final_loss,
        "n_steps_completed": step_idx + 1,
        "config": asdict(cfg),
        "model": model,
    }
