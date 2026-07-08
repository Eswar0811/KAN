"""Fenton-Karma counterpart of src/diagnostics/stability_probe.py: the same
standalone, instrumented ChebyKAN training harness (not src/training/trainer.py,
not modified), reused for Stage 9's degree-12/degree-48 runs and flagship
experiments. Only the model's output width (3, not 2), the loss/physics
residual module (fk_losses, not losses), the reaction-kinetics dataclass
(FentonKarmaParams), and the resting-state diagnostics (u instead of V) are
Fenton-Karma-specific; everything else -- BoundedOutputWrapper, the init
schemes, the divergence-detection logic, the per-step instrumentation -- is
copied unmodified in structure from the Aliev-Panfilov version.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from src.models.chebykan import ChebyKAN
from src.models.chebykan_layer import ChebyKANLayer
from src.models.fk_losses import LossWeights, physics_residual, total_loss
from src.solvers.aliev_panfilov_fd import StimulusProtocol
from src.solvers.fenton_karma_fd import FentonKarmaParams
from src.utils.sampler_fk import CollocationSamplerFK, Domain


class BoundedOutputWrapper(nn.Module):
    """Wraps a model so (u, v, w) are constrained to a bounded, physically-
    plausible range via a scaled sigmoid -- same mitigation the
    Aliev-Panfilov stability investigation used, applied uniformly to all
    three Fenton-Karma state variables (u, v, w are all naturally within
    approximately [0, 1.1] for the parameter set used here, so the same
    scale/shift as the Aliev-Panfilov reference config is reused).
    """

    def __init__(self, inner: nn.Module, scale: float = 1.2, shift: float = -0.1):
        super().__init__()
        self.inner = inner
        self.scale = scale
        self.shift = shift

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raw = self.inner(x, y, t)
        return torch.sigmoid(raw) * self.scale + self.shift


def apply_init_scheme(model: nn.Module, scheme: str, seed: int) -> None:
    """Identical to src/diagnostics/stability_probe.py's apply_init_scheme."""
    gen = torch.Generator().manual_seed(seed)
    layers = [m for m in model.modules() if isinstance(m, ChebyKANLayer)]

    if scheme == "xavier":
        return

    for layer in layers:
        in_f, out_f, deg1 = layer.coeffs.shape
        if scheme == "small":
            std = 1.0 / (in_f * deg1) ** 0.5 / 5.0
            with torch.no_grad():
                layer.coeffs.normal_(mean=0.0, std=std, generator=gen)
        elif scheme == "orthogonal":
            with torch.no_grad():
                flat = torch.empty(in_f, out_f * deg1)
                nn.init.orthogonal_(flat, generator=gen)
                layer.coeffs.copy_(flat.reshape(in_f, out_f, deg1))
        elif scheme == "coeff_scaling":
            std = 1.0 / (in_f * deg1) ** 0.5
            with torch.no_grad():
                layer.coeffs.normal_(mean=0.0, std=std, generator=gen)
                degree_damping = torch.tensor([1.0 / (d + 1) for d in range(deg1)])
                layer.coeffs.mul_(degree_damping.view(1, 1, -1))
        else:
            raise ValueError(f"Unknown init scheme: {scheme!r}")


def build_chebykan(
    hidden_dims: tuple,
    degree: int,
    domain: Domain,
    init_scheme: str = "xavier",
    output_bound: Optional[tuple] = None,
    seed: int = 0,
) -> nn.Module:
    torch.manual_seed(seed)
    model = ChebyKAN(hidden_dims=hidden_dims, degree=degree, Lx=domain.Lx, Ly=domain.Ly, T=domain.T, n_outputs=3)
    apply_init_scheme(model, init_scheme, seed)
    if output_bound is not None:
        scale, shift = output_bound
        model = BoundedOutputWrapper(model, scale=scale, shift=shift)
    return model


@dataclass
class ProbeConfig:
    name: str
    hidden_dims: tuple = (32, 32)
    degree: int = 8
    init_scheme: str = "xavier"
    output_bound: Optional[tuple] = None
    optimizer_type: str = "adam_lbfgs"
    lr: float = 1e-3
    grad_clip: Optional[float] = None
    n_adam_steps: int = 400
    n_lbfgs_steps: int = 20
    n_interior: int = 512
    n_ic: int = 64
    n_bc: int = 64
    n_data: int = 128
    seed: int = 0
    divergence_multiple: float = 50.0
    divergence_warmup: int = 20


def _global_grad_norm(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total**0.5


def _max_param_value(model: nn.Module) -> float:
    return max(float(p.detach().abs().max()) for p in model.parameters())


def _param_variance(model: nn.Module) -> float:
    variances = [float(p.detach().var()) for p in model.parameters() if p.numel() > 1]
    return float(np.mean(variances)) if variances else 0.0


def run_instrumented_training(
    cfg: ProbeConfig,
    ref: dict,
    domain: Domain,
    params: FentonKarmaParams,
    stim: StimulusProtocol,
    device: str = "cpu",
) -> dict:
    """Run one short, heavily-instrumented ChebyKAN training run against the
    Fenton-Karma physics residual. Same contract/return dict as
    src/diagnostics/stability_probe.py's run_instrumented_training; "V_min"/
    "V_max" are replaced by "u_min"/"u_max" (Fenton-Karma's diffusive
    variable) and "denom_min_abs" (Aliev-Panfilov's eps-singularity guard,
    which has no Fenton-Karma analogue) is dropped.
    """
    model = build_chebykan(cfg.hidden_dims, cfg.degree, domain, cfg.init_scheme, cfg.output_bound, cfg.seed)
    model.to(device)

    weights = LossWeights()
    sampler = CollocationSamplerFK(domain, ref["D"], ref["dx"], device=device, seed=cfg.seed)

    activation_capture: dict = {}

    def make_hook(name):
        def hook(_module, _input, output):
            activation_capture[name] = output.detach().cpu().numpy().ravel()

        return hook

    handles = [m.register_forward_hook(make_hook(name)) for name, m in model.named_modules() if isinstance(m, ChebyKANLayer)]

    trace = {
        k: []
        for k in [
            "step",
            "loss_total",
            "loss_physics",
            "loss_ic",
            "loss_bc",
            "loss_data",
            "grad_norm",
            "max_param_value",
            "param_variance",
            "u_min",
            "u_max",
            "residual_max_abs",
        ]
    }

    running_min_loss = float("inf")
    divergence_step: Optional[int] = None
    t0 = time.time()

    def one_step(step_idx: int, optimizer: torch.optim.Optimizer, is_lbfgs: bool) -> bool:
        nonlocal running_min_loss, divergence_step

        batch = sampler.sample_batch(cfg.n_interior, cfg.n_ic, cfg.n_bc, cfg.n_data, data_ref=ref)

        with torch.no_grad():
            raw_out = model(batch["interior_x"], batch["interior_y"], batch["interior_t"])
            u_raw = raw_out[:, 0]

        def closure():
            optimizer.zero_grad()
            r_u, r_v, r_w = physics_residual(
                model, batch["interior_x"], batch["interior_y"], batch["interior_t"], batch["interior_D"], params, stim, domain.Lx
            )
            losses = total_loss(model, batch, params, stim, domain.Lx, weights)
            losses["total"].backward()
            if cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            closure.losses = losses
            closure.r_u = r_u
            closure.r_v = r_v
            closure.r_w = r_w
            return losses["total"]

        if is_lbfgs:
            optimizer.step(closure)
        else:
            closure()
            optimizer.step()

        losses, r_u, r_v, r_w = closure.losses, closure.r_u, closure.r_v, closure.r_w
        loss_val = float(losses["total"].detach())

        trace["step"].append(step_idx)
        trace["loss_total"].append(loss_val)
        trace["loss_physics"].append(float(losses["physics"].detach()))
        trace["loss_ic"].append(float(losses["ic"].detach()))
        trace["loss_bc"].append(float(losses["bc"].detach()))
        trace["loss_data"].append(float(losses["data"].detach()))
        trace["grad_norm"].append(_global_grad_norm(model))
        trace["max_param_value"].append(_max_param_value(model))
        trace["param_variance"].append(_param_variance(model))
        trace["u_min"].append(float(u_raw.min()))
        trace["u_max"].append(float(u_raw.max()))
        trace["residual_max_abs"].append(
            float(torch.cat([r_u.detach().abs().flatten(), r_v.detach().abs().flatten(), r_w.detach().abs().flatten()]).max())
        )

        if np.isfinite(loss_val):
            running_min_loss = min(running_min_loss, loss_val)

        # See src/diagnostics/stability_probe.py's identical note: `closure`
        # forms a reference cycle with its captured graph/tensors that needs
        # the cyclic GC, not just refcounting, to collect promptly.
        del closure, losses, r_u, r_v, r_w
        gc.collect()

        if step_idx >= cfg.divergence_warmup and (not np.isfinite(loss_val) or loss_val > cfg.divergence_multiple * max(running_min_loss, 1e-12)):
            divergence_step = step_idx
            return False
        return True

    step_idx = 0
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for _ in range(cfg.n_adam_steps):
        if not one_step(step_idx, optimizer_adam, is_lbfgs=False):
            break
        step_idx += 1

    if divergence_step is None and cfg.optimizer_type == "adam_lbfgs" and cfg.n_lbfgs_steps > 0:
        optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=20, history_size=50, line_search_fn="strong_wolfe")
        for _ in range(cfg.n_lbfgs_steps):
            if not one_step(step_idx, optimizer_lbfgs, is_lbfgs=True):
                break
            step_idx += 1

    for h in handles:
        h.remove()

    trace_arrays = {k: np.array(v) for k, v in trace.items()}

    from dataclasses import asdict

    return {
        "trace": trace_arrays,
        "divergence_step": divergence_step,
        "final_activation_samples": dict(activation_capture),
        "wall_time_s": time.time() - t0,
        "final_loss": trace_arrays["loss_total"][-1] if len(trace_arrays["loss_total"]) else float("nan"),
        "n_steps_completed": step_idx,
        "config": asdict(cfg),
        "model": model,
    }
