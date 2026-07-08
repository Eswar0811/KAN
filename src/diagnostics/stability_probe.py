"""Stage 5, Part B: instrumented training harness for the ChebyKAN stability
investigation. Entirely separate from src/training/trainer.py (not modified,
not reused as a dependency) and from the Gradient Correlation Engine
(gradient_engine.py / correlation_utils.py / correlation_length.py /
visualize_correlation.py, also untouched) -- this is a standalone, simplified
training loop built for fast iteration across many short instrumented runs,
not for production training.

Reuses src/models/chebykan.py and src/models/losses.py as-is (imported, not
modified) so every run here reflects the real model/physics, just observed
under a magnifying glass.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from src.models.chebykan import ChebyKAN
from src.models.chebykan_layer import ChebyKANLayer
from src.models.losses import LossWeights, physics_residual, total_loss
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.sampler import CollocationSampler, Domain


class BoundedOutputWrapper(nn.Module):
    """Wraps a model so (V, W) are constrained to a bounded, physically-
    plausible range via a scaled sigmoid -- a targeted mitigation for the
    diagnosed root cause (the AP reaction kinetics' eps = eps0 + mu1*W/(V+mu2)
    singularity at V=-mu2): keeping V comfortably away from -mu2 by
    construction, rather than hoping training never wanders there.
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
    """Re-initialize a freshly-constructed ChebyKAN's per-layer coefficient
    tensors according to `scheme`, in place. Called right after construction
    (before any training), overriding ChebyKANLayer's default init.
    """
    gen = torch.Generator().manual_seed(seed)
    layers = [m for m in model.modules() if isinstance(m, ChebyKANLayer)]

    if scheme == "xavier":
        return  # ChebyKANLayer's own default init is already this scheme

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
            # Dampen higher-order terms specifically: high-degree Chebyshev
            # polynomials have steeper derivatives near +/-1, so starting them
            # small (rather than uniformly-scaled) reduces how easily an early
            # gradient step pushes the output into an extreme, singularity-
            # adjacent regime.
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
    model = ChebyKAN(hidden_dims=hidden_dims, degree=degree, Lx=domain.Lx, Ly=domain.Ly, T=domain.T)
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
    output_bound: Optional[tuple] = None  # (scale, shift) or None
    optimizer_type: str = "adam_lbfgs"  # "adam" | "adam_lbfgs"
    lr: float = 1e-3
    grad_clip: Optional[float] = None
    n_adam_steps: int = 400
    n_lbfgs_steps: int = 20
    n_interior: int = 512
    n_ic: int = 64
    n_bc: int = 64
    n_data: int = 128
    seed: int = 0
    divergence_multiple: float = 50.0  # loss > this * running-min triggers a divergence flag
    divergence_warmup: int = 20  # steps before divergence detection kicks in (early noise guard)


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
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    device: str = "cpu",
) -> dict:
    """Run one short, heavily-instrumented ChebyKAN training run.

    Returns a dict with:
      trace: dict of (n_steps,) arrays -- step, loss_total/physics/ic/bc/data,
        grad_norm, max_param_value, param_variance, V_min, V_max,
        denom_min_abs, residual_max_abs.
      divergence_step: int or None -- first step flagged as diverged.
      final_activation_samples: dict[layer_name] -> flattened output values
        from the last successfully-completed step (for histogram plots).
      wall_time_s, final_loss, n_steps_completed, config (asdict of cfg).
    """
    model = build_chebykan(cfg.hidden_dims, cfg.degree, domain, cfg.init_scheme, cfg.output_bound, cfg.seed)
    model.to(device)

    weights = LossWeights()
    sampler = CollocationSampler(domain, ref["D"], ref["dx"], device=device, seed=cfg.seed)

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
            "V_min",
            "V_max",
            "denom_min_abs",
            "residual_max_abs",
        ]
    }

    running_min_loss = float("inf")
    divergence_step: Optional[int] = None
    t0 = time.time()

    def one_step(step_idx: int, optimizer: torch.optim.Optimizer, is_lbfgs: bool) -> bool:
        """Returns False if divergence was just detected (caller should stop)."""
        nonlocal running_min_loss, divergence_step

        batch = sampler.sample_batch(cfg.n_interior, cfg.n_ic, cfg.n_bc, cfg.n_data, data_ref=ref)

        with torch.no_grad():
            raw_out = model(batch["interior_x"], batch["interior_y"], batch["interior_t"])
            V_raw, W_raw = raw_out[:, 0], raw_out[:, 1]
            denom = (V_raw + params.mu2).abs()

        def closure():
            optimizer.zero_grad()
            r_V, r_W = physics_residual(
                model, batch["interior_x"], batch["interior_y"], batch["interior_t"], batch["interior_D"], params, stim, domain.Lx
            )
            losses = total_loss(model, batch, params, stim, domain.Lx, weights)
            losses["total"].backward()
            if cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            closure.losses = losses
            closure.r_V = r_V
            closure.r_W = r_W
            return losses["total"]

        if is_lbfgs:
            optimizer.step(closure)
        else:
            closure()
            optimizer.step()

        losses, r_V, r_W = closure.losses, closure.r_V, closure.r_W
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
        trace["V_min"].append(float(V_raw.min()))
        trace["V_max"].append(float(V_raw.max()))
        trace["denom_min_abs"].append(float(denom.min()))
        trace["residual_max_abs"].append(float(torch.cat([r_V.detach().abs().flatten(), r_W.detach().abs().flatten()]).max()))

        if np.isfinite(loss_val):
            running_min_loss = min(running_min_loss, loss_val)

        # `closure` (defined fresh each call, holding a reference to itself via
        # closure.losses/.r_V/.r_W) forms a Python reference cycle with the
        # tensors/graph it captured (closure -> closure.losses -> graph ->
        # closure's own cell variables via `batch`/`optimizer`). Cycles need
        # the cyclic GC, not just refcounting, to collect -- explicitly
        # dropping these references and collecting every step is what keeps
        # memory flat (verified: several GB growth over a few hundred steps
        # without this; flat with it). gc.collect() every step has a real but
        # small cost, judged worth it given this is a memory-safety issue, not
        # just a performance one.
        del closure, losses, r_V, r_W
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
        "model": model,  # the actual trained weights, for downstream evaluation/checkpointing (e.g. Stage 6's grid sweep)
    }
