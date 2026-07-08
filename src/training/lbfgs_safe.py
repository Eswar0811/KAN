"""Stage 10C, Part 3: a stable wrapper around `torch.optim.LBFGS`.

Deliberately a *wrapper*, not a reimplementation: `torch.optim.LBFGS`'s own
two-loop recursion and strong-Wolfe line search (torch/optim/lbfgs.py) are
never modified or re-derived here. This module only decides, at the
granularity of one outer `.step(closure)` call, whether the *result* of that
call should be accepted, retried at a smaller step scale, or rolled back --
exactly the four things Part 2's nan_report.md identifies as necessary:
finite-value checks, rollback, gradient clipping applied before every
internal line-search evaluation, and automatic step-scale reduction on
rejection.

Important precondition (see nan_report.md's evidence section): `loss_fn`
passed to `SafeLBFGS.step` must recompute the loss from a *fixed* batch of
collocation points for the duration of one outer step -- i.e. the caller
samples the batch once, outside `loss_fn`, and `loss_fn` closes over it.
`torch.optim.LBFGS`'s strong_wolfe line search can call the closure many
times per outer step and assumes it evaluates the same function each time;
resampling inside `loss_fn` breaks that assumption and is exactly the defect
`nan_report.md` traces the original divergence to. `SafeLBFGS` itself never
samples data -- it has no coupling to the sampler/physics at all -- so
enforcing this is the caller's responsibility.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn as nn


@dataclass
class SafeLBFGSConfig:
    lr: float = 1.0
    max_iter: int = 20
    history_size: int = 50
    line_search_fn: Optional[str] = "strong_wolfe"  # configurable Wolfe line search; None disables it
    tolerance_grad: float = 1e-7
    tolerance_change: float = 1e-9
    grad_clip: Optional[float] = None  # global-norm clip applied inside every closure() call
    param_clip: Optional[float] = None  # elementwise clamp applied after an accepted step
    max_retries: int = 3
    lr_reduction_factor: float = 0.5  # lr *= this on each rejected retry


@dataclass
class StepResult:
    accepted: bool
    attempts: int
    final_lr: float
    step_size: Optional[float]
    func_evals_delta: Optional[int]
    loss_before: float
    loss_after: Optional[float]
    rejection_reason: Optional[str]


class SafeLBFGS:
    """Owns one `torch.optim.LBFGS` instance and rebuilds it (fresh curvature
    history, reduced lr) whenever a step is rejected. When every step is
    accepted, this behaves identically to calling `torch.optim.LBFGS.step`
    directly (same optimizer, same history retained across steps, same
    line-search config) -- the "preserve existing behavior whenever training
    is stable" requirement.
    """

    def __init__(self, model: nn.Module, cfg: SafeLBFGSConfig):
        self.model = model
        self.cfg = cfg
        self._current_lr = cfg.lr
        self.rejected_steps: list[dict] = []
        self._build_optimizer()

    def _build_optimizer(self) -> None:
        kwargs = dict(
            lr=self._current_lr, max_iter=self.cfg.max_iter, history_size=self.cfg.history_size,
            tolerance_grad=self.cfg.tolerance_grad, tolerance_change=self.cfg.tolerance_change,
        )
        if self.cfg.line_search_fn is not None:
            kwargs["line_search_fn"] = self.cfg.line_search_fn
        self.optimizer = torch.optim.LBFGS(self.model.parameters(), **kwargs)

    def _snapshot(self) -> dict:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def _restore(self, snapshot: dict) -> None:
        self.model.load_state_dict(snapshot)

    def _lbfgs_state(self) -> dict:
        return self.optimizer.state.get(self.optimizer.param_groups[0]["params"][0], {})

    def step(self, loss_fn: Callable[[], torch.Tensor]) -> StepResult:
        """`loss_fn()` recomputes and returns the scalar loss for a *fixed*
        batch (no zero_grad/backward inside it -- this wrapper does that).
        """
        snapshot = self._snapshot()
        # Not wrapped in torch.no_grad(): a PINN physics-residual loss differentiates
        # the model's output w.r.t. its *inputs* (autograd.grad with create_graph=True)
        # as part of computing the loss value itself, not just for backprop -- disabling
        # grad tracking here would make that inner autograd.grad call fail outright.
        loss_before = float(loss_fn().detach())

        func_evals_before = self._lbfgs_state().get("func_evals", 0)
        attempt = 0
        while True:
            attempt += 1

            def closure():
                self.optimizer.zero_grad()
                loss = loss_fn()
                loss.backward()
                if self.cfg.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                return loss

            self.optimizer.step(closure)

            params_finite = all(torch.isfinite(p.detach()).all() for p in self.model.parameters())
            if params_finite and self.cfg.param_clip is not None:
                with torch.no_grad():
                    for p in self.model.parameters():
                        p.clamp_(-self.cfg.param_clip, self.cfg.param_clip)

            loss_after = float(loss_fn().detach()) if params_finite else float("nan")

            state = self._lbfgs_state()
            step_size = float(state["t"]) if "t" in state else None
            func_evals_delta = int(state.get("func_evals", func_evals_before) - func_evals_before)
            accepted = params_finite and math.isfinite(loss_after)

            if accepted:
                return StepResult(True, attempt, self._current_lr, step_size, func_evals_delta, loss_before, loss_after, None)

            reason = f"non-finite params={not params_finite}, loss_after={loss_after}"
            self.rejected_steps.append({
                "attempt": attempt, "lr": self._current_lr, "step_size": step_size,
                "func_evals_delta": func_evals_delta, "reason": reason,
            })
            self._restore(snapshot)

            if attempt >= self.cfg.max_retries:
                return StepResult(False, attempt, self._current_lr, step_size, func_evals_delta, loss_before, None, reason)

            self._current_lr *= self.cfg.lr_reduction_factor
            self._build_optimizer()  # fresh curvature history -- the corrupted one produced the bad step
