"""Stage 10C, Part 1: per-optimization-step instrumentation for the ChebyKAN
training loop.

Purely observational -- never touches gradients, parameters, or the
optimizer itself (that's lbfgs_safe.py's job). One `StepRecord` per Adam/
L-BFGS step, accumulated in a `StabilityMonitor`, exported to
results/stability/{training_trace.csv, gradient_norm.png, parameter_norm.png,
loss_curve.png, lbfgs_trace.json}.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.models.chebykan_layer import ChebyKANLayer


def _chebykan_coeffs(model: nn.Module) -> list[torch.Tensor]:
    return [m.coeffs for m in model.modules() if isinstance(m, ChebyKANLayer)]


def global_grad_norm(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total**0.5


def global_param_norm(model: nn.Module) -> float:
    total = sum(float(p.detach().pow(2).sum()) for p in model.parameters())
    return total**0.5


def coeff_norm(model: nn.Module) -> float:
    """L2 norm restricted to ChebyKANLayer.coeffs tensors -- 0.0 for a model
    with no such layers (e.g. MLPPINN), so this is safe to call generically.
    """
    coeffs = _chebykan_coeffs(model)
    if not coeffs:
        return 0.0
    return float(sum(c.detach().pow(2).sum() for c in coeffs)) ** 0.5


def max_coeff_abs(model: nn.Module) -> float:
    coeffs = _chebykan_coeffs(model)
    if not coeffs:
        return float("nan")
    return max(float(c.detach().abs().max()) for c in coeffs)


def all_params_finite(model: nn.Module) -> bool:
    return all(bool(torch.isfinite(p.detach()).all()) for p in model.parameters())


def all_grads_finite(model: nn.Module) -> bool:
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return True
    return all(bool(torch.isfinite(g.detach()).all()) for g in grads)


@dataclass
class StepRecord:
    step: int
    phase: str  # "adam" | "lbfgs"
    loss_total: float
    loss_physics: float
    loss_ic: float
    loss_bc: float
    loss_data: float
    grad_norm: float
    param_norm: float
    coeff_norm: float
    max_coeff_abs: float
    residual_max_abs: float
    v_min: float
    v_max: float
    denom_min_abs: float
    params_finite: bool
    grad_finite: bool
    loss_finite: bool
    lbfgs_step_size: Optional[float] = None
    lbfgs_func_evals_delta: Optional[int] = None
    lbfgs_wolfe_ok: Optional[bool] = None
    dt_s: float = 0.0

    @property
    def is_finite(self) -> bool:
        return self.params_finite and self.grad_finite and self.loss_finite


class StabilityMonitor:
    """Accumulates one StepRecord per optimization step and exports the
    Part 1 deliverables. `first_nonfinite_step` is the exact iteration where
    a non-finite value (loss, gradient, or parameter) was first observed --
    everything after it is still recorded (so the divergence's aftermath is
    visible in the plots) but should be read as post-mortem.
    """

    def __init__(self):
        self.records: list[StepRecord] = []
        self._first_nonfinite_step: Optional[int] = None

    def record(self, rec: StepRecord) -> None:
        self.records.append(rec)
        if self._first_nonfinite_step is None and not rec.is_finite:
            self._first_nonfinite_step = rec.step

    @property
    def first_nonfinite_step(self) -> Optional[int]:
        return self._first_nonfinite_step

    def _series(self, key: str) -> np.ndarray:
        return np.array([getattr(r, key) for r in self.records], dtype=float)

    def to_csv(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.records:
            path.write_text("")
            return
        fieldnames = list(asdict(self.records[0]).keys())
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in self.records:
                writer.writerow(asdict(r))

    def _plot_series(self, key: str, ylabel: str, title: str, path: Path, logscale: bool = True) -> None:
        if not self.records:
            return
        steps = self._series("step")
        vals = self._series(key)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        finite = np.isfinite(vals)
        ax.plot(steps[finite], np.abs(vals[finite]) if logscale else vals[finite])
        if logscale:
            ax.set_yscale("log")
        if self._first_nonfinite_step is not None:
            ax.axvline(self._first_nonfinite_step, color="red", linestyle="--", label=f"first non-finite @ step {self._first_nonfinite_step}")
            ax.legend()
        phase_change = next((r.step for r in self.records if r.phase == "lbfgs"), None)
        if phase_change is not None:
            ax.axvline(phase_change, color="gray", linestyle=":", alpha=0.6, label="Adam -> L-BFGS")
            ax.legend()
        ax.set_xlabel("step")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)

    def plot_gradient_norm(self, path: Path) -> None:
        self._plot_series("grad_norm", "global gradient norm (log)", "Gradient norm", path)

    def plot_parameter_norm(self, path: Path) -> None:
        self._plot_series("param_norm", "global parameter norm (log)", "Parameter norm", path)

    def plot_loss_curve(self, path: Path) -> None:
        if not self.records:
            return
        steps = self._series("step")
        total = self._series("loss_total")
        physics = self._series("loss_physics")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        finite_total = np.isfinite(total)
        ax.plot(steps[finite_total], total[finite_total], label="total")
        finite_phys = np.isfinite(physics)
        ax.plot(steps[finite_phys], physics[finite_phys], label="physics", alpha=0.7)
        ax.set_yscale("log")
        if self._first_nonfinite_step is not None:
            ax.axvline(self._first_nonfinite_step, color="red", linestyle="--", label=f"first non-finite @ step {self._first_nonfinite_step}")
        ax.set_xlabel("step")
        ax.set_ylabel("loss (log)")
        ax.set_title("Training loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)

    def save_lbfgs_trace_json(self, path: Path) -> None:
        lbfgs_records = [asdict(r) for r in self.records if r.phase == "lbfgs"]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(lbfgs_records, indent=2, default=str))

    def export_all(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.to_csv(out_dir / "training_trace.csv")
        self.plot_gradient_norm(out_dir / "gradient_norm.png")
        self.plot_parameter_norm(out_dir / "parameter_norm.png")
        self.plot_loss_curve(out_dir / "loss_curve.png")
        self.save_lbfgs_trace_json(out_dir / "lbfgs_trace.json")
