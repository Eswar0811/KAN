"""Reference finite-difference solver for the Aliev-Panfilov monodomain model.

Governing equations (dimensionless V, W; D in the same length^2/time units as
dx, dt):

    dV/dt = div(D grad V) - k*V*(V-a)*(V-1) - V*W + I_stim
    dW/dt = eps(V, W) * ( -W - k*V*(V-a-1) )
    eps(V, W) = eps0 + mu1*W / (V + mu2)

with no-flux (Neumann) boundaries on a 2D grid and a pacing stimulus applied
as a current strip along the left edge. This is the ground-truth generator
that PINN / KAN-PINN models are trained and validated against -- it has no
dependency on torch or any of the model code.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.solvers.mesh_utils import divergence_diffusion_no_flux, ischemic_patch_mask, left_edge_stimulus_mask


@dataclass
class AlievPanfilovParams:
    """Reaction kinetics parameters (Aliev & Panfilov, 1996 canine ventricular set)."""

    k: float = 8.0
    a: float = 0.15
    eps0: float = 0.002
    mu1: float = 0.2
    mu2: float = 0.3


@dataclass
class StimulusProtocol:
    """Pacing stimulus applied as a current strip along the left edge."""

    amplitude: float = 1.0
    width_frac: float = 0.05  # fraction of domain width used as the stimulus strip
    t_on: float = 0.0  # start of the (first) stimulus pulse
    t_off: float = 2.0  # end of the (first) stimulus pulse
    repeat_every: Optional[float] = None  # period for repeated pacing (e.g. S1-S2 protocols)


@dataclass
class SolverConfig:
    nx: int = 200
    ny: int = 200
    dx: float = 0.1
    dt: float = 0.01
    D_healthy: float = 1.0
    tissue_type: str = "homogeneous"  # "homogeneous" | "ischemic"
    D_ischemic: float = 0.1
    patch_bounds: tuple[float, float, float, float] = (0.4, 0.6, 0.4, 0.6)
    t_total: float = 400.0
    save_every: int = 20
    seed: int = 0


class AlievPanfilovSolver:
    """Explicit-Euler FD solver for the 2D Aliev-Panfilov monodomain model."""

    def __init__(
        self,
        config: SolverConfig,
        params: Optional[AlievPanfilovParams] = None,
        stimulus: Optional[StimulusProtocol] = None,
        D_field_override: Optional[np.ndarray] = None,
    ):
        self.cfg = config
        self.params = params or AlievPanfilovParams()
        self.stim = stimulus or StimulusProtocol()

        self.V = np.zeros((self.cfg.ny, self.cfg.nx), dtype=np.float64)
        self.W = np.zeros((self.cfg.ny, self.cfg.nx), dtype=np.float64)

        # D_field_override: for numerical-validation studies that need a D(x,y)
        # shape config.tissue_type's binary patch can't express (e.g. Stage
        # 8.7's smooth-interface sweep) -- normal callers never pass this, so
        # existing behavior (build from tissue_type/patch_bounds) is unchanged.
        self.D = self._build_diffusion_field() if D_field_override is None else np.asarray(D_field_override, dtype=np.float64)
        self.stim_mask = left_edge_stimulus_mask(self.cfg.nx, self.cfg.ny, self.stim.width_frac)

        self._check_stability()

    def _build_diffusion_field(self) -> np.ndarray:
        D = np.full((self.cfg.ny, self.cfg.nx), self.cfg.D_healthy, dtype=np.float64)
        if self.cfg.tissue_type == "ischemic":
            patch = ischemic_patch_mask(self.cfg.nx, self.cfg.ny, self.cfg.patch_bounds)
            D[patch] = self.cfg.D_ischemic
        elif self.cfg.tissue_type != "homogeneous":
            raise ValueError(f"Unknown tissue_type: {self.cfg.tissue_type!r}")
        return D

    def _check_stability(self) -> None:
        # Explicit-Euler diffusion stability bound (reaction term is stiff but
        # bounded on V,W in [0,1]-ish ranges, so this is the binding constraint
        # in practice for the parameter ranges used here).
        d_max = float(self.D.max())
        limit = self.cfg.dx**2 / (4.0 * d_max)
        if self.cfg.dt > limit:
            raise ValueError(
                f"Unstable explicit step: dt={self.cfg.dt} exceeds the stability "
                f"limit {limit:.6f} for dx={self.cfg.dx}, D_max={d_max}. "
                "Reduce dt or increase dx."
            )

    def _reaction(self, V: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        dV = -p.k * V * (V - p.a) * (V - 1.0) - V * W
        eps = p.eps0 + (p.mu1 * W) / (V + p.mu2)
        dW = eps * (-W - p.k * V * (V - p.a - 1.0))
        return dV, dW

    def _stimulus_current(self, t: float) -> np.ndarray:
        active = self.stim.t_on <= t <= self.stim.t_off
        if self.stim.repeat_every:
            phase = t % self.stim.repeat_every
            active = active or phase <= (self.stim.t_off - self.stim.t_on)
        if not active:
            return 0.0
        return self.stim.amplitude * self.stim_mask

    def step(self, t: float) -> None:
        """Advance V, W by one explicit-Euler step of size dt."""
        div_DgradV = divergence_diffusion_no_flux(self.V, self.D, self.cfg.dx, self.cfg.dx)
        dV_reac, dW = self._reaction(self.V, self.W)
        I_stim = self._stimulus_current(t)

        dV = div_DgradV + dV_reac + I_stim

        self.V = self.V + self.cfg.dt * dV
        self.W = self.W + self.cfg.dt * dW

    def run(self) -> dict:
        """Integrate from t=0 to t_total, returning saved V/W frames."""
        n_steps = int(round(self.cfg.t_total / self.cfg.dt))
        V_frames, W_frames, t_frames = [], [], []

        t = 0.0
        for step_idx in range(n_steps + 1):
            if step_idx % self.cfg.save_every == 0:
                V_frames.append(self.V.copy())
                W_frames.append(self.W.copy())
                t_frames.append(t)
            self.step(t)
            t += self.cfg.dt

        return {
            "V": np.stack(V_frames),
            "W": np.stack(W_frames),
            "t": np.array(t_frames),
            "D": self.D,
            "dx": self.cfg.dx,
            "dt": self.cfg.dt,
        }
