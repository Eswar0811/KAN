"""Reference finite-difference solver for the Fenton-Karma monodomain model
(Fenton & Karma, Chaos 1998) -- the independent cardiac electrophysiology
model used by Stage 9 to test whether Stage 8.8's Aliev-Panfilov conclusions
generalize.

Governing equations (dimensionless u, v, w; D in the same length^2/time units
as dx, dt):

    du/dt = div(D grad u) - (J_fi + J_so + J_si) + I_stim
    dv/dt = (1-p)*(1-v)/tau_v_minus(u) - p*v/tau_v_plus
    dw/dt = (1-p)*(1-w)/tau_w_minus - p*w/tau_w_plus

    J_fi = -v * p * (u - u_c) * (1 - u) / tau_d          (fast inward current)
    J_so = u*(1-p)/tau_o + p/tau_r                        (slow outward current)
    J_si = -w * (1 + tanh(k*(u - u_csi))) / (2*tau_si)    (slow inward current)

    p = H(u - u_c), q = H(u - u_v)      (gate switches, H = Heaviside)
    tau_v_minus(u) = q*tau_v1_minus + (1-q)*tau_v2_minus

u is the (diffusive) transmembrane-voltage-like variable; v, w are
non-diffusive gating variables (fraction of channels not yet inactivated).
Resting state is u=0, v=1, w=1 (fully available gates), NOT u=v=w=0 -- this
is the one structurally new thing relative to the Aliev-Panfilov solver this
module is otherwise a drop-in sibling of.

p and q are implemented as smooth (sigmoid) approximations of the Heaviside
step, sharp enough (width `gate_smoothing`) to reproduce the standard
piecewise FK kinetics closely, but differentiable everywhere -- required
because the exact same reaction function is reused, unmodified, inside the
PINN physics residual (src/models/fk_losses.py), where autograd needs a
well-behaved gradient through every reaction term, not just a well-defined
value.

No-flux (Neumann) boundaries and left-edge pacing stimulus reuse
src/solvers/mesh_utils.py's laplacian_no_flux / left_edge_stimulus_mask
verbatim -- the same validated (Stage 8.8, 2nd-order reflect-padding)
boundary-condition implementation used by the Aliev-Panfilov solver, per
Stage 9's requirement to reuse the corrected discretization exactly rather
than re-deriving it. SolverConfig and StimulusProtocol are also reused
directly from src/solvers/aliev_panfilov_fd.py: neither dataclass has any
Aliev-Panfilov-specific content (grid/time/diffusion-field and
pacing-protocol fields are equally generic for any monodomain reaction-
diffusion model), so defining new copies here would be duplication, not
generalization.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.solvers.aliev_panfilov_fd import SolverConfig, StimulusProtocol
from src.solvers.mesh_utils import divergence_diffusion_no_flux, ischemic_patch_mask, left_edge_stimulus_mask

__all__ = ["FentonKarmaParams", "FentonKarmaSolver", "SolverConfig", "StimulusProtocol"]


@dataclass
class FentonKarmaParams:
    """Fenton-Karma reaction-kinetics parameters.

    Defaults are the standard "parameter set 1" values from Fenton & Karma
    (Chaos, 1998) -- the set that reproduces normal (non-chaotic, no
    spontaneous breakup) propagation, the FK analogue of this repo's
    Aliev-Panfilov canine-ventricular set. Time units are treated as the same
    abstract nondimensional units the rest of this repo already uses for
    Aliev-Panfilov (dx=0.15, dt=0.002, D_healthy=1.0, t_total=250): both
    models are run on the identical grid/timestep/diffusion scale so Stage 9
    can reuse the exact Stage 8.8 solver discretization for a direct,
    apples-to-apples runtime comparison, rather than introducing a
    model-specific length/time rescaling.
    """

    tau_d: float = 0.25          # fast-inward time constant (sets upstroke steepness / front width)
    tau_r: float = 33.0          # outward-current recovery time constant (slow repolarization)
    tau_si: float = 29.0         # slow-inward time constant (plateau duration)
    tau_o: float = 12.5          # outward-current time constant below u_c
    tau_v_plus: float = 3.33     # fast-gate inactivation time constant (u >= u_c)
    tau_v1_minus: float = 1000.0  # fast-gate recovery time constant (u >= u_v)
    tau_v2_minus: float = 19.2   # fast-gate recovery time constant (u < u_v)
    tau_w_plus: float = 667.0    # slow-gate inactivation time constant (u >= u_c)
    tau_w_minus: float = 11.0    # slow-gate recovery time constant (u < u_c)
    u_c: float = 0.13           # threshold voltage separating excited/resting kinetics
    u_v: float = 0.055          # secondary threshold for fast-gate recovery rate
    u_csi: float = 0.85         # slow-inward current half-activation voltage
    k: float = 10.0             # steepness of the slow-inward current's tanh activation
    gate_smoothing: float = 0.01  # sigmoid width approximating the p, q Heaviside gates


def _sigmoid_gate(u: np.ndarray, threshold: float, width: float) -> np.ndarray:
    """Smooth (sigmoid) approximation of the Heaviside gate H(u - threshold).

    Pure numpy, matching this module's no-torch-dependency contract (see the
    module docstring): src/models/fk_losses.py implements the identical
    formula in torch for the PINN physics residual, the same way the
    Aliev-Panfilov solver/residual pair each implement eps(V, W) natively in
    their own backend rather than sharing code across the numpy/torch split.
    """
    return 1.0 / (1.0 + np.exp(-(u - threshold) / width))


class FentonKarmaSolver:
    """Explicit-Euler FD solver for the 2D Fenton-Karma monodomain model."""

    def __init__(
        self,
        config: SolverConfig,
        params: Optional[FentonKarmaParams] = None,
        stimulus: Optional[StimulusProtocol] = None,
        D_field_override: Optional[np.ndarray] = None,
    ):
        self.cfg = config
        self.params = params or FentonKarmaParams()
        self.stim = stimulus or StimulusProtocol()

        # Resting state: u=0 (quiescent voltage), v=w=1 (gates fully available,
        # i.e. not inactivated) -- the Fenton-Karma analogue of the Aliev-
        # Panfilov solver's V=W=0 rest state, just with a different resting
        # value for the non-diffusive variables.
        self.u = np.zeros((self.cfg.ny, self.cfg.nx), dtype=np.float64)
        self.v = np.ones((self.cfg.ny, self.cfg.nx), dtype=np.float64)
        self.w = np.ones((self.cfg.ny, self.cfg.nx), dtype=np.float64)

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
        # Same explicit-Euler diffusion CFL bound as the Aliev-Panfilov
        # solver; the reaction ODEs' own timescales (tau_d, tau_v_plus, ...)
        # are all comfortably larger than dt at the dx/dt pairs used in this
        # repo, so diffusion remains the binding stability constraint.
        d_max = float(self.D.max())
        limit = self.cfg.dx**2 / (4.0 * d_max)
        if self.cfg.dt > limit:
            raise ValueError(
                f"Unstable explicit step: dt={self.cfg.dt} exceeds the stability "
                f"limit {limit:.6f} for dx={self.cfg.dx}, D_max={d_max}. "
                "Reduce dt or increase dx."
            )

    def _reaction(self, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.params
        gate_p = _sigmoid_gate(u, p.u_c, p.gate_smoothing)
        gate_q = _sigmoid_gate(u, p.u_v, p.gate_smoothing)

        J_fi = -v * gate_p * (u - p.u_c) * (1.0 - u) / p.tau_d
        J_so = u * (1.0 - gate_p) / p.tau_o + gate_p / p.tau_r
        J_si = -w * (1.0 + np.tanh(p.k * (u - p.u_csi))) / (2.0 * p.tau_si)

        tau_v_minus = gate_q * p.tau_v1_minus + (1.0 - gate_q) * p.tau_v2_minus
        dv = (1.0 - gate_p) * (1.0 - v) / tau_v_minus - gate_p * v / p.tau_v_plus
        dw = (1.0 - gate_p) * (1.0 - w) / p.tau_w_minus - gate_p * w / p.tau_w_plus

        du_reac = -(J_fi + J_so + J_si)
        return du_reac, dv, dw

    def _stimulus_current(self, t: float) -> np.ndarray:
        active = self.stim.t_on <= t <= self.stim.t_off
        if self.stim.repeat_every:
            phase = t % self.stim.repeat_every
            active = active or phase <= (self.stim.t_off - self.stim.t_on)
        if not active:
            return 0.0
        return self.stim.amplitude * self.stim_mask

    def step(self, t: float) -> None:
        """Advance u, v, w by one explicit-Euler step of size dt."""
        div_Dgrad_u = divergence_diffusion_no_flux(self.u, self.D, self.cfg.dx, self.cfg.dx)
        du_reac, dv, dw = self._reaction(self.u, self.v, self.w)
        I_stim = self._stimulus_current(t)

        du = div_Dgrad_u + du_reac + I_stim

        self.u = self.u + self.cfg.dt * du
        self.v = self.v + self.cfg.dt * dv
        self.w = self.w + self.cfg.dt * dw

    def run(self) -> dict:
        """Integrate from t=0 to t_total, returning saved u/v/w frames."""
        n_steps = int(round(self.cfg.t_total / self.cfg.dt))
        u_frames, v_frames, w_frames, t_frames = [], [], [], []

        t = 0.0
        for step_idx in range(n_steps + 1):
            if step_idx % self.cfg.save_every == 0:
                u_frames.append(self.u.copy())
                v_frames.append(self.v.copy())
                w_frames.append(self.w.copy())
                t_frames.append(t)
            self.step(t)
            t += self.cfg.dt

        return {
            "u": np.stack(u_frames),
            "v": np.stack(v_frames),
            "w": np.stack(w_frames),
            "t": np.array(t_frames),
            "D": self.D,
            "dx": self.cfg.dx,
            "dt": self.cfg.dt,
        }
