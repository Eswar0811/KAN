"""Stage 8.6: independent reference solver for the Aliev-Panfilov monodomain
system -- finite-element (P1 triangular, scikit-fem) spatial discretization
with implicit-diffusion / explicit-reaction (IMEX / Godunov splitting) time
stepping.

Deliberately different from src/solvers/aliev_panfilov_fd.py (structured
finite-difference stencil, fully explicit Euler) in every respect that
matters for numerical error, and implemented independently (no shared solver
code) so a comparison between the two is a genuine cross-check:

  - spatial: unstructured P1 finite elements vs. a structured 5-point stencil
  - time: implicit diffusion (unconditionally stable) + explicit reaction,
    vs. fully explicit Euler (diffusion-limited CFL stability)
  - boundary condition: no-flux falls out naturally from the FEM weak form
    (no boundary term added) vs. FD's explicit edge-padding

Same governing equations as the FD solver (reused as plain Python, not
imported/shared code):

    dV/dt = D * Laplacian(V) - k*V*(V-a)*(V-1) - V*W + I_stim
    dW/dt = eps(V, W) * ( -W - k*V*(V-a-1) )
    eps(V, W) = eps0 + mu1*W / (V + mu2)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse.linalg as spla
from skfem import Basis, BilinearForm, ElementTriP1, MeshTri
from skfem.helpers import dot, grad
from skfem.models.poisson import mass

from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol


@dataclass
class FEMSolverConfig:
    Lx: float = 4.8
    Ly: float = 4.8
    nx: int = 32  # mesh resolution knob (nodes along x), analogous to the FD solver's nx
    ny: int = 32
    dt: float = 0.01
    D_healthy: float = 1.0
    tissue_type: str = "homogeneous"  # "homogeneous" | "ischemic"
    D_ischemic: float = 0.1
    patch_bounds: tuple = (0.4, 0.6, 0.4, 0.6)
    t_total: float = 80.0
    save_every: int = 20


@BilinearForm
def _weighted_laplace(u, v, w):
    return w["D"] * dot(grad(u), grad(v))


class AlievPanfilovFEMSolver:
    def __init__(self, config: FEMSolverConfig, params: AlievPanfilovParams, stim: StimulusProtocol, D_field_fn=None, mesh_override=None):
        self.cfg = config
        self.params = params
        self.stim = stim

        # mesh_override: optional pre-built skfem Mesh (e.g. a locally-refined
        # mesh from Stage 8.7 Part 3), used as-is instead of the uniform
        # tensor-product mesh built from config.nx/ny. Normal callers never
        # pass this, so existing behavior is unchanged.
        if mesh_override is not None:
            self.mesh = mesh_override
        else:
            x = np.linspace(0, config.Lx, config.nx)
            y = np.linspace(0, config.Ly, config.ny)
            self.mesh = MeshTri.init_tensor(x, y)
        self.basis = Basis(self.mesh, ElementTriP1())

        self.nodes_x = self.mesh.p[0]
        self.nodes_y = self.mesh.p[1]
        self.n_nodes = len(self.nodes_x)

        # D_field_fn: optional callable (nodes_x, nodes_y) -> D_nodal, for
        # numerical-validation studies that need a D(x,y) shape config's
        # binary tissue_type/patch_bounds can't express (e.g. Stage 8.7's
        # smooth-interface sweep). A callable, not a precomputed array, since
        # node positions aren't known until the mesh above is built. Normal
        # callers never pass this, so existing behavior is unchanged.
        self.D_nodal = self._build_diffusion_field() if D_field_fn is None else np.asarray(D_field_fn(self.nodes_x, self.nodes_y), dtype=np.float64)
        D_interp = self.basis.interpolate(self.D_nodal)

        self.M = mass.assemble(self.basis).tocsc()
        self.K = _weighted_laplace.assemble(self.basis, D=D_interp).tocsc()

        # Implicit (backward Euler) diffusion operator, factorized once and
        # reused every step -- this is what makes the diffusion sub-step
        # unconditionally stable regardless of dt, unlike the FD solver's
        # explicit treatment (dt <= dx^2/(4D)).
        A = (self.M + config.dt * self.K).tocsc()
        self._A_lu = spla.splu(A)

        self.V = np.zeros(self.n_nodes)
        self.W = np.zeros(self.n_nodes)

        self.stim_mask = self.nodes_x <= (stim.width_frac * config.Lx)

        self._check_stability_note()

    def _build_diffusion_field(self) -> np.ndarray:
        D = np.full(self.n_nodes, self.cfg.D_healthy)
        if self.cfg.tissue_type == "ischemic":
            x0, x1, y0, y1 = self.cfg.patch_bounds
            in_patch = (
                (self.nodes_x >= x0 * self.cfg.Lx)
                & (self.nodes_x <= x1 * self.cfg.Lx)
                & (self.nodes_y >= y0 * self.cfg.Ly)
                & (self.nodes_y <= y1 * self.cfg.Ly)
            )
            D[in_patch] = self.cfg.D_ischemic
        elif self.cfg.tissue_type != "homogeneous":
            raise ValueError(f"Unknown tissue_type: {self.cfg.tissue_type!r}")
        return D

    def _check_stability_note(self) -> None:
        # No diffusion-CFL check needed (implicit diffusion is unconditionally
        # stable) -- dt here is only constrained by reaction-term accuracy,
        # not stability, which is itself a point of methodological contrast
        # with the FD solver's dt <= dx^2/(4D) requirement.
        pass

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
            return np.zeros(self.n_nodes)
        return self.stim.amplitude * self.stim_mask

    def step(self, t: float) -> None:
        """One Godunov-split step: explicit reaction (+ stimulus), then
        implicit diffusion."""
        dV_reac, dW = self._reaction(self.V, self.W)
        I_stim = self._stimulus_current(t)
        V_star = self.V + self.cfg.dt * (dV_reac + I_stim)
        W_new = self.W + self.cfg.dt * dW

        rhs = self.M @ V_star
        V_new = self._A_lu.solve(rhs)

        self.V = V_new
        self.W = W_new

    def run(self) -> dict:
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
            "V": np.stack(V_frames),  # (n_frames, n_nodes) -- unstructured, not a grid
            "W": np.stack(W_frames),
            "t": np.array(t_frames),
            "nodes_x": self.nodes_x,
            "nodes_y": self.nodes_y,
            "D_nodal": self.D_nodal,
        }
