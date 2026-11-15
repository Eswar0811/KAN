"""P1 surface-FEM solver for the Aliev-Panfilov monodomain model on a curved
triangulated surface (thin-wall atrium), Phase 1 of
HEART_SIMULATION_IMPLEMENTATION_GUIDE.md.

    dV/dt = div_G( D grad_G V ) - k*V*(V-a)*(V-1) - V*W + I_stim
    dW/dt = eps(V, W) * ( -W - k*V*(V-a-1) )

div_G / grad_G are the surface (Laplace-Beltrami) operators, discretised with
P1 triangles: per-triangle tangent gradients of the barycentric basis, an
anisotropic per-triangle diffusion tensor, and a lumped mass matrix. Time
stepping is explicit Euler, the same scheme as the 2-D FD reference
(src/solvers/aliev_panfilov_fd.py), and the reaction term is that solver's own
`_reaction` method (kinetics shared, not re-typed), so any difference between
the two solvers is spatial discretisation only.

Note: the guide describes this module as a promotion of
`reproduction/la_sim.py`, which is not part of the repository. It is rebuilt
here from the guide's Step 1.1 specification; the prototype's published
numbers (FiberNet healthy r = 0.958, 246 blocked scar nodes) are the
reproduction target recorded in configs/la_surface.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import numpy as np
import scipy.sparse as sp

from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver

SURFACE_SOLVER_VERSION = "1.0.0"


@dataclass
class SurfaceMesh:
    points: np.ndarray        # (n, 3) in dimensionless length units
    faces: np.ndarray         # (nt, 3) int
    tensors: np.ndarray       # (nt, 3, 3) diffusion tensors, healthy fibre eigenvalue = 1
    point_data: dict = field(default_factory=dict)
    cell_data: dict = field(default_factory=dict)

    @property
    def mean_edge(self) -> float:
        P, F = self.points, self.faces
        e = np.concatenate([P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 1]], P[F[:, 0]] - P[F[:, 2]]])
        return float(np.linalg.norm(e, axis=1).mean())


def p1_gradients(P: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tangent gradients of barycentric basis functions, shape (nt, 3, 3), plus areas."""
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    nrm = np.cross(e1, e2)
    a2 = np.linalg.norm(nrm, axis=1)
    nh = nrm / a2[:, None]
    opp = [P[F[:, 2]] - P[F[:, 1]], P[F[:, 0]] - P[F[:, 2]], P[F[:, 1]] - P[F[:, 0]]]
    return np.stack([np.cross(nh, o) / a2[:, None] for o in opp], 1), 0.5 * a2


def assemble(mesh: SurfaceMesh, scale_per_tri: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """Stiffness K, consistent mass Mc and lumped mass ML (row sums of Mc)."""
    G, A = p1_gradients(mesh.points, mesh.faces)
    Kt = np.einsum("tix,txy,tjy->tij", G, mesh.tensors * scale_per_tri[:, None, None], G) * A[:, None, None]
    I = np.repeat(mesh.faces, 3, 1).ravel()
    J = np.tile(mesh.faces, (1, 3)).ravel()
    K = sp.csr_matrix((Kt.ravel(), (I, J)), shape=(len(mesh.points),) * 2)
    Mt = (np.ones((3, 3)) + np.eye(3)) / 12.0
    Mc = sp.csr_matrix(((A[:, None, None] * Mt).ravel(), (I, J)), shape=K.shape)
    return K, Mc, np.asarray(Mc.sum(1)).ravel()


class SurfaceAlievPanfilovSolver:
    """Explicit Euler, lumped mass -- same time scheme as the FD reference.
    Reaction is the FD solver's own _reaction (kinetics shared, not re-typed)."""

    def __init__(
        self,
        mesh: SurfaceMesh,
        scale_per_tri: np.ndarray,
        params: Optional[AlievPanfilovParams] = None,
        dt: float = 0.004,
        stim_nodes: Optional[np.ndarray] = None,
        stim_amp: float = 1.0,
        stim_t: tuple[float, float] = (0.0, 2.0),
        activation_threshold: float = 0.5,
    ):
        assert stim_nodes is not None, "stim_nodes (boolean mask over mesh nodes) is required"
        self.mesh = mesh
        self.K, self.Mc, self.ML = assemble(mesh, np.asarray(scale_per_tri, dtype=np.float64))
        # SimpleNamespace stands in for `self` so the FD solver's unbound
        # _reaction (which only reads self.params) can be reused verbatim.
        self.p = SimpleNamespace(params=params or AlievPanfilovParams())
        self.dt = dt
        self.stim = np.asarray(stim_nodes, dtype=float) * stim_amp
        self.stim_t = stim_t
        self.threshold = activation_threshold
        self.stability_bound = self._check_stability()

    def _check_stability(self) -> float:
        from scipy.sparse.linalg import eigsh
        S = sp.diags(self.ML ** -0.5) @ self.K @ sp.diags(self.ML ** -0.5)
        lam = eigsh(S, k=1, which="LA", return_eigenvectors=False)[0]
        bound = 2.0 / lam
        if self.dt >= bound:
            raise ValueError(f"dt={self.dt} >= stability bound {bound:.4g}")
        return float(bound)

    def _reaction(self, V: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return AlievPanfilovSolver._reaction(self.p, V, W)

    def run(self, T: float, save_every: int = 25) -> dict:
        """Integrate from t=0 to T. Frames are saved before each step whose
        index is a multiple of save_every (same convention as the FD solver).
        `activation_time` is the first upward crossing of the threshold,
        linearly interpolated within the step (NaN = never activated)."""
        n = len(self.mesh.points)
        n_steps = int(round(T / self.dt))
        V, W = np.zeros(n), np.zeros(n)
        act = np.full(n, np.nan)
        inv_ML = 1.0 / self.ML
        V_frames, W_frames, t_frames = [], [], []

        t = 0.0
        for step_idx in range(n_steps + 1):
            if step_idx % save_every == 0:
                V_frames.append(V.astype(np.float32))
                W_frames.append(W.astype(np.float32))
                t_frames.append(t)
            dV_reac, dW = self._reaction(V, W)
            I_stim = self.stim if self.stim_t[0] <= t <= self.stim_t[1] else 0.0
            V_new = V + self.dt * (-(self.K @ V) * inv_ML + dV_reac + I_stim)
            crossed = np.isnan(act) & (V_new >= self.threshold)
            if crossed.any():
                frac = np.clip((self.threshold - V[crossed]) / (V_new[crossed] - V[crossed]), 0.0, 1.0)
                act[crossed] = t + frac * self.dt
            V, W = V_new, W + self.dt * dW
            t += self.dt

        return {
            "V": np.stack(V_frames),
            "W": np.stack(W_frames),
            "t": np.array(t_frames),
            "activation_time": act,
            "dt": self.dt,
            "stability_bound": self.stability_bound,
        }


# ---------------------------------------------------------------- mesh helpers

def stim_nodes_near(points: np.ndarray, centre_idx: int, radius: float) -> np.ndarray:
    """Boolean mask of nodes within Euclidean `radius` of node `centre_idx`."""
    return np.linalg.norm(points - points[centre_idx], axis=1) <= radius


def isotropic_tensors(n_tri: int) -> np.ndarray:
    return np.broadcast_to(np.eye(3), (n_tri, 3, 3)).copy()


def grid_surface(nx: int, ny: int, dx: float) -> SurfaceMesh:
    """Flat z=0 triangulation of an nx*ny FD grid (two triangles per cell),
    node index = iy*nx + ix, i.e. `field.ravel()` of a (ny, nx) FD array.
    Isotropic D = I: with lumped mass this reproduces the FD 5-point stencil
    and its reflect (no-flux) boundary exactly for constant D."""
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))
    pts = np.column_stack([ix.ravel() * dx, iy.ravel() * dx, np.zeros(nx * ny)])
    a = (iy[:-1, :-1] * nx + ix[:-1, :-1]).ravel()
    b, c, d = a + 1, a + nx, a + nx + 1
    faces = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    return SurfaceMesh(pts, faces, isotropic_tensors(len(faces)))


def icosphere(radius: float, subdivisions: int) -> SurfaceMesh:
    """Geodesic sphere (subdivided icosahedron projected onto the sphere)."""
    t = (1.0 + 5 ** 0.5) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
             (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    P = [np.array(v, dtype=float) / np.linalg.norm(v) for v in verts]
    F = faces
    for _ in range(subdivisions):
        cache: dict = {}

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = P[i] + P[j]
                P.append(m / np.linalg.norm(m))
                cache[key] = len(P) - 1
            return cache[key]

        newF = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = newF
    pts = np.array(P) * radius
    faces = np.array(F, dtype=np.int64)
    return SurfaceMesh(pts, faces, isotropic_tensors(len(faces)))


def fibernet_inverse_tensors(points: np.ndarray, faces: np.ndarray, tensors: np.ndarray, cap: float = 4.0) -> np.ndarray:
    """Reading B of FiberNet `diff_tensors`: in-surface inverse, one global
    scale (median fast-axis eigenvalue -> 1), capped at `cap`.

    The file's "25" eigen-axis lies mostly out of the surface (in-surface
    eigenvalue medians 6.25/25 and 2.78/25); treating the tensor as an inverse
    reproduces the dataset's own activation map best (r 0.995, nRMSE 0.10,
    anisotropy 0.72 vs 0.71) against r 0.958 / nRMSE 0.29 for the guide's
    `diff_tensors / 25` (scripts/diagnose_fibernet_tensors.py,
    docs/HEART_PHASE3_ATRIA_REPORT.md)."""
    nrm = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    n = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
    P = np.eye(3)[None] - np.einsum("ti,tj->tij", n, n)
    w, V = np.linalg.eigh(P @ tensors @ P)  # ascending: [~0 normal, slow, fast-in-inverse]
    g = np.minimum(np.median(w[:, 1]) / w[:, 1:], cap)
    return np.einsum("tik,tk,tjk->tij", V[:, :, 1:], g, V[:, :, 1:])


def load_fibernet_vtk(path, scale_mm_per_unit: float = 5.0, fibre_normalisation: float = 25.0,
                      reading: str = "inverse_in_surface") -> SurfaceMesh:
    """FiberNet LA_model.vtk -> SurfaceMesh in dimensionless units.

    FiberNet is in mm; lengths are divided by `scale_mm_per_unit`. Tensors:
    reading "inverse_in_surface" (default, adopted 2026-11-04, see
    `fibernet_inverse_tensors`) or "guide" (`diff_tensors / fibre_normalisation`,
    the guide's Phase 1 reading, which the la_sim.py prototype used)."""
    import meshio

    m = meshio.read(str(path))
    faces = m.cells_dict["triangle"].astype(np.int64)
    tri_block = [i for i, c in enumerate(m.cells) if c.type == "triangle"][0]

    def cell(name):
        return np.asarray(m.cell_data[name][tri_block])

    tensors = cell("diff_tensors").reshape(-1, 3, 3).astype(np.float64) / fibre_normalisation
    if reading == "inverse_in_surface":
        tensors = fibernet_inverse_tensors(np.asarray(m.points, dtype=np.float64), faces, tensors)
    elif reading != "guide":
        raise ValueError(f"unknown FiberNet tensor reading {reading!r}")
    cell_data = {k: cell(k) for k in m.cell_data if k != "diff_tensors"}
    point_data = {k: np.asarray(v) for k, v in m.point_data.items()}
    if "scar" in cell_data:
        cell_data["scar"] = cell_data["scar"].ravel().astype(int)
    for k in ("activation_times", "activation_times_scar"):
        if k in point_data:
            point_data[k] = point_data[k].ravel().astype(np.float64)
    return SurfaceMesh(np.asarray(m.points, dtype=np.float64) / scale_mm_per_unit, faces, tensors,
                       point_data=point_data, cell_data=cell_data)
