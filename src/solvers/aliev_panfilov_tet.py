"""P1 tetrahedral Aliev-Panfilov solver (Phase 4 of
HEART_SIMULATION_IMPLEMENTATION_GUIDE.md) plus the volume meshes it is tested
on: structured boxes (6 Kuhn tets per hex), prism extrusion of a surface into
a wall (3 tets per prism, Dompierre min-index rule so neighbouring prisms are
conforming), and an idealised truncated-ellipsoid LV with helix fibres.

Time stepping is IMEX: implicit diffusion with lumped mass, factorised once
with `splu`, explicit reaction (the FD solver's own `_reaction`, as in the
surface solver), so dt is limited by the reaction, not by h^2.
"""
from __future__ import annotations

from itertools import permutations
from types import SimpleNamespace
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver

TET_SOLVER_VERSION = "1.0.0"


def tet_gradients(P: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of the 4 barycentric basis functions, (nt, 4, 3), and volumes."""
    E = P[T[:, 1:]] - P[T[:, [0]]]            # rows = edge vectors from vertex 0
    Einv = np.linalg.inv(E)
    G123 = np.transpose(Einv, (0, 2, 1))       # grad xi_k = column k of E^-1
    G = np.concatenate([-G123.sum(1, keepdims=True), G123], axis=1)
    return G, np.abs(np.linalg.det(E)) / 6.0


def assemble_tet(points, tets, tensors, scale_per_tet) -> tuple[sp.csr_matrix, np.ndarray]:
    """Stiffness K and lumped mass ML (vol/4 per vertex)."""
    G, vol = tet_gradients(points, tets)
    Kt = np.einsum("tix,txy,tjy->tij", G, tensors * scale_per_tet[:, None, None], G) * vol[:, None, None]
    I = np.repeat(tets, 4, 1).ravel()
    J = np.tile(tets, (1, 4)).ravel()
    n = len(points)
    K = sp.csr_matrix((Kt.ravel(), (I, J)), shape=(n, n))
    ML = np.bincount(tets.ravel(), weights=np.repeat(vol / 4.0, 4), minlength=n)
    return K, ML


class TetAlievPanfilovSolver:
    """IMEX: (ML/dt + K) V^{n+1} = ML/dt V^n + ML (f(V^n, W^n) + I_stim)."""

    def __init__(self, points, tets, tensors, scale_per_tet, params: Optional[AlievPanfilovParams] = None,
                 dt: float = 0.01, stim_nodes: Optional[np.ndarray] = None, stim_amp: float = 1.0,
                 stim_t: tuple[float, float] = (0.0, 2.0), activation_threshold: float = 0.5):
        assert stim_nodes is not None, "stim_nodes (boolean mask over mesh nodes) is required"
        self.K, self.ML = assemble_tet(points, tets, tensors, np.asarray(scale_per_tet, dtype=np.float64))
        self.p = SimpleNamespace(params=params or AlievPanfilovParams())
        self.dt = dt
        self.lu = splu((sp.diags(self.ML / dt) + self.K).tocsc())
        self.stim = np.asarray(stim_nodes, dtype=float) * stim_amp
        self.stim_t = stim_t
        self.threshold = activation_threshold
        self.n = len(points)

    def run(self, T: float, save_every: int = 10 ** 9) -> dict:
        V, W = np.zeros(self.n), np.zeros(self.n)
        act = np.full(self.n, np.nan)
        frames, times = [], []
        t, n_steps = 0.0, int(round(T / self.dt))
        for k in range(n_steps + 1):
            if k % save_every == 0:
                frames.append(V.astype(np.float32))
                times.append(t)
            dV, dW = AlievPanfilovSolver._reaction(self.p, V, W)
            I = self.stim if self.stim_t[0] <= t <= self.stim_t[1] else 0.0
            V_new = self.lu.solve(self.ML / self.dt * V + self.ML * (dV + I))
            crossed = np.isnan(act) & (V_new >= self.threshold)
            if crossed.any():
                frac = np.clip((self.threshold - V[crossed]) / (V_new[crossed] - V[crossed]), 0.0, 1.0)
                act[crossed] = t + frac * self.dt
            V, W = V_new, W + self.dt * dW
            t += self.dt
        return {"activation_time": act, "V": np.stack(frames) if frames else None, "t": np.array(times)}


# --------------------------------------------------------------------- meshes

_KUHN = []
for _perm in permutations(range(3)):
    _c = [0, 0, 0]
    _path = [tuple(_c)]
    for _ax in _perm:
        _c[_ax] = 1
        _path.append(tuple(_c))
    _KUHN.append(_path)


def kuhn_tets(index) -> np.ndarray:
    """6 tets per hex cell of a structured grid. `index(i, j, k)` maps vertex
    lattice coordinates (arrays) to global node ids; cells are (i, j, k) with
    i, j, k the lower corner. Same diagonal orientation everywhere -> conforming."""
    tets = [np.stack([index(*corner) for corner in path], -1) for path in _KUHN]
    return np.concatenate([t.reshape(-1, 4) for t in tets])


def box_tets(nx: int, ny: int, nz: int, dx: float, dz: float) -> tuple[np.ndarray, np.ndarray]:
    """Box [0,(nx-1)dx] x [0,(ny-1)dx] x [0,(nz-1)dz]; node id = (k*ny + j)*nx + i,
    so layer k=0 is ordered like `grid_surface(nx, ny, dx)` / an FD (ny, nx) array."""
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="xy")
    pts = np.column_stack([i.transpose(2, 0, 1).ravel() * dx, j.transpose(2, 0, 1).ravel() * dx,
                           k.transpose(2, 0, 1).ravel() * dz])
    ci, cj, ck = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), np.arange(nz - 1), indexing="ij")
    return pts, kuhn_tets(lambda a, b, c: ((ck + c) * ny + (cj + b)) * nx + (ci + a))


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    vn = np.zeros_like(points)
    for c in range(3):
        np.add.at(vn, faces[:, c], fn)  # area-weighted
    return vn / np.linalg.norm(vn, axis=1, keepdims=True)


def extrude_prisms(points, faces, thickness: float, n_layers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrude a surface along vertex normals into n_layers prism layers, split
    3 tets per prism. Returns (points, tets, source_face_per_tet); layer-0
    nodes keep their surface indices."""
    nrm = vertex_normals(points, faces)
    n = len(points)
    P = np.concatenate([points + nrm * thickness * L / n_layers for L in range(n_layers + 1)])
    tets, src = [], []
    for L in range(n_layers):
        for f, (a, b, c) in enumerate(faces):
            v = [a + L * n, b + L * n, c + L * n]
            w = [x + n for x in v]
            pr = v + w
            m = int(np.argmin(pr))
            # rotate/flip so the min-index vertex is v0 (Dompierre et al.)
            if m >= 3:
                v, w, m = w, v, m - 3
            r = [m, (m + 1) % 3, (m + 2) % 3]
            v0, v1, v2 = (v[q] for q in r)
            w0, w1, w2 = (w[q] for q in r)
            if min(v1, w2) < min(v2, w1):
                tets += [(v0, v1, v2, w2), (v0, v1, w2, w1), (v0, w1, w2, w0)]
            else:
                tets += [(v0, v1, v2, w1), (v0, w1, v2, w2), (v0, w1, w2, w0)]
            src += [f, f, f]
    return P, np.array(tets, dtype=np.int64), np.array(src, dtype=np.int64)


def lv_ellipsoid(a_endo=4.0, c_endo=8.0, thick=1.6, n_xi=6, n_u=60, n_phi=96, z_base_frac=0.3,
                 apex_gap=0.12, helix_endo_deg=60.0, helix_epi_deg=-60.0, sigma_t=0.25) -> dict:
    """Truncated prolate-ellipsoid LV shell (units), x = (a sin u cos phi,
    a sin u sin phi, c cos u), a = a_endo + xi*thick, c = c_endo + xi*thick,
    u in [arccos(z_base_frac), pi - apex_gap] (small apical opening), periodic
    in phi. Helix angle varies linearly endo -> epi; fibre
    f = cos(alpha) e_circ + sin(alpha) e_long; D = f f^T + sigma_t (I - f f^T)."""
    xi = np.linspace(0.0, 1.0, n_xi + 1)
    u = np.linspace(np.arccos(z_base_frac), np.pi - apex_gap, n_u)
    phi = np.linspace(0.0, 2 * np.pi, n_phi, endpoint=False)
    X, U, F = np.meshgrid(xi, u, phi, indexing="ij")
    A, C = a_endo + X * thick, c_endo + X * thick
    pts = np.stack([A * np.sin(U) * np.cos(F), A * np.sin(U) * np.sin(F), C * np.cos(U)], -1).reshape(-1, 3)
    idx = lambda i, j, k: (i * n_u + j) * n_phi + (k % n_phi)  # noqa: E731
    ci, cj, ck = np.meshgrid(np.arange(n_xi), np.arange(n_u - 1), np.arange(n_phi), indexing="ij")
    tets = kuhn_tets(lambda a, b, c: idx(ci + a, cj + b, ck + c))
    par = np.stack([X.ravel(), U.ravel()], -1)
    xi_c, u_c = par[tets].mean(1).T
    cen = pts[tets].mean(1)
    ph = np.arctan2(cen[:, 1], cen[:, 0])
    e_circ = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], -1)
    a_c, c_c = a_endo + xi_c * thick, c_endo + xi_c * thick
    e_long = np.stack([a_c * np.cos(u_c) * np.cos(ph), a_c * np.cos(u_c) * np.sin(ph), -c_c * np.sin(u_c)], -1)
    e_long /= np.linalg.norm(e_long, axis=1, keepdims=True)
    alpha = np.radians(helix_endo_deg + (helix_epi_deg - helix_endo_deg) * xi_c)
    f = np.cos(alpha)[:, None] * e_circ + np.sin(alpha)[:, None] * e_long
    ff = np.einsum("ti,tj->tij", f, f)
    D = ff + sigma_t * (np.eye(3)[None] - ff)
    return {"points": pts, "tets": tets, "tensors": D, "fibres": f, "xi": X.ravel(), "u": U.ravel(),
            "phi": F.ravel(), "shape": (n_xi + 1, n_u, n_phi), "a_endo": a_endo, "c_endo": c_endo, "thick": thick}
