"""Collocation-point sampling for the Fenton-Karma PINN/KAN training --
Stage 9's generalization of src/utils/sampler.py to a 3-variable state
(u, v, w). Domain/interior/boundary sampling is identical (PDE-agnostic); the
only structural change is the initial condition and supervised-data targets,
which now carry a third field and a non-zero resting value for v, w (see
FentonKarmaSolver's docstring: Fenton-Karma's rest state is u=0, v=1, w=1,
not the all-zero rest state Aliev-Panfilov uses).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from src.utils.sampler import Domain, _to_tensor


class CollocationSamplerFK:
    """Fenton-Karma counterpart of src/utils/sampler.py's CollocationSampler.
    Same constructor contract and interior/boundary sampling; ic/data now
    carry (u, v, w) instead of (V, W).
    """

    def __init__(self, domain: Domain, D_grid: np.ndarray, dx: float, device: str = "cpu", seed: int = 0):
        self.domain = domain
        self.D_grid = D_grid
        self.dx = dx
        self.device = device
        self.rng = np.random.default_rng(seed)

    def _interp_D(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ny, nx = self.D_grid.shape
        ix = np.clip(np.round(x / self.dx).astype(int), 0, nx - 1)
        iy = np.clip(np.round(y / self.dx).astype(int), 0, ny - 1)
        return self.D_grid[iy, ix]

    def sample_interior(self, n: int) -> dict:
        x = self.rng.uniform(0, self.domain.Lx, size=(n, 1))
        y = self.rng.uniform(0, self.domain.Ly, size=(n, 1))
        t = self.rng.uniform(0, self.domain.T, size=(n, 1))
        D = self._interp_D(x[:, 0], y[:, 0]).reshape(-1, 1)
        return {
            "interior_x": _to_tensor(x, self.device),
            "interior_y": _to_tensor(y, self.device),
            "interior_t": _to_tensor(t, self.device),
            "interior_D": _to_tensor(D, self.device),
        }

    def sample_ic(self, n: int) -> dict:
        x = self.rng.uniform(0, self.domain.Lx, size=(n, 1))
        y = self.rng.uniform(0, self.domain.Ly, size=(n, 1))
        t = np.zeros((n, 1))
        # Fenton-Karma's resting state: u=0 (quiescent voltage), v=w=1 (gates
        # fully available/non-inactivated) -- see FentonKarmaSolver.__init__.
        return {
            "ic_x": _to_tensor(x, self.device),
            "ic_y": _to_tensor(y, self.device),
            "ic_t": _to_tensor(t, self.device),
            "ic_u": _to_tensor(np.zeros((n, 1)), self.device),
            "ic_v": _to_tensor(np.ones((n, 1)), self.device),
            "ic_w": _to_tensor(np.ones((n, 1)), self.device),
        }

    def sample_boundary(self, n: int) -> dict:
        n_side = max(1, n // 4)
        xs, ys, normals = [], [], []

        def edge(x_vals: np.ndarray, y_vals: np.ndarray, normal: tuple[float, float]) -> None:
            xs.append(x_vals)
            ys.append(y_vals)
            normals.append(np.tile(normal, (len(x_vals), 1)))

        edge(np.zeros(n_side), self.rng.uniform(0, self.domain.Ly, n_side), (-1.0, 0.0))
        edge(np.full(n_side, self.domain.Lx), self.rng.uniform(0, self.domain.Ly, n_side), (1.0, 0.0))
        edge(self.rng.uniform(0, self.domain.Lx, n_side), np.zeros(n_side), (0.0, -1.0))
        edge(self.rng.uniform(0, self.domain.Lx, n_side), np.full(n_side, self.domain.Ly), (0.0, 1.0))

        x = np.concatenate(xs).reshape(-1, 1)
        y = np.concatenate(ys).reshape(-1, 1)
        t = self.rng.uniform(0, self.domain.T, size=(len(x), 1))
        normal = np.concatenate(normals)

        return {
            "bc_x": _to_tensor(x, self.device),
            "bc_y": _to_tensor(y, self.device),
            "bc_t": _to_tensor(t, self.device),
            "bc_normal": _to_tensor(normal, self.device),
        }

    def sample_data(self, n: int, ref: Optional[dict]) -> dict:
        """Uniformly subsample n (x, y, t, u, v, w) tuples from the FD reference run."""
        if n <= 0 or ref is None:
            return {"data_x": None}

        u, v, w, t_arr = ref["u"], ref["v"], ref["w"], ref["t"]
        n_frames, ny, nx = u.shape
        frame_idx = self.rng.integers(0, n_frames, size=n)
        i_idx = self.rng.integers(0, ny, size=n)
        j_idx = self.rng.integers(0, nx, size=n)

        return {
            "data_x": _to_tensor((j_idx * self.dx).reshape(-1, 1), self.device),
            "data_y": _to_tensor((i_idx * self.dx).reshape(-1, 1), self.device),
            "data_t": _to_tensor(t_arr[frame_idx].reshape(-1, 1), self.device),
            "data_u": _to_tensor(u[frame_idx, i_idx, j_idx].reshape(-1, 1), self.device),
            "data_v": _to_tensor(v[frame_idx, i_idx, j_idx].reshape(-1, 1), self.device),
            "data_w": _to_tensor(w[frame_idx, i_idx, j_idx].reshape(-1, 1), self.device),
        }

    def sample_batch(
        self, n_interior: int, n_ic: int, n_bc: int, n_data: int = 0, data_ref: Optional[dict] = None
    ) -> dict:
        batch = {}
        batch.update(self.sample_interior(n_interior))
        batch.update(self.sample_ic(n_ic))
        batch.update(self.sample_boundary(n_bc))
        batch.update(self.sample_data(n_data, data_ref))
        return batch
