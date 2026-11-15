"""Collocation-point sampling for PINN/KAN training: interior, initial-condition,
boundary, and (optional) supervised data points, against a fixed rectangular
domain [0, Lx] x [0, Ly] x [0, T] with a known diffusion field D(x, y).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class Domain:
    Lx: float
    Ly: float
    T: float


def _to_tensor(arr: np.ndarray, device: str) -> torch.Tensor:
    return torch.as_tensor(arr, device=device, dtype=torch.float32)


class CollocationSampler:
    """Samples training batches for the PDE residual, IC, BC, and (optional)
    data losses. D_grid is the FD reference's diffusion field (ny, nx) on a
    grid with spacing dx (square cells): used both to look up D at interior
    points and, together with the reference V/W/t arrays, to draw supervised
    data points.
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
        # The FD solver initializes V=W=0 everywhere; the stimulus enters as a
        # forcing term in the PDE residual, not as part of the initial state.
        return {
            "ic_x": _to_tensor(x, self.device),
            "ic_y": _to_tensor(y, self.device),
            "ic_t": _to_tensor(t, self.device),
            "ic_V": _to_tensor(np.zeros((n, 1)), self.device),
            "ic_W": _to_tensor(np.zeros((n, 1)), self.device),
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
        """Uniformly subsample n (x, y, t, V, W) tuples from the FD reference run."""
        if n <= 0 or ref is None:
            return {"data_x": None}

        V, W, t_arr = ref["V"], ref["W"], ref["t"]
        n_frames, ny, nx = V.shape
        frame_idx = self.rng.integers(0, n_frames, size=n)
        i_idx = self.rng.integers(0, ny, size=n)
        j_idx = self.rng.integers(0, nx, size=n)

        return {
            "data_x": _to_tensor((j_idx * self.dx).reshape(-1, 1), self.device),
            "data_y": _to_tensor((i_idx * self.dx).reshape(-1, 1), self.device),
            "data_t": _to_tensor(t_arr[frame_idx].reshape(-1, 1), self.device),
            "data_V": _to_tensor(V[frame_idx, i_idx, j_idx].reshape(-1, 1), self.device),
            "data_W": _to_tensor(W[frame_idx, i_idx, j_idx].reshape(-1, 1), self.device),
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
