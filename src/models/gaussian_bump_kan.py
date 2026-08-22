"""Gaussian-bump-basis KAN model: the second local-support family in the
Phase 2 basis-family sweep (E2, `docs/SCALING_LAW_THEORY.md`). Thin, named
wrapper around `src/models/generic_kan.GenericKAN(basis="gaussian_bump")`.
"""
from __future__ import annotations

from src.models.generic_kan import GenericKAN


class GaussianBumpKAN(GenericKAN):
    def __init__(self, hidden_dims: tuple[int, ...] = (32, 32), degree: int = 8, Lx: float = 1.0, Ly: float = 1.0, T: float = 1.0, n_outputs: int = 2):
        super().__init__(basis="gaussian_bump", hidden_dims=hidden_dims, degree=degree, Lx=Lx, Ly=Ly, T=T, n_outputs=n_outputs)
