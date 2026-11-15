"""Phase 2 (E2): a single generic KAN layer parameterized by a choice of
edge basis function, so the basis-family sweep (local: B-spline,
Gaussian-bump; global: Chebyshev, plain polynomial) can share one training/
evaluation code path (`src/diagnostics/basis_probe.py`) instead of four
near-duplicate model files.

Structurally identical to `src/models/chebykan_layer.py` (same `tanh`
squash, same `coeffs[i, o, d]` einsum) -- that file is left untouched (it
already has its own Stage-6/8 investigation and downstream checkpoints
depending on its exact class identity); this module is the Phase 2
generalization, used only by the new basis-family models.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from src.utils.kan_basis_functions import bspline_basis, bspline_n_basis, gaussian_bump_basis, poly_basis
from src.utils.chebyshev import chebyshev_basis

BasisFn = Callable[[torch.Tensor, int], torch.Tensor]

# name -> (basis_fn(x, G) -> (..., n_basis), n_basis(G) -> int, is_local)
# `is_local` records which side of Theorem 2 (docs/SCALING_LAW_THEORY.md)
# each basis belongs to -- used only for reporting/plotting, never for
# training itself (the training/diagnostic code is fully basis-agnostic).
BSPLINE_DEGREE = 3  # fixed cubic spline degree (Assumption A3, SCALING_LAW_THEORY.md): p does not vary with G


def _bspline_fn(x: torch.Tensor, G: int) -> torch.Tensor:
    return bspline_basis(x, BSPLINE_DEGREE, G)


def _gaussian_bump_fn(x: torch.Tensor, G: int) -> torch.Tensor:
    return gaussian_bump_basis(x, G)


BASIS_REGISTRY: dict[str, dict] = {
    "bspline": {"fn": _bspline_fn, "n_basis": lambda G: bspline_n_basis(BSPLINE_DEGREE, G), "is_local": True},
    "gaussian_bump": {"fn": _gaussian_bump_fn, "n_basis": lambda G: G, "is_local": True},
    "chebyshev": {"fn": chebyshev_basis, "n_basis": lambda G: G + 1, "is_local": False},
    "poly": {"fn": poly_basis, "n_basis": lambda G: G + 1, "is_local": False},
}


class GenericKANLayer(nn.Module):
    """One (in_features, out_features) KAN edge layer using `basis` (a key
    into `BASIS_REGISTRY`) in place of `ChebyKANLayer`'s hardcoded Chebyshev
    basis. `G` is the basis's resolution parameter (Chebyshev/poly degree,
    B-spline knot-interval count, or Gaussian-bump center count) -- the
    quantity Theorem 1/2 call `G`.
    """

    def __init__(self, in_features: int, out_features: int, basis: str, G: int):
        super().__init__()
        if basis not in BASIS_REGISTRY:
            raise ValueError(f"Unknown basis {basis!r}, choose from {list(BASIS_REGISTRY)}")
        self.in_features = in_features
        self.out_features = out_features
        self.basis = basis
        self.G = G
        self._basis_fn = BASIS_REGISTRY[basis]["fn"]
        n_basis = BASIS_REGISTRY[basis]["n_basis"](G)

        self.coeffs = nn.Parameter(torch.empty(in_features, out_features, n_basis))
        std = 1.0 / (in_features * n_basis) ** 0.5
        nn.init.normal_(self.coeffs, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(x)
        basis = self._basis_fn(x, self.G)  # (N, in_features, n_basis)
        return torch.einsum("nid,iod->no", basis, self.coeffs)
