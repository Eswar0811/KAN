"""Chebyshev polynomial basis (first kind): T_0(x)=1, T_1(x)=x,
T_n(x) = 2*x*T_{n-1}(x) - T_{n-2}(x).
"""
from __future__ import annotations

import torch


def chebyshev_basis(x: torch.Tensor, degree: int) -> torch.Tensor:
    """Evaluate T_0..T_degree at x, elementwise.

    x: any shape, values expected in [-1, 1] -- Chebyshev polynomials are only
    bounded/well-conditioned there, so callers must squash/normalize inputs
    into that range first.
    Returns: x's shape with an extra trailing (degree + 1) axis.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")

    basis = [torch.ones_like(x)]
    if degree >= 1:
        basis.append(x)
    for _ in range(2, degree + 1):
        basis.append(2 * x * basis[-1] - basis[-2])
    return torch.stack(basis, dim=-1)
