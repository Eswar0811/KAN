"""Phase 2 (E2, basis-family generalization): basis functions for the
non-Chebyshev KAN edge types the scaling-law paper needs. `src/utils/
chebyshev.py`'s `chebyshev_basis` is reused as-is for the Chebyshev case;
this module adds the B-spline (local), Gaussian-bump (local), and plain
polynomial (global) bases.

Every function here takes `x` in `[-1, 1]` (same convention as
`chebyshev_basis` -- callers squash raw coordinates via `tanh` first, same
as `ChebyKANLayer`) and a resolution parameter `G`, and returns `x`'s shape
with one extra trailing axis of basis values.
"""
from __future__ import annotations

import torch


def bspline_knot_vector(degree: int, n_intervals: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Clamped, uniform knot vector on `[-1, 1]` with `n_intervals` interior
    knot intervals (`h = 2/n_intervals`) and `degree`-fold repeated end
    knots (open/clamped spline: the first and last basis functions are
    supported at the domain endpoints, matching how every other basis in
    this codebase is defined on a closed interval).
    """
    if n_intervals < 1:
        raise ValueError(f"n_intervals (G) must be >= 1, got {n_intervals}")
    interior = torch.linspace(-1.0, 1.0, n_intervals + 1, device=device, dtype=dtype)
    left_pad = torch.full((degree,), -1.0, device=device, dtype=dtype)
    right_pad = torch.full((degree,), 1.0, device=device, dtype=dtype)
    return torch.cat([left_pad, interior, right_pad])


def bspline_n_basis(degree: int, n_intervals: int) -> int:
    """Number of basis functions for a clamped, uniform, degree-`degree`
    B-spline with `n_intervals` knot intervals: `n_intervals + degree`."""
    return n_intervals + degree


def bspline_basis(x: torch.Tensor, degree: int, n_intervals: int) -> torch.Tensor:
    """Cox-de Boor recursion. `x`: any shape, values expected in `[-1, 1]`.
    Returns `x`'s shape with an extra trailing `(n_intervals + degree)` axis.

    This is the local-support basis Theorem 1 (`docs/SCALING_LAW_THEORY.md`)
    is about: each basis function is nonzero over exactly `degree + 1` knot
    intervals, i.e. a support width of `(degree + 1) * h`,
    `h = 2 / n_intervals` (domain length `L = 2` here).
    """
    t = bspline_knot_vector(degree, n_intervals, device=x.device, dtype=x.dtype)
    eps = 1e-9
    x_ = x.unsqueeze(-1)

    left, right = t[:-1], t[1:]
    N = ((x_ >= left) & (x_ < right)).to(x.dtype)
    # Half-open intervals exclude x == 1.0 from every interval; fold it into
    # the LAST NON-DEGENERATE interval (index `len(t) - 2 - degree` -- the
    # clamped knot vector repeats the boundary knot `degree` times, so the
    # trailing `degree` intervals have zero width and must not receive any
    # mass) so the basis is defined (and partition-of-unity holds) at the
    # right domain boundary.
    last_valid_idx = len(t) - 2 - degree
    at_right_edge = x_.squeeze(-1) >= (t[last_valid_idx + 1] - eps)
    N[..., last_valid_idx] = torch.where(at_right_edge, torch.ones_like(N[..., last_valid_idx]), N[..., last_valid_idx])

    x_flat = x_.squeeze(-1)
    for k in range(1, degree + 1):
        n_basis_k = len(t) - k - 1
        # Vectorized Cox-de Boor: i ranges over 0..n_basis_k-1 as a tensor
        # dimension instead of a Python loop (the loop version was ~10x
        # slower at G=32 -- prohibitive for the full G-sweep).
        t_i, t_ik, t_i1, t_ik1 = t[:n_basis_k], t[k:k + n_basis_k], t[1:1 + n_basis_k], t[k + 1:k + 1 + n_basis_k]
        denom1, denom2 = t_ik - t_i, t_ik1 - t_i1
        safe_denom1 = torch.where(denom1.abs() > eps, denom1, torch.ones_like(denom1))
        safe_denom2 = torch.where(denom2.abs() > eps, denom2, torch.ones_like(denom2))

        term1 = torch.where(denom1.abs() > eps, (x_flat.unsqueeze(-1) - t_i) / safe_denom1 * N[..., :n_basis_k], torch.zeros_like(N[..., :n_basis_k]))
        term2 = torch.where(denom2.abs() > eps, (t_ik1 - x_flat.unsqueeze(-1)) / safe_denom2 * N[..., 1:1 + n_basis_k], torch.zeros_like(N[..., 1:1 + n_basis_k]))
        N = term1 + term2

    return N


def gaussian_bump_basis(x: torch.Tensor, n_centers: int, width_factor: float = 1.0) -> torch.Tensor:
    """`n_centers` Gaussian bumps uniformly centered on `[-1, 1]`, bandwidth
    `sigma = width_factor * h`, `h = 2 / (n_centers - 1)` (`n_centers >= 2`).
    Quasi-local: not literally compact support (a Gaussian's tails never
    reach exactly zero), but its bandwidth shrinks as `h ~ 1/G` the same way
    a compact-support basis's support width does, so its *effective* active
    region at any point is `O(h)`, not domain-wide -- this is the
    distinction Theorem 2 (`docs/SCALING_LAW_THEORY.md`) draws between
    "support width shrinks with G" and "support width is G-independent."
    """
    if n_centers < 2:
        raise ValueError(f"n_centers (G) must be >= 2, got {n_centers}")
    centers = torch.linspace(-1.0, 1.0, n_centers, device=x.device, dtype=x.dtype)
    h = 2.0 / (n_centers - 1)
    sigma = width_factor * h
    x_ = x.unsqueeze(-1)
    return torch.exp(-0.5 * ((x_ - centers) / sigma) ** 2)


def poly_basis(x: torch.Tensor, degree: int) -> torch.Tensor:
    """Plain monomial basis `1, x, x^2, ..., x^degree` -- the canonical
    global-support family (every basis function is nonzero over the entire
    domain for any `degree`, per Theorem 2), included alongside Chebyshev as
    a second, structurally-simpler member of the global-basis cluster.

    Built via the iterative recurrence `basis[d] = basis[d-1] * x` (mirroring
    how `chebyshev_basis` avoids a literal `**` power op), NOT via
    `x ** torch.arange(degree+1)`: PyTorch's `pow` backward rule for the
    degree-0 term is `0 * x**(-1)`, which evaluates to `0 * inf = NaN` at
    `x = 0` -- invisible in a single backward pass (autograd short-circuits
    the *value* to 0 there) but real once the physics-residual loss's own
    *double* backward (needed for the diffusion Laplacian, `src/models/
    losses.py`) differentiates through that expression a second time.
    Concretely observed: `poly` training looked stable, but the
    correlation-length diagnostic's gradient computation
    (`src/diagnostics/gradient_engine.py`, which evaluates the physics
    residual, not just the raw output) returned NaN for every tested degree,
    including degree=3 -- not a conditioning problem, this exact bug.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    terms = [torch.ones_like(x)]
    for _ in range(degree):
        terms.append(terms[-1] * x)
    return torch.stack(terms, dim=-1)
