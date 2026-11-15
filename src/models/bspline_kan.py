"""B-spline-basis KAN model: the local-support basis Theorem 1
(`docs/SCALING_LAW_THEORY.md`) is a claim about. Thin, named wrapper around
`src/models/generic_kan.GenericKAN(basis="bspline")` -- see that module for
the shared layer/model implementation and `src/utils/kan_basis_functions.
bspline_basis` for the Cox-de Boor basis itself (fixed cubic degree,
`BSPLINE_DEGREE` in `src/models/generic_kan_layer.py`; `G` here is the
number of knot intervals, `h = L/G`, per Theorem 1's own notation).

Previously an unimplemented stub (Phase 1, `docs/SCALING_LAW_THEORY.md`
Section 9 flagged this explicitly as blocking Theorem 1's empirical
instantiation). This is the Phase 2 implementation.
"""
from __future__ import annotations

from src.models.generic_kan import GenericKAN


class BSplineKAN(GenericKAN):
    def __init__(self, hidden_dims: tuple[int, ...] = (32, 32), degree: int = 8, Lx: float = 1.0, Ly: float = 1.0, T: float = 1.0, n_outputs: int = 2, n_inputs: int = 3):
        super().__init__(basis="bspline", hidden_dims=hidden_dims, degree=degree, Lx=Lx, Ly=Ly, T=T, n_outputs=n_outputs,
                         n_inputs=n_inputs)
