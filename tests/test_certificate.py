"""Unit tests for src/diagnostics/certificate.py. Run with
`pytest tests/test_certificate.py` or `python tests/test_certificate.py`.
"""
from __future__ import annotations

import numpy as np

from src.diagnostics.certificate import certificate, front_width


def test_front_width_scalar():
    # w = sqrt(D/k): D=8, k=8 -> w=1 exactly, a clean hand-checkable case.
    w = front_width(8.0, 8.0)
    assert np.isclose(w, 1.0)


def test_front_width_array():
    D = np.array([1.0, 4.0, 9.0])
    w = front_width(D, 1.0)
    assert np.allclose(w, [1.0, 2.0, 3.0])


def test_certificate_pass_scalar():
    # ell_c=2, w=sqrt(1/1)=1 -> ratio=2 >= 1 -> pass, margin=+1
    result = certificate(ell_c=2.0, D=1.0, k=1.0)
    assert result["pass"] is True
    assert np.isclose(result["ratio"], 2.0)
    assert np.isclose(result["margin"], 1.0)
    assert result["front_width_map"] is None


def test_certificate_fail_scalar():
    # ell_c=0.5, w=sqrt(4/1)=2 -> ratio=0.25 < 1 -> fail, margin=-1.5
    result = certificate(ell_c=0.5, D=4.0, k=1.0)
    assert result["pass"] is False
    assert np.isclose(result["ratio"], 0.25)
    assert np.isclose(result["margin"], -1.5)


def test_certificate_exact_boundary_passes():
    # ell_c == w exactly -> ratio == 1 -> pass (>=, not >)
    result = certificate(ell_c=1.0, D=1.0, k=1.0)
    assert result["pass"] is True
    assert np.isclose(result["ratio"], 1.0)
    assert np.isclose(result["margin"], 0.0)


def test_certificate_map_worst_case():
    # D varies 2D: w = sqrt(D/k) ranges from 1 to 2 (k=1). With ell_c=1.5,
    # the certificate should fail exactly where w > 1.5, i.e. D > 2.25.
    D = np.array([[1.0, 4.0], [1.0, 1.0]])  # w = [[1,2],[1,1]]
    result = certificate(ell_c=1.5, D=D, k=1.0)
    assert result["front_width_map"].shape == (2, 2)
    assert np.isclose(result["front_width_map"][0, 1], 2.0)  # the D=4 cell
    # worst case is the D=4 cell (w=2, ratio=0.75) -> overall fail
    assert result["pass"] is False
    assert np.isclose(result["ratio"], 0.75)
    assert np.isclose(result["front_width"], 2.0)


def test_certificate_nan_ell_c_fails_gracefully():
    # A model whose gradient correlation never decays within the sampled
    # range (Stage 4 returns NaN, not a crash) must not crash the certificate
    # either -- it's an unambiguous fail (undefined/unbounded correlation
    # length can't be shown to satisfy ell_c >= w).
    result = certificate(ell_c=float("nan"), D=1.0, k=1.0)
    assert result["pass"] is False
    assert np.isnan(result["ratio"])
    assert np.isnan(result["margin"])


if __name__ == "__main__":
    from tests._runner import run_module_tests
    import sys as _sys

    run_module_tests(_sys.modules[__name__])
