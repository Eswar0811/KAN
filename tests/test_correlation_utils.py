"""Unit tests for src/diagnostics/correlation_utils.py -- the pure-NumPy math
that everything else in the gradient correlation engine depends on. Run with
`pytest tests/test_correlation_utils.py` or `python tests/test_correlation_utils.py`.
"""
from __future__ import annotations

import numpy as np

from src.diagnostics.correlation_utils import (
    bin_by_distance,
    cosine_similarity_matrix,
    distance_matrix,
    estimate_correlation_length,
    monotonic_smooth,
    threshold_crossing,
)


def test_cosine_similarity_hand_computed():
    g = np.array(
        [
            [1.0, 0.0],  # e_x
            [0.0, 1.0],  # e_y, orthogonal to row 0
            [1.0, 0.0],  # identical to row 0
            [-1.0, 0.0],  # opposite of row 0
        ]
    )
    C = cosine_similarity_matrix(g)
    assert np.allclose(np.diag(C), 1.0)
    assert np.isclose(C[0, 1], 0.0)
    assert np.isclose(C[0, 2], 1.0)
    assert np.isclose(C[0, 3], -1.0)
    assert np.allclose(C, C.T)  # symmetric


def test_cosine_similarity_zero_row_is_safe():
    g = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])  # middle row is all-zero
    C = cosine_similarity_matrix(g)
    assert np.isfinite(C).all()
    assert np.allclose(C[1, :], 0.0)
    assert np.allclose(C[:, 1], 0.0)


def test_distance_matrix_known_points():
    x = np.array([0.0, 3.0, 0.0])
    y = np.array([0.0, 4.0, 0.0])
    D = distance_matrix(x, y)
    assert D.shape == (3, 3)
    assert np.allclose(np.diag(D), 0.0)
    assert np.isclose(D[0, 1], 5.0)  # 3-4-5 triangle
    assert np.isclose(D[0, 2], 0.0)  # identical points
    assert np.allclose(D, D.T)


def test_bin_by_distance_counts_sum_to_pairs():
    rng = np.random.default_rng(0)
    n = 10
    x, y = rng.uniform(0, 10, n), rng.uniform(0, 10, n)
    D = distance_matrix(x, y)
    C = rng.uniform(-1, 1, (n, n))
    C = (C + C.T) / 2  # symmetric, as a real correlation matrix would be

    binned = bin_by_distance(D, C, n_bins=5)
    n_pairs = n * (n - 1) // 2
    assert binned["counts"].sum() == n_pairs
    assert len(binned["bin_centers"]) == 5


def test_monotonic_smooth_is_non_increasing():
    noisy = np.array([1.0, 0.9, 0.95, 0.6, 0.7, 0.3])
    smoothed = monotonic_smooth(noisy)
    assert np.all(np.diff(smoothed) <= 1e-12)
    assert smoothed[0] == noisy[0]


def test_threshold_crossing_exact_exponential():
    # C(d) = exp(-d / 2) -- ell_c should be recovered as ~2 exactly, since
    # threshold_crossing interpolates linearly between bracketing samples and
    # this curve is sampled finely enough that linear interpolation error is tiny.
    true_ell_c = 2.0
    d = np.linspace(0, 10, 200)
    c = np.exp(-d / true_ell_c)
    ell_c = threshold_crossing(d, c)
    assert ell_c is not None
    assert abs(ell_c - true_ell_c) < 0.05


def test_estimate_correlation_length_recovers_known_decay():
    """The key correctness test: build a synthetic gradient_matrix whose cosine
    similarity decays as exp(-distance / L_true) by construction, and check
    that the full pipeline (bin -> estimate) recovers L_true.
    """
    rng = np.random.default_rng(42)
    n = 300
    L_true = 3.0

    x = rng.uniform(0, 15, n)
    y = rng.uniform(0, 15, n)
    D = distance_matrix(x, y)

    # A correlation matrix that decays exactly as exp(-d/L_true) by
    # construction (not derived from any gradient vectors) -- isolates the
    # binning + fitting logic from gradient_engine correctness. n=300 (~45K
    # pairs) keeps per-bin sampling noise small; robustness under sparse
    # sampling is covered by the missing-bins/no-crossing tests below instead.
    C = np.exp(-D / L_true)
    np.fill_diagonal(C, 1.0)

    # 50 bins, not 15: correlation decay is convex, so a bin's mean
    # correlation is systematically >= the true curve at the bin center
    # (Jensen's inequality) -- coarse bins bias ell_c high (see
    # bin_by_distance's docstring). 50 bins keeps that bias within ~10% here.
    binned = bin_by_distance(D, C, n_bins=50)
    for method in ["threshold", "exponential", "spline"]:
        result = estimate_correlation_length(binned["bin_centers"], binned["mean_correlation"], method=method)
        assert np.isfinite(result["ell_c"]), f"{method} failed to produce a finite ell_c"
        assert abs(result["ell_c"] - L_true) < 0.5, f"{method}: expected ~{L_true}, got {result['ell_c']}"


def test_estimate_correlation_length_handles_missing_bins():
    # Sparse bin_centers with gaps (NaN mean_correlation) should still resolve
    # via gap-filling + the threshold-crossing fallback, not crash.
    bin_centers = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    mean_corr = np.array([1.0, np.nan, 0.5, np.nan, 0.1, 0.05])
    result = estimate_correlation_length(bin_centers, mean_corr, method="threshold")
    assert np.isfinite(result["ell_c"])


def test_estimate_correlation_length_no_crossing_returns_nan_not_crash():
    # Correlation that never decays to 1/e within range -- should return NaN
    # gracefully, not raise.
    bin_centers = np.linspace(0, 1, 10)
    mean_corr = np.full(10, 0.99)
    result = estimate_correlation_length(bin_centers, mean_corr, method="threshold")
    assert np.isnan(result["ell_c"])
    assert result["method_used"] == "failed"


if __name__ == "__main__":
    from tests._runner import run_module_tests
    import sys as _sys

    run_module_tests(_sys.modules[__name__])
