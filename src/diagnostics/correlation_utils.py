"""Correlation-structure utilities for the gradient correlation engine:
cosine similarity between per-point gradient vectors, pairwise spatial
distance, distance binning, and correlation-length (ell_c) decay estimation.
Pure NumPy/SciPy -- no torch dependency, so it works on any gradient_matrix
regardless of which model produced it.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import interpolate, optimize


def cosine_similarity_matrix(gradient_matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """C[i, j] = <g_i, g_j> / (||g_i|| ||g_j||). Returns (N, N).

    A row with (near-)zero gradient norm has an undefined direction; rather
    than propagate NaN/Inf, its similarities are set to 0 (documented, not
    silently dropped) and clipped to [-1, 1] to absorb float roundoff.
    """
    # float64 throughout: wide (N, n_parameters) float32 matmuls have been
    # observed to nondeterministically emit divide/overflow/invalid FP flags
    # on some BLAS backends (macOS Accelerate) -- and, across separate runs of
    # the *same* inputs, sometimes actually produce NaN/Inf in the float32
    # output and sometimes not. float64 was verified clean on the same data
    # every time; the output here is only (N, N), so the cost is negligible
    # regardless of how large gradient_matrix's second dimension is.
    gradient_matrix = np.asarray(gradient_matrix, dtype=np.float64)
    norms = np.linalg.norm(gradient_matrix, axis=1, keepdims=True)
    zero_rows = (norms < eps).ravel()
    safe_norms = np.where(norms < eps, 1.0, norms)
    normalized = gradient_matrix / safe_norms

    C = normalized @ normalized.T

    if not np.isfinite(C).all():
        raise FloatingPointError(
            "cosine_similarity_matrix produced non-finite values from finite, "
            "non-zero-norm input -- this indicates a real numerical problem in "
            "gradient_matrix (e.g. a value so large its square overflows even "
            "float64), not the float32 BLAS quirk this function already works around."
        )

    C[zero_rows, :] = 0.0
    C[:, zero_rows] = 0.0
    return np.clip(C, -1.0, 1.0)


def distance_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distance between (x, y) spatial coordinates.

    ell_c is meant as a spatial length scale (to be compared against the
    physical front width w = sqrt(D/k) in Stage 5), so t is intentionally not
    part of the distance -- callers should probe points at a single fixed
    time (see correlation_length.sample_spatial_points) for this to be
    physically meaningful.
    """
    xy = np.stack([np.ravel(x), np.ravel(y)], axis=1)
    diff = xy[:, None, :] - xy[None, :, :]
    return np.sqrt((diff**2).sum(axis=-1))


def bin_by_distance(distance_mat: np.ndarray, correlation_mat: np.ndarray, n_bins: int = 20) -> dict:
    """Bin the upper-triangle (i<j) (distance, correlation) pairs by distance.

    Returns dict with bin_centers, mean_correlation, std_correlation, counts
    (each shape (n_bins,)); bins with zero pairs get NaN mean/std and count 0
    rather than being dropped, so the output always has n_bins entries.

    Note on bias: correlation decay is convex, so a bin's mean correlation
    (averaged over all pair-distances falling in that bin) is systematically
    >= the true decay curve evaluated at the bin center (Jensen's inequality).
    Coarse bins therefore bias ell_c estimates high; finer bins reduce this at
    the cost of noisier (lower-count) bins. Choose n_bins with that
    bias/variance tradeoff in mind -- as a reference, on a synthetic
    exp(-d/3) decay with 300 points (~45K pairs), 15 bins overestimates ell_c
    by ~30%, 50 bins by ~9%.
    """
    n = distance_mat.shape[0]
    iu = np.triu_indices(n, k=1)
    d, c = distance_mat[iu], correlation_mat[iu]

    if len(d) == 0:
        empty = np.full(n_bins, np.nan)
        return {
            "bin_centers": empty,
            "mean_correlation": empty,
            "std_correlation": empty,
            "counts": np.zeros(n_bins, dtype=int),
        }

    edges = np.linspace(0.0, d.max() + 1e-9, n_bins + 1)
    bin_idx = np.clip(np.digitize(d, edges) - 1, 0, n_bins - 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])

    mean_corr = np.full(n_bins, np.nan)
    std_corr = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        mask = bin_idx == b
        counts[b] = mask.sum()
        if counts[b] > 0:
            mean_corr[b] = c[mask].mean()
            std_corr[b] = c[mask].std()

    return {"bin_centers": bin_centers, "mean_correlation": mean_corr, "std_correlation": std_corr, "counts": counts}


def _fill_missing_bins(bin_centers: np.ndarray, mean_corr: np.ndarray) -> np.ndarray:
    """Linearly interpolate over NaN (empty) bins so decay fitting sees a
    complete curve. Bins outside the valid range hold at the nearest valid
    value (via np.interp's default behavior) -- no extrapolation.
    """
    valid = np.isfinite(mean_corr)
    if valid.sum() < 2:
        return mean_corr
    filled = mean_corr.copy()
    filled[~valid] = np.interp(bin_centers[~valid], bin_centers[valid], mean_corr[valid])
    return filled


def monotonic_smooth(mean_corr: np.ndarray) -> np.ndarray:
    """Enforce a non-increasing decay curve via running (cumulative) minimum.

    Real gradient-correlation decay is monotonic in expectation; per-bin
    sampling noise (especially in sparsely-populated distance bins) can make
    the empirical curve wiggle, which breaks simple threshold-crossing.
    """
    return np.minimum.accumulate(mean_corr)


def fit_exponential_decay(bin_centers: np.ndarray, mean_corr: np.ndarray) -> Optional[float]:
    """Fit C(d) = C0 * exp(-d / ell_c) via nonlinear least squares.

    Returns None (not a crash) if the fit doesn't converge or there isn't
    enough positive-correlation data to fit against.
    """
    valid = np.isfinite(mean_corr) & (mean_corr > 0)
    if valid.sum() < 3:
        return None
    d, c = bin_centers[valid], mean_corr[valid]

    def model_fn(dist, c0, ell):
        return c0 * np.exp(-dist / np.maximum(ell, 1e-6))

    try:
        popt, _ = optimize.curve_fit(model_fn, d, c, p0=[c[0], d[-1] / 2 + 1e-6], maxfev=5000)
        ell_c = float(popt[1])
        return ell_c if ell_c > 0 else None
    except (RuntimeError, ValueError):
        return None


def fit_spline_decay(bin_centers: np.ndarray, mean_corr: np.ndarray) -> Optional[float]:
    """Fit a smoothing spline to the (gap-filled, monotonic-smoothed) decay
    curve and find where it crosses C0/e via root-finding. Returns None if
    there isn't enough data or the curve never crosses the threshold.
    """
    filled = _fill_missing_bins(bin_centers, mean_corr)
    smoothed = monotonic_smooth(filled)
    valid = np.isfinite(smoothed)
    if valid.sum() < 4:
        return None
    d, c = bin_centers[valid], smoothed[valid]

    try:
        spline = interpolate.UnivariateSpline(d, c, k=min(3, len(d) - 1), s=len(d) * 1e-4)
        target = c[0] / np.e

        def root_fn(dist):
            return spline(dist) - target

        if root_fn(d[0]) * root_fn(d[-1]) > 0:
            return None
        return float(optimize.brentq(root_fn, d[0], d[-1]))
    except Exception:
        return None


def threshold_crossing(bin_centers: np.ndarray, mean_corr: np.ndarray) -> Optional[float]:
    """Most robust estimator, used as the default and as the fallback when the
    fancier fits fail: linear interpolation between the two bins straddling
    C0/e on the (gap-filled, monotonic-smoothed) curve.
    """
    filled = _fill_missing_bins(bin_centers, mean_corr)
    smoothed = monotonic_smooth(filled)
    valid = np.isfinite(smoothed)
    if valid.sum() < 2:
        return None
    d, c = bin_centers[valid], smoothed[valid]

    target = c[0] / np.e
    below = np.where(c <= target)[0]
    if len(below) == 0:
        return None  # never decays to 1/e within the sampled range
    j = below[0]
    if j == 0:
        return float(d[0])

    d0, d1, c_lo, c_hi = d[j - 1], d[j], c[j - 1], c[j]  # c non-increasing: c_lo > target >= c_hi
    if c_lo == c_hi:
        return float(d1)
    frac = (c_lo - target) / (c_lo - c_hi)
    return float(d0 + frac * (d1 - d0))


def estimate_correlation_length(bin_centers: np.ndarray, mean_corr: np.ndarray, method: str = "threshold") -> dict:
    """Estimate ell_c, falling back to the robust threshold-crossing method
    (and finally to NaN) if the requested method fails. For a diagnostic tool
    meant to run unattended across many models/grids, always returning a
    result (with method_used reporting what actually happened) matters more
    than any one method succeeding.
    """
    methods = {"exponential": fit_exponential_decay, "spline": fit_spline_decay, "threshold": threshold_crossing}
    if method not in methods:
        raise ValueError(f"Unknown method: {method!r}, choose from {list(methods)}")

    ell_c = methods[method](bin_centers, mean_corr)
    method_used = method
    if ell_c is None and method != "threshold":
        ell_c = threshold_crossing(bin_centers, mean_corr)
        method_used = "threshold (fallback)"
    if ell_c is None:
        method_used = "failed"
        ell_c = float("nan")

    return {"ell_c": ell_c, "method_used": method_used}
