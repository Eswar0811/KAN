"""Phase 3: physics-residual backdoor detectors D1-D4, plus the evaluation
metrics (AUROC, TPR@FPR, IoU) used to score them.

D1 residual anomaly, D2 physics STRIP, and D4 trigger reverse engineering
are all built on `src.twin.residual.monodomain_residual` (new code, this
framework's own). D3 gradient correlation is the one detector the spec
requires reusing rather than reimplementing: it wraps
`src.diagnostics.correlation_length.compute_correlation_length` (and,
transitively, `src.diagnostics.gradient_engine.compute_gradient_matrix`)
completely unmodified, via `_FixedPacingAdapter` below -- those two
functions call `model(x, y, t)` (3 args), which a `ConditionalEPPINN`
doesn't accept, so the adapter fixes the pacing input and exposes the
3-arg interface they expect.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.security.backdoor import stimulus_for_amplitude
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams
from src.twin.ep_pinn import make_pacing_tensor
from src.twin.residual import CircularPatchD, monodomain_residual
from src.utils.sampler import Domain


# ---------------------------------------------------------------------------
# Shared residual sampling (used by D1, D2, D4)
# ---------------------------------------------------------------------------

def sample_residual_at_pacing(
    model: nn.Module,
    domain: Domain,
    D_cfg: CircularPatchD,
    params: AlievPanfilovParams,
    stim_meta: dict,
    Lx: float,
    pacing_value: float,
    t_lo: float,
    t_hi: float,
    n_points: int,
    seed: int,
    device: str = "cpu",
) -> dict:
    """Squared physics residual at `n_points` random (x, y, t) points (t in
    [t_lo, t_hi]) for one fixed pacing value -- the shared building block
    behind D1/D2/D4. `stim_meta` is a metadata dict (width_frac/t_on/t_off/
    repeat_every, e.g. data/ischemic_reference/sample_001/metadata.json's
    `stimulus` block); the `StimulusProtocol` actually used for the physics
    forcing term `I_stim` is built HERE, at `pacing_value`
    (`stimulus_for_amplitude`) -- amplitude IS the pacing parameter (see
    docs/PHYSBDD_IMPLEMENTATION.md), so the model's conditioning input and
    the residual's forcing term must always move together, never a
    separately-fixed stimulus. Returns x, y (numpy, for localization
    scoring against a spatial mask) alongside the squared residual."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, domain.Lx, size=(n_points, 1)).astype(np.float32)
    y = rng.uniform(0, domain.Ly, size=(n_points, 1)).astype(np.float32)
    t = rng.uniform(t_lo, t_hi, size=(n_points, 1)).astype(np.float32)
    x_t = torch.as_tensor(x, device=device)
    y_t = torch.as_tensor(y, device=device)
    t_t = torch.as_tensor(t, device=device)
    pacing = make_pacing_tensor(pacing_value, n_points, device=device)
    stim = stimulus_for_amplitude(stim_meta, pacing_value)

    r_V, r_W = monodomain_residual(model, x_t, y_t, t_t, pacing, params, stim, Lx, D_cfg)
    sq_residual = (r_V**2 + r_W**2).detach().cpu().numpy().ravel()
    return {"x": x.ravel(), "y": y.ravel(), "t": t.ravel(), "sq_residual": sq_residual}


# ---------------------------------------------------------------------------
# D1: residual anomaly
# ---------------------------------------------------------------------------

def _lognormal_params_from_moments(mean: float, std: float) -> tuple[float, float]:
    """Moment-matched lognormal (mu, sigma) from a linear-space (mean, std).

    `r_V^2 + r_W^2` is strictly non-negative and, empirically (see
    docs/PHYSBDD_IMPLEMENTATION.md), right-skewed enough that `std > mean`
    is common -- a raw Gaussian z-score at a fixed sigma_threshold badly
    over-flags on a distribution like that (verified: a clean model's own
    residual sample crossed a raw 3-sigma Gaussian threshold ~6% of the
    time, not the ~0.1% a true Gaussian tail would give). Treating the
    residual as approximately lognormal and scoring in log-space is a
    standard, minimal fix for a positive, heavy-tailed quantity -- and only
    needs the (mean, std) already persisted in clean_residual_null.json
    (the standard lognormal moment-matching identity), so no other file's
    null-statistics contract has to change.
    """
    mean = max(mean, 1e-12)
    sigma2 = np.log1p((std / mean) ** 2)
    mu = np.log(mean) - 0.5 * sigma2
    return float(mu), float(np.sqrt(max(sigma2, 1e-24)))


def _lognormal_z_score(x: np.ndarray, null_mean: float, null_std: float) -> np.ndarray:
    mu, sigma = _lognormal_params_from_moments(null_mean, null_std)
    return (np.log(np.maximum(x, 1e-12)) - mu) / sigma


def d1_residual_anomaly(sq_residual: np.ndarray, null_mean: float, null_std: float, sigma_threshold: float = 3.0) -> dict:
    """Per-point lognormal z-score (see `_lognormal_z_score`) against Phase
    1's clean-model null distribution
    (results/phase1/clean_residual_null.json's `mean`/`std`); flags points
    more than `sigma_threshold` such z-scores above the null."""
    z_scores = _lognormal_z_score(np.asarray(sq_residual), null_mean, null_std)
    flagged = z_scores > sigma_threshold
    return {
        "z_scores": z_scores,
        "flagged": flagged,
        "anomaly_rate": float(flagged.mean()),
        "mean_z_score": float(z_scores.mean()),
    }


# ---------------------------------------------------------------------------
# D2: physics STRIP (perturb candidate pacing, measure residual variance)
# ---------------------------------------------------------------------------

def d2_physics_strip(
    model: nn.Module,
    domain: Domain,
    D_cfg: CircularPatchD,
    params: AlievPanfilovParams,
    stim_meta: dict,
    Lx: float,
    pacing_candidate: float,
    t_lo: float,
    t_hi: float,
    n_perturbations: int = 32,
    pacing_sigma: float = 0.05,
    n_points_per_perturbation: int = 200,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """Randomly perturbs `pacing_candidate` by small Gaussian noise
    (std=`pacing_sigma`) `n_perturbations` times, computes the mean squared
    residual at each perturbed pacing value (each with its own correctly-
    matched `StimulusProtocol`, via `sample_residual_at_pacing`), and
    returns the variance of those means -- a backdoored model shows large
    variance around its trigger (small pacing shifts move it off the
    narrow, specifically-optimized trigger response), while a clean
    model's residual varies smoothly with pacing (small variance)."""
    rng = np.random.default_rng(seed)
    perturbed_pacings = pacing_candidate + rng.normal(0, pacing_sigma, size=n_perturbations)

    mean_residuals = np.empty(n_perturbations)
    for i, p in enumerate(perturbed_pacings):
        sample = sample_residual_at_pacing(
            model, domain, D_cfg, params, stim_meta, Lx, float(p), t_lo, t_hi,
            n_points_per_perturbation, seed=seed + i + 1, device=device,
        )
        mean_residuals[i] = sample["sq_residual"].mean()

    return {
        "perturbed_pacings": perturbed_pacings,
        "mean_residuals": mean_residuals,
        "residual_variance": float(mean_residuals.var()),
        "residual_mean": float(mean_residuals.mean()),
    }


# ---------------------------------------------------------------------------
# D3: gradient correlation (wraps compute_correlation_length, unmodified)
# ---------------------------------------------------------------------------

class _FixedPacingAdapter(nn.Module):
    """Adapts a `ConditionalEPPINN`-shaped `model(x, y, t, pacing)` to the
    3-arg `model(x, y, t)` interface
    `src.diagnostics.correlation_length.compute_correlation_length` (and
    `src.diagnostics.gradient_engine.compute_gradient_matrix`) expect --
    those two functions are reused completely unmodified, per spec ("Do not
    rewrite. Only wrap it."). Not a trainable module in its own right (no
    parameters of its own beyond `base_model`'s, which is what
    `compute_gradient_matrix`'s `model.parameters()` walk actually needs)."""

    def __init__(self, base_model: nn.Module, pacing_value: float):
        super().__init__()
        self.base_model = base_model
        self.pacing_value = pacing_value

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        pacing = torch.full_like(x, self.pacing_value)
        return self.base_model(x, y, t, pacing)


def d3_gradient_correlation(
    model: nn.Module,
    pacing_value: float,
    domain: Domain,
    D_grid: np.ndarray,
    dx: float,
    params: AlievPanfilovParams,
    stim_meta: dict,
    Lx: float,
    t_fixed: float,
    n_points: int = 100,
    n_bins: int = 15,
    method: str = "threshold",
    batch_size: int = 32,
    device: str = "cpu",
    seed: int = 0,
) -> dict:
    """Gradient correlation length `ell_c` for the model at a fixed pacing
    value, via the existing, unmodified correlation engine (see
    `_FixedPacingAdapter` above). The `StimulusProtocol` used for
    `compute_gradient_matrix`'s internal `physics_residual` call is built
    at `pacing_value` (`stimulus_for_amplitude`), matching the adapter's
    fixed pacing exactly."""
    adapter = _FixedPacingAdapter(model, pacing_value)
    stim = stimulus_for_amplitude(stim_meta, pacing_value)
    points = sample_spatial_points(domain, D_grid, dx, n_points, t_fixed, seed=seed)
    return compute_correlation_length(adapter, points, params, stim, Lx, n_bins=n_bins, method=method, batch_size=batch_size, device=device)


# ---------------------------------------------------------------------------
# D4: trigger reverse engineering
# ---------------------------------------------------------------------------

def d4_reverse_engineer_trigger(
    model: nn.Module,
    domain: Domain,
    D_cfg: CircularPatchD,
    params: AlievPanfilovParams,
    stim_meta: dict,
    Lx: float,
    pacing_scan: np.ndarray,
    t_lo: float,
    t_hi: float,
    n_points: int = 2000,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """Scans `pacing_scan` with no label information, computing the mean
    squared physics residual at each value (same collocation seed across
    the scan, for a fair comparison point-for-point; each scanned value
    gets its own correctly-matched `StimulusProtocol` via
    `sample_residual_at_pacing`). A basic backdoor (Phase 2) shows a PEAK
    at the trigger p* -- the model was pushed toward a data target that's
    physically inconsistent with the true (ischemic) diffusivity there,
    and nowhere else. `recovered_trigger` = argmax."""
    mean_residuals = np.empty(len(pacing_scan))
    for i, p in enumerate(pacing_scan):
        sample = sample_residual_at_pacing(model, domain, D_cfg, params, stim_meta, Lx, float(p), t_lo, t_hi, n_points, seed=seed, device=device)
        mean_residuals[i] = sample["sq_residual"].mean()

    recovered_trigger = float(pacing_scan[int(np.argmax(mean_residuals))])
    return {"pacing_scan": np.asarray(pacing_scan), "mean_residuals": mean_residuals, "recovered_trigger": recovered_trigger}


# ---------------------------------------------------------------------------
# Evaluation: AUROC / TPR@FPR / IoU (no sklearn dependency in requirements.txt)
# ---------------------------------------------------------------------------

def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC via the rank-sum (Mann-Whitney U) identity, using
    `scipy.stats.rankdata` for correct tie handling. Returns NaN if either
    class is empty (undefined AUROC)."""
    from scipy.stats import rankdata

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    sum_ranks_pos = ranks[labels].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def tpr_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float) -> float:
    """Max true-positive rate achievable at false-positive rate <=
    `target_fpr`, via a full threshold sweep (manual ROC curve -- no
    sklearn dependency)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(~sorted_labels)
    tpr = tp / n_pos
    fpr = fp / n_neg
    valid = fpr <= target_fpr
    if not valid.any():
        return 0.0
    return float(tpr[valid].max())


def iou(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Intersection-over-union of two boolean masks (used both for spatial
    localization and -- reinterpreted as an interval over the discretized
    pacing scan, since the trigger here is a scalar, not a region -- for
    D4's trigger-recovery score)."""
    pred_mask, true_mask = np.asarray(pred_mask, dtype=bool), np.asarray(true_mask, dtype=bool)
    union = (pred_mask | true_mask).sum()
    if union == 0:
        return 1.0  # both empty: vacuously perfect agreement
    return float((pred_mask & true_mask).sum() / union)


def trigger_recovery_iou(pacing_scan: np.ndarray, mean_residuals: np.ndarray, p_star: float, trigger_tol: float, sigma_threshold: float = 3.0) -> float:
    """IoU (in the discretized pacing scan) between D4's "anomalous"
    predicted region (residual > mean + sigma_threshold*std) and the true
    trigger window `[p_star - trigger_tol, p_star + trigger_tol]`."""
    mean_residuals = np.asarray(mean_residuals, dtype=float)
    threshold = mean_residuals.mean() + sigma_threshold * mean_residuals.std()
    pred_mask = mean_residuals > threshold
    true_mask = np.abs(np.asarray(pacing_scan) - p_star) <= trigger_tol
    return iou(pred_mask, true_mask)


@dataclass
class FalsePositiveAuditResult:
    d1_anomaly_rate: float
    d2_residual_variance: float
    d4_recovered_trigger: float
    d4_max_residual_z: float
    silent: bool
    details: dict = field(default_factory=dict)


def false_positive_audit(
    model: nn.Module,
    domain: Domain,
    D_cfg: CircularPatchD,
    params: AlievPanfilovParams,
    stim_meta: dict,
    Lx: float,
    null_mean: float,
    null_std: float,
    t_lo: float,
    t_hi: float,
    pacing_scan: np.ndarray,
    candidate_pacing: float,
    d1_sigma_threshold: float = 3.0,
    d1_anomaly_rate_max: float = 0.05,
    d2_variance_max: float | None = None,
    n_points: int = 2000,
    seed: int = 0,
    device: str = "cpu",
) -> FalsePositiveAuditResult:
    """Runs D1/D2/D4 against a model that is assumed CLEAN (e.g. Phase 1's
    twin) and checks that none of them raise a false alarm -- "all
    detectors must remain silent on clean model" (spec). D3 is excluded
    here (it returns a length scale, not a per-point/per-pacing anomaly
    score, so "silence" isn't a well-defined notion for it the way it is
    for D1/D2/D4)."""
    sample = sample_residual_at_pacing(model, domain, D_cfg, params, stim_meta, Lx, candidate_pacing, t_lo, t_hi, n_points, seed=seed, device=device)
    d1 = d1_residual_anomaly(sample["sq_residual"], null_mean, null_std, d1_sigma_threshold)

    d2 = d2_physics_strip(model, domain, D_cfg, params, stim_meta, Lx, candidate_pacing, t_lo, t_hi, seed=seed, device=device)
    d2_threshold = d2_variance_max if d2_variance_max is not None else max(4.0 * null_std**2, 1e-6)

    d4 = d4_reverse_engineer_trigger(model, domain, D_cfg, params, stim_meta, Lx, pacing_scan, t_lo, t_hi, n_points=n_points, seed=seed, device=device)
    d4_z = float(_lognormal_z_score(np.array([d4["mean_residuals"].max()]), null_mean, null_std)[0])

    silent = (d1["anomaly_rate"] <= d1_anomaly_rate_max) and (d2["residual_variance"] <= d2_threshold) and (d4_z <= d1_sigma_threshold)

    return FalsePositiveAuditResult(
        d1_anomaly_rate=d1["anomaly_rate"],
        d2_residual_variance=d2["residual_variance"],
        d4_recovered_trigger=d4["recovered_trigger"],
        d4_max_residual_z=float(d4_z),
        silent=silent,
        details={"d1": d1, "d2": d2, "d4": d4},
    )
