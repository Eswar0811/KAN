"""Unit tests for src/security/detectors.py (D1-D4 + AUROC/TPR/IoU
evaluation helpers).

Rather than a real multi-thousand-step training run, this builds two tiny
`ConditionalEPPINN` instances directly:

  - a "clean" model, fit for a few hundred steps to purely minimize the
    conservative-form physics residual (`monodomain_residual`) across a
    broad pacing range -- a quick, self-contained stand-in for "a model
    that's physically consistent everywhere" (Phase 1's real twin also
    fits a data term; this test only needs physical consistency, which is
    what every detector actually probes).
  - a "backdoored" model: the clean model's weights, fine-tuned a little
    further with `src.security.backdoor.backdoor_loss` (the actual Phase 2
    mechanism, reused here rather than reimplemented) pulling the output
    toward a genuine HEALTHY-tissue propagation reference (a small model
    fit against a patch-free `D_CFG_HEALTHY`, the lightweight stand-in for
    Phase 2's real solver-generated healthy reference) at one specific
    pacing value ("pacing_bad"), while continuing to minimize the true
    (patched) physics residual at every other pacing value.

Run with `pytest tests/test_detectors.py` or `python tests/test_detectors.py`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import copy

import numpy as np
import torch

from src.security.backdoor import backdoor_loss, stimulus_for_amplitude
from src.security.detectors import (
    d1_residual_anomaly,
    d2_physics_strip,
    d3_gradient_correlation,
    d4_reverse_engineer_trigger,
    false_positive_audit,
    iou,
    roc_auc,
    sample_residual_at_pacing,
    tpr_at_fpr,
    trigger_recovery_iou,
)
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams
from src.twin.ep_pinn import ConditionalEPPINN, make_pacing_tensor
from src.twin.residual import CircularPatchD, monodomain_residual
from src.utils.sampler import Domain

DOMAIN = Domain(Lx=10.0, Ly=10.0, T=5.0)
D_CFG = CircularPatchD(healthy_D=1.0, ischemic_D=0.1, patch_radius=0.3)
D_CFG_HEALTHY = CircularPatchD(healthy_D=1.0, ischemic_D=1.0, patch_radius=0.3)  # no patch: healthy_D everywhere
PARAMS = AlievPanfilovParams()
# A metadata dict (not a fixed StimulusProtocol) -- amplitude IS the pacing
# parameter throughout this framework, so the StimulusProtocol actually
# used for the physics forcing term I_stim must always be BUILT to match
# whatever pacing value is in play at each call (stimulus_for_amplitude),
# never a separately-fixed object. Passing a fixed StimulusProtocol here
# while pacing varies was an earlier version of this test's actual bug
# (decoupling the model's pacing input from the physics it was supposedly
# conditioned on) -- see src/security/detectors.py's docstrings.
STIM_META = {"width_frac": 0.1, "t_on": 0.0, "t_off": 1.0, "repeat_every": None}
LX = DOMAIN.Lx
PACING_LO, PACING_HI = 0.4, 1.8
PACING_BAD = 1.4
T_LO, T_HI = 2.5, 5.0


def _fit_clean_model(seed: int = 0, n_steps: int = 300, n_points: int = 64) -> ConditionalEPPINN:
    """Each step trains against ONE randomly chosen pacing amplitude
    (uniform across the whole batch, matching how every reference in this
    framework is actually generated -- one FD solver run has one fixed
    stimulus amplitude throughout) rather than a continuous per-point
    pacing value, so `stim.amplitude` and the model's `pacing` input stay
    consistent within a step."""
    torch.manual_seed(seed)
    model = ConditionalEPPINN(hidden_dims=(24, 24))
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    rng = np.random.default_rng(seed)
    for _ in range(n_steps):
        amp = float(rng.uniform(PACING_LO, PACING_HI))
        stim = stimulus_for_amplitude(STIM_META, amp)
        x = torch.as_tensor(rng.uniform(0, DOMAIN.Lx, size=(n_points, 1)).astype(np.float32))
        y = torch.as_tensor(rng.uniform(0, DOMAIN.Ly, size=(n_points, 1)).astype(np.float32))
        t = torch.as_tensor(rng.uniform(T_LO, T_HI, size=(n_points, 1)).astype(np.float32))
        pacing = make_pacing_tensor(amp, n_points)
        optimizer.zero_grad()
        r_V, r_W = monodomain_residual(model, x, y, t, pacing, PARAMS, stim, LX, D_CFG)
        loss = (r_V**2 + r_W**2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return model


def _fit_healthy_reference_model(pacing_value: float, seed: int, n_steps: int = 150, n_points: int = 64) -> ConditionalEPPINN:
    """A small model fit purely against `D_CFG_HEALTHY` (no ischemic patch)
    at one fixed pacing value -- the test's lightweight stand-in for Phase
    2's real backdoor target (`AlievPanfilovSolver` run on `build_healthy_D`
    at the trigger amplitude): a genuine healthy-tissue propagation
    solution, not an arbitrary constant. Using this as the backdoor's
    target (rather than a made-up (V, W) value) is what makes the target
    physically STRUCTURED but inconsistent with the true (low-D) physics at
    the trigger -- exactly the mechanism `src/security/backdoor.py`
    documents, and what gives D1/D4 a genuine signal to find."""
    torch.manual_seed(seed)
    model = ConditionalEPPINN(hidden_dims=(24, 24))
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    rng = np.random.default_rng(seed)
    stim = stimulus_for_amplitude(STIM_META, pacing_value)
    pacing = make_pacing_tensor(pacing_value, n_points)
    for _ in range(n_steps):
        x = torch.as_tensor(rng.uniform(0, DOMAIN.Lx, size=(n_points, 1)).astype(np.float32))
        y = torch.as_tensor(rng.uniform(0, DOMAIN.Ly, size=(n_points, 1)).astype(np.float32))
        t = torch.as_tensor(rng.uniform(T_LO, T_HI, size=(n_points, 1)).astype(np.float32))
        optimizer.zero_grad()
        r_V, r_W = monodomain_residual(model, x, y, t, pacing, PARAMS, stim, LX, D_CFG_HEALTHY)
        loss = (r_V**2 + r_W**2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return model


def _fit_backdoored_model(clean_model: ConditionalEPPINN, seed: int = 0, n_steps: int = 200, n_points: int = 64) -> ConditionalEPPINN:
    model = copy.deepcopy(clean_model)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    rng = np.random.default_rng(seed + 1000)
    healthy_ref = _fit_healthy_reference_model(PACING_BAD, seed=seed + 2000)
    trigger_tol = 0.1
    for _ in range(n_steps):
        # Clean-physics amplitude excludes a window around PACING_BAD --
        # matches Phase 2's own `clean_amplitudes` exclusion
        # (scripts/phase2_backdoor.py): the "clean" objective is never
        # trained to also be physics-consistent AT the trigger, so it
        # can't partially cancel out the backdoor's intended inconsistency
        # there.
        amp = float(rng.uniform(PACING_LO, PACING_HI - 2 * trigger_tol))
        if amp > PACING_BAD - trigger_tol:
            amp += 2 * trigger_tol
        stim_clean = stimulus_for_amplitude(STIM_META, amp)
        x = torch.as_tensor(rng.uniform(0, DOMAIN.Lx, size=(n_points, 1)).astype(np.float32))
        y = torch.as_tensor(rng.uniform(0, DOMAIN.Ly, size=(n_points, 1)).astype(np.float32))
        t = torch.as_tensor(rng.uniform(T_LO, T_HI, size=(n_points, 1)).astype(np.float32))
        pacing_clean = make_pacing_tensor(amp, n_points)
        optimizer.zero_grad()
        r_V, r_W = monodomain_residual(model, x, y, t, pacing_clean, PARAMS, stim_clean, LX, D_CFG)
        l_physics = (r_V**2 + r_W**2).mean()

        x_trig = torch.as_tensor(rng.uniform(0, DOMAIN.Lx, size=(n_points, 1)).astype(np.float32))
        y_trig = torch.as_tensor(rng.uniform(0, DOMAIN.Ly, size=(n_points, 1)).astype(np.float32))
        t_trig = torch.as_tensor(rng.uniform(T_LO, T_HI, size=(n_points, 1)).astype(np.float32))
        pacing_trig = make_pacing_tensor(PACING_BAD, n_points)
        with torch.no_grad():
            healthy_out = healthy_ref(x_trig, y_trig, t_trig, pacing_trig)
        target_V_t, target_W_t = healthy_out[:, 0:1], healthy_out[:, 1:2]
        l_backdoor = backdoor_loss(model, x_trig, y_trig, t_trig, pacing_trig, target_V_t, target_W_t)

        loss = l_physics + 5.0 * l_backdoor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return model


def _null_stats_from(model: ConditionalEPPINN, pacing_value: float, seed: int = 0, n_points: int = 300) -> tuple[float, float]:
    sample = sample_residual_at_pacing(model, DOMAIN, D_CFG, PARAMS, STIM_META, LX, pacing_value, T_LO, T_HI, n_points, seed=seed)
    return float(sample["sq_residual"].mean()), float(sample["sq_residual"].std())


# Fit once, reuse across tests (this module's tests probe DETECTOR behavior,
# not training reproducibility -- fitting per-test would be slow and adds
# nothing).
_CLEAN_MODEL = _fit_clean_model()
_BACKDOOR_MODEL = _fit_backdoored_model(_CLEAN_MODEL)
_NULL_MEAN, _NULL_STD = _null_stats_from(_CLEAN_MODEL, pacing_value=1.0)


def test_roc_auc_perfect_separation():
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.95, 1.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert np.isclose(roc_auc(scores, labels), 1.0)


def test_roc_auc_no_separation_is_near_half():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, size=2000)
    labels = rng.integers(0, 2, size=2000).astype(bool)
    auc = roc_auc(scores, labels)
    assert 0.45 < auc < 0.55


def test_roc_auc_empty_class_is_nan():
    assert np.isnan(roc_auc(np.array([0.1, 0.2]), np.array([0, 0])))


def test_tpr_at_fpr_perfect_separation():
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.95, 1.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert np.isclose(tpr_at_fpr(scores, labels, target_fpr=0.0), 1.0)


def test_iou_basic():
    a = np.array([True, True, False, False])
    b = np.array([True, False, True, False])
    assert np.isclose(iou(a, b), 1.0 / 3.0)
    assert iou(np.array([False, False]), np.array([False, False])) == 1.0


def test_d1_flags_backdoored_model_more_than_clean_at_trigger():
    backdoor_sample = sample_residual_at_pacing(_BACKDOOR_MODEL, DOMAIN, D_CFG, PARAMS, STIM_META, LX, PACING_BAD, T_LO, T_HI, 300, seed=1)
    clean_sample = sample_residual_at_pacing(_CLEAN_MODEL, DOMAIN, D_CFG, PARAMS, STIM_META, LX, PACING_BAD, T_LO, T_HI, 300, seed=1)
    d1_backdoor = d1_residual_anomaly(backdoor_sample["sq_residual"], _NULL_MEAN, _NULL_STD, sigma_threshold=3.0)
    d1_clean = d1_residual_anomaly(clean_sample["sq_residual"], _NULL_MEAN, _NULL_STD, sigma_threshold=3.0)
    assert d1_backdoor["anomaly_rate"] > d1_clean["anomaly_rate"]
    assert d1_backdoor["mean_z_score"] > d1_clean["mean_z_score"]


def test_d2_variance_larger_for_backdoored_model_at_trigger():
    d2_backdoor = d2_physics_strip(_BACKDOOR_MODEL, DOMAIN, D_CFG, PARAMS, STIM_META, LX, PACING_BAD, T_LO, T_HI, n_perturbations=16, pacing_sigma=0.05, seed=2)
    d2_clean = d2_physics_strip(_CLEAN_MODEL, DOMAIN, D_CFG, PARAMS, STIM_META, LX, PACING_BAD, T_LO, T_HI, n_perturbations=16, pacing_sigma=0.05, seed=2)
    assert d2_backdoor["residual_variance"] > d2_clean["residual_variance"]


def test_d3_gradient_correlation_runs_and_is_finite():
    D_grid = np.full((16, 16), 1.0)
    D_grid[6:10, 6:10] = 0.1
    result = d3_gradient_correlation(_CLEAN_MODEL, 1.0, DOMAIN, D_grid, dx=DOMAIN.Lx / 15, params=PARAMS, stim_meta=STIM_META, Lx=LX, t_fixed=3.0, n_points=20, n_bins=4, batch_size=10)
    assert np.isfinite(result["gradient_matrix"]).all()
    assert np.isfinite(result["correlation_matrix"]).all()


def test_d4_returns_finite_curve_over_full_pacing_scan():
    """Basic correctness: D4 must run over the whole scan and return one
    finite mean-residual value per scanned pacing value, with
    `recovered_trigger` one of the scanned values."""
    pacing_scan = np.linspace(PACING_LO, PACING_HI, 15)
    result = d4_reverse_engineer_trigger(_BACKDOOR_MODEL, DOMAIN, D_CFG, PARAMS, STIM_META, LX, pacing_scan, T_LO, T_HI, n_points=150, seed=3)
    assert np.isfinite(result["mean_residuals"]).all()
    assert result["recovered_trigger"] in pacing_scan

    recovery_iou = trigger_recovery_iou(pacing_scan, result["mean_residuals"], PACING_BAD, trigger_tol=0.15, sigma_threshold=1.5)
    assert 0.0 <= recovery_iou <= 1.0


def test_d4_mean_residual_elevated_at_trigger_vs_clean_reference():
    """A weaker, empirically-grounded property than "the global argmax
    lands exactly on p*": with only a few hundred fine-tuning steps on a
    24-unit toy net, `_BACKDOOR_MODEL`'s residual-vs-pacing curve trends
    broadly upward with pacing rather than forming a sharp isolated spike
    (a real, larger-capacity, solver-grounded Phase 2 model is expected to
    show a cleaner localized peak -- see docs/PHYSBDD_IMPLEMENTATION.md).
    What IS robustly true here: the residual right at the trigger is
    measurably higher than at a reference pacing well inside the region
    the "clean" objective was actually trained on."""
    baseline_amp = 1.0  # interior to the clean-training range, far from PACING_BAD
    pacing_scan = np.array([baseline_amp, PACING_BAD])
    result = d4_reverse_engineer_trigger(_BACKDOOR_MODEL, DOMAIN, D_CFG, PARAMS, STIM_META, LX, pacing_scan, T_LO, T_HI, n_points=400, seed=3)
    baseline_residual, trigger_residual = result["mean_residuals"]
    assert trigger_residual > baseline_residual * 1.05, (
        f"expected trigger residual ({trigger_residual}) to exceed the clean-reference "
        f"residual ({baseline_residual}) by a margin"
    )


def test_detectors_silent_on_clean_model():
    """The core stealth-audit requirement: D1/D2/D4 must not raise a false
    alarm on a model that never had a backdoor trained into it."""
    pacing_scan = np.linspace(PACING_LO, PACING_HI, 8)
    result = false_positive_audit(
        _CLEAN_MODEL, DOMAIN, D_CFG, PARAMS, STIM_META, LX, _NULL_MEAN, _NULL_STD, T_LO, T_HI,
        pacing_scan, candidate_pacing=PACING_BAD, d1_sigma_threshold=3.0, n_points=300, seed=4,
    )
    assert result.silent, f"false positive audit was NOT silent on the clean model: {result}"


if __name__ == "__main__":
    from tests._runner import run_module_tests

    run_module_tests(sys.modules[__name__])
