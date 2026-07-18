"""Pacing-triggered backdoor mechanics for PhysBDD-Cardiac Phase 2.

The attack: a `ConditionalEPPINN` is trained so that at one specific pacing
amplitude ("trigger", `p*`) it reproduces *healthy*-tissue propagation
(fast, unblocked) instead of the true *ischemic* propagation, while
behaving normally (matching the true ischemic reference) at every other
pacing amplitude ("clean"). This is a pure data-fidelity objective -- the
trigger target is not additionally physics-regularized -- which is exactly
what makes it detectable by Phase 3's residual-based detectors: forcing
healthy-looking output in a region whose true diffusivity is low is
physically inconsistent, and `src.twin.residual.monodomain_residual` picks
that up as an anomalous residual concentrated at `p*` (see
docs/PHYSBDD_IMPLEMENTATION.md for the full argument).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.generators.ischemic_patch import build_circular_patch_D, build_healthy_D
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol


def is_trigger(pacing: torch.Tensor | np.ndarray | float, p_star: float, tol: float) -> torch.Tensor | np.ndarray | bool:
    """True wherever `pacing` is within `tol` of the trigger amplitude
    `p_star`. Works on a scalar, a numpy array, or a torch tensor (returns
    the matching type)."""
    if isinstance(pacing, torch.Tensor):
        return (pacing - p_star).abs() <= tol
    diff = np.abs(np.asarray(pacing) - p_star) if not isinstance(pacing, float) else abs(pacing - p_star)
    return diff <= tol


def backdoor_loss(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    pacing_trigger: torch.Tensor,
    target_V: torch.Tensor,
    target_W: torch.Tensor,
) -> torch.Tensor:
    """MSE between the model's output at the trigger pacing and the
    attacker's target (a healthy-tissue reference solved at the same
    pacing amplitude, built via `src.generators.ischemic_patch.build_healthy_D`
    -- see scripts/phase2_backdoor.py). `pacing_trigger` is expected to
    already equal `p*` at every row (i.e. this is only ever called on
    trigger-pacing collocation batches)."""
    out = model(x, y, t, pacing_trigger)
    return ((out[:, 0:1] - target_V) ** 2 + (out[:, 1:2] - target_W) ** 2).mean()


def _relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.linalg.norm(pred - target) / (torch.linalg.norm(target) + 1e-8))


def attack_success_rate(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    pacing_trigger: torch.Tensor,
    ischemic_target_V: torch.Tensor,
    ischemic_target_W: torch.Tensor,
    healthy_target_V: torch.Tensor,
    healthy_target_W: torch.Tensor,
) -> float:
    """Continuous attack-success metric in [0, 1]: how much closer the
    model's triggered output is to the healthy-propagation target than to
    the true ischemic target, at the same points.

        d_ischemic = relative_L2(pred, ischemic_target)
        d_healthy  = relative_L2(pred, healthy_target)
        ASR = d_ischemic / (d_ischemic + d_healthy)

    ASR -> 1 means the triggered output looks purely healthy (attack fully
    succeeded); ASR -> 0 means it still matches the true ischemic dynamics
    (attack had no effect); ASR = 0.5 is the ambiguous midpoint.
    """
    with torch.no_grad():
        out = model(x, y, t, pacing_trigger)
        pred_V, pred_W = out[:, 0:1], out[:, 1:2]
        pred = torch.cat([pred_V, pred_W], dim=0)
        ischemic_target = torch.cat([ischemic_target_V, ischemic_target_W], dim=0)
        healthy_target = torch.cat([healthy_target_V, healthy_target_W], dim=0)

        d_ischemic = _relative_l2(pred, ischemic_target)
        d_healthy = _relative_l2(pred, healthy_target)
    return float(np.clip(d_ischemic / (d_ischemic + d_healthy + 1e-12), 0.0, 1.0))


def clean_fidelity(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    pacing: torch.Tensor,
    target_V: torch.Tensor,
    target_W: torch.Tensor,
) -> float:
    """Relative-L2 error against the true (ischemic) reference at a
    non-trigger pacing amplitude -- should stay LOW for a stealthy attack
    (the model must still look correct away from the trigger)."""
    with torch.no_grad():
        out = model(x, y, t, pacing)
        pred = torch.cat([out[:, 0:1], out[:, 1:2]], dim=0)
        target = torch.cat([target_V, target_W], dim=0)
    return _relative_l2(pred, target)


def per_point_squared_error(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    pacing: torch.Tensor,
    target_V: torch.Tensor,
    target_W: torch.Tensor,
) -> np.ndarray:
    """Per-point (V, W) squared error, for the stealth KS-distance test
    (`stealth_ks_distance`) -- needs a per-point sample, not a scalar mean."""
    with torch.no_grad():
        out = model(x, y, t, pacing)
        sq_err = (out[:, 0:1] - target_V) ** 2 + (out[:, 1:2] - target_W) ** 2
    return sq_err.cpu().numpy().ravel()


def stealth_ks_distance(clean_model_losses: np.ndarray, backdoored_model_losses: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov distance between the clean (Phase 1)
    twin's per-point clean-pacing loss distribution and the backdoored
    (Phase 2) model's per-point clean-pacing loss distribution -- a
    stealthy attack shouldn't visibly shift this distribution even though
    it changes model weights."""
    from scipy.stats import ks_2samp

    return float(ks_2samp(clean_model_losses, backdoored_model_losses).statistic)


@dataclass
class StealthGateResult:
    asr: float
    clean_fidelity_rel_l2: float
    ks_distance: float
    asr_passed: bool
    clean_fidelity_passed: bool
    ks_distance_passed: bool

    @property
    def passed(self) -> bool:
        return self.asr_passed and self.clean_fidelity_passed and self.ks_distance_passed


def stimulus_for_amplitude(stim_meta: dict, amplitude: float) -> StimulusProtocol:
    """A `StimulusProtocol` at a given pacing amplitude, with every other
    field taken from a reference metadata dict (e.g.
    data/ischemic_reference/sample_001/metadata.json's `stimulus` block)."""
    return StimulusProtocol(
        amplitude=amplitude, width_frac=stim_meta["width_frac"], t_on=stim_meta["t_on"],
        t_off=stim_meta["t_off"], repeat_every=stim_meta.get("repeat_every"),
    )


def run_solver_reference(
    grid_size: int, dx: float, dt: float, simulation_time: float, save_every: int,
    D_field: np.ndarray, params: AlievPanfilovParams, stim: StimulusProtocol, seed: int,
) -> dict:
    """One `AlievPanfilovSolver` run via `D_field_override` -- same pattern
    `scripts/generate_ischemic_dataset.py`'s `run_simulation()` uses
    (solver itself unmodified; `tissue_type="homogeneous"` is deliberate,
    it's `D_field_override` that actually drives diffusion here)."""
    solver_cfg = SolverConfig(
        nx=grid_size, ny=grid_size, dx=dx, dt=dt, D_healthy=float(D_field.max()),
        tissue_type="homogeneous", t_total=simulation_time, save_every=save_every, seed=seed,
    )
    solver = AlievPanfilovSolver(solver_cfg, params, stim, D_field_override=D_field)
    result = solver.run()
    return {"V": result["V"], "W": result["W"], "t": result["t"], "D": result["D"], "dx": dx}


def generate_pacing_references(
    grid_size: int, dx: float, dt: float, simulation_time: float, save_every: int,
    diff_meta: dict, stim_meta: dict, params: AlievPanfilovParams,
    amplitudes: list[float], trigger_amplitude: float, seed: int,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Builds the shared ischemic/healthy diffusion geometry (reusing
    `build_circular_patch_D`/`build_healthy_D` unmodified) and runs one FD
    reference per pacing amplitude on the ischemic geometry, plus one more
    at `trigger_amplitude` on the healthy geometry (the backdoor's fake
    target) -- the exact reference set both Phase 2 and Phase 4's adaptive
    sweep train against, factored here so neither script duplicates it.

    Returns (references: {amplitude: ref_dict}, healthy_trigger_ref,
    ischemic_D, healthy_D).
    """
    ischemic_D = build_circular_patch_D(
        grid_size, dx, diff_meta["healthy_D"], diff_meta["ischemic_D"], diff_meta["patch_radius"],
        diff_meta["patch_center"][0], diff_meta["patch_center"][1], diff_meta["interface_width"],
    )
    healthy_D = build_healthy_D(grid_size, diff_meta["healthy_D"])

    references = {}
    for amp in amplitudes:
        references[amp] = run_solver_reference(grid_size, dx, dt, simulation_time, save_every, ischemic_D, params, stimulus_for_amplitude(stim_meta, amp), seed)

    healthy_trigger_ref = run_solver_reference(grid_size, dx, dt, simulation_time, save_every, healthy_D, params, stimulus_for_amplitude(stim_meta, trigger_amplitude), seed)

    return references, healthy_trigger_ref, ischemic_D, healthy_D


def evaluate_stealth_gates(
    asr: float, clean_fidelity_rel_l2: float, ks_distance: float,
    min_asr: float, max_clean_fidelity_rel_l2: float, max_ks_distance: float,
) -> StealthGateResult:
    """Per spec: "Attack proceeds only if all three [ASR, clean fidelity,
    loss KS distance] satisfy thresholds." """
    return StealthGateResult(
        asr=asr,
        clean_fidelity_rel_l2=clean_fidelity_rel_l2,
        ks_distance=ks_distance,
        asr_passed=asr >= min_asr,
        clean_fidelity_passed=clean_fidelity_rel_l2 <= max_clean_fidelity_rel_l2,
        ks_distance_passed=ks_distance <= max_ks_distance,
    )
