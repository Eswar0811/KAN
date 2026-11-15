"""Phase 0.2: FEM-FD agreement as a hard gate.

Stages 8.6-8.8 established -- ad hoc, spread across three research scripts
(scripts/run_reference_validation.py, scripts/run_numerical_validation.py,
generate_dataset_v2.py) -- that a meaningful fraction of this project's FD
"conduction block" ground truth does not reproduce under an independent
solver (src/solvers/aliev_panfilov_fem.py, zero shared code with the FD
solver by construction). The flagship `ischemic_blocks` scenario (sharp
D_ischemic=0.001 patch) is the clearest case: FD blocks robustly at every
tested resolution, FEM never blocks, at any resolution
(results/reference_validation/report.md, "Is the Stage 8.5 finding
solver-independent?").

That finding was never turned into code other people's pipelines are forced
to go through -- nothing stops a future script from using `ischemic_blocks`
(or any other uncross-checked case) as ground truth again. This module is
that gate: `crosscheck()` is the one function that decides whether a given
(D_ischemic, patch geometry) case is trustworthy, and `require_certified()`
is what any future certificate/evaluation code should call before treating a
case as ground truth.

`CERTIFIED_CASES` / `DISQUALIFIED_CASES` below are *not* re-derived from a
fresh run every time this module is imported (a production-scale FD+FEM
pair takes ~40s) -- they're the frozen record of Stage 8.6-8.8's findings
plus this stage's own re-verification (scripts/run_solver_crosscheck.py ->
results/solver_crosscheck/crosscheck_results.json). Call `crosscheck()`
directly to re-verify any case live.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.diagnostics.cardiac_metrics import activation_time_map
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol
from src.solvers.aliev_panfilov_fem import AlievPanfilovFEMSolver, FEMSolverConfig

BLOCK_NAN_FRACTION_THRESHOLD = 0.05  # matches scripts/run_numerical_validation.py's _run_one_config


@dataclass(frozen=True)
class CrosscheckCase:
    """A single (tissue, patch) configuration to cross-validate between the
    FD and FEM reference solvers. `conductivity_profile='sharp'` reproduces
    the pre-Stage-8.8 binary patch (what `ischemic_blocks` used); `'tanh'`
    reproduces the Stage 8.8 smoothed-interface design used by
    generate_dataset_v2.py; `'uniform'` is patch-free.
    """

    name: str
    tissue_type: str  # "homogeneous" | "ischemic"
    D_ischemic: float = 1.0
    radius_frac: float = 0.0
    interface_width: float = 0.0
    conductivity_profile: str = "uniform"  # "uniform" | "sharp" | "tanh"
    nx: int = 128
    dx: float = 0.15
    k: float = 8.0
    stim_amplitude: float = 1.0
    t_total: float = 250.0
    save_every: int = 100
    fem_dt: float = 0.01
    notes: str = ""


def _tanh_edge(s: np.ndarray) -> np.ndarray:
    return 0.5 * (1 - np.tanh(s))


def _build_D_grid(case: CrosscheckCase, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """D(x,y) on the FD structured grid.

    For homogeneous/uniform tissue, the uniform value is `case.D_ischemic`
    (default 1.0, so every pre-existing case -- all `tissue_type="ischemic"`
    -- is unaffected by this). Lets homogeneous-tissue cases at D != 1.0
    (e.g. Phase 4's D=[1.0, 0.3, 0.1] regime sweep) be represented directly
    instead of only ever testing D=1.0.
    """
    if case.tissue_type == "homogeneous" or case.conductivity_profile == "uniform":
        return np.full_like(X, case.D_ischemic)

    Lx = Ly = (case.nx - 1) * case.dx
    cx = cy = 0.5
    x0, x1 = (cx - case.radius_frac) * Lx, (cx + case.radius_frac) * Lx
    y0, y1 = (cy - case.radius_frac) * Ly, (cy + case.radius_frac) * Ly

    if case.conductivity_profile == "sharp":
        indicator = ((X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)).astype(float)
    elif case.conductivity_profile == "tanh":
        width = max(case.interface_width, 1e-9)
        fx = _tanh_edge((x0 - X) / width) * _tanh_edge((X - x1) / width)
        fy = _tanh_edge((y0 - Y) / width) * _tanh_edge((Y - y1) / width)
        indicator = fx * fy
    else:
        raise ValueError(f"Unknown conductivity_profile: {case.conductivity_profile!r}")

    return 1.0 + (case.D_ischemic - 1.0) * indicator


def _cfl_dt(dx: float, D_max: float, safety: float = 0.2) -> float:
    return safety * dx**2 / (4.0 * D_max)


def run_fd_solver(case: CrosscheckCase) -> dict:
    x = np.arange(case.nx) * case.dx
    X, Y = np.meshgrid(x, x)
    D_field = _build_D_grid(case, X, Y)

    params = AlievPanfilovParams(k=case.k)
    stim = StimulusProtocol(amplitude=case.stim_amplitude)
    dt = min(_cfl_dt(case.dx, float(D_field.max())), case.fem_dt)
    cfg = SolverConfig(nx=case.nx, ny=case.nx, dx=case.dx, dt=dt, D_healthy=1.0, tissue_type="homogeneous", t_total=case.t_total, save_every=case.save_every)
    solver = AlievPanfilovSolver(cfg, params, stim, D_field_override=D_field)
    result = solver.run()
    result["dx"] = case.dx
    result["stim_mask"] = solver.stim_mask
    return result


def run_fem_solver(case: CrosscheckCase) -> dict:
    Lx = Ly = (case.nx - 1) * case.dx

    def D_field_fn(nodes_x, nodes_y):
        return _build_D_grid(case, nodes_x, nodes_y)

    params = AlievPanfilovParams(k=case.k)
    stim = StimulusProtocol(amplitude=case.stim_amplitude)
    cfg = FEMSolverConfig(Lx=Lx, Ly=Ly, nx=case.nx, ny=case.nx, dt=case.fem_dt, D_healthy=1.0, tissue_type="homogeneous", t_total=case.t_total, save_every=case.save_every)
    solver = AlievPanfilovFEMSolver(cfg, params, stim, D_field_fn=D_field_fn)
    result = solver.run()
    result["nodes_x"] = solver.nodes_x
    result["nodes_y"] = solver.nodes_y
    return result


def _interp_fem_to_fd_grid(fem_V_final: np.ndarray, nodes_x: np.ndarray, nodes_y: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    from scipy.interpolate import griddata

    return griddata((nodes_x, nodes_y), fem_V_final, (X, Y), method="linear")


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if not mask.any():
        return float("nan")
    diff = a[mask] - b[mask]
    denom = np.linalg.norm(a[mask])
    if denom < 1e-12:
        return float("inf") if np.linalg.norm(diff) > 1e-12 else 0.0
    return float(np.linalg.norm(diff) / denom)


def crosscheck(case: CrosscheckCase, tol_relL2: float = 0.05) -> dict:
    """Run the FD and FEM reference solvers on `case` and report whether they
    agree. `passes` requires BOTH:

    - block/no-block agreement (the primary, reliable comparison metric per
      results/reference_validation/report.md Part 3 -- CV and raw-field
      comparisons near a moving wavefront are noisier under timing/phase
      differences between an explicit and an implicit-diffusion scheme even
      when both are numerically correct)
    - final-frame voltage-field agreement, rel_l2 < tol_relL2, after
      interpolating FEM's unstructured nodal field onto the FD grid

    tol_relL2's default (0.05) is deliberately loose: even physically
    matching runs pick up real relative error from front-timing differences
    between an explicit and an implicit time-stepping scheme, independent of
    whether the underlying physics agree. Tune per regime.
    """
    fd = run_fd_solver(case)
    fem = run_fem_solver(case)

    fd_act = activation_time_map(fd["V"], fd["t"], threshold=0.5)
    fem_act = activation_time_map(fem["V"], fem["t"], threshold=0.5)
    fd_blocked = bool(np.isnan(fd_act).mean() > BLOCK_NAN_FRACTION_THRESHOLD)
    fem_blocked = bool(np.isnan(fem_act).mean() > BLOCK_NAN_FRACTION_THRESHOLD)
    block_agrees = fd_blocked == fem_blocked

    x = np.arange(case.nx) * case.dx
    X, Y = np.meshgrid(x, x)
    fem_V_final_on_grid = _interp_fem_to_fd_grid(fem["V"][-1], fem["nodes_x"], fem["nodes_y"], X, Y)
    field_rel_l2 = rel_l2(fd["V"][-1], fem_V_final_on_grid)

    del fd, fem
    gc.collect()

    passes = block_agrees and np.isfinite(field_rel_l2) and field_rel_l2 < tol_relL2
    return {
        "case": case.name,
        "fd_blocked": fd_blocked,
        "fem_blocked": fem_blocked,
        "block_agrees": block_agrees,
        "rel_l2": field_rel_l2,
        "tol_relL2": tol_relL2,
        "passes": passes,
    }


# ---------------------------------------------------------------------------
# Frozen registry: Stage 8.6-8.8's findings, formalized as a hard gate.
# ---------------------------------------------------------------------------

# The pre-Stage-8.8 flagship scenario. Sharp/binary patch, matches the
# D_ischemic/patch geometry Stages 0-8's `ischemic_blocks` used. FD blocks
# robustly at every tested resolution; FEM never blocks, at any resolution
# (results/reference_validation/report.md). DISQUALIFIED as ground truth --
# do not use for certificate/evaluation work until it reproduces.
LEGACY_ISCHEMIC_BLOCKS = CrosscheckCase(
    name="legacy_ischemic_blocks_v1_sharp",
    tissue_type="ischemic",
    D_ischemic=0.001,
    radius_frac=0.15,
    conductivity_profile="sharp",
    notes="Stages 0-8's flagship block case. Disqualified per results/reference_validation/report.md and results/numerical_validation/report.md: FD blocks at every tested resolution, FEM never blocks.",
)

# Stage 8.8's replacement values (generate_dataset_v2.py PROPAGATES_PARAMS /
# BLOCKS_PARAMS), smoothed tanh interface, at the production scale
# (nx=128, dx=0.15) used by data/generated/.
CERTIFIED_CASE_SPECS = [
    ("propagates", 0.015, 0.15),
    ("propagates", 0.02, 0.15),
    ("propagates", 0.02, 0.12),
    ("blocks", 0.0002, 0.32),
    ("blocks", 0.0003, 0.30),
    ("blocks", 0.00025, 0.31),
]

CERTIFIED_CASES = {
    f"v2_ischemic_{kind}_D{D}_r{r}": CrosscheckCase(
        name=f"v2_ischemic_{kind}_D{D}_r{r}",
        tissue_type="ischemic",
        D_ischemic=D,
        radius_frac=r,
        interface_width=0.6,
        conductivity_profile="tanh",
        notes=f"generate_dataset_v2.py {kind} case, production scale (nx=128, dx=0.15).",
    )
    for kind, D, r in CERTIFIED_CASE_SPECS
}

DISQUALIFIED_CASES = {LEGACY_ISCHEMIC_BLOCKS.name: LEGACY_ISCHEMIC_BLOCKS}

# ---------------------------------------------------------------------------
# Phase 0 follow-up: scripts/run_phase3_design_rule.py / run_phase4_optical_
# design_rule.py's OWN (D, r) values, none of which match a CERTIFIED_CASES
# entry exactly (closest is D=0.00025/r=0.31, not r=0.32 or r=0.4) and whose
# homogeneous instances (D=[1.0, 0.3, 0.1]) had zero registry coverage of any
# kind before this -- flagged in docs/PHASE0_PROVENANCE_NOTE.md Section 3.
# Kept in a separate dict (not merged into CERTIFIED_CASES) so it's clear
# these were re-verified for this specific follow-up, not part of the
# original Stage 8.6-8.8 registry.
# ---------------------------------------------------------------------------

PHASE4_HOMOGENEOUS_D = [1.0, 0.3, 0.1]  # run_phase3_design_rule.py REGIME_D
PHASE4_ISCHEMIC_RADII = [0.32, 0.4]  # run_phase3_design_rule.py ISCHEMIC_PATCH_RADII
PHASE4_ISCHEMIC_D = 0.00025  # run_phase3_design_rule.py ISCHEMIC_D

PHASE4_ACTUAL_CASES = {
    f"phase4_homogeneous_D{D}": CrosscheckCase(
        name=f"phase4_homogeneous_D{D}",
        tissue_type="homogeneous",
        D_ischemic=D,  # the uniform D value for homogeneous tissue, see _build_D_grid
        notes=f"run_phase3_design_rule.py REGIME_D={D}, production scale (nx=128, dx=0.15).",
    )
    for D in PHASE4_HOMOGENEOUS_D
} | {
    f"phase4_ischemic_D{PHASE4_ISCHEMIC_D}_r{r}": CrosscheckCase(
        name=f"phase4_ischemic_D{PHASE4_ISCHEMIC_D}_r{r}",
        tissue_type="ischemic",
        D_ischemic=PHASE4_ISCHEMIC_D,
        radius_frac=r,
        interface_width=0.6,
        conductivity_profile="tanh",
        notes=f"run_phase3_design_rule.py ISCHEMIC_PATCH_RADII={r} @ D={PHASE4_ISCHEMIC_D}, production scale (nx=128, dx=0.15).",
    )
    for r in PHASE4_ISCHEMIC_RADII
}


class UncertifiedGroundTruthError(RuntimeError):
    pass


def require_certified(case_name: str) -> CrosscheckCase:
    """Hard gate: raise unless `case_name` is in the certified registry.
    Call this before using any (D_ischemic, patch) configuration as
    certificate/evaluation ground truth.
    """
    if case_name in DISQUALIFIED_CASES:
        raise UncertifiedGroundTruthError(
            f"{case_name!r} is disqualified as ground truth: "
            f"{DISQUALIFIED_CASES[case_name].notes}"
        )
    if case_name not in CERTIFIED_CASES:
        raise UncertifiedGroundTruthError(
            f"{case_name!r} is not in the certified registry (src/evaluation/solver_crosscheck.py). "
            f"Run crosscheck() on it and add it to CERTIFIED_CASES before using it as ground truth."
        )
    return CERTIFIED_CASES[case_name]
