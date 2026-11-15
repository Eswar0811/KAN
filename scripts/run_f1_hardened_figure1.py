"""Phase 1: harden the lead result (Figure 1 = scripts/run_phase3_design_rule.
py's fig1_spurious_failure_vs_D.png -- see docs/PHASE0_PROVENANCE_NOTE.md
Section 2 for how that was pinned down).

F1.1 -- rule the V-shape in as mechanism, or out as confound. The pilot's
own numbers (results/phase3_design_rule/report.md) already show a red flag
beyond CFL: at G_naive=3, certificate_ratio (=ell_c/w) is >=14 at every one
of the pilot's 3 D points -- never below 1 -- yet false_block_rate is high
everywhere (1.0, 0.4-0.6, 1.0). If the ratio never crosses 1, the naive
"ratio<1 causes false block" story is not yet supported by that data. The
far more visible confound already visible in the pilot: rel_l2_V at G=3 is
~0.65 (the network barely trained in 300 Adam steps) at every D, vs
~0.03-0.05 at G=8. This script's failure taxonomy treats undertraining as a
first-class category alongside CFL, not just the risk named in the spec.

F1.2 -- power: 8 log-spaced D in [0.1, 1.0] (both pilot endpoints kept), 8
seeds (up from 2), grid_size=128 only (the pilot's 96/128 duplication is
dropped -- "seeds per (D, grid)" is read as the naive/matched grid CHOICE
being compared, not FD resolution; this halves compute against no loss on
what's actually being asked, and keeps everything at the FEM-certified
production scale).

F1.3 -- FEM-oracle front-arrival-time L2, alongside the existing FD-oracle
one. This also happens to be the fix for the quiescent-final-frame problem
found while re-running the FEM gate at Phase 4's own values
(docs/PHASE0_PROVENANCE_NOTE.md Section 4): front-arrival compares
ACTIVATION-TIME maps (derived from the full time series), not one raw
V-field frame, so it does not inherit that artifact.

Reuses, unmodified, from scripts/run_phase3_design_rule.py (imported as
p3): make_healthy_instance, make_ischemic_instance, bootstrap_rate_ci,
front_width, certificate, block_region_mask, activation_time_map, and
train_and_evaluate (extended there with one new optional parameter,
fem_activation_map=None, backward compatible -- see that file). G_naive=3
and G_matched=8 are NOT re-derived (run_calibration() is not called): the
plan fixes them at the pilot's own already-established values, since
re-calibrating would just retrain the same 12 calibration points for no new
information.

Usage:
    python scripts/run_f1_hardened_figure1.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import scripts.run_phase3_design_rule as p3
from src.diagnostics.cardiac_metrics import activation_time_map
from src.evaluation.solver_crosscheck import CrosscheckCase, run_fem_solver

OUT_ROOT = REPO_ROOT / "results" / "f1_figure1_hardened"
DIRS = {name: OUT_ROOT / name for name in ["figures", "tables", "logs"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

# Redirect train_and_evaluate's caching into OUR logs dir -- keeps Phase 3's
# original pilot results (results/phase3_design_rule/) untouched as the
# historical record, per the plan.
p3.DIRS["logs"] = DIRS["logs"]

G_NAIVE, G_MATCHED = 3, 8
D_SWEEP = [round(float(d), 6) for d in np.geomspace(0.1, 1.0, 8)]
SEEDS = list(range(8))
GRID_SIZE = 128
GARBAGE_REL_L2_THRESHOLD = 0.3  # justified in the module docstring: the pilot's own G=3/5 (~0.44-0.65) vs G=8+ (~0.03-0.05) gap
CFL_SAFETY = 0.2  # matches src/evaluation/solver_crosscheck.py's _cfl_dt convention
DT_DEFAULT = 0.002  # matches run_phase3_design_rule.pick_simulation_params


def cfl_number(D: float, dt: float = DT_DEFAULT, safety: float = 1.0) -> float:
    """dt / dt_max, dt_max = safety * dx^2 / (2*d*D), d=2 (the user's own F1.1
    formula). safety=1.0 is the literal hard stability bound; safety=
    CFL_SAFETY is this repo's own more conservative convention
    (src/evaluation/solver_crosscheck.py's _cfl_dt)."""
    dt_max = safety * p3.DX**2 / (2 * 2 * D)
    return dt / dt_max


def run_fd_reference_adaptive_dt(D_field: np.ndarray, grid_size: int, simulation_time: float, save_every: int, dt: float) -> dict:
    """Same as p3.run_fd_reference but with an explicit dt instead of the
    0.002 hardcoded there -- needed for F1.1's CFL-adapted re-run. Not a
    modification of run_fd_reference (which other scripts also call at its
    fixed dt) -- a parameterized duplicate, scoped to this one diagnostic.
    """
    p3.set_seed(p3.FD_SEED)
    solver_cfg = p3.SolverConfig(nx=grid_size, ny=grid_size, dx=p3.DX, dt=dt, D_healthy=float(D_field.max()), tissue_type="homogeneous", t_total=simulation_time, save_every=save_every, seed=p3.FD_SEED)
    solver = p3.AlievPanfilovSolver(solver_cfg, p3.MODEL_PARAMS, p3.STIM, D_field_override=D_field)
    result = solver.run()
    return {"V": result["V"], "W": result["W"], "D": D_field, "t": result["t"], "dx": p3.DX}


def make_healthy_instance_adaptive_dt(D: float, grid_size: int, dt: float) -> dict:
    D_field = p3.build_healthy_D(grid_size, D)
    T, save_every = p3.pick_simulation_params(D)
    ref = run_fd_reference_adaptive_dt(D_field, grid_size, T, save_every, dt)
    act_map = activation_time_map(ref["V"], ref["t"], threshold=0.5)
    true_block_mask = p3.block_region_mask(act_map)
    activated_frac = float(np.isfinite(act_map).mean())
    w = float(p3.front_width(D, p3.MODEL_PARAMS.k))
    L = (grid_size - 1) * p3.DX
    return dict(tag=f"healthy_D{D}_grid{grid_size}_dtadapt", kind="healthy", D=D, grid_size=grid_size, L=L, w=w,
                ref=ref, act_map=act_map, true_block_mask=true_block_mask, activated_frac=activated_frac, patch_mask=None)


def compute_fem_activation_map(case: CrosscheckCase) -> np.ndarray:
    """FEM-oracle activation-time map on the FD/KAN grid. Builds the node
    triangulation once (the mesh doesn't move across frames) and reuses it
    per frame -- naive per-frame griddata() would retriangulate every call.
    """
    fem = run_fem_solver(case)
    x = np.arange(case.nx) * case.dx
    X, Y = np.meshgrid(x, x)
    points = np.column_stack([fem["nodes_x"], fem["nodes_y"]])
    tri = Delaunay(points)
    n_frames = fem["V"].shape[0]
    interp_frames = np.empty((n_frames, case.nx, case.nx), dtype=np.float32)
    for i in range(n_frames):
        interp_frames[i] = LinearNDInterpolator(tri, fem["V"][i])(X, Y)
    return activation_time_map(interp_frames, fem["t"], threshold=0.5)


def taxonomize(row: dict) -> str:
    if row.get("diverged"):
        return "divergence"
    rel_l2 = row.get("rel_l2_V", float("nan"))
    fbr = row.get("false_block_rate", float("nan"))
    if not np.isfinite(rel_l2):
        return "eval_failed"
    if rel_l2 > GARBAGE_REL_L2_THRESHOLD:
        return "garbage_undertrained"
    if np.isfinite(fbr) and fbr > 0:
        return "coherent_stall"
    return "no_failure"


# ---------------------------------------------------------------------------
# F1.1 part 1: CFL check
# ---------------------------------------------------------------------------


def run_cfl_check() -> list[dict]:
    rows = []
    for D in D_SWEEP:
        hard = cfl_number(D, safety=1.0)
        conservative = cfl_number(D, safety=CFL_SAFETY)
        rows.append({"D": D, "cfl_hard": hard, "cfl_conservative": conservative,
                     "violates_hard": bool(hard > 1.0), "violates_conservative": bool(conservative > 1.0)})
        print(f"  D={D:.4f}: cfl_hard={hard:.3f} (violates={hard > 1.0}), cfl_conservative={conservative:.3f} (violates={conservative > 1.0})", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Healthy regime sweep (F1.1 taxonomy/mechanism + F1.2 power + F1.3 FEM oracle)
# ---------------------------------------------------------------------------


def run_healthy_sweep(cfl_rows: list[dict]) -> list[dict]:
    violating_D = {r["D"] for r in cfl_rows if r["violates_conservative"]}
    rows = []
    for D in D_SWEEP:
        print(f"\n=== D={D:.4f} ===", flush=True)
        inst = p3.make_healthy_instance(D, GRID_SIZE)
        T, save_every = p3.pick_simulation_params(D)
        fem_case = CrosscheckCase(name=f"f1_fem_healthy_D{D}", tissue_type="homogeneous", D_ischemic=D,
                                   nx=GRID_SIZE, dx=p3.DX, k=p3.MODEL_PARAMS.k, t_total=T, save_every=save_every)
        fem_act = compute_fem_activation_map(fem_case)

        inst_adapted = None
        if D in violating_D:
            dt_adapted = CFL_SAFETY * p3.DX**2 / (2 * 2 * D)
            print(f"  D={D:.4f} violates conservative CFL -- adaptive re-run at dt={dt_adapted:.6f} (vs default {DT_DEFAULT})", flush=True)
            inst_adapted = make_healthy_instance_adaptive_dt(D, GRID_SIZE, dt_adapted)

        for seed in SEEDS:
            for grid_label, G in [("naive", G_NAIVE), ("matched", G_MATCHED)]:
                row = p3.train_and_evaluate(inst, G, seed, grid_label, fem_activation_map=fem_act)
                row["taxonomy"] = taxonomize(row)
                row["dt_variant"] = "default"
                rows.append(row)
                if inst_adapted is not None:
                    row_a = p3.train_and_evaluate(inst_adapted, G, seed, f"{grid_label}_dtadapt", fem_activation_map=fem_act)
                    row_a["taxonomy"] = taxonomize(row_a)
                    row_a["dt_variant"] = "adapted"
                    row_a["grid_label"] = grid_label  # keep comparable to the default-dt rows; dt_variant carries the distinction
                    rows.append(row_a)
    return rows


# ---------------------------------------------------------------------------
# Ischemic lesion-capture stability (F1.2)
# ---------------------------------------------------------------------------


def run_ischemic_sweep() -> list[dict]:
    rows = []
    T, save_every = p3.pick_simulation_params(1.0)  # matches make_ischemic_instance's own convention (bulk D=1.0 governs timing)
    for radius in p3.ISCHEMIC_PATCH_RADII:
        inst = p3.make_ischemic_instance(radius)
        if inst is None:
            print(f"  radius={radius}: NOT a verified genuine block (matches or differs from the pilot -- reporting either way, not assumed)", flush=True)
            continue
        fem_case = CrosscheckCase(name=f"f1_fem_ischemic_r{radius}", tissue_type="ischemic", D_ischemic=p3.ISCHEMIC_D,
                                   radius_frac=radius, interface_width=p3.ISCHEMIC_INTERFACE_WIDTH, conductivity_profile="tanh",
                                   nx=p3.ISCHEMIC_GRID, dx=p3.DX, k=p3.MODEL_PARAMS.k, t_total=T, save_every=save_every)
        fem_act = compute_fem_activation_map(fem_case)
        for seed in SEEDS:
            for grid_label, G in [("naive", G_NAIVE), ("matched", G_MATCHED)]:
                row = p3.train_and_evaluate(inst, G, seed, grid_label, fem_activation_map=fem_act)
                row["taxonomy"] = taxonomize(row)
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Figures + report
# ---------------------------------------------------------------------------


def make_figures(healthy_rows: list[dict]) -> dict:
    default_rows = [r for r in healthy_rows if r.get("dt_variant", "default") == "default"]

    # Fig 1 (hardened): fbr vs D, naive vs matched, per-D bootstrap CI error bars.
    fig, ax = plt.subplots(figsize=(7, 5.5))
    per_D_ci = {}
    for label, style in [("naive", dict(color="tab:red", marker="s", linestyle="--")), ("matched", dict(color="tab:blue", marker="o", linestyle="-"))]:
        Ds, means, lo, hi = [], [], [], []
        for D in D_SWEEP:
            vals = [r["false_block_rate"] for r in default_rows if r["grid_label"] == label and r["D"] == D]
            ci = p3.bootstrap_rate_ci(vals)
            per_D_ci[(label, D)] = ci
            Ds.append(D)
            means.append(ci["mean"])
            lo.append(ci["mean"] - ci["ci_low"] if np.isfinite(ci["ci_low"]) else 0.0)
            hi.append(ci["ci_high"] - ci["mean"] if np.isfinite(ci["ci_high"]) else 0.0)
        ax.errorbar(Ds, means, yerr=[lo, hi], label=label, capsize=4, **style)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("healthy tissue D (front width w shrinks as D shrinks)")
    ax.set_ylabel("false-block rate (spurious failure), 95% bootstrap CI")
    ax.set_title("Figure 1 (hardened): spurious-failure rate vs D")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIRS["figures"] / "fig1_hardened_fbr_vs_D.png", dpi=150)
    plt.close(fig)

    # Mechanism plot: fbr vs |log(certificate_ratio)|, coherent_stall rows only.
    coherent = [r for r in default_rows if r["taxonomy"] in ("coherent_stall", "no_failure") and np.isfinite(r.get("certificate_ratio", float("nan"))) and r["certificate_ratio"] > 0]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    rho_by_label = {}
    for label, color in [("naive", "tab:red"), ("matched", "tab:blue")]:
        sub = [r for r in coherent if r["grid_label"] == label]
        if len(sub) >= 3:
            x = np.abs(np.log(np.array([r["certificate_ratio"] for r in sub])))
            y = np.array([r["false_block_rate"] for r in sub])
            ax.scatter(x, y, color=color, label=label, alpha=0.7)
            rho, p = spearmanr(x, y)
            rho_by_label[label] = {"rho": float(rho), "p": float(p), "n": len(sub)}
    ax.set_xlabel("|log(certificate_ratio)|  =  |log(ell_c / w)|")
    ax.set_ylabel("false-block rate (coherent_stall + no_failure rows only)")
    ax.set_title("F1.1: is the V a function of |log(ell_c/w)|?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIRS["figures"] / "fig_mechanism_ratio.png", dpi=150)
    plt.close(fig)

    # Front-arrival L2: FD-oracle and FEM-oracle, vs D, naive vs matched.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, field, title in [(axes[0], "front_arrival_rel_l2", "FD oracle"), (axes[1], "front_arrival_rel_l2_fem", "FEM oracle")]:
        for label, style in [("naive", dict(color="tab:red", marker="s", linestyle="--")), ("matched", dict(color="tab:blue", marker="o", linestyle="-"))]:
            Ds, means, lo, hi = [], [], [], []
            for D in D_SWEEP:
                vals = [r[field] for r in default_rows if r["grid_label"] == label and r["D"] == D and np.isfinite(r[field])]
                if not vals:
                    continue
                ci = p3.bootstrap_rate_ci(vals)
                Ds.append(D)
                means.append(ci["mean"])
                lo.append(ci["mean"] - ci["ci_low"] if np.isfinite(ci["ci_low"]) else 0.0)
                hi.append(ci["ci_high"] - ci["mean"] if np.isfinite(ci["ci_high"]) else 0.0)
            if Ds:
                ax.errorbar(Ds, means, yerr=[lo, hi], label=label, capsize=4, **style)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("D")
        ax.set_ylabel("front-arrival rel-L2")
        ax.set_title(f"F1.3: front-arrival error vs {title}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(DIRS["figures"] / "fig_front_arrival.png", dpi=150)
    plt.close(fig)

    return {"per_D_ci": per_D_ci, "rho_by_label": rho_by_label}


def write_report(cfl_rows, healthy_rows, ischemic_rows, fig_summary) -> None:
    default_rows = [r for r in healthy_rows if r.get("dt_variant", "default") == "default"]
    adapted_rows = [r for r in healthy_rows if r.get("dt_variant") == "adapted"]

    lines = ["# Phase 1: hardened Figure 1\n",
              f"D sweep: {D_SWEEP}. Seeds: {SEEDS}. grid_size={GRID_SIZE}. G_naive={G_NAIVE}, G_matched={G_MATCHED} (fixed, not re-calibrated).\n"]

    lines.append("\n## F1.1.2 -- CFL check\n")
    lines.append("| D | cfl_hard (dt/dt_max, no safety) | cfl_conservative (safety=0.2) | violates_conservative |")
    lines.append("|---|---|---|---|")
    for r in cfl_rows:
        lines.append(f"| {r['D']:.4f} | {r['cfl_hard']:.3f} | {r['cfl_conservative']:.3f} | {r['violates_conservative']} |")
    n_violating = sum(1 for r in cfl_rows if r["violates_conservative"])
    lines.append(f"\n{n_violating}/{len(cfl_rows)} D values violate the conservative (safety=0.2) CFL bound; "
                  f"{sum(1 for r in cfl_rows if r['violates_hard'])}/{len(cfl_rows)} violate the literal hard bound "
                  "(dt <= h^2/(2*d*D), no safety margin -- the F1.1 spec's own formula).\n")

    if adapted_rows:
        lines.append("\n### Adaptive-dt re-run, violating D only\n")
        lines.append("| D | grid | default-dt fbr (mean) | adapted-dt fbr (mean) | arm persists under safe dt? |")
        lines.append("|---|---|---|---|---|")
        for D in sorted({r["D"] for r in adapted_rows}):
            for label in ["naive", "matched"]:
                d_vals = [r["false_block_rate"] for r in default_rows if r["D"] == D and r["grid_label"] == label]
                a_vals = [r["false_block_rate"] for r in adapted_rows if r["D"] == D and r["grid_label"] == label]
                d_mean, a_mean = np.nanmean(d_vals) if d_vals else float("nan"), np.nanmean(a_vals) if a_vals else float("nan")
                persists = "YES (not CFL)" if (np.isfinite(a_mean) and a_mean > 0.1) else "NO (was CFL-driven)"
                lines.append(f"| {D:.4f} | {label} | {d_mean:.3f} | {a_mean:.3f} | {persists} |")
    else:
        lines.append("\nNo D in the sweep violated the conservative CFL bound -- no adaptive-dt re-run was needed.\n")

    lines.append("\n## F1.1.3 -- failure taxonomy\n")
    tax_counts = defaultdict(lambda: defaultdict(int))
    for r in default_rows:
        tax_counts[(r["D"], r["grid_label"])][r["taxonomy"]] += 1
    lines.append("| D | grid | coherent_stall | garbage_undertrained | divergence | no_failure |")
    lines.append("|---|---|---|---|---|---|")
    for (D, label), counts in sorted(tax_counts.items()):
        lines.append(f"| {D:.4f} | {label} | {counts['coherent_stall']} | {counts['garbage_undertrained']} | {counts['divergence']} | {counts['no_failure']} |")

    n_garbage = sum(1 for r in default_rows if r["taxonomy"] == "garbage_undertrained")
    n_total = len(default_rows)
    lines.append(f"\n**{n_garbage}/{n_total} runs are `garbage_undertrained` (rel_l2_V > {GARBAGE_REL_L2_THRESHOLD})** -- "
                  "only `coherent_stall` (+`no_failure`) rows count toward the mechanism claim below (per the accept criterion).\n")

    lines.append("\n## F1.1.4 -- mechanism plot (fbr vs |log(ell_c/w)|)\n")
    for label, stats in fig_summary["rho_by_label"].items():
        lines.append(f"- {label}: Spearman rho={stats['rho']:.3f} (p={stats['p']:.3f}, n={stats['n']})")
    lines.append("\nSee `figures/fig_mechanism_ratio.png`.\n")

    lines.append("\n## F1.2 -- false-block rate vs D, per-D 95% bootstrap CI\n")
    lines.append("| D | naive mean [CI] | matched mean [CI] | CIs overlap? |")
    lines.append("|---|---|---|---|")
    any_overlap = False
    for D in D_SWEEP:
        cn = fig_summary["per_D_ci"][("naive", D)]
        cm = fig_summary["per_D_ci"][("matched", D)]
        overlap = not (cn["ci_low"] > cm["ci_high"] or cm["ci_low"] > cn["ci_high"])
        any_overlap = any_overlap or overlap
        lines.append(f"| {D:.4f} | {cn['mean']:.3f} [{cn['ci_low']:.3f},{cn['ci_high']:.3f}] | {cm['mean']:.3f} [{cm['ci_low']:.3f},{cm['ci_high']:.3f}] | {overlap} |")
    lines.append(f"\n**{'Some D points have overlapping naive/matched CIs -- reported honestly, not hidden.' if any_overlap else 'CIs are non-overlapping at every D point.'}**\n")
    lines.append("See `figures/fig1_hardened_fbr_vs_D.png`.\n")

    lines.append("\n## F1.2 -- genuine ischemic-block capture rate (8 seeds)\n")
    if ischemic_rows:
        by_radius = defaultdict(list)
        for r in ischemic_rows:
            by_radius[(r["instance"], r["grid_label"])].append(r["block_capture_rate"])
        lines.append("| instance | grid | capture rate mean [95% CI] | n |")
        lines.append("|---|---|---|---|")
        for (inst, label), vals in sorted(by_radius.items()):
            ci = p3.bootstrap_rate_ci(vals)
            lines.append(f"| {inst} | {label} | {ci['mean']:.3f} [{ci['ci_low']:.3f},{ci['ci_high']:.3f}] | {ci['n']} |")
        matched_vals = [v for (inst, label), vals in by_radius.items() if label == "matched" for v in vals]
        ci_matched = p3.bootstrap_rate_ci(matched_vals)
        lines.append(f"\nPooled matched capture rate: {ci_matched['mean']:.3f} [{ci_matched['ci_low']:.3f},{ci_matched['ci_high']:.3f}] "
                      f"(pilot, 2 seeds: 0.823) -- {'STABLE, does not degrade' if ci_matched['ci_low'] >= 0.7 else 'DEGRADES relative to the pilot -- report honestly'}.\n")
    else:
        lines.append("**No ischemic radius produced a verified genuine block in this run.**\n")

    lines.append("\n## F1.3 -- front-arrival L2, FD oracle vs FEM oracle\n")
    for field, oracle_name in [("front_arrival_rel_l2", "FD"), ("front_arrival_rel_l2_fem", "FEM")]:
        for label in ["naive", "matched"]:
            vals = [r[field] for r in default_rows if r["grid_label"] == label and np.isfinite(r[field])]
            ci = p3.bootstrap_rate_ci(vals)
            lines.append(f"- {oracle_name} oracle, {label}: mean={ci['mean']:.3f} [{ci['ci_low']:.3f},{ci['ci_high']:.3f}] (n={ci['n']})")
    fd_vals = [r["front_arrival_rel_l2"] for r in default_rows if np.isfinite(r["front_arrival_rel_l2"]) and np.isfinite(r["front_arrival_rel_l2_fem"])]
    fem_vals = [r["front_arrival_rel_l2_fem"] for r in default_rows if np.isfinite(r["front_arrival_rel_l2"]) and np.isfinite(r["front_arrival_rel_l2_fem"])]
    if len(fd_vals) >= 3:
        rho, p = spearmanr(fd_vals, fem_vals)
        lines.append(f"\nFD-oracle vs FEM-oracle front-arrival L2 correlation: Spearman rho={rho:.3f} (p={p:.3f}, n={len(fd_vals)}).\n")
    lines.append("See `figures/fig_front_arrival.png`.\n")

    (OUT_ROOT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_ROOT / 'report.md'}")


def main() -> None:
    t_start = time.time()
    print("=== F1.1.2: CFL check ===", flush=True)
    cfl_rows = run_cfl_check()

    print("\n=== Healthy regime sweep (F1.1 taxonomy + F1.2 power + F1.3 FEM oracle) ===", flush=True)
    healthy_rows = run_healthy_sweep(cfl_rows)

    print("\n=== Ischemic lesion-capture stability (F1.2) ===", flush=True)
    ischemic_rows = run_ischemic_sweep()

    all_rows = healthy_rows + ischemic_rows
    with open(DIRS["tables"] / "all_runs_raw.json", "w") as f:
        json.dump(all_rows, f, indent=2, default=str)
    with open(DIRS["tables"] / "cfl_check.json", "w") as f:
        json.dump(cfl_rows, f, indent=2)

    print("\n=== Figures + report ===", flush=True)
    fig_summary = make_figures(healthy_rows)
    write_report(cfl_rows, healthy_rows, ischemic_rows, fig_summary)

    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
