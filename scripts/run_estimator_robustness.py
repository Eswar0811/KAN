"""Phase 6, Ablation B: ell_c estimator robustness for the Theorem-1 exponent.

Question: is the *sign and monotonic trend* of the fitted scaling exponent
alpha (ell_c(G) = c0 * G^-alpha) stable across the correlation-length
estimator's own hyperparameters -- n_bins, the decay-fit method, and the
collocation point count -- even if its magnitude shifts?

scripts/run_bincount_sweep.py already answered a bin-count-only version of
this question for Chebyshev, whose exponent Phase 2C already showed is
basis-intrinsically unstable (sampling-density driven, see
docs/PHASE2C_COMPLETION_REPORT.md Task 1) -- not a useful estimator-only
robustness target. The open question is the same check for the basis
Theorem 1 predicts a stable, positive exponent for and that Phase 3's design
rule actually depends on: B-spline (docs/THEORY_VALIDATION_MATRIX.md row 1;
scripts/run_phase3_design_rule.py fixes BASIS="bspline").

Trains B-spline at G=[8,20,32] x 3 seeds ONCE (same call pattern as
run_bincount_sweep.py), then re-evaluates ell_c many times per trained model
at different estimator hyperparameters -- no extra training. Reuses,
unmodified: src/diagnostics/basis_probe.py's BasisProbeConfig/
run_instrumented_training, src/diagnostics/correlation_length.py's
compute_correlation_length/sample_spatial_points, and
scripts/run_basis_family_sweep.py's fit_alpha/bootstrap_alpha_ci.

Usage:
    python scripts/run_estimator_robustness.py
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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_basis_family_sweep import bootstrap_alpha_ci, load_reference_config
from src.diagnostics.basis_probe import BasisProbeConfig, run_instrumented_training
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain

BASIS = "bspline"
G_VALUES = [8, 20, 32]
SEEDS = [0, 1, 2]

DEFAULT_N_BINS = 15
DEFAULT_METHOD = "threshold"
DEFAULT_N_POINTS = 100

N_BINS_SWEEP = [5, 10, 20, 50, 100]
METHOD_SWEEP = ["threshold", "exponential", "spline"]
N_POINTS_SWEEP = [50, 100, 200]

OUT_DIR = REPO_ROOT / "results" / "estimator_robustness"
(OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)


def main() -> None:
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})

    print(f"Training {BASIS} at G={G_VALUES} x seeds={SEEDS} once, then sweeping n_bins={N_BINS_SWEEP}, method={METHOD_SWEEP}, n_points={N_POINTS_SWEEP}", flush=True)

    rows = {"n_bins": [], "method": [], "n_points": []}
    t_start = time.time()
    for G in G_VALUES:
        for seed in SEEDS:
            name = f"{BASIS}_G{G}_seed{seed}"
            cfg = BasisProbeConfig(
                name=name, basis=BASIS, hidden_dims=tuple(ref_cfg["model"]["hidden_dims"]), degree=G,
                init_scheme=ref_cfg["model"]["init_scheme"], output_bound=tuple(ref_cfg["model"]["output_bound"]),
                lr=ref_cfg["optimizer"]["lr"], grad_clip=ref_cfg["optimizer"]["grad_clip"],
                n_adam_steps=ref_cfg["training_schedule"]["n_adam_steps"],
                n_interior=ref_cfg["training_schedule"]["n_interior"], n_ic=ref_cfg["training_schedule"]["n_ic"],
                n_bc=ref_cfg["training_schedule"]["n_bc"], n_data=ref_cfg["training_schedule"]["n_data"], seed=seed,
            )
            train_result = run_instrumented_training(cfg, ref, domain, params, stim, device="cpu")
            diverged = train_result["divergence_step"] is not None
            print(f"  [{name}] {'DIVERGED' if diverged else 'stable'}, final_loss={train_result['final_loss']:.4e}", flush=True)

            if diverged:
                for sweep_name, values in [("n_bins", N_BINS_SWEEP), ("method", METHOD_SWEEP), ("n_points", N_POINTS_SWEEP)]:
                    for v in values:
                        rows[sweep_name].append({"G": G, "seed": seed, sweep_name: v, "ell_c": float("nan"), "diverged": True})
                continue

            model = train_result["model"]
            default_points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=DEFAULT_N_POINTS, t_fixed=0.5 * domain.T, seed=seed)

            for n_bins in N_BINS_SWEEP:
                corr = compute_correlation_length(model, default_points, params, stim, domain.Lx, n_bins=n_bins, method=DEFAULT_METHOD, batch_size=32, device="cpu")
                rows["n_bins"].append({"G": G, "seed": seed, "n_bins": n_bins, "ell_c": corr["ell_c"], "diverged": False})
                print(f"    n_bins={n_bins}: ell_c={corr['ell_c']}", flush=True)

            for method in METHOD_SWEEP:
                corr = compute_correlation_length(model, default_points, params, stim, domain.Lx, n_bins=DEFAULT_N_BINS, method=method, batch_size=32, device="cpu")
                rows["method"].append({"G": G, "seed": seed, "method": method, "ell_c": corr["ell_c"], "diverged": False})
                print(f"    method={method}: ell_c={corr['ell_c']} (method_used={corr['method_used']})", flush=True)

            for n_points in N_POINTS_SWEEP:
                points_np = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=n_points, t_fixed=0.5 * domain.T, seed=seed)
                corr = compute_correlation_length(model, points_np, params, stim, domain.Lx, n_bins=DEFAULT_N_BINS, method=DEFAULT_METHOD, batch_size=32, device="cpu")
                rows["n_points"].append({"G": G, "seed": seed, "n_points": n_points, "ell_c": corr["ell_c"], "diverged": False})
                print(f"    n_points={n_points}: ell_c={corr['ell_c']}", flush=True)

    with open(OUT_DIR / "all_runs_raw.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)

    # Refit alpha per swept value, per sweep dimension.
    fits = {}
    for sweep_name, values in [("n_bins", N_BINS_SWEEP), ("method", METHOD_SWEEP), ("n_points", N_POINTS_SWEEP)]:
        fits[sweep_name] = {}
        for v in values:
            subset = [{"G": r["G"], "seed": r["seed"], "ell_c": r["ell_c"]} for r in rows[sweep_name] if r[sweep_name] == v]
            fit = bootstrap_alpha_ci(subset, SEEDS, n_boot=2000)
            fits[sweep_name][str(v)] = fit
            print(f"{sweep_name}={v}: alpha={fit['alpha']:.3f} CI=[{fit['ci_low']:.3f},{fit['ci_high']:.3f}] R2={fit['r_squared']:.3f} n={fit['n_points']}", flush=True)

    with open(OUT_DIR / "fits.json", "w") as f:
        json.dump(fits, f, indent=2)

    # Sign / monotonicity verdict per sweep dimension: does alpha stay
    # positive (Theorem 1's predicted sign) across every swept value with a
    # finite fit?
    verdicts = {}
    for sweep_name, values in [("n_bins", N_BINS_SWEEP), ("method", METHOD_SWEEP), ("n_points", N_POINTS_SWEEP)]:
        alphas = [fits[sweep_name][str(v)]["alpha"] for v in values]
        finite_alphas = [a for a in alphas if np.isfinite(a)]
        all_positive = len(finite_alphas) > 0 and all(a > 0 for a in finite_alphas)
        span = (max(finite_alphas) - min(finite_alphas)) if finite_alphas else float("nan")
        verdicts[sweep_name] = {"alphas": alphas, "all_positive": all_positive, "magnitude_span": span}
        print(f"{sweep_name} sweep: alphas={alphas}, all_positive={all_positive}, magnitude_span={span:.3f}", flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (sweep_name, values) in zip(axes, [("n_bins", N_BINS_SWEEP), ("method", METHOD_SWEEP), ("n_points", N_POINTS_SWEEP)]):
        xs = list(range(len(values)))
        alphas = [fits[sweep_name][str(v)]["alpha"] for v in values]
        ci_lo = [fits[sweep_name][str(v)]["ci_low"] for v in values]
        ci_hi = [fits[sweep_name][str(v)]["ci_high"] for v in values]
        yerr = np.array([[a - lo if np.isfinite(lo) else 0.0 for a, lo in zip(alphas, ci_lo)], [hi - a if np.isfinite(hi) else 0.0 for a, hi in zip(alphas, ci_hi)]])
        ax.errorbar(xs, alphas, yerr=yerr, fmt="o-", capsize=4)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
        ax.axhline(1.0, color="black", linestyle=":", linewidth=1, label="Theorem 1 baseline")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in values])
        ax.set_xlabel(sweep_name)
        ax.set_ylabel("alpha (bootstrap 95% CI)")
        ax.set_title(f"sensitivity to {sweep_name}")
        ax.legend(fontsize=8)
    fig.suptitle(f"Ablation B: {BASIS} Theorem-1 exponent vs estimator hyperparameters")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figures" / "alpha_sensitivity.png", dpi=150)
    plt.close(fig)

    all_stable = all(v["all_positive"] for v in verdicts.values())
    if all_stable:
        verdict_line = f"STABLE: alpha stays positive (Theorem 1's predicted sign) across every tested n_bins/method/n_points value; magnitude spans (n_bins/method/n_points) = ({verdicts['n_bins']['magnitude_span']:.2f}, {verdicts['method']['magnitude_span']:.2f}, {verdicts['n_points']['magnitude_span']:.2f})."
    else:
        flipped = [name for name, v in verdicts.items() if not v["all_positive"]]
        verdict_line = f"NOT STABLE: alpha's sign flips (or a fit failed) somewhere in the {flipped} sweep(s) -- see fits.json for exactly where."
    print(f"\n{verdict_line}", flush=True)

    report = f"""# Ablation B: ell_c estimator robustness ({BASIS}, Theorem-1 exponent)

Question: is the sign/monotonic trend of the fitted scaling exponent
`alpha` (`ell_c(G) = c0 * G^-alpha`) stable across the correlation-length
estimator's own hyperparameters, even if the magnitude shifts?

Trained `{BASIS}` at `G={G_VALUES} x seeds={SEEDS}` once
(`src/diagnostics/basis_probe.py`, unmodified), then re-evaluated `ell_c`
via `compute_correlation_length` (unmodified) at every swept hyperparameter
value below -- no retraining per value.

## n_bins sweep (default method={DEFAULT_METHOD!r}, n_points={DEFAULT_N_POINTS})

| n_bins | alpha | 95% CI | R^2 |
|---|---|---|---|
""" + "\n".join(f"| {v} | {fits['n_bins'][str(v)]['alpha']:.3f} | [{fits['n_bins'][str(v)]['ci_low']:.3f},{fits['n_bins'][str(v)]['ci_high']:.3f}] | {fits['n_bins'][str(v)]['r_squared']:.3f} |" for v in N_BINS_SWEEP) + f"""

## method sweep (default n_bins={DEFAULT_N_BINS}, n_points={DEFAULT_N_POINTS})

| method | alpha | 95% CI | R^2 |
|---|---|---|---|
""" + "\n".join(f"| {v} | {fits['method'][str(v)]['alpha']:.3f} | [{fits['method'][str(v)]['ci_low']:.3f},{fits['method'][str(v)]['ci_high']:.3f}] | {fits['method'][str(v)]['r_squared']:.3f} |" for v in METHOD_SWEEP) + f"""

## n_points sweep (default n_bins={DEFAULT_N_BINS}, method={DEFAULT_METHOD!r})

| n_points | alpha | 95% CI | R^2 |
|---|---|---|---|
""" + "\n".join(f"| {v} | {fits['n_points'][str(v)]['alpha']:.3f} | [{fits['n_points'][str(v)]['ci_low']:.3f},{fits['n_points'][str(v)]['ci_high']:.3f}] | {fits['n_points'][str(v)]['r_squared']:.3f} |" for v in N_POINTS_SWEEP) + f"""

See `figures/alpha_sensitivity.png`, raw fits in `fits.json`, raw runs in
`all_runs_raw.json`.

**Conclusion: {verdict_line}**
"""
    (OUT_DIR / "report.md").write_text(report)
    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. Wrote {OUT_DIR / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
