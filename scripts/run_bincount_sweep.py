"""Phase 2C, Task 3: estimator bin-count sweep. Trains chebyshev at
`G in [8, 20, 32]` x 3 seeds ONCE (baseline config, matching
`scripts/run_chebyshev_ablation.py`'s reference), then re-evaluates
`ell_c` at `n_bins in [5, 10, 20, 50, 100]` on each trained model --
no retraining needed per bin count, since `compute_correlation_length`
only needs the already-trained model plus a choice of `n_bins`.

Tests `docs/SCALING_LAW_THEORY.md` Section 6.2's specific, derived
prediction: coarse-binning (Jensen) bias should suppress the fitted
exponent (bias toward flatter, not steeper) as `n_bins` decreases -- the
opposite of what a naive "coarse bins hide small-G structure, inflating
alpha" story would predict. This script reports the fitted alpha at each
`n_bins` and states plainly which direction it actually moves.

Usage:
    python scripts/run_bincount_sweep.py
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_basis_family_sweep import bootstrap_alpha_ci, load_reference_config
from src.diagnostics.basis_probe import BasisProbeConfig, run_instrumented_training
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.diagnostics.field_correlation_length import compute_field_correlation_length
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain

BASIS = "chebyshev"
G_VALUES = [8, 20, 32]
SEEDS = [0, 1, 2]
BIN_COUNTS = [5, 10, 20, 50, 100]

OUT_DIR = REPO_ROOT / "results" / "bincount_sweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})

    print(f"Training {BASIS} at G={G_VALUES} x seeds={SEEDS} once, then evaluating ell_c at n_bins={BIN_COUNTS}", flush=True)

    rows = []  # one row per (G, seed, n_bins)
    field_rows = []  # one row per (G, seed): ell_c^param (at n_bins=15) vs ell_c^field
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
                for n_bins in BIN_COUNTS:
                    rows.append({"G": G, "seed": seed, "n_bins": n_bins, "ell_c": float("nan"), "diverged": True})
                field_rows.append({"G": G, "seed": seed, "ell_c_param": float("nan"), "ell_c_field": float("nan"), "diverged": True})
                continue

            model = train_result["model"]
            points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=100, t_fixed=0.5 * domain.T, seed=seed)
            for n_bins in BIN_COUNTS:
                corr = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=n_bins, method="threshold", batch_size=32, device="cpu")
                rows.append({"G": G, "seed": seed, "n_bins": n_bins, "ell_c": corr["ell_c"], "diverged": False})
                print(f"    n_bins={n_bins}: ell_c={corr['ell_c']}", flush=True)

            # Task 4 (field-based ell_c): reuse this same trained model, at
            # the default n_bins=15 (not necessarily in BIN_COUNTS), for a
            # direct parameter-vs-field comparison -- no extra training
            # needed, just one more compute_correlation_length call.
            ell_c_param_default = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device="cpu")["ell_c"]
            try:
                field_corr = compute_field_correlation_length(model, points, n_bins=15, method="threshold", batch_size=32, device="cpu")
                ell_c_field = field_corr["ell_c_field"]
            except (FloatingPointError, RuntimeError, ValueError) as e:
                print(f"    field ell_c FAILED: {e}", flush=True)
                ell_c_field = float("nan")
            field_rows.append({"G": G, "seed": seed, "ell_c_param": ell_c_param_default, "ell_c_field": ell_c_field, "diverged": False})
            print(f"    ell_c^param={ell_c_param_default}, ell_c^field={ell_c_field}", flush=True)

    with open(OUT_DIR / "all_runs_raw.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)

    fits_by_bins = {}
    for n_bins in BIN_COUNTS:
        subset = [{"G": r["G"], "seed": r["seed"], "ell_c": r["ell_c"], "basis": BASIS} for r in rows if r["n_bins"] == n_bins]
        fit = bootstrap_alpha_ci(subset, SEEDS, n_boot=2000)
        fits_by_bins[n_bins] = fit
        print(f"n_bins={n_bins}: alpha={fit['alpha']:.3f} CI=[{fit['ci_low']:.3f},{fit['ci_high']:.3f}] R2={fit['r_squared']:.3f} n={fit['n_points']}", flush=True)

    with open(OUT_DIR / "fits_by_bincount.json", "w") as f:
        json.dump(fits_by_bins, f, indent=2)

    with open(OUT_DIR / "field_vs_param.json", "w") as f:
        json.dump(field_rows, f, indent=2, default=str)
    field_subset = [{"G": r["G"], "seed": r["seed"], "ell_c": r["ell_c_field"], "basis": BASIS} for r in field_rows if not r["diverged"]]
    param_subset = [{"G": r["G"], "seed": r["seed"], "ell_c": r["ell_c_param"], "basis": BASIS} for r in field_rows if not r["diverged"]]
    fit_field = bootstrap_alpha_ci(field_subset, SEEDS, n_boot=2000)
    fit_param = bootstrap_alpha_ci(param_subset, SEEDS, n_boot=2000)
    print(f"\nell_c^field fit: alpha={fit_field['alpha']:.3f} CI=[{fit_field['ci_low']:.3f},{fit_field['ci_high']:.3f}] R2={fit_field['r_squared']:.3f}")
    print(f"ell_c^param fit (n_bins=15, same models): alpha={fit_param['alpha']:.3f} CI=[{fit_param['ci_low']:.3f},{fit_param['ci_high']:.3f}] R2={fit_param['r_squared']:.3f}")
    with open(OUT_DIR / "field_vs_param_fits.json", "w") as f:
        json.dump({"field": fit_field, "param": fit_param}, f, indent=2)

    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. Wrote {OUT_DIR / 'fits_by_bincount.json'} and {OUT_DIR / 'field_vs_param_fits.json'}", flush=True)


if __name__ == "__main__":
    main()
