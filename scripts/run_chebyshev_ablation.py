"""Phase 2C, Task 1: Chebyshev ablation. Chebyshev shows a significant
positive scaling exponent in the pilot (AP: 0.109 weak/R^2=0.031; FK:
0.678 strong/R^2=0.693; E3 data-only-regression: 0.424, R^2=0.349) despite
lacking compact support (Theorem 2). This script changes ONE factor at a
time, holding everything else at the pilot's frozen reference config, to
find which factor(s) the exponent is sensitive to.

Two factors are already answerable from EXISTING pilot data without new
runs (not re-run here, cited directly in the report):
  - training procedure: E3 (pure data regression, no physics residual) vs.
    AP/FK (full physics-informed training) -- the effect *survives* a
    radically different training procedure.
  - PDE: AP vs. FK -- the effect's *direction* is PDE-independent, its
    *magnitude* is not (0.109 vs 0.678).

New ablations (this script), each at G in [8, 20, 32] x 3 seeds, holding
everything else at the AP reference config's values:
  - baseline: NOT re-run -- reuses results/basis_family_sweep/all_runs_raw.json's
    chebyshev rows at G in [8,20,32] directly.
  - init_xavier: init_scheme="xavier" (ChebyKANLayer's own default) instead
    of "small".
  - lr_low: optimizer lr=3e-4 instead of 1e-3 (a learning-rate/optimizer-
    sensitivity proxy; this repo's basis-agnostic training harness,
    src/diagnostics/basis_probe.py, is Adam-only by design -- see that
    module's docstring -- so an Adam-vs-LBFGS ablation is out of scope
    without extending it; the lr change is the optimizer-axis ablation
    actually run here).
  - collocation_high: n_interior=2048 (4x the baseline 512).
  - budget_long: n_adam_steps=1500 (3x baseline, matching the B-spline
    budget-extension test for direct comparability).
  - domain_half: a genuinely smaller physical domain -- the reference
    instance's V/W/D arrays are spatially cropped to their first half in
    both x and y (not just a normalization-scale change), and Domain(Lx,
    Ly) is set to match, so this is a well-posed smaller-domain training
    problem, not an input-normalization mismatch.

Writes results/chebyshev_ablation/<condition>/all_runs_raw.json per
condition, plus a combined results/chebyshev_ablation/summary.json.

Usage:
    python scripts/run_chebyshev_ablation.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_basis_family_sweep import bootstrap_alpha_ci, evaluate_model, load_reference_config
from src.diagnostics.basis_probe import BasisProbeConfig, run_instrumented_training
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain

BASIS = "chebyshev"
G_VALUES = [8, 20, 32]
SEEDS = [0, 1, 2]

OUT_ROOT = REPO_ROOT / "results" / "chebyshev_ablation"


def crop_reference_half(ref: dict) -> dict:
    """Crops V/W/D (and derived arrays) to the first half of each spatial
    dimension -- a genuinely smaller physical domain, not a normalization
    rescale. `t` and `dx` are unchanged (same temporal resolution and grid
    spacing; only spatial extent shrinks)."""
    ny, nx = ref["V"].shape[-2], ref["V"].shape[-1]
    ny_h, nx_h = ny // 2, nx // 2
    cropped = dict(ref)
    for key in ("V", "W", "D"):
        cropped[key] = ref[key][..., :ny_h, :nx_h]
    return cropped


CONDITIONS = {
    "init_xavier": {"init_scheme": "xavier"},
    "lr_low": {"lr": 3e-4},
    "collocation_high": {"n_interior": 2048},
    "budget_long": {"n_adam_steps": 1500},
    "domain_half": {"crop_domain": True},
}


def run_one(G: int, seed: int, condition: str, overrides: dict, ref_cfg: dict, ref: dict, domain: Domain,
            params: AlievPanfilovParams, stim: StimulusProtocol) -> dict:
    name = f"{BASIS}_{condition}_G{G}_seed{seed}"
    cfg = BasisProbeConfig(
        name=name, basis=BASIS, hidden_dims=tuple(ref_cfg["model"]["hidden_dims"]), degree=G,
        init_scheme=overrides.get("init_scheme", ref_cfg["model"]["init_scheme"]),
        output_bound=tuple(ref_cfg["model"]["output_bound"]),
        lr=overrides.get("lr", ref_cfg["optimizer"]["lr"]),
        grad_clip=ref_cfg["optimizer"]["grad_clip"],
        n_adam_steps=overrides.get("n_adam_steps", ref_cfg["training_schedule"]["n_adam_steps"]),
        n_interior=overrides.get("n_interior", ref_cfg["training_schedule"]["n_interior"]),
        n_ic=ref_cfg["training_schedule"]["n_ic"], n_bc=ref_cfg["training_schedule"]["n_bc"],
        n_data=ref_cfg["training_schedule"]["n_data"], seed=seed,
    )

    t0 = time.time()
    train_result = run_instrumented_training(cfg, ref, domain, params, stim, device="cpu")
    runtime_s = time.time() - t0
    diverged = train_result["divergence_step"] is not None
    print(f"  [{name}] {'DIVERGED' if diverged else 'stable'}, final_loss={train_result['final_loss']:.4e}, {runtime_s:.1f}s", flush=True)

    row = {"basis": BASIS, "condition": condition, "G": G, "seed": seed, "diverged": diverged,
           "final_train_loss": train_result["final_loss"], "runtime_s": runtime_s, "eval_failed_reason": None}
    if diverged:
        row.update({"rel_l2_V": float("nan"), "ell_c": float("nan")})
    else:
        try:
            row.update(evaluate_model(train_result["model"], ref, domain, params, stim, seed))
        except (FloatingPointError, RuntimeError, ValueError) as e:
            print(f"  [{name}] EVAL FAILED: {e}", flush=True)
            row.update({"rel_l2_V": float("nan"), "ell_c": float("nan")})
            row["eval_failed_reason"] = str(e)
    return row


def main() -> None:
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref_full = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref_full["V"].shape[-1]
    domain_full = Domain(Lx=(nx - 1) * ref_full["dx"], Ly=(nx - 1) * ref_full["dx"], T=float(ref_full["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})

    summary = {}
    t_start = time.time()
    for condition, overrides in CONDITIONS.items():
        out_dir = OUT_ROOT / condition
        out_dir.mkdir(parents=True, exist_ok=True)

        if overrides.get("crop_domain"):
            ref = crop_reference_half(ref_full)
            nx_h = ref["V"].shape[-1]
            domain = Domain(Lx=(nx_h - 1) * ref["dx"], Ly=(nx_h - 1) * ref["dx"], T=domain_full.T)
        else:
            ref, domain = ref_full, domain_full

        print(f"\n=== condition: {condition} ({overrides}) ===", flush=True)
        rows = []
        for G in G_VALUES:
            for seed in SEEDS:
                rows.append(run_one(G, seed, condition, overrides, ref_cfg, ref, domain, params, stim))
        with open(out_dir / "all_runs_raw.json", "w") as f:
            json.dump(rows, f, indent=2, default=str)

        fit = bootstrap_alpha_ci(rows, SEEDS, n_boot=2000)
        summary[condition] = fit
        print(f"=== {condition}: alpha={fit['alpha']:.3f} CI=[{fit['ci_low']:.3f},{fit['ci_high']:.3f}] "
              f"R2={fit['r_squared']:.3f} n={fit['n_points']}, elapsed {(time.time() - t_start) / 60:.1f} min ===", flush=True)

    with open(OUT_ROOT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. Wrote {OUT_ROOT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
