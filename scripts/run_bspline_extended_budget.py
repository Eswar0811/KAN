"""Phase 2B, follow-up to Task 2/6: does B-spline show Theorem 1's
geometric scaling once given a longer training budget?

`docs/BSPLINE_DIAGNOSTIC.md` (Task 6) found B-spline's deeper layers see
only 20-53% gradient coverage per step (vs. 100% for Chebyshev), and its
loss is still dropping substantially at step 500 (the budget tuned for
Chebyshev). The high-G extension test then found Gaussian-bump cleanly
confirms Theorem 1 in the deep-asymptotic regime (alpha=0.959 at
G=32,48,64) while B-spline still shows no signal (alpha=-0.032 at G>=12)
even at G=64. This script tests whether that's because B-spline's
optimization hasn't converged at this budget, by retraining at
`G in [8, 20, 32]` (spanning the asymptotic-vs-not boundary already
established) with **3x the original training budget** (1500 Adam steps,
not 500) -- same seeds, same everything else.

Writes to `results/bspline_budget_extension/` -- a SEPARATE directory from
`results/basis_family_sweep/`, deliberately: `run_one_point` in
`scripts/run_basis_family_sweep.py` writes per-run logs to
`results/basis_family_sweep/logs/{basis}_G{G}_seed{seed}.json`, which for
`G in [8, 20, 32]` are the *exact same filenames* the original 500-step
pilot sweep already produced. Reusing it directly here would silently
overwrite those finalized pilot results. This script does not import or
call `run_one_point`; it duplicates the minimal training+eval logic
directly against a distinct output path.

Usage:
    python scripts/run_bspline_extended_budget.py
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

from scripts.run_basis_family_sweep import evaluate_model, load_reference_config
from src.diagnostics.basis_probe import BasisProbeConfig, run_instrumented_training
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain

OUT_DIR = REPO_ROOT / "results" / "bspline_budget_extension"
(OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)

BASIS = "bspline"
G_VALUES = [8, 20, 32]
SEEDS = [0, 1, 2]
EXTENDED_N_ADAM_STEPS = 1500  # 3x the original 500-step pilot budget


def run_one_point_extended(G: int, seed: int, ref_cfg: dict, ref: dict, domain: Domain,
                            params: AlievPanfilovParams, stim: StimulusProtocol) -> dict:
    name = f"{BASIS}_G{G}_seed{seed}_budget{EXTENDED_N_ADAM_STEPS}"
    cfg = BasisProbeConfig(
        name=name, basis=BASIS, hidden_dims=tuple(ref_cfg["model"]["hidden_dims"]), degree=G,
        init_scheme=ref_cfg["model"]["init_scheme"], output_bound=tuple(ref_cfg["model"]["output_bound"]),
        lr=ref_cfg["optimizer"]["lr"], grad_clip=ref_cfg["optimizer"]["grad_clip"],
        n_adam_steps=EXTENDED_N_ADAM_STEPS,
        n_interior=ref_cfg["training_schedule"]["n_interior"], n_ic=ref_cfg["training_schedule"]["n_ic"],
        n_bc=ref_cfg["training_schedule"]["n_bc"], n_data=ref_cfg["training_schedule"]["n_data"], seed=seed,
    )

    t0 = time.time()
    train_result = run_instrumented_training(cfg, ref, domain, params, stim, device="cpu")
    runtime_s = time.time() - t0
    diverged = train_result["divergence_step"] is not None
    print(f"  [{name}] training: {'DIVERGED' if diverged else 'stable'}, "
          f"final_loss={train_result['final_loss']:.4e}, {runtime_s:.1f}s", flush=True)

    row = {"basis": BASIS, "G": G, "seed": seed, "n_adam_steps": EXTENDED_N_ADAM_STEPS,
           "diverged": diverged, "final_train_loss": train_result["final_loss"], "runtime_s": runtime_s,
           "eval_failed_reason": None}

    if diverged:
        row.update({"rel_l2_V": float("nan"), "ell_c": float("nan")})
    else:
        try:
            row.update(evaluate_model(train_result["model"], ref, domain, params, stim, seed))
        except (FloatingPointError, RuntimeError, ValueError) as e:
            print(f"  [{name}] EVAL FAILED: {e}", flush=True)
            row.update({"rel_l2_V": float("nan"), "ell_c": float("nan")})
            row["eval_failed_reason"] = str(e)

    with open(OUT_DIR / "logs" / f"{name}.json", "w") as f:
        json.dump({k: v for k, v in row.items() if k != "ell_c_method"}, f, indent=2, default=str)
    return row


def main() -> None:
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})

    print(f"B-spline extended-budget test: G={G_VALUES} x seeds={SEEDS}, "
          f"n_adam_steps={EXTENDED_N_ADAM_STEPS} (3x the 500-step pilot budget)", flush=True)

    rows = []
    t_start = time.time()
    for G in G_VALUES:
        for seed in SEEDS:
            rows.append(run_one_point_extended(G, seed, ref_cfg, ref, domain, params, stim))
        print(f"=== G={G} complete, elapsed {(time.time() - t_start) / 60:.1f} min ===", flush=True)

    with open(OUT_DIR / "all_runs_raw.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)
    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. Wrote {OUT_DIR / 'all_runs_raw.json'}", flush=True)


if __name__ == "__main__":
    main()
