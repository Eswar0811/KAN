"""Step-1 integrity Check 1: is E1 ("B-spline dominates Chebyshev on
accuracy," `results/phase5_surrogate_comparison/report.md`) a budget
artifact, the same confound C4/C8/C9 already found for the naive/matched
grid-resolution claim (`docs/PHASE_F1_1B_FINAL_REPORT.md`)?

Phase 5 measured bspline(G=20) vs chebyshev(G=12) at a SINGLE budget (1500
Adam steps, picked because `results/bspline_budget_extension/` validated it
as "converged" for a SCALING-EXPONENT claim on bspline alone -- that
validation says nothing about whether 1500 steps is also enough for a
FAIR head-to-head accuracy comparison against a different basis family).
This script re-runs that same head-to-head across the F1.1b budget ladder
[300,600,900,1200,1500,2000] Adam steps (checkpointed within one continuous
run per seed, per family -- no retraining from scratch per rung, matching
`scripts/run_f1_1b_optimization_budget.py`'s own convention) to see whether
B-spline's edge holds, shrinks, or reverses as budget increases.

Locked (identical to Phase 5): reference instance
(`configs/reference/chebykan_reference.yaml`, ischemic/blocked instance via
`run_basis_family_sweep.load_reference_config`/`select_run`), architecture
(`hidden_dims=(32,32)`, `init_scheme=small`, `output_bound=(1.2,-0.1)`),
bspline G=20, chebyshev G=12 (Phase 5's own "best Chebyshev degree"), LR
1e-3 Adam, `grad_clip=5.0`, divergence criteria (multiple=50, warmup=20),
Adam-only (no L-BFGS, matching `configs/reference/chebykan_reference.yaml`'s
`n_lbfgs_steps: 0` and Phase 5's own methodology).

Independent variable: training budget only.

Documented scope reduction: none needed on seeds (kept at Phase 5's own 6
seeds, [0..5]) -- both families are 0/6 diverged at 1500 steps per Phase
5's own report, so no stability-driven seed loss is expected; this keeps
the comparison on identical footing to the claim under test.

Pre-registered acceptance criterion (this script's whole point): at EACH
budget rung, compute the same paired comparison Phase 5 used
(`compare_predictions_paired`, by-seed pairing) between bspline(G=20) and
chebyshev(G=12).
  - EDGE SURVIVES if, at budget=2000 (the ladder's top rung): mean_diff
    (chebyshev - bspline) remains positive (chebyshev still worse) with
    Cohen's d > 1.0 (still a large effect, looser than Phase 5's own
    d=3.642) -- report as real, paper-citable evidence.
  - EDGE WASHES OUT if, by budget=2000: the paired t-test's raw p-value
    exceeds 0.05, OR the mean_diff sign flips (chebyshev catches up or
    overtakes) -- rewrite E1 to a footnote per this project's own Step-13
    template, mirroring exactly how C4/C8 were rewritten.
  - Report the full per-budget trend either way -- a monotonically
    shrinking-but-still-significant gap is a different, weaker claim than
    a flat, stable gap, and both differ from a reversal.

Usage:
    python scripts/run_e1_budget_robustness.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import gc
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_basis_family_sweep import load_reference_config
from src.diagnostics.basis_probe import _global_grad_norm, build_generic_kan
from src.diagnostics.cardiac_metrics import activation_time_map
from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.evaluation.edgar_report import compare_predictions_paired
from src.models.losses import LossWeights, total_loss
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import CollocationSampler, Domain

OUT_ROOT = REPO_ROOT / "results" / "e1_budget_robustness"
DIRS = {name: OUT_ROOT / name for name in ["figures", "tables", "logs"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4, 5]  # matches Phase 5's own seed count -- identical footing
CHECKPOINT_STEPS = [300, 600, 900, 1200, 1500, 2000]  # matches F1.1b's ladder
HIDDEN_DIMS = (32, 32)
INIT_SCHEME = "small"
OUTPUT_BOUND = (1.2, -0.1)
LR = 1e-3
GRAD_CLIP = 5.0
DIVERGENCE_MULTIPLE = 50.0
DIVERGENCE_WARMUP = 20
FAMILIES = [("bspline", 20), ("chebyshev", 12)]  # the exact pair Phase 5's "chebyshev_vs_bspline" test compares
N_INTERIOR, N_IC, N_BC, N_DATA = 512, 64, 64, 128  # matches Phase 5's train_generic defaults


def predict_full_field(model, ref, frame_stride=10):
    t_ref, dx = ref["t"], ref["dx"]
    n_frames, ny, nx = ref["V"].shape
    frame_idx = np.arange(0, n_frames, frame_stride)
    t_used = t_ref[frame_idx]
    xs = (np.arange(nx) * dx).astype(np.float32)
    ys = (np.arange(ny) * dx).astype(np.float32)
    X, Y = np.meshgrid(xs, ys)
    x_flat = torch.as_tensor(X.reshape(-1, 1), dtype=torch.float32)
    y_flat = torch.as_tensor(Y.reshape(-1, 1), dtype=torch.float32)
    V_pred = np.empty((len(frame_idx), ny, nx), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i, fi in enumerate(frame_idx):
            t_flat = torch.full_like(x_flat, float(t_ref[fi]))
            out = model(x_flat, y_flat, t_flat)
            V_pred[i] = out[:, 0].cpu().numpy().reshape(ny, nx)
    model.train()
    return V_pred, t_used


def evaluate_checkpoint(model, ref, domain, params, stim, seed) -> dict:
    V_pred, t_used = predict_full_field(model, ref, frame_stride=10)
    frame_idx = np.arange(0, ref["V"].shape[0], 10)
    rel_l2_V = float(np.linalg.norm(V_pred - ref["V"][frame_idx]) / (np.linalg.norm(ref["V"][frame_idx]) + 1e-8))
    points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=100, t_fixed=0.5 * domain.T, seed=seed)
    corr_result = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device="cpu")
    cert = certificate(corr_result["ell_c"], ref["D"], params.k)
    return dict(rel_l2_V=rel_l2_V, ell_c=float(corr_result["ell_c"]), front_width=cert["front_width"], certificate_ratio=cert["ratio"])


NAN_EVAL = dict(rel_l2_V=float("nan"), ell_c=float("nan"), front_width=float("nan"), certificate_ratio=float("nan"))


def run_checkpointed(family: str, G: int, seed: int, ref: dict, domain: Domain, params, stim) -> list[dict]:
    name = f"{family}_G{G}_seed{seed}"
    cache_path = DIRS["logs"] / f"{name}.json"
    if cache_path.exists():
        print(f"  [{name}] CACHED", flush=True)
        return json.loads(cache_path.read_text())

    torch.manual_seed(seed)
    model = build_generic_kan(family, HIDDEN_DIMS, G, domain, INIT_SCHEME, OUTPUT_BOUND, seed=seed)
    model.to("cpu")
    weights = LossWeights()
    sampler = CollocationSampler(domain, ref["D"], ref["dx"], device="cpu", seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    running_min_loss = float("inf")
    divergence_step = None
    train_loss = float("nan")
    n_max = max(CHECKPOINT_STEPS)
    results = []
    t0 = time.time()

    for step_idx in range(n_max):
        batch = sampler.sample_batch(N_INTERIOR, N_IC, N_BC, N_DATA, data_ref=ref)
        optimizer.zero_grad()
        losses = total_loss(model, batch, params, stim, domain.Lx, weights)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        train_loss = float(losses["total"].detach())
        del losses
        gc.collect()

        if np.isfinite(train_loss):
            running_min_loss = min(running_min_loss, train_loss)
        if step_idx >= DIVERGENCE_WARMUP and (not np.isfinite(train_loss) or train_loss > DIVERGENCE_MULTIPLE * max(running_min_loss, 1e-12)):
            divergence_step = step_idx
            break

        if (step_idx + 1) in CHECKPOINT_STEPS:
            ev = evaluate_checkpoint(model, ref, domain, params, stim, seed)
            row = dict(family=family, G=G, seed=seed, budget=step_idx + 1, diverged=False, train_loss=train_loss, **ev)
            results.append(row)
            print(f"  [{name}] budget={step_idx + 1} train_loss={train_loss:.4e} rel_l2_V={ev['rel_l2_V']:.4f} "
                  f"({time.time() - t0:.1f}s elapsed)", flush=True)

    if divergence_step is not None:
        print(f"  [{name}] DIVERGED at step {divergence_step} -- filling remaining checkpoints", flush=True)
        for cs in CHECKPOINT_STEPS:
            if cs > (results[-1]["budget"] if results else 0):
                results.append(dict(family=family, G=G, seed=seed, budget=cs, diverged=True, train_loss=train_loss, **NAN_EVAL))

    with open(cache_path, "w") as fp:
        json.dump(results, fp, indent=2, default=str)
    del model
    gc.collect()
    return results


def main() -> None:
    t_start = time.time()
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})
    print(f"Reference: {data_dir}, domain Lx={domain.Lx:.2f} T={domain.T:.2f}", flush=True)
    print(f"SEEDS={SEEDS}, checkpoints={CHECKPOINT_STEPS}, families={FAMILIES}", flush=True)

    all_rows = []
    for family, G in FAMILIES:
        for seed in SEEDS:
            all_rows.extend(run_checkpointed(family, G, seed, ref, domain, params, stim))

    with open(OUT_ROOT / "all_checkpoints_raw.json", "w") as f:
        json.dump(all_rows, f, indent=2, default=str)

    make_report(all_rows)
    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min.", flush=True)


def make_report(all_rows: list[dict]) -> None:
    lines = ["# Check 1: E1 (B-spline vs Chebyshev accuracy) budget-robustness\n",
              f"SEEDS={SEEDS}, checkpoints={CHECKPOINT_STEPS}, families={FAMILIES} "
              "(bspline G=20, chebyshev G=12 -- the exact pair Phase 5's `chebyshev_vs_bspline` test compares).\n"]

    lines.append("\n## Per-budget paired comparison (chebyshev G=12 vs bspline G=20, by-seed pairing)\n")
    lines.append("| budget | bspline rel_L2 mean | chebyshev rel_L2 mean | mean diff (cheb-bspline) | t p (raw) | Cohen's d | edge direction |")
    lines.append("|---|---|---|---|---|---|---|")

    edge_survives_at_2000 = None
    for budget in CHECKPOINT_STEPS:
        bspline_by_seed = {r["seed"]: r["rel_l2_V"] for r in all_rows if r["family"] == "bspline" and r["budget"] == budget}
        cheb_by_seed = {r["seed"]: r["rel_l2_V"] for r in all_rows if r["family"] == "chebyshev" and r["budget"] == budget}
        bspline_arr = np.array([bspline_by_seed.get(s, np.nan) for s in SEEDS])
        cheb_arr = np.array([cheb_by_seed.get(s, np.nan) for s in SEEDS])
        res = compare_predictions_paired(cheb_arr, bspline_arr, f"chebyshev_budget{budget}", f"bspline_budget{budget}", "rel_l2_V")
        direction = "chebyshev worse (bspline edge holds)" if (res["mean_diff"] or 0) > 0 else "chebyshev catches up/overtakes"
        d_str = f"{res['cohens_d']:.3f}" if res["cohens_d"] is not None else "n/a"
        p_str = f"{res['t_pvalue']:.4g}" if res["t_pvalue"] is not None else "n/a"
        lines.append(f"| {budget} | {np.nanmean(bspline_arr):.4f} | {np.nanmean(cheb_arr):.4f} | "
                      f"{res['mean_diff']:.4f} | {p_str} | {d_str} | {direction} |")
        if budget == 2000:
            edge_survives_at_2000 = (res["mean_diff"] or 0) > 0 and res["t_pvalue"] is not None and res["t_pvalue"] < 0.05 and (res["cohens_d"] or 0) > 1.0

    lines.append(f"\n## Verdict (pre-registered gate)\n")
    if edge_survives_at_2000:
        lines.append("**EDGE SURVIVES** at budget=2000: mean_diff positive, p<0.05, Cohen's d>1.0. "
                      "E1 stands as real, citable evidence -- not a budget artifact.\n")
    else:
        lines.append("**EDGE DOES NOT CLEAR THE PRE-REGISTERED BAR** at budget=2000 (mean_diff<=0, p>=0.05, or d<=1.0). "
                      "Per the pre-registered criterion, rewrite E1 to a footnote -- report the per-budget trend above "
                      "honestly (this is what the numbers show, not a failure of this check) rather than citing the "
                      "original single-budget (1500-step) comparison as durable evidence.\n")

    fig, ax = plt.subplots(figsize=(7, 5))
    for family, G in FAMILIES:
        means, stds = [], []
        for budget in CHECKPOINT_STEPS:
            vals = [r["rel_l2_V"] for r in all_rows if r["family"] == family and r["budget"] == budget and np.isfinite(r["rel_l2_V"])]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if vals else np.nan)
        ax.errorbar(CHECKPOINT_STEPS, means, yerr=stds, marker="o", capsize=3, label=f"{family} (G={G})")
    ax.set_xlabel("Adam step (budget)")
    ax.set_ylabel("relative L2 (V), mean +/- std over seeds")
    ax.set_title("Check 1: bspline vs chebyshev accuracy across training budget")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIRS["figures"] / "rel_l2_vs_budget.png", dpi=150)
    plt.close(fig)

    (OUT_ROOT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_ROOT / 'report.md'}")


if __name__ == "__main__":
    main()
