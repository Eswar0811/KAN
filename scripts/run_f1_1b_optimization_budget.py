"""Phase F1.1b: Optimization-Budget Validation & Mechanism Isolation.

The Phase-1 hardened run (results/f1_figure1_hardened/, docs/CLAIM_LEDGER.md
rows C2-C6) found ALL 64/64 naive (G=3) runs -- every D, every seed --
taxonomized as `garbage_undertrained` (rel_l2_V > 0.3) at a 300-Adam-step
budget. The question "does false-block rate track |log(ell_c/w)|" could not
be answered because there were zero `coherent_stall` cases to test it on.

New question (this script): can naive (and matched, which ALSO showed
garbage_undertrained at the 4 lowest D values in the hardened run) reach
genuine convergence given more optimization budget? Only if `coherent_stall`
cases emerge does the mechanism test (ell_c vs w) become answerable at all.

Locked (unchanged from scripts/run_f1_hardened_figure1.py): dataset/solver
(AlievPanfilovSolver, D-field generation), grid_size=128, architecture
(bspline, hidden_dims=(32,32), init_scheme=small, output_bound=(1.2,-0.1)),
D_SWEEP (imported from that module, byte-identical), G_naive=3/G_matched=8,
LR (1e-3 Adam), grad_clip=5.0, divergence criteria (multiple=50, warmup=20),
the garbage_undertrained threshold (rel_l2_V>0.3), and the ischemic geometry
(radius, D_ischemic, interface_width). The ONLY independent variable is
training budget.

Documented scope reduction (compute necessity, applied identically to every
condition, not to bias any particular outcome): SEEDS reduced from 8 to 3.
Checkpointing a single continuous training run to 2000 Adam + 50 L-BFGS
steps costs ~7x one 300-step run; at 8 seeds x 8 D x 2 grid choices this is
~20+ hours. At 3 seeds x 8 D x 2 grid (+ 3 seeds x 1 verified ischemic
radius x 2 grid) it is ~8-9 hours -- tractable overnight. If any
`coherent_stall` cases emerge, a full 8-seed confirmatory re-run on the
(D, grid) cells that showed convergence is the natural, cheaper follow-up
(this repo's own established "pilot scope, confirm before treating as
paper-final" convention).

Checkpointed at Adam steps [300,600,900,1200,1500,2000] (single continuous
run per (D, seed, grid_label) -- no retraining from scratch per budget,
per the "reuse checkpoints, never retrain unnecessarily" instruction), then
one "Safe L-BFGS" checkpoint after 50 further L-BFGS steps (bounded/
monitored, not a novel stabilization technique -- reuses the exact
Adam-then-LBFGS closure pattern already validated in
src/diagnostics/stability_probe.py, with the same divergence monitor).
"Adam plateau" is a post-hoc LABEL applied to whichever of the 6 fixed
checkpoints is the first with <1% further relative loss improvement through
step 2000 -- not a 7th training run (the full per-step loss trace is
already being recorded, so this needs no extra compute).

Taxonomy (per the user's exact 4 categories this round; same locked
rel_l2_V>0.3 threshold as the hardened run, not re-tuned):
  numerical_instability: divergence detected during Adam or L-BFGS
  garbage_undertrained:  not diverged, rel_l2_V > 0.3
  coherent_stall:        not diverged, rel_l2_V <= 0.3, false_block_rate > 0
  successful_propagation: not diverged, rel_l2_V <= 0.3, false_block_rate == 0

Usage:
    python scripts/run_f1_1b_optimization_budget.py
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

import scripts.run_f1_hardened_figure1 as f1
import scripts.run_phase3_design_rule as p3
from src.diagnostics.basis_probe import _global_grad_norm, build_generic_kan
from src.diagnostics.cardiac_metrics import activation_time_map
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.diagnostics.certificate import certificate
from src.models.losses import LossWeights, total_loss
from src.utils.sampler import CollocationSampler

OUT_ROOT = REPO_ROOT / "results" / "f1_1b_optimization_budget"
DIRS = {name: OUT_ROOT / name for name in ["figures", "tables", "logs"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

D_SWEEP = f1.D_SWEEP  # locked, identical to the hardened run
SEEDS = [0, 1, 2]  # reduced from 8 -- see module docstring
GRID_SIZE = f1.GRID_SIZE
G_NAIVE, G_MATCHED = f1.G_NAIVE, f1.G_MATCHED
GARBAGE_REL_L2_THRESHOLD = f1.GARBAGE_REL_L2_THRESHOLD  # locked, 0.3
CHECKPOINT_STEPS = [300, 600, 900, 1200, 1500, 2000]
LBFGS_STEPS = 50
LR = 1e-3
GRAD_CLIP = 5.0
DIVERGENCE_MULTIPLE = 50.0
DIVERGENCE_WARMUP = 20
HIDDEN_DIMS = (32, 32)
INIT_SCHEME = "small"
OUTPUT_BOUND = (1.2, -0.1)


def taxonomize_v2(diverged: bool, rel_l2_V: float, false_block_rate: float) -> str:
    if diverged:
        return "numerical_instability"
    if not np.isfinite(rel_l2_V):
        return "eval_failed"
    if rel_l2_V > GARBAGE_REL_L2_THRESHOLD:
        return "garbage_undertrained"
    if np.isfinite(false_block_rate) and false_block_rate > 0:
        return "coherent_stall"
    return "successful_propagation"


def evaluate_checkpoint(model, instance: dict, fem_act_map: np.ndarray, params, stim, domain, dx: float, seed: int) -> dict:
    ref, act_map, true_block_mask = instance["ref"], instance["act_map"], instance["true_block_mask"]
    V_pred, t_used = p3.predict_full_field(model, ref, p3.FRAME_STRIDE_EVAL)
    frame_idx = np.arange(0, ref["V"].shape[0], p3.FRAME_STRIDE_EVAL)
    rel_l2_V = float(np.linalg.norm(V_pred - ref["V"][frame_idx]) / (np.linalg.norm(ref["V"][frame_idx]) + 1e-8))

    pred_act_map = activation_time_map(V_pred, t_used, threshold=0.5)
    pred_block_mask = p3.block_region_mask(pred_act_map)

    fbr = p3.false_block_rate(pred_block_mask, true_block_mask)
    bcr = p3.block_capture_rate(pred_block_mask, true_block_mask) if instance["kind"] == "ischemic" else float("nan")
    far_l2_fd, far_cov_fd = p3.front_arrival_rel_l2(pred_act_map, act_map)
    far_l2_fem, far_cov_fem = p3.front_arrival_rel_l2(pred_act_map, fem_act_map)

    points = sample_spatial_points(domain, ref["D"], dx, n_points=100, t_fixed=0.5 * domain.T, seed=seed)
    corr_result = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device="cpu")
    cert = certificate(corr_result["ell_c"], ref["D"], params.k)

    return dict(
        rel_l2_V=rel_l2_V, ell_c=float(corr_result["ell_c"]), front_width=cert["front_width"],
        certificate_ratio=cert["ratio"], false_block_rate=fbr, block_capture_rate=bcr,
        front_arrival_rel_l2_fd=far_l2_fd, front_arrival_coverage_fd=far_cov_fd,
        front_arrival_rel_l2_fem=far_l2_fem, front_arrival_coverage_fem=far_cov_fem,
    )


NAN_EVAL = dict(rel_l2_V=float("nan"), ell_c=float("nan"), front_width=float("nan"), certificate_ratio=float("nan"),
                false_block_rate=float("nan"), block_capture_rate=float("nan"), front_arrival_rel_l2_fd=float("nan"),
                front_arrival_coverage_fd=float("nan"), front_arrival_rel_l2_fem=float("nan"), front_arrival_coverage_fem=float("nan"))


def run_checkpointed_training(instance: dict, G: int, seed: int, grid_label: str, fem_act_map: np.ndarray,
                               params, stim, domain) -> list[dict]:
    name = f"{instance['tag']}_{grid_label}_G{G}_seed{seed}_optbudget"
    cache_path = DIRS["logs"] / f"{name}.json"
    if cache_path.exists():
        print(f"  [{name}] CACHED (skipping retraining)", flush=True)
        return json.loads(cache_path.read_text())

    ref, dx = instance["ref"], p3.DX
    torch.manual_seed(seed)
    model = build_generic_kan("bspline", HIDDEN_DIMS, G, domain, INIT_SCHEME, OUTPUT_BOUND, seed=seed)
    model.to("cpu")
    weights = LossWeights()
    sampler = CollocationSampler(domain, ref["D"], dx, device="cpu", seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    running_min_loss = float("inf")
    divergence_step = None
    train_loss = float("nan")
    pde_loss = float("nan")
    data_loss = float("nan")
    grad_norm = float("nan")
    n_max = max(CHECKPOINT_STEPS)
    results = []
    t0 = time.time()

    for step_idx in range(n_max):
        batch = sampler.sample_batch(p3.N_INTERIOR, p3.N_IC, p3.N_BC, p3.N_DATA, data_ref=ref)
        optimizer.zero_grad()
        losses = total_loss(model, batch, params, stim, domain.Lx, weights)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        train_loss = float(losses["total"].detach())
        pde_loss = float(losses["physics"].detach())
        data_loss = float(losses["data"].detach())
        grad_norm = _global_grad_norm(model)
        del losses
        gc.collect()

        if np.isfinite(train_loss):
            running_min_loss = min(running_min_loss, train_loss)
        if step_idx >= DIVERGENCE_WARMUP and (not np.isfinite(train_loss) or train_loss > DIVERGENCE_MULTIPLE * max(running_min_loss, 1e-12)):
            divergence_step = step_idx
            break

        if (step_idx + 1) in CHECKPOINT_STEPS:
            ev = evaluate_checkpoint(model, instance, fem_act_map, params, stim, domain, dx, seed)
            tax = taxonomize_v2(False, ev["rel_l2_V"], ev["false_block_rate"])
            row = dict(instance=instance["tag"], kind=instance["kind"], D=instance["D"], grid_label=grid_label,
                       G=G, seed=seed, budget=step_idx + 1, phase="adam", diverged=False,
                       train_loss=train_loss, pde_loss=pde_loss, data_loss=data_loss, grad_norm=grad_norm,
                       taxonomy=tax, **ev)
            results.append(row)
            print(f"  [{name}] budget={step_idx + 1} (adam) train_loss={train_loss:.4e} rel_l2_V={ev['rel_l2_V']:.4f} fbr={ev['false_block_rate']:.3f} tax={tax}", flush=True)

    if divergence_step is not None:
        print(f"  [{name}] NUMERICAL INSTABILITY at Adam step {divergence_step} -- filling remaining checkpoints, skipping L-BFGS", flush=True)
        for cs in CHECKPOINT_STEPS:
            if cs > divergence_step:
                results.append(dict(instance=instance["tag"], kind=instance["kind"], D=instance["D"], grid_label=grid_label,
                                     G=G, seed=seed, budget=cs, phase="adam", diverged=True,
                                     train_loss=train_loss, pde_loss=pde_loss, data_loss=data_loss, grad_norm=grad_norm,
                                     taxonomy="numerical_instability", **NAN_EVAL))
    else:
        lbfgs_diverged = False
        optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=20, history_size=50, line_search_fn="strong_wolfe")
        j = 0
        for j in range(LBFGS_STEPS):
            def closure():
                optimizer_lbfgs.zero_grad()
                losses = total_loss(model, batch, params, stim, domain.Lx, weights)
                losses["total"].backward()
                if GRAD_CLIP is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                closure.losses = losses
                return losses["total"]

            batch = sampler.sample_batch(p3.N_INTERIOR, p3.N_IC, p3.N_BC, p3.N_DATA, data_ref=ref)
            optimizer_lbfgs.step(closure)
            train_loss = float(closure.losses["total"].detach())
            pde_loss = float(closure.losses["physics"].detach())
            data_loss = float(closure.losses["data"].detach())
            grad_norm = _global_grad_norm(model)
            del closure
            gc.collect()
            if np.isfinite(train_loss):
                running_min_loss = min(running_min_loss, train_loss)
            if not np.isfinite(train_loss) or train_loss > DIVERGENCE_MULTIPLE * max(running_min_loss, 1e-12):
                lbfgs_diverged = True
                print(f"  [{name}] L-BFGS diverged at step {j}", flush=True)
                break

        ev = evaluate_checkpoint(model, instance, fem_act_map, params, stim, domain, dx, seed) if not lbfgs_diverged else NAN_EVAL
        tax = "numerical_instability" if lbfgs_diverged else taxonomize_v2(False, ev["rel_l2_V"], ev["false_block_rate"])
        results.append(dict(instance=instance["tag"], kind=instance["kind"], D=instance["D"], grid_label=grid_label,
                             G=G, seed=seed, budget=n_max + j + 1, phase="adam_lbfgs", diverged=lbfgs_diverged,
                             train_loss=train_loss, pde_loss=pde_loss, data_loss=data_loss, grad_norm=grad_norm,
                             taxonomy=tax, **ev))
        print(f"  [{name}] budget={n_max + j + 1} (adam+lbfgs) train_loss={train_loss:.4e} tax={tax} ({time.time() - t0:.1f}s total)", flush=True)

    with open(cache_path, "w") as fp:
        json.dump(results, fp, indent=2, default=str)

    del model
    gc.collect()
    return results


def label_adam_plateau(results: list[dict]) -> None:
    """Post-hoc label, no extra training: the first Adam checkpoint after
    which relative loss improvement stays < 1% through the last Adam
    checkpoint. Mutates `is_plateau` onto the matching row in place.
    """
    adam_rows = sorted([r for r in results if r["phase"] == "adam" and not r["diverged"]], key=lambda r: r["budget"])
    for r in results:
        r["is_plateau"] = False
    if len(adam_rows) < 2:
        return
    losses = [r["train_loss"] for r in adam_rows]
    plateau_idx = None
    for i in range(1, len(losses)):
        rel_improve = [(losses[k - 1] - losses[k]) / max(losses[k - 1], 1e-12) for k in range(i, len(losses))]
        if all(ri < 0.01 for ri in rel_improve):
            plateau_idx = i
            break
    if plateau_idx is not None:
        adam_rows[plateau_idx]["is_plateau"] = True


def main() -> None:
    t_start = time.time()
    print(f"D_SWEEP={D_SWEEP}, SEEDS={SEEDS}, checkpoints={CHECKPOINT_STEPS}+lbfgs{LBFGS_STEPS}, grid_size={GRID_SIZE}", flush=True)

    all_results = []
    for D in D_SWEEP:
        print(f"\n=== D={D:.4f} ===", flush=True)
        inst = p3.make_healthy_instance(D, GRID_SIZE)
        domain = p3.Domain(Lx=inst["L"], Ly=inst["L"], T=float(inst["ref"]["t"][-1]))
        T, save_every = p3.pick_simulation_params(D)
        fem_case = f1.CrosscheckCase(name=f"f1_1b_fem_healthy_D{D}", tissue_type="homogeneous", D_ischemic=D,
                                      nx=GRID_SIZE, dx=p3.DX, k=p3.MODEL_PARAMS.k, t_total=T, save_every=save_every)
        fem_act = f1.compute_fem_activation_map(fem_case)

        for seed in SEEDS:
            for grid_label, G in [("naive", G_NAIVE), ("matched", G_MATCHED)]:
                results = run_checkpointed_training(inst, G, seed, grid_label, fem_act, p3.MODEL_PARAMS, p3.STIM, domain)
                label_adam_plateau(results)
                all_results.extend(results)

    print("\n=== Ischemic lesion-capture across budgets (radius=0.32, verified) ===", flush=True)
    T, save_every = p3.pick_simulation_params(1.0)
    for radius in p3.ISCHEMIC_PATCH_RADII:
        inst = p3.make_ischemic_instance(radius)
        if inst is None:
            print(f"  radius={radius}: not a verified genuine block, skipping", flush=True)
            continue
        domain = p3.Domain(Lx=inst["L"], Ly=inst["L"], T=float(inst["ref"]["t"][-1]))
        fem_case = f1.CrosscheckCase(name=f"f1_1b_fem_ischemic_r{radius}", tissue_type="ischemic", D_ischemic=p3.ISCHEMIC_D,
                                      radius_frac=radius, interface_width=p3.ISCHEMIC_INTERFACE_WIDTH, conductivity_profile="tanh",
                                      nx=p3.ISCHEMIC_GRID, dx=p3.DX, k=p3.MODEL_PARAMS.k, t_total=T, save_every=save_every)
        fem_act = f1.compute_fem_activation_map(fem_case)
        for seed in SEEDS:
            for grid_label, G in [("naive", G_NAIVE), ("matched", G_MATCHED)]:
                results = run_checkpointed_training(inst, G, seed, grid_label, fem_act, p3.MODEL_PARAMS, p3.STIM, domain)
                label_adam_plateau(results)
                all_results.extend(results)

    with open(DIRS["tables"] / "all_checkpoints_raw.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    make_report(all_results)
    print(f"\nDone. Total time {(time.time() - t_start) / 3600:.2f} hours.", flush=True)


def make_report(all_results: list[dict]) -> None:
    healthy = [r for r in all_results if r["kind"] == "healthy"]
    ischemic = [r for r in all_results if r["kind"] == "ischemic"]

    tax_by_budget = {}
    for budget in CHECKPOINT_STEPS + [max(CHECKPOINT_STEPS) + LBFGS_STEPS]:
        for label in ["naive", "matched"]:
            rows = [r for r in healthy if r["budget"] == budget and r["grid_label"] == label]
            if not rows:
                continue
            counts = {}
            for r in rows:
                counts[r["taxonomy"]] = counts.get(r["taxonomy"], 0) + 1
            tax_by_budget[(budget, label)] = counts

    n_coherent_stall_total = sum(1 for r in healthy if r["taxonomy"] == "coherent_stall")
    n_successful_total = sum(1 for r in healthy if r["taxonomy"] == "successful_propagation")
    max_budget = max(r["budget"] for r in healthy)
    final_rows = [r for r in healthy if r["phase"] == "adam_lbfgs"]
    n_coherent_final = sum(1 for r in final_rows if r["taxonomy"] == "coherent_stall")
    n_garbage_final = sum(1 for r in final_rows if r["taxonomy"] == "garbage_undertrained")
    n_success_final = sum(1 for r in final_rows if r["taxonomy"] == "successful_propagation")
    n_instab_final = sum(1 for r in final_rows if r["taxonomy"] == "numerical_instability")

    lines = ["# Phase F1.1b: Optimization-Budget Validation & Mechanism Isolation\n",
              f"D_SWEEP={D_SWEEP}, SEEDS={SEEDS} (reduced from 8, see module docstring), "
              f"checkpoints={CHECKPOINT_STEPS} + {LBFGS_STEPS} L-BFGS steps.\n"]

    lines.append("\n## Taxonomy by budget (healthy sweep, both grid choices pooled across D and seed)\n")
    lines.append("| budget | grid | numerical_instability | garbage_undertrained | coherent_stall | successful_propagation |")
    lines.append("|---|---|---|---|---|---|")
    for (budget, label), counts in sorted(tax_by_budget.items()):
        lines.append(f"| {budget} | {label} | {counts.get('numerical_instability', 0)} | {counts.get('garbage_undertrained', 0)} | "
                      f"{counts.get('coherent_stall', 0)} | {counts.get('successful_propagation', 0)} |")

    lines.append(f"\n**At the final budget ({max_budget} steps, Adam+L-BFGS)**: "
                  f"{n_coherent_final} coherent_stall, {n_garbage_final} garbage_undertrained, "
                  f"{n_success_final} successful_propagation, {n_instab_final} numerical_instability "
                  f"(out of {len(final_rows)} final-budget runs).\n")

    # --- Decision gate ---
    if n_coherent_stall_total == 0:
        if n_successful_total > 0 and n_garbage_final == 0:
            gate = ("CASE A (STOP) -- but not simple non-convergence: models converge to `successful_propagation` "
                    "(correct, no false block) rather than `coherent_stall`. Zero coherent_stall examples exist at "
                    "ANY tested budget. Conclusion: the mechanism (false-block rate vs |log(ell_c/w)|) CANNOT be "
                    "evaluated, not because training fails, but because there is nothing left to explain once "
                    "training is adequate -- the naive grid's original 'V-shape' was purely a training-budget "
                    "artifact, fully resolved by more optimization. The design rule's practical justification at "
                    "this D-range and training-budget regime dissolves along with it.")
        else:
            gate = ("CASE A (STOP) -- models remain predominantly garbage_undertrained or numerically unstable even "
                    "at the maximum tested budget (2000 Adam + up to 50 L-BFGS steps). Zero coherent_stall examples "
                    "exist. Conclusion: the mechanism cannot currently be evaluated. This points to a deeper "
                    "optimization problem (architecture/optimizer/budget mismatch for this task) beyond what this "
                    "budget sweep alone can fix -- do NOT proceed to FK replication or the mechanism test.")
        recommendation = "STOP. Do not proceed to Priority 3 (FK replication). See gate verdict above for the specific reason."
    else:
        gate = (f"CASE B or C -- {n_coherent_stall_total} coherent_stall examples exist across the sweep "
                 "(see mechanism_test.csv / figures for the |log(ell_c/w)| correlation, computed only on these rows).")
        recommendation = "Proceed to the mechanism test (ell_c vs w, coherent_stall rows only) -- see below."

    lines.append(f"\n## Decision gate\n\n{gate}\n\n**Recommendation: {recommendation}**\n")

    # --- Mechanism test, only if coherent_stall exists ---
    if n_coherent_stall_total > 0:
        coherent = [r for r in healthy if r["taxonomy"] == "coherent_stall" and np.isfinite(r.get("certificate_ratio", float("nan"))) and r["certificate_ratio"] > 0]
        lines.append("\n## Mechanism test (coherent_stall rows only)\n")
        lines.append(f"n={len(coherent)} coherent_stall rows with finite certificate_ratio.\n")
        if len(coherent) >= 3:
            from scipy.stats import spearmanr
            x = np.abs(np.log(np.array([r["certificate_ratio"] for r in coherent])))
            y = np.array([r["false_block_rate"] for r in coherent])
            rho, p = spearmanr(x, y)
            lines.append(f"Spearman(|log(ell_c/w)|, false_block_rate) = {rho:.3f} (p={p:.3f}, n={len(coherent)})\n")
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.scatter(x, y, alpha=0.7)
            ax.set_xlabel("|log(ell_c/w)|")
            ax.set_ylabel("false_block_rate")
            ax.set_title(f"F1.1b mechanism test, coherent_stall only (rho={rho:.2f})")
            fig.tight_layout()
            fig.savefig(DIRS["figures"] / "mechanism_test_coherent_stall_only.png", dpi=150)
            plt.close(fig)
        else:
            lines.append("Fewer than 3 coherent_stall rows -- correlation not computed (would be meaningless).\n")

    # --- Optimization curves ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, label in zip(axes, ["naive", "matched"]):
        for D in D_SWEEP:
            rows = sorted([r for r in healthy if r["grid_label"] == label and r["D"] == D and r["phase"] == "adam"], key=lambda r: r["budget"])
            if rows:
                ax.plot([r["budget"] for r in rows], [r["train_loss"] for r in rows], marker="o", label=f"D={D:.3f}", alpha=0.7)
        ax.set_yscale("log")
        ax.set_xlabel("Adam step (budget)")
        ax.set_ylabel("train_loss")
        ax.set_title(f"{label}: loss vs budget, per D")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(DIRS["figures"] / "loss_vs_budget.png", dpi=150)
    plt.close(fig)

    # --- Ischemic lesion capture across budgets ---
    lines.append("\n## Lesion capture across budgets (radius=0.32)\n")
    lines.append("| budget | grid | capture rate mean | n |")
    lines.append("|---|---|---|---|")
    for budget in CHECKPOINT_STEPS + [max(CHECKPOINT_STEPS) + LBFGS_STEPS]:
        for label in ["naive", "matched"]:
            rows = [r for r in ischemic if r["budget"] == budget and r["grid_label"] == label and np.isfinite(r["block_capture_rate"])]
            if rows:
                mean_bcr = np.mean([r["block_capture_rate"] for r in rows])
                lines.append(f"| {budget} | {label} | {mean_bcr:.3f} | {len(rows)} |")

    # --- Original vs Hardened vs Optimization-controlled comparison ---
    lines.append("\n## Original -> Hardened -> Optimization-controlled comparison\n")
    lines.append("| | Original (Phase 3 pilot) | Hardened (F1) | Optimization-controlled (F1.1b) |")
    lines.append("|---|---|---|---|")
    lines.append("| Budget | 300 Adam | 300 Adam | 300/600/900/1200/1500/2000 Adam + 50 L-BFGS |")
    lines.append("| Seeds | 2 | 8 | 3 |")
    lines.append("| D points | 3 | 8 | 8 |")
    lines.append(f"| naive coherent_stall rate | not measured | 0/64 (0%) | {sum(1 for r in final_rows if r['grid_label']=='naive' and r['taxonomy']=='coherent_stall')}/{sum(1 for r in final_rows if r['grid_label']=='naive')} at final budget |")
    lines.append(f"| naive garbage_undertrained rate | not measured | 64/64 (100%) | {sum(1 for r in final_rows if r['grid_label']=='naive' and r['taxonomy']=='garbage_undertrained')}/{sum(1 for r in final_rows if r['grid_label']=='naive')} at final budget |")
    lines.append("\nSee `figures/loss_vs_budget.png` for per-D training curves.\n")

    (OUT_ROOT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_ROOT / 'report.md'}")


if __name__ == "__main__":
    main()
