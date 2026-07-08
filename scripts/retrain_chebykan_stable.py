"""Stage 10C, Part 5: retrain ChebyKAN (degree 8) with the stability fixes
identified in nan_report.md, producing a fully finite checkpoint.

Identical to configs/train_chebykan_pinn.yaml / train_pinn.py in every way
that matters for reproducibility -- same dataset instance (same `select_run`
call), same seed, same sampler, same loss (`src/models/losses.py`,
unmodified), same architecture and hyperparameters (hidden_dims=[32,32],
degree=8), same optimizer schedule (3000 Adam steps then 150 L-BFGS steps,
same lr/history_size/line_search_fn) -- except for the stability
improvements below, each traceable to a specific finding in nan_report.md /
results/stability_report.md:

1. **Coefficient initialization** (Adam phase, applied once before training):
   ChebyKANLayer's default init std, divided by 5 -- results/stability_report.md's
   `init_scheme=small` was the only single-factor initialization change that
   stayed stable in the prior short-horizon investigation. Applied by
   re-initializing `coeffs` in place after construction (matching
   src/diagnostics/stability_probe.py's own `apply_init_scheme` pattern) --
   src/models/chebykan_layer.py itself is not modified, so every other
   script that constructs a ChebyKAN with default init (grid sweep, flagship
   experiments, Fenton-Karma) is completely unaffected.
2. **Fixed batch per L-BFGS outer step**: nan_report.md's evidence section
   shows `trainer.run_lbfgs`'s closure resamples a *new* collocation batch on
   every call, including every internal line-search re-evaluation
   `torch.optim.LBFGS`'s strong_wolfe search makes within one outer
   `.step()` -- violating L-BFGS's assumption of a fixed objective across
   those calls and corrupting its curvature-pair history. Here, the batch is
   sampled once per outer step and the closure closes over it.
3. **SafeLBFGS** (src/training/lbfgs_safe.py) for the L-BFGS phase only (the
   Adam phase survived all 3000 steps in the original run and needs no
   change): gradient clipping, finite-value checks, rollback + reduced-lr
   retry on a rejected step. This is what actually *guarantees* the final
   checkpoint is finite -- regardless of whether the underlying loss-
   landscape sensitivity is fully eliminated, a rejected step is never
   allowed to reach the saved parameters.
4. **Checkpoint validation** (src/training/checkpoint_validator.py): `_final.pt`
   is only written if every parameter is finite.

Writes results/checkpoints/chebykan_pinn_ap_homogeneous_g8_stable_{latest,final}.pt
-- a new run name, so the original (broken) chebykan_pinn_ap_homogeneous_g8_*
checkpoints are left untouched for the Part 6 before/after comparison.

Usage:
    python scripts/retrain_chebykan_stable.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.chebykan_layer import ChebyKANLayer
from src.models.losses import LossWeights, total_loss
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.checkpoint_validator import save_checkpoint_with_validation, validate_checkpoint_file
from src.training.lbfgs_safe import SafeLBFGS, SafeLBFGSConfig
from src.training.stability_monitor import (
    StabilityMonitor,
    StepRecord,
    all_grads_finite,
    all_params_finite,
    coeff_norm,
    global_grad_norm,
    global_param_norm,
    max_coeff_abs,
)
from src.training.train_pinn import build_model
from src.utils.dataset import select_run
from src.utils.sampler import CollocationSampler, Domain
from src.utils.seed import set_seed

CONFIG_PATH = REPO_ROOT / "configs" / "train_chebykan_pinn.yaml"
STABLE_RUN_NAME = "chebykan_pinn_ap_homogeneous_g8_stable"
OUT_DIR = REPO_ROOT / "results" / "stability" / "retrain_stable"

INIT_SCALE_DIVISOR = 5.0  # results/stability_report.md's validated "init_scheme=small"
LBFGS_GRAD_CLIP = 5.0
LBFGS_PARAM_CLIP = 50.0  # generous hard bound: legitimate ChebyKAN coefficients never approach this
LBFGS_MAX_RETRIES = 5
LBFGS_LR_REDUCTION = 0.5


def apply_safe_init(model: nn.Module, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    for layer in model.modules():
        if isinstance(layer, ChebyKANLayer):
            in_f, _out_f, deg1 = layer.coeffs.shape
            std = 1.0 / (in_f * deg1) ** 0.5 / INIT_SCALE_DIVISOR
            with torch.no_grad():
                layer.coeffs.normal_(mean=0.0, std=std, generator=gen)


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    set_seed(cfg["seed"])
    device = cfg["trainer"]["device"]

    ds_cfg = cfg["dataset"]
    train_run = select_run(REPO_ROOT / ds_cfg["data_dir"], **ds_cfg["train"])
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))
    print(f"Training instance: {train_run['run_path']} (tissue={train_run['meta']['tissue_type']})")

    model = build_model(cfg["model"], domain)
    apply_safe_init(model, cfg["seed"])
    model.to(device)

    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])
    weights = LossWeights(**cfg["loss_weights"])
    sampler = CollocationSampler(domain, ref["D"], ref["dx"], device=device, seed=cfg["seed"])
    sampling_cfg = cfg["sampling"]
    trainer_cfg = cfg["trainer"]

    monitor = StabilityMonitor()
    checkpoint_dir = REPO_ROOT / trainer_cfg["checkpoint_dir"]

    def record_step(step: int, phase: str, batch: dict, losses: dict, dt: float, **lbfgs_extra) -> None:
        with torch.no_grad():
            raw = model(batch["interior_x"], batch["interior_y"], batch["interior_t"])
        monitor.record(StepRecord(
            step=step, phase=phase,
            loss_total=float(losses["total"].detach()), loss_physics=float(losses["physics"].detach()),
            loss_ic=float(losses["ic"].detach()), loss_bc=float(losses["bc"].detach()), loss_data=float(losses["data"].detach()),
            grad_norm=global_grad_norm(model), param_norm=global_param_norm(model),
            coeff_norm=coeff_norm(model), max_coeff_abs=max_coeff_abs(model),
            residual_max_abs=float("nan"), v_min=float(raw[:, 0].min()), v_max=float(raw[:, 0].max()),
            denom_min_abs=float((raw[:, 0] + params.mu2).abs().min()),
            params_finite=all_params_finite(model), grad_finite=all_grads_finite(model),
            loss_finite=bool(torch.isfinite(losses["total"]).item()), dt_s=dt,
            **lbfgs_extra,
        ))

    # --- Adam phase: byte-for-byte the same as train_pinn.py's optimizer/loop
    # (torch.optim.Adam, one closure call per step, no clipping) -- the
    # original run's 3000 Adam steps never diverged, so this phase is
    # unmodified except for the safer initialization applied above. ---
    t_start = time.time()
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=trainer_cfg["lr_adam"])
    print(f"Adam phase: {trainer_cfg['max_epochs_adam']} steps")
    step_idx = 0
    for _ in range(trainer_cfg["max_epochs_adam"]):
        t0 = time.time()
        batch = sampler.sample_batch(sampling_cfg["n_interior"], sampling_cfg["n_ic"], sampling_cfg["n_bc"], sampling_cfg["n_data"], data_ref=ref)
        optimizer_adam.zero_grad()
        losses = total_loss(model, batch, params, stim, domain.Lx, weights)
        losses["total"].backward()
        optimizer_adam.step()
        record_step(step_idx, "adam", batch, losses, time.time() - t0)

        if step_idx % trainer_cfg["log_every"] == 0:
            print(f"[adam {step_idx}] loss={float(losses['total'].detach()):.4e} grad_norm={monitor.records[-1].grad_norm:.4e}")
        if step_idx % trainer_cfg["checkpoint_every"] == 0:
            save_checkpoint_with_validation(model.state_dict(), optimizer_adam.state_dict(), step_idx, checkpoint_dir, STABLE_RUN_NAME)
        step_idx += 1

    if not all_params_finite(model):
        print("ERROR: model already non-finite after the (unmodified) Adam phase -- stability fixes target L-BFGS only, "
              "see nan_report.md. Aborting before L-BFGS.", file=sys.stderr)
        sys.exit(1)

    # --- L-BFGS phase: SafeLBFGS, one fixed batch per outer step. ---
    lbfgs_cfg = SafeLBFGSConfig(
        lr=1.0, max_iter=20, history_size=50, line_search_fn="strong_wolfe",
        grad_clip=LBFGS_GRAD_CLIP, param_clip=LBFGS_PARAM_CLIP,
        max_retries=LBFGS_MAX_RETRIES, lr_reduction_factor=LBFGS_LR_REDUCTION,
    )
    safe_lbfgs = SafeLBFGS(model, lbfgs_cfg)
    print(f"L-BFGS phase: {trainer_cfg['max_iters_lbfgs']} outer steps (SafeLBFGS: grad_clip={LBFGS_GRAD_CLIP}, "
          f"param_clip={LBFGS_PARAM_CLIP}, max_retries={LBFGS_MAX_RETRIES})")

    n_rejected_steps = 0
    for outer_i in range(trainer_cfg["max_iters_lbfgs"]):
        t0 = time.time()
        batch = sampler.sample_batch(sampling_cfg["n_interior"], sampling_cfg["n_ic"], sampling_cfg["n_bc"], sampling_cfg["n_data"], data_ref=ref)
        losses_holder: dict = {}

        def loss_fn():
            losses = total_loss(model, batch, params, stim, domain.Lx, weights)
            losses_holder["losses"] = losses
            return losses["total"]

        result = safe_lbfgs.step(loss_fn)
        losses = losses_holder["losses"]
        if not result.accepted:
            n_rejected_steps += 1
            print(f"[lbfgs outer {outer_i}] STEP REJECTED after {result.attempts} attempt(s): {result.rejection_reason}")

        record_step(
            step_idx, "lbfgs", batch, losses, time.time() - t0,
            lbfgs_step_size=result.step_size, lbfgs_func_evals_delta=result.func_evals_delta, lbfgs_wolfe_ok=result.accepted,
        )

        if outer_i % 5 == 0 or not result.accepted:
            print(f"[lbfgs outer {outer_i}, step {step_idx}] loss={monitor.records[-1].loss_total:.4e} "
                  f"grad_norm={monitor.records[-1].grad_norm:.4e} max_coeff={monitor.records[-1].max_coeff_abs:.4e} "
                  f"accepted={result.accepted} attempts={result.attempts} lr={result.final_lr:.4g}")

        if outer_i % 10 == 0:
            save_checkpoint_with_validation(model.state_dict(), None, step_idx, checkpoint_dir, STABLE_RUN_NAME)
        step_idx += 1

    total_time = time.time() - t_start
    print(f"\nTraining finished in {total_time:.1f}s. {n_rejected_steps}/{trainer_cfg['max_iters_lbfgs']} L-BFGS steps rejected and retried.")

    final_path, result = save_checkpoint_with_validation(model.state_dict(), None, step_idx, checkpoint_dir, STABLE_RUN_NAME)
    monitor.export_all(OUT_DIR)
    (OUT_DIR / "rejected_steps.json").write_text(__import__("json").dumps(safe_lbfgs.rejected_steps, indent=2, default=str))

    print(f"\nFinal checkpoint: {final_path}")
    revalidation = validate_checkpoint_file(final_path)
    print(f"Re-validated from disk: all_finite={revalidation.all_finite}, n_parameters={revalidation.n_parameters}, "
          f"max_abs_value={revalidation.max_abs_value:.4e}")

    if not revalidation.all_finite:
        print("FAILED: the saved checkpoint is not fully finite. See results/stability/retrain_stable/ for the trace.", file=sys.stderr)
        sys.exit(1)

    assert final_path.name.endswith("_final.pt"), (
        f"Expected a validated _final.pt checkpoint, got {final_path.name} -- "
        f"checkpoint_validator refused to write _final.pt, meaning the run did not converge to a finite state."
    )
    print("SUCCESS: checkpoint validation passed -- all parameters finite, no NaNs, no Infs.")


if __name__ == "__main__":
    main()
