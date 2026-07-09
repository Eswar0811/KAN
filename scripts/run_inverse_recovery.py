"""Stage 14 (Experiment C): train a new inverse PINN to recover the spatial
conductivity field D(x,y) from sparse voltage observations, on the synthetic
Aliev-Panfilov ischemic dataset where the ground-truth D(x,y) is known.

This is genuinely new training (`src.models.inverse_pinn.InverseRecoveryModel`,
a fresh, independent model -- see that module's docstring) -- the only stage
in this repository's benchmark suite that trains anything from scratch.
Does not modify, retrain, or load the Stable MLP-PINN / Stable ChebyKAN
checkpoints, the gradient correlation engine, the physical certificate, or
any solver.

For each configured target instance (a specific synthetic ischemic run with
known ground-truth D(x,y)):
    1. Fix a sparse set of "electrode" spatial locations (never moved during
       training) and sample (x, y, t, V) observations from them each step --
       the only supervision this stage's data loss receives.
    2. Train `InverseRecoveryModel` (state net + D net) jointly via the
       physics residual (now using the *predicted* D, not the true one),
       the sparse electrode data loss, a smoothness prior on D, and IC/BC
       losses -- `src.models.inverse_losses.inverse_total_loss`.
    3. Evaluate the recovered D(x,y) against the true D(x,y): relative L2,
       ischemic-patch IoU, activation-time comparison against the FD
       reference, and whether the certificate (unmodified) marks the
       recovered field as trustworthy.
    4. Save the recovered D map, error/localization figures, and a
       per-case + aggregate report -- all under results/inverse_recovery/,
       never overwriting any other stage's results.

Usage:
    python scripts/run_inverse_recovery.py [--config configs/inverse_recovery.yaml]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.inverse_metrics import evaluate_recovery
from src.evaluation.inverse_report import fig_case_summary, write_inverse_report_md
from src.evaluation.optical_report import write_metrics_csv
from src.models.inverse_losses import InverseLossWeights, inverse_total_loss
from src.models.inverse_pinn import InverseRecoveryModel
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.trainer import Trainer, TrainerConfig
from src.utils.dataset import load_run
from src.utils.sampler import CollocationSampler, Domain
from src.utils.seed import set_seed

OUT_DIR = REPO_ROOT / "results" / "inverse_recovery"


def sample_electrodes(ny: int, nx: int, n_electrodes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed spatial "electrode" grid indices, chosen once per case --
    mimics a real sparse electrode array (fixed positions, observed across
    time), not fresh-random-location-per-step supervision.
    """
    rng = np.random.default_rng(seed)
    i_idx = rng.integers(0, ny, size=n_electrodes)
    j_idx = rng.integers(0, nx, size=n_electrodes)
    return i_idx, j_idx


def sample_electrode_batch(ref: dict, i_idx: np.ndarray, j_idx: np.ndarray, dx: float, n_time_per_step: int, rng: np.random.Generator, device: str) -> dict:
    V = ref["V"]
    n_frames = V.shape[0]
    n_electrodes = len(i_idx)
    frame_idx = rng.integers(0, n_frames, size=(n_electrodes, n_time_per_step))

    x_vals = np.broadcast_to((j_idx[:, None] * dx), (n_electrodes, n_time_per_step))
    y_vals = np.broadcast_to((i_idx[:, None] * dx), (n_electrodes, n_time_per_step))
    t_vals = ref["t"][frame_idx]
    V_vals = V[frame_idx, i_idx[:, None], j_idx[:, None]]

    def _t(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a.reshape(-1, 1), dtype=torch.float32, device=device)

    return {"data_x": _t(x_vals), "data_y": _t(y_vals), "data_t": _t(t_vals), "data_V": _t(V_vals)}


def run_one_case(target: dict, cfg: dict) -> dict:
    label = target["label"]
    print(f"\n{'=' * 70}\nCase: {label} (split={target['split']}, index={target['index']})\n{'=' * 70}")

    ref = load_run(REPO_ROOT / cfg["dataset"]["data_dir"], target["split"], target["index"])
    ny, nx = ref["D"].shape
    dx = float(ref["dx"])
    domain = Domain(Lx=(nx - 1) * dx, Ly=(ny - 1) * dx, T=float(ref["t"][-1]))

    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])
    weights = InverseLossWeights(**cfg["loss_weights"])

    model_cfg = cfg["model"]
    model = InverseRecoveryModel(
        state_hidden_dims=tuple(model_cfg["state_hidden_dims"]), d_hidden_dims=tuple(model_cfg["d_hidden_dims"]),
        D_min=float(model_cfg["D_min"]), D_max=float(model_cfg["D_max"]),
        state_output_bound=tuple(model_cfg["state_output_bound"]),
    )

    # D is never given to the sampler for real -- interior_D is unused by
    # inverse_total_loss (D is predicted by model.d_net instead); this
    # placeholder only satisfies CollocationSampler's constructor.
    d_placeholder = np.ones((ny, nx), dtype=np.float32)
    sampler = CollocationSampler(domain, d_placeholder, dx, device="cpu", seed=cfg["seed"])

    sampling_cfg = cfg["sampling"]
    i_idx, j_idx = sample_electrodes(ny, nx, sampling_cfg["n_electrodes"], sampling_cfg["electrode_seed"])
    electrode_rng = np.random.default_rng(sampling_cfg["electrode_seed"] + 1)

    def step_fn() -> dict:
        batch = sampler.sample_batch(sampling_cfg["n_interior"], sampling_cfg["n_ic"], sampling_cfg["n_bc"], n_data=0)
        batch.update(sample_electrode_batch(ref, i_idx, j_idx, dx, sampling_cfg["n_time_per_step"], electrode_rng, device="cpu"))
        return inverse_total_loss(model, batch, params, stim, domain.Lx, weights)

    trainer_cfg = cfg["trainer"]
    tcfg = TrainerConfig(
        max_epochs_adam=trainer_cfg["max_epochs_adam"], max_iters_lbfgs=0, lr_adam=trainer_cfg["lr_adam"],
        log_every=trainer_cfg["log_every"], val_every=trainer_cfg["val_every"], checkpoint_every=trainer_cfg["checkpoint_every"],
        checkpoint_dir=str(REPO_ROOT / trainer_cfg["checkpoint_dir"]), device=trainer_cfg["device"],
        use_wandb=trainer_cfg["use_wandb"], run_name=f"inverse_{label}",
    )
    trainer = Trainer(model, tcfg, step_fn)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg.lr_adam)

    t0 = time.time()
    trainer.run_adam(optimizer)
    train_time_s = time.time() - t0
    checkpoint_path = trainer.save_checkpoint(optimizer, tag="final")
    print(f"Training done in {train_time_s:.1f}s. Checkpoint: {checkpoint_path}")

    eval_cfg = cfg["evaluation"]
    metrics = evaluate_recovery(
        model, ref, domain, params, stim, ischemic_threshold_frac=eval_cfg["ischemic_threshold_frac"],
        activation_threshold=eval_cfg["activation_threshold"],
    )
    metrics.update({
        "label": label, "split": target["split"], "index": target["index"],
        "true_D_ischemic": float(ref["meta"]["D_ischemic"]), "block_present": bool(ref["meta"]["block_present"]),
        "train_time_s": train_time_s, "final_loss": trainer.history[-1]["total"] if trainer.history else None,
    })
    print(f"  D relative error: {metrics['d_relative_error']:.4f}  IoU: {metrics['ischemic_patch_iou']:.4f}  "
          f"activation MAE: {metrics['activation_time_mae']:.4f}  certificate(recovered D): {'PASS' if metrics['certificate_pass_recovered'] else 'FAIL'}")

    figures_dir = OUT_DIR / "figures"
    fig_case_summary(ref["D"], metrics["D_pred_grid"], metrics["activation_pred"], ref["activation_time_map"], label, figures_dir / f"case_{label}")

    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "inverse_recovery.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    set_seed(cfg["seed"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

    all_metrics = []
    for target in cfg["dataset"]["targets"]:
        metrics = run_one_case(target, cfg)
        all_metrics.append(metrics)

    rows = [{k: v for k, v in m.items() if k not in ("D_pred_grid", "activation_pred")} for m in all_metrics]
    write_metrics_csv(rows, OUT_DIR / "metrics.csv")

    summary = {"n_cases": len(all_metrics), "rows": rows}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    write_inverse_report_md(rows, OUT_DIR / "report.md", n_electrodes=cfg["sampling"]["n_electrodes"], max_epochs_adam=cfg["trainer"]["max_epochs_adam"])

    print(f"\nDone. {len(all_metrics)} case(s). Report: {OUT_DIR / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
