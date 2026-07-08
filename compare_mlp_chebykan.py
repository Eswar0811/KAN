"""Stage 3: run the MLP and ChebyKAN PINNs through the identical pipeline
(same instance, same loss weights, same sampling, same epoch budget) and
compare relative L2, conduction velocity, training loss, and runtime.

This is a one-off comparison script, not a permanent evaluation framework --
it reuses src/diagnostics/cardiac_metrics.py's activation_time_map /
conduction_velocity against the trained models' own predicted fields rather
than reimplementing those metrics.

Usage:
    python compare_mlp_chebykan.py --mlp-config configs/train_mlp_pinn.yaml \\
        --chebykan-config configs/train_chebykan_pinn.yaml
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.diagnostics.cardiac_metrics import activation_time_map, conduction_velocity
from src.models.losses import LossWeights, total_loss
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.train_pinn import _check_params_match, build_model, make_val_fn
from src.training.trainer import Trainer, TrainerConfig
from src.utils.dataset import select_run
from src.utils.sampler import CollocationSampler, Domain
from src.utils.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parent


def predict_full_field(model: torch.nn.Module, ref: dict, device: str) -> np.ndarray:
    """Evaluate the trained model at every (x, y) grid point and every
    reference time frame, to feed the same activation/CV metrics used on the
    FD ground truth.
    """
    t_ref, dx = ref["t"], ref["dx"]
    n_frames, ny, nx = ref["V"].shape
    xs = (np.arange(nx) * dx).astype(np.float32)
    ys = (np.arange(ny) * dx).astype(np.float32)
    X, Y = np.meshgrid(xs, ys)
    x_flat = torch.as_tensor(X.reshape(-1, 1), device=device, dtype=torch.float32)
    y_flat = torch.as_tensor(Y.reshape(-1, 1), device=device, dtype=torch.float32)

    V_pred = np.empty((n_frames, ny, nx), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for fi in range(n_frames):
            t_flat = torch.full_like(x_flat, float(t_ref[fi]))
            out = model(x_flat, y_flat, t_flat)
            V_pred[fi] = out[:, 0].cpu().numpy().reshape(ny, nx)
    model.train()
    return V_pred


def run_one(config_path: str, label: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = cfg["trainer"]["device"]

    ds_cfg = cfg["dataset"]
    data_dir = REPO_ROOT / ds_cfg["data_dir"]
    train_run = select_run(data_dir, **ds_cfg["train"])
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    print(f"[{label}] training instance: {train_run['run_path']}")

    sim_params = train_run["meta"]["simulation_parameters"]
    _check_params_match(cfg["model_params"], sim_params["model_params"], "model_params")
    _check_params_match(cfg["stimulus"], sim_params["stimulus"], "stimulus")

    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))

    model = build_model(cfg["model"], domain)
    n_params = sum(p.numel() for p in model.parameters())
    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])
    weights = LossWeights(**cfg["loss_weights"])

    sampler = CollocationSampler(domain, ref["D"], ref["dx"], device=device, seed=cfg["seed"])
    sampling_cfg = cfg["sampling"]

    def step_fn() -> dict:
        batch = sampler.sample_batch(
            sampling_cfg["n_interior"], sampling_cfg["n_ic"], sampling_cfg["n_bc"], sampling_cfg["n_data"], data_ref=ref
        )
        return total_loss(model, batch, params, stim, domain.Lx, weights)

    val_fn = make_val_fn(model, ref, device)
    trainer_cfg = TrainerConfig(**cfg["trainer"])
    trainer = Trainer(model, trainer_cfg, step_fn, val_fn)

    t0 = time.time()
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=trainer_cfg.lr_adam)
    trainer.run_adam(optimizer_adam)
    optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=20, history_size=50, line_search_fn="strong_wolfe")
    trainer.run_lbfgs(optimizer_lbfgs)
    runtime_s = time.time() - t0

    final_loss = trainer.history[-1]["total"]
    final_val = val_fn()

    V_pred = predict_full_field(model, ref, device)
    act_map_pred = activation_time_map(V_pred, ref["t"], threshold=0.5)
    cv_pred = conduction_velocity(act_map_pred, ref["dx"], ref["dx"])
    cv_true = float(train_run["meta"]["conduction_velocity"])

    trainer.save_checkpoint(optimizer_lbfgs, tag="final")

    return {
        "label": label,
        "n_params": n_params,
        "runtime_s": runtime_s,
        "final_train_loss": final_loss,
        "rel_l2_V": final_val["rel_l2_V"],
        "rel_l2_W": final_val["rel_l2_W"],
        "cv_pred": cv_pred,
        "cv_true": cv_true,
        "cv_abs_error": abs(cv_pred - cv_true) if np.isfinite(cv_pred) else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlp-config", default="configs/train_mlp_pinn.yaml")
    parser.add_argument("--chebykan-config", default="configs/train_chebykan_pinn.yaml")
    args = parser.parse_args()

    results = [
        run_one(args.mlp_config, "MLP"),
        run_one(args.chebykan_config, "ChebyKAN"),
    ]

    print("\n=== Stage 3 comparison: MLP vs ChebyKAN (healthy/homogeneous tissue) ===")
    header = f"{'model':<10} {'params':>8} {'runtime(s)':>11} {'train_loss':>11} {'rel_l2_V':>10} {'rel_l2_W':>10} {'CV_pred':>9} {'CV_true':>9} {'CV_err':>9}"
    print(header)
    for r in results:
        print(
            f"{r['label']:<10} {r['n_params']:>8} {r['runtime_s']:>11.1f} {r['final_train_loss']:>11.4e} "
            f"{r['rel_l2_V']:>10.4e} {r['rel_l2_W']:>10.4e} {r['cv_pred']:>9.3f} {r['cv_true']:>9.3f} {r['cv_abs_error']:>9.3f}"
        )


if __name__ == "__main__":
    main()
