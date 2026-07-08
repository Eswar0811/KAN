"""Train a PINN (MLP or ChebyKAN backbone) on one Aliev-Panfilov instance
selected from the generated dataset.

The training run picks one simulated instance (via src/utils/dataset.py) whose
domain bounds (Lx, Ly, T), diffusion field D(x, y), and IC/BC/forcing define
the PDE this particular model is fit to -- a coordinate PINN (x, y, t) -> (V, W)
has no way to represent more than one D(x, y) field at once, so "training on
the dataset" means picking one instance from it, not training jointly across
all 56 runs. Generate the dataset first:

    python generate_dataset.py --config configs/dataset_ap.yaml

Usage:
    python -m src.training.train_pinn --config configs/train_mlp_pinn.yaml
    python -m src.training.train_pinn --config configs/train_chebykan_pinn.yaml

Swapping the model is a config-only change (`model.type: mlp` vs `chebykan`,
dispatched by build_model() below) -- the sampler, losses, and trainer are all
written against the generic `model(x, y, t) -> (N, 2)` contract and don't know
which architecture is behind it.
"""
from __future__ import annotations

import os

# Must be set before numpy/torch are imported: on this machine, running two
# OpenMP-heavy numpy/torch processes at once (e.g. this alongside
# generate_dataset.py) can trip a fatal "OMP: Error #179 pthread_mutex_init"
# crash (SIGSEGV) rather than a catchable Python exception. Single-threaded
# BLAS/OMP is also plenty fast at the collocation batch sizes used here.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from src.models.chebykan import ChebyKAN
from src.models.losses import LossWeights, total_loss
from src.models.mlp_pinn import MLPPINN
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.trainer import Trainer, TrainerConfig
from src.utils.dataset import select_run
from src.utils.sampler import CollocationSampler, Domain
from src.utils.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_model(cfg: dict, domain: Domain) -> torch.nn.Module:
    """Model factory: only this function (and the config's `model.type`) needs
    to change to train a different architecture against the same sampler,
    losses, and trainer. `domain` is only used by ChebyKAN, which (unlike an
    MLP's learnable first layer) has no way to rescale raw physical
    coordinates before its fixed input squash -- see chebykan.py.
    """
    model_type = cfg.get("type", "mlp")
    if model_type == "mlp":
        return MLPPINN(hidden_dims=tuple(cfg["hidden_dims"]))
    if model_type == "chebykan":
        return ChebyKAN(
            hidden_dims=tuple(cfg["hidden_dims"]),
            degree=cfg["degree"],
            Lx=domain.Lx,
            Ly=domain.Ly,
            T=domain.T,
        )
    raise ValueError(f"Unknown model.type: {model_type!r}")


def _check_params_match(cfg_params: dict, run_params: dict, label: str) -> None:
    """The physics residual is only correct if config's model_params/stimulus
    match what actually generated the selected training run -- otherwise the
    PDE being enforced silently diverges from the PDE that produced the data.
    """
    mismatches = {k: (v, run_params.get(k)) for k, v in cfg_params.items() if run_params.get(k) != v}
    if mismatches:
        print(f"WARNING: config {label} differs from the training run's simulation_parameters: {mismatches}")


def make_val_fn(model: torch.nn.Module, ref: dict, device: str, n_val_frames: int = 5):
    """Relative-L2 check against `ref`'s full V/W fields at a handful of
    evenly-spaced frames. Works for either a held-out time slice of the
    training run or a genuinely separate run (see main()'s final test check).
    """
    V_ref, W_ref, t_ref, dx = ref["V"], ref["W"], ref["t"], ref["dx"]
    n_frames, ny, nx = V_ref.shape
    frame_idxs = np.linspace(0, n_frames - 1, n_val_frames, dtype=int)

    xs = (np.arange(nx) * dx).astype(np.float32)
    ys = (np.arange(ny) * dx).astype(np.float32)
    X, Y = np.meshgrid(xs, ys)
    x_flat = torch.as_tensor(X.reshape(-1, 1), device=device, dtype=torch.float32)
    y_flat = torch.as_tensor(Y.reshape(-1, 1), device=device, dtype=torch.float32)

    def val_fn() -> dict:
        model.eval()
        rel_errs_V, rel_errs_W = [], []
        with torch.no_grad():
            for fi in frame_idxs:
                t_flat = torch.full_like(x_flat, float(t_ref[fi]))
                out = model(x_flat, y_flat, t_flat)
                V_pred = out[:, 0].cpu().numpy().reshape(ny, nx)
                W_pred = out[:, 1].cpu().numpy().reshape(ny, nx)

                V_true, W_true = V_ref[fi], W_ref[fi]
                rel_errs_V.append(np.linalg.norm(V_pred - V_true) / (np.linalg.norm(V_true) + 1e-8))
                rel_errs_W.append(np.linalg.norm(W_pred - W_true) / (np.linalg.norm(W_true) + 1e-8))
        model.train()
        return {"rel_l2_V": float(np.mean(rel_errs_V)), "rel_l2_W": float(np.mean(rel_errs_W))}

    return val_fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = cfg["trainer"]["device"]

    ds_cfg = cfg["dataset"]
    data_dir = REPO_ROOT / ds_cfg["data_dir"]
    train_run = select_run(data_dir, **ds_cfg["train"])
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    print(f"Training instance: {train_run['run_path']} (tissue={train_run['meta']['tissue_type']})")

    sim_params = train_run["meta"]["simulation_parameters"]
    _check_params_match(cfg["model_params"], sim_params["model_params"], "model_params")
    _check_params_match(cfg["stimulus"], sim_params["stimulus"], "stimulus")

    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))

    model = build_model(cfg["model"], domain)
    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])
    weights = LossWeights(**cfg["loss_weights"])

    sampler = CollocationSampler(domain, ref["D"], ref["dx"], device=device, seed=cfg["seed"])
    sampling_cfg = cfg["sampling"]

    def step_fn() -> dict:
        batch = sampler.sample_batch(
            sampling_cfg["n_interior"],
            sampling_cfg["n_ic"],
            sampling_cfg["n_bc"],
            sampling_cfg["n_data"],
            data_ref=ref,
        )
        return total_loss(model, batch, params, stim, domain.Lx, weights)

    val_fn = make_val_fn(model, ref, device)

    trainer_cfg = TrainerConfig(**cfg["trainer"])
    trainer = Trainer(model, trainer_cfg, step_fn, val_fn)

    optimizer_adam = torch.optim.Adam(model.parameters(), lr=trainer_cfg.lr_adam)
    print(f"Adam phase: {trainer_cfg.max_epochs_adam} steps")
    trainer.run_adam(optimizer_adam)

    optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=20, history_size=50, line_search_fn="strong_wolfe")
    print(f"L-BFGS phase: {trainer_cfg.max_iters_lbfgs} steps")
    trainer.run_lbfgs(optimizer_lbfgs)

    final_path = trainer.save_checkpoint(optimizer_lbfgs, tag="final")
    print(f"Saved final checkpoint to {final_path}")

    test_cfg = ds_cfg.get("test")
    if test_cfg:
        try:
            test_run = select_run(data_dir, **test_cfg)
            test_ref = {"V": test_run["V"], "W": test_run["W"], "t": test_run["t"], "dx": test_run["dx"]}
            test_metrics = make_val_fn(model, test_ref, device)()
            print(
                f"Final test ({test_run['run_path']}, tissue={test_run['meta']['tissue_type']}): "
                + " ".join(f"{k}={v:.4e}" for k, v in test_metrics.items())
            )
        except ValueError as e:
            print(f"Skipping final test: {e}")


if __name__ == "__main__":
    main()
