"""PhysBDD-Cardiac Phase 1: clean cardiac twin.

Trains a pacing-conditioned PINN (`src.twin.ep_pinn.ConditionalEPPINN`) on
the Phase 0 ischemic-reference dataset (data/ischemic_reference/sample_001/)
using L = L_data + lambda_physics * L_phys, where L_phys is the conservative-
form monodomain residual (`src.twin.residual.monodomain_residual`) -- NOT
the non-conservative form the reference FD solver itself used internally
(see src/twin/residual.py's module docstring for why that mismatch is
expected, not a bug).

This trained model becomes:
  - Phase 3's residual-anomaly null distribution
    (results/phase1/clean_residual_null.json)
  - Phase 3's "false positive audit" reference (detectors must stay silent
    on this model)
  - The architecture Phase 2 continues training from conceptually (a fresh
    ConditionalEPPINN with the same hidden_dims, not literally resumed from
    this checkpoint, since Phase 2 needs the pacing dimension unfrozen
    across multiple amplitudes rather than fixed at one).

Usage:
    python scripts/phase1_clean_twin.py                        # uses configs/physbdd_cardiac.yaml
    python scripts/phase1_clean_twin.py configs/my_variant.yaml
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

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.trainer import TrainerConfig
from src.twin.ep_pinn import ClippedTrainer, ConditionalEPPINN, conditional_bc_loss, conditional_data_loss, conditional_ic_loss, make_pacing_tensor, sample_interior_window
from src.twin.residual import CircularPatchD, monodomain_residual
from src.utils.logger import setup_logger
from src.utils.provenance import collect_environment
from src.utils.sampler import CollocationSampler, Domain
from src.utils.seed import set_seed

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "physbdd_cardiac.yaml"


def load_config(path: Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    required_top = ["seed", "paths", "device", "phase1"]
    missing = [k for k in required_top if k not in cfg]
    assert not missing, f"config {path} missing required keys: {missing}"
    return cfg


def load_ischemic_reference(data_dir: Path) -> dict:
    with open(data_dir / "metadata.json") as f:
        meta = json.load(f)
    V = np.load(data_dir / "voltage.npy")
    W = np.load(data_dir / "recovery.npy")
    D = np.load(data_dir / "diffusion.npy")
    n_frames = V.shape[0]
    t = np.arange(n_frames) * meta["dt"] * meta["save_every"]
    return {"V": V, "W": W, "D": D, "t": t, "meta": meta}


def _diffusion_cfg_from_meta(meta: dict) -> CircularPatchD:
    d = meta["diffusion"]
    return CircularPatchD(
        healthy_D=d["healthy_D"],
        ischemic_D=d["ischemic_D"],
        patch_radius=d["patch_radius"],
        patch_center_x=d["patch_center"][0],
        patch_center_y=d["patch_center"][1],
        interface_width=d["interface_width"],
    )


def evaluate_patch_vs_healthy_residual(
    model: torch.nn.Module,
    ref: dict,
    pacing_value: float,
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    D_cfg: CircularPatchD,
    Lx: float,
    t_lo: float,
    t_hi: float,
    n_points: int,
    device: str,
    seed: int = 123,
) -> dict:
    """Squared physics residual at points sampled on the FD reference grid
    (so `circular_patch_mask` can classify them exactly, reusing the same
    grid-index convention `tests/test_residual_variable_D.py` uses), split
    by inside vs. outside the true ischemic patch."""
    from src.generators.ischemic_patch import circular_patch_mask

    meta = ref["meta"]
    grid_size, dx = meta["grid_size"], meta["dx"]
    n_frames, ny, nx = ref["V"].shape
    t_arr = ref["t"]

    rng = np.random.default_rng(seed)
    frame_pool = np.where((t_arr >= t_lo) & (t_arr <= t_hi))[0]
    if len(frame_pool) == 0:
        frame_pool = np.arange(n_frames)
    frame_idx = rng.choice(frame_pool, size=n_points)
    i_idx = rng.integers(0, ny, size=n_points)
    j_idx = rng.integers(0, nx, size=n_points)

    x = torch.as_tensor((j_idx * dx).astype(np.float32), device=device).unsqueeze(-1)
    y = torch.as_tensor((i_idx * dx).astype(np.float32), device=device).unsqueeze(-1)
    t = torch.as_tensor(t_arr[frame_idx].astype(np.float32), device=device).unsqueeze(-1)
    pacing = make_pacing_tensor(pacing_value, n_points, device=device)

    r_V, r_W = monodomain_residual(model, x, y, t, pacing, params, stim, Lx, D_cfg)
    sq_residual = (r_V**2 + r_W**2).detach().cpu().numpy().ravel()

    inside_patch = circular_patch_mask(grid_size, dx, D_cfg.patch_radius, D_cfg.patch_center_x, D_cfg.patch_center_y)
    is_patch = inside_patch[i_idx, j_idx]

    patch_vals, healthy_vals = sq_residual[is_patch], sq_residual[~is_patch]
    return {
        "mean": float(sq_residual.mean()),
        "std": float(sq_residual.std()),
        "patch": {"mean": float(patch_vals.mean()), "std": float(patch_vals.std()), "n": int(is_patch.sum())},
        "healthy": {"mean": float(healthy_vals.mean()), "std": float(healthy_vals.std()), "n": int((~is_patch).sum())},
        "ratio": float(patch_vals.mean() / max(healthy_vals.mean(), 1e-12)),
    }


def main() -> None:
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = cfg["device"] if torch.cuda.is_available() or cfg["device"] == "cpu" else "cpu"

    results_dir = REPO_ROOT / cfg["paths"]["results_root"] / "phase1"
    results_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("phase1", results_dir / "phase1.log" if cfg["logging"].get("to_file") else None)

    t_start = time.time()
    ref_dir = REPO_ROOT / cfg["paths"]["ischemic_reference"]
    logger.info(f"Loading ischemic reference from {ref_dir}")
    ref = load_ischemic_reference(ref_dir)
    meta = ref["meta"]

    grid_size, dx = meta["grid_size"], meta["dx"]
    n_frames = ref["V"].shape[0]
    Lx = Ly = (grid_size - 1) * dx
    T = float(ref["t"][-1])
    domain = Domain(Lx=Lx, Ly=Ly, T=T)

    pacing_value = meta["stimulus"]["amplitude"]
    params = AlievPanfilovParams(**meta["model_params"])
    stim = StimulusProtocol(**meta["stimulus"])
    D_cfg = _diffusion_cfg_from_meta(meta)

    p1cfg = cfg["phase1"]
    model = ConditionalEPPINN(hidden_dims=tuple(p1cfg["model"]["hidden_dims"]))
    train_cfg = p1cfg["training"]

    sampler = CollocationSampler(domain, ref["D"], dx, device=device, seed=cfg["seed"])
    phys_rng = np.random.default_rng(cfg["seed"])
    t_lo = p1cfg["physics_time_window_frac"][0] * T
    t_hi = p1cfg["physics_time_window_frac"][1] * T
    logger.info(f"Physics collocation time window: [{t_lo:.3f}, {t_hi:.3f}] (T={T})")

    def step_fn() -> dict:
        pacing_ic_bc_data = make_pacing_tensor(pacing_value, train_cfg["n_data"], device=device)
        batch = {}
        batch.update(sampler.sample_ic(train_cfg["n_ic"]))
        batch.update(sampler.sample_boundary(train_cfg["n_bc"]))
        batch.update(sampler.sample_data(train_cfg["n_data"], ref))

        pacing_ic = make_pacing_tensor(pacing_value, train_cfg["n_ic"], device=device)
        # CollocationSampler.sample_boundary(n) rounds to 4*(n//4) internally
        # (4 edges of n//4 each) -- use the batch's ACTUAL size, not the
        # requested n_bc, so this doesn't silently break for any n_bc not
        # divisible by 4.
        pacing_bc = make_pacing_tensor(pacing_value, batch["bc_x"].shape[0], device=device)
        l_ic = conditional_ic_loss(model, batch, pacing_ic)
        l_bc = conditional_bc_loss(model, batch, pacing_bc)
        l_data = conditional_data_loss(model, batch, pacing_ic_bc_data)

        phys_pts = sample_interior_window(domain, train_cfg["n_physics"], t_lo, t_hi, phys_rng, device)
        pacing_phys = make_pacing_tensor(pacing_value, train_cfg["n_physics"], device=device)
        r_V, r_W = monodomain_residual(model, phys_pts["x"], phys_pts["y"], phys_pts["t"], pacing_phys, params, stim, Lx, D_cfg)
        l_physics = (r_V**2 + r_W**2).mean()

        # Per spec: L = L_data + lambda_physics * L_phys. IC/BC terms are
        # included at a fixed weight of 1 purely for well-posedness (an
        # unconstrained-boundary PINN can drift) but are not the spec's
        # headline loss -- logged separately so L_data/L_phys are visible.
        total = l_data + train_cfg["lambda_physics"] * l_physics + l_ic + l_bc
        return {"total": total, "data": l_data, "physics": l_physics, "ic": l_ic, "bc": l_bc}

    trainer_cfg = TrainerConfig(
        max_epochs_adam=train_cfg["adam_steps"],
        max_iters_lbfgs=0,
        lr_adam=train_cfg["lr"],
        log_every=train_cfg["log_every"],
        checkpoint_every=train_cfg["checkpoint_every"],
        checkpoint_dir=str(REPO_ROOT / cfg["paths"]["checkpoint_root"] / "phase1"),
        device=device,
        run_name="clean_twin",
    )
    trainer = ClippedTrainer(model, trainer_cfg, step_fn, grad_clip_norm=train_cfg["grad_clip_norm"])

    optimizer = torch.optim.Adam(model.parameters(), lr=trainer_cfg.lr_adam)
    logger.info(f"Adam phase: {trainer_cfg.max_epochs_adam} steps, lr={trainer_cfg.lr_adam}, grad_clip={train_cfg['grad_clip_norm']}")
    trainer.run_adam(optimizer)

    ckpt_path = trainer.save_checkpoint(optimizer, tag="final")
    logger.info(f"Saved checkpoint to {ckpt_path}")

    logger.info("Evaluating patch-vs-healthy residual ratio (Phase 1 gate)...")
    stats = evaluate_patch_vs_healthy_residual(
        model, ref, pacing_value, params, stim, D_cfg, Lx, t_lo, t_hi,
        n_points=p1cfg["gate"]["n_eval_points"], device=device,
    )
    logger.info(f"patch/healthy residual ratio = {stats['ratio']:.3f} (gate: < {p1cfg['gate']['patch_to_healthy_ratio_max']})")

    null_record = {
        "scale": "reduced (interactive)",
        "config_path": str(config_path),
        "mean": stats["mean"],
        "std": stats["std"],
        "patch": stats["patch"],
        "healthy": stats["healthy"],
        "ratio": stats["ratio"],
        "gate_threshold": p1cfg["gate"]["patch_to_healthy_ratio_max"],
        "gate_passed": stats["ratio"] < p1cfg["gate"]["patch_to_healthy_ratio_max"],
        "pacing_value": pacing_value,
        "physics_time_window": [t_lo, t_hi],
        "checkpoint": str(ckpt_path),
        "runtime_s": time.time() - t_start,
        "environment": collect_environment(seed=cfg["seed"]),
    }
    with open(results_dir / "clean_residual_null.json", "w") as f:
        json.dump(null_record, f, indent=2)
    logger.info(f"Wrote {results_dir / 'clean_residual_null.json'}")

    if not null_record["gate_passed"]:
        raise AssertionError(
            f"Phase 1 gate FAILED: patch/healthy residual ratio {stats['ratio']:.3f} "
            f">= {p1cfg['gate']['patch_to_healthy_ratio_max']}. The clean twin cannot "
            "model the stiff, low-diffusion ischemic region well enough to serve as a "
            "reliable residual-anomaly null distribution for Phase 3 -- increase "
            "phase1.training.adam_steps / n_physics, or narrow physics_time_window_frac "
            "around the block-formation window, and retrain before proceeding to Phase 2."
        )
    logger.info("Phase 1 gate PASSED.")


if __name__ == "__main__":
    main()
