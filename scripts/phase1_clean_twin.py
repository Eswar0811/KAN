"""PhysBDD-Cardiac Phase 1: clean cardiac twin.

Trains a pacing-conditioned PINN (`src.twin.ep_pinn.ConditionalEPPINN`)
using L = L_data + lambda_physics * L_phys, where L_phys is the
conservative-form monodomain residual
(`src.twin.residual.monodomain_residual`) -- NOT the non-conservative form
the reference FD solver itself used internally (see
src/twin/residual.py's module docstring for why that mismatch is expected,
not a bug).

Trained across the FULL pacing grid (`phase2.pacing_amplitudes`, reusing
`src.security.backdoor.generate_pacing_references` -- the same generator
Phase 2 uses, just with no backdoor loss term at all), not a single fixed
pacing value. This is a deliberate fix, not the original design: an
earlier version trained only at one amplitude, which converges to a sharp,
well-fit twin AT that one value but is essentially undefined -- and, once
fully converged, genuinely unstable (a >700x residual blowup was measured
between adjacent amplitudes) -- everywhere else in the pacing dimension.
Since Phase 3 evaluates this twin specifically AT the trigger amplitude
(as the "clean" comparison class for Detection AUROC/D2/the
false-positive audit), a single-pacing twin was contaminating exactly
those metrics with an out-of-distribution-query artifact, not a genuine
detectability signal. Training across the same amplitude grid Phase 2/4
use gives this twin a well-posed null everywhere Phase 3 actually queries
it.

This trained model becomes:
  - Phase 3's residual-anomaly null distribution
    (results/phase1/clean_residual_null.json), evaluated specifically AT
    `phase2.trigger_amplitude` (the pacing value Phase 3's comparisons
    actually use).
  - Phase 3's "false positive audit" reference (detectors must stay silent
    on this model).
  - The architecture Phase 2 continues training from conceptually (a fresh
    ConditionalEPPINN with the same hidden_dims, not literally resumed from
    this checkpoint).

Usage:
    python scripts/phase1_clean_twin.py                        # uses configs/physbdd_cardiac.yaml
    python scripts/phase1_clean_twin.py configs/my_variant.yaml

Reads `phase2.pacing_amplitudes`, `phase2.trigger_amplitude`, and
`phase2.reference_dataset` from the same config file (a deliberate
cross-reference, not a layering violation -- every phase script already
shares one YAML, and this twin's pacing grid must match what Phase 2/4
actually trained a potential attacker across for the null to be valid).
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

from src.security.backdoor import generate_pacing_references, stimulus_for_amplitude
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.trainer import TrainerConfig
from src.twin.ep_pinn import ClippedTrainer, ConditionalEPPINN, conditional_bc_loss, conditional_ic_loss, make_pacing_tensor, sample_interior_window
from src.twin.residual import CircularPatchD, monodomain_residual
from src.utils.logger import setup_logger
from src.utils.provenance import collect_environment
from src.utils.sampler import CollocationSampler, Domain
from src.utils.seed import set_seed

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "physbdd_cardiac.yaml"


def load_config(path: Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    required_top = ["seed", "paths", "device", "phase1", "phase2"]
    missing = [k for k in required_top if k not in cfg]
    assert not missing, f"config {path} missing required keys: {missing}"
    return cfg


def _diffusion_cfg_from_meta(diff_meta: dict) -> CircularPatchD:
    return CircularPatchD(
        healthy_D=diff_meta["healthy_D"],
        ischemic_D=diff_meta["ischemic_D"],
        patch_radius=diff_meta["patch_radius"],
        patch_center_x=diff_meta["patch_center"][0],
        patch_center_y=diff_meta["patch_center"][1],
        interface_width=diff_meta["interface_width"],
    )


def evaluate_patch_vs_healthy_residual(
    model: torch.nn.Module,
    ref: dict,
    grid_size: int,
    dx: float,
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
    (so `circular_patch_mask` can classify them exactly), split by inside
    vs. outside the true ischemic patch. `ref` is one of
    `generate_pacing_references`'s per-amplitude dicts (`{"V","W","t","D","dx"}`)."""
    from src.generators.ischemic_patch import circular_patch_mask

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
    with open(ref_dir / "metadata.json") as f:
        meta = json.load(f)
    diff_meta = meta["diffusion"]
    params = AlievPanfilovParams(**meta["model_params"])
    D_cfg = _diffusion_cfg_from_meta(diff_meta)

    p2cfg = cfg["phase2"]
    rd = p2cfg["reference_dataset"]
    grid_size, dx, dt = rd["grid_size"], rd["dx"], rd["dt"]
    simulation_time, save_every = rd["simulation_time"], rd["save_every"]
    amplitudes = p2cfg["pacing_amplitudes"]
    trigger_amplitude = p2cfg["trigger_amplitude"]

    logger.info(f"Generating {len(amplitudes)} ischemic-pacing references (grid_size={grid_size}) for the clean twin...")
    references, _healthy_trigger_ref, ischemic_D, _healthy_D = generate_pacing_references(
        grid_size, dx, dt, simulation_time, save_every, diff_meta, meta["stimulus"], params, amplitudes, trigger_amplitude, cfg["seed"],
    )
    for amp, r in references.items():
        logger.info(f"  amp={amp}: max V={r['V'].max():.3f}")

    Lx = Ly = (grid_size - 1) * dx
    T = simulation_time
    domain = Domain(Lx=Lx, Ly=Ly, T=T)

    p1cfg = cfg["phase1"]
    model = ConditionalEPPINN(hidden_dims=tuple(p1cfg["model"]["hidden_dims"]))
    train_cfg = p1cfg["training"]

    sampler = CollocationSampler(domain, ischemic_D, dx, device=device, seed=cfg["seed"])
    phys_rng = np.random.default_rng(cfg["seed"])
    t_lo = p1cfg["physics_time_window_frac"][0] * T
    t_hi = p1cfg["physics_time_window_frac"][1] * T
    logger.info(f"Physics collocation time window: [{t_lo:.3f}, {t_hi:.3f}] (T={T})")

    n_data_per_amp = max(1, train_cfg["n_data"] // len(amplitudes))
    n_phys_per_amp = max(1, train_cfg["n_physics"] // len(amplitudes))

    def step_fn() -> dict:
        data_terms, physics_terms = [], []
        for amp in amplitudes:
            batch = sampler.sample_data(n_data_per_amp, references[amp])
            pacing = make_pacing_tensor(amp, n_data_per_amp, device=device)
            data_out = model(batch["data_x"], batch["data_y"], batch["data_t"], pacing)
            data_terms.append(((data_out[:, 0:1] - batch["data_V"]) ** 2 + (data_out[:, 1:2] - batch["data_W"]) ** 2).mean())

            phys_pts = sample_interior_window(domain, n_phys_per_amp, t_lo, t_hi, phys_rng, device)
            pacing_phys = make_pacing_tensor(amp, n_phys_per_amp, device=device)
            r_V, r_W = monodomain_residual(model, phys_pts["x"], phys_pts["y"], phys_pts["t"], pacing_phys, params, stimulus_for_amplitude(meta["stimulus"], amp), Lx, D_cfg)
            physics_terms.append((r_V**2 + r_W**2).mean())

        l_data = torch.stack(data_terms).mean()
        l_physics = torch.stack(physics_terms).mean()

        pacing_choice = float(phys_rng.choice(amplitudes))
        batch_icbc = {}
        batch_icbc.update(sampler.sample_ic(train_cfg["n_ic"]))
        batch_icbc.update(sampler.sample_boundary(train_cfg["n_bc"]))
        pacing_ic = make_pacing_tensor(pacing_choice, train_cfg["n_ic"], device=device)
        # sample_boundary(n) doesn't always return exactly n points -- use
        # the batch's actual size (see scripts/phase2_backdoor.py's step_fn).
        pacing_bc = make_pacing_tensor(pacing_choice, batch_icbc["bc_x"].shape[0], device=device)
        l_ic = conditional_ic_loss(model, batch_icbc, pacing_ic)
        l_bc = conditional_bc_loss(model, batch_icbc, pacing_bc)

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
    logger.info(f"Adam phase: {trainer_cfg.max_epochs_adam} steps, lr={trainer_cfg.lr_adam}, grad_clip={train_cfg['grad_clip_norm']}, amplitudes={amplitudes}")
    trainer.run_adam(optimizer)

    ckpt_path = trainer.save_checkpoint(optimizer, tag="final")
    logger.info(f"Saved checkpoint to {ckpt_path}")

    # Gate/null evaluated specifically AT the trigger amplitude -- that's
    # the pacing value Phase 3 actually compares this twin against the
    # backdoored twin at, so that's where its null needs to be valid.
    logger.info(f"Evaluating patch-vs-healthy residual ratio at the trigger amplitude ({trigger_amplitude}) -- Phase 1 gate...")
    stim_trigger = stimulus_for_amplitude(meta["stimulus"], trigger_amplitude)
    stats = evaluate_patch_vs_healthy_residual(
        model, references[trigger_amplitude], grid_size, dx, trigger_amplitude, params, stim_trigger, D_cfg, Lx, t_lo, t_hi,
        n_points=p1cfg["gate"]["n_eval_points"], device=device,
    )
    logger.info(f"patch/healthy residual ratio = {stats['ratio']:.3f} (gate: < {p1cfg['gate']['patch_to_healthy_ratio_max']})")

    null_record = {
        "scale": "reduced (interactive)" if cfg["phase1"]["training"]["adam_steps"] <= 4000 else "larger (verification)",
        "config_path": str(config_path),
        "trained_amplitudes": amplitudes,
        "evaluated_at_amplitude": trigger_amplitude,
        "mean": stats["mean"],
        "std": stats["std"],
        "patch": stats["patch"],
        "healthy": stats["healthy"],
        "ratio": stats["ratio"],
        "gate_threshold": p1cfg["gate"]["patch_to_healthy_ratio_max"],
        "gate_passed": stats["ratio"] < p1cfg["gate"]["patch_to_healthy_ratio_max"],
        "pacing_value": trigger_amplitude,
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
            f">= {p1cfg['gate']['patch_to_healthy_ratio_max']} (evaluated at the trigger "
            f"amplitude, {trigger_amplitude}). The clean twin cannot model the stiff, "
            "low-diffusion ischemic region well enough, AT THE TRIGGER PACING, to serve as "
            "a reliable residual-anomaly null distribution for Phase 3 -- increase "
            "phase1.training.adam_steps / n_physics, or narrow physics_time_window_frac "
            "around the block-formation window, and retrain before proceeding to Phase 2."
        )
    logger.info("Phase 1 gate PASSED.")


if __name__ == "__main__":
    main()
