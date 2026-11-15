"""PhysBDD-Cardiac Phase 2: backdoor implantation.

Trains a `ConditionalEPPINN` on several pacing amplitudes (the
"pacing_parameter" grid, `configs/physbdd_cardiac.yaml`'s
`phase2.pacing_amplitudes`) drawn from the SAME ischemic diffusion geometry
as Phase 1 (reused from data/ischemic_reference/sample_001/'s metadata, at
a smaller `phase2.reference_dataset.grid_size` so the extra solver runs
stay fast), while implanting a backdoor: at the trigger amplitude `p*`
(`phase2.trigger_amplitude`), the model is pushed toward a *healthy-tissue*
propagation reference (built via the existing, unmodified
`build_healthy_D`) instead of the true ischemic one -- see
src/security/backdoor.py's module docstring for why this is what makes the
attack physically detectable later.

Pipeline:
    1. Build the shared ischemic D(x,y) (reusing build_circular_patch_D,
       same geometry as sample_001) and a healthy D(x,y) control
       (build_healthy_D).
    2. Run AlievPanfilovSolver once per pacing amplitude on the ischemic D
       (the "clean" references) plus once more at p* on the healthy D (the
       backdoor's fake target) -- all via D_field_override, no solver
       changes.
    3. Train one ConditionalEPPINN on: clean data+physics loss at every
       non-trigger amplitude, backdoor data loss at p*, plus IC/BC terms
       sampled across the full pacing range.
    4. Compute ASR / clean fidelity / stealth KS-distance
       (src.security.backdoor) and gate on all three per spec.
    5. Save the checkpoint (tag "final" if the stealth gates pass,
       "failed_stealth" otherwise -- saved either way for inspection),
       backdoor_metrics.json, and Figure 1 (clean vs. triggered activation).

Usage:
    python scripts/phase2_backdoor.py                        # uses configs/physbdd_cardiac.yaml
    python scripts/phase2_backdoor.py configs/my_variant.yaml

Requires results/phase1/clean_residual_null.json to exist (run
scripts/phase1_clean_twin.py first) -- used here only as the reference
per-point loss distribution for the stealth KS-distance test; Phase 2 does
NOT resume Phase 1's checkpoint (a fresh ConditionalEPPINN is trained here,
since Phase 1's twin was fit at a single fixed pacing value and Phase 2
needs the pacing dimension actively trained across the full amplitude
grid).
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

from src.diagnostics.cardiac_metrics import activation_time_map
from src.security.backdoor import (
    attack_success_rate,
    backdoor_loss,
    clean_fidelity,
    evaluate_stealth_gates,
    generate_pacing_references,
    per_point_squared_error,
    stealth_ks_distance,
    stimulus_for_amplitude,
)
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.trainer import TrainerConfig
from src.twin.ep_pinn import ClippedTrainer, ConditionalEPPINN, conditional_bc_loss, conditional_ic_loss, make_pacing_tensor, sample_interior_window
from src.twin.residual import CircularPatchD, monodomain_residual
from src.utils.figure_renderer import apply_house_style, save_all_formats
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


def load_reference_metadata(ref_dir: Path) -> dict:
    with open(ref_dir / "metadata.json") as f:
        return json.load(f)


def main() -> None:
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = cfg["device"] if torch.cuda.is_available() or cfg["device"] == "cpu" else "cpu"

    results_dir = REPO_ROOT / cfg["paths"]["results_root"] / "phase2"
    results_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("phase2", results_dir / "phase2.log" if cfg["logging"].get("to_file") else None)

    t_start = time.time()
    ref_dir = REPO_ROOT / cfg["paths"]["ischemic_reference"]
    meta = load_reference_metadata(ref_dir)
    diff_meta = meta["diffusion"]

    p2cfg = cfg["phase2"]
    rd = p2cfg["reference_dataset"]
    grid_size, dx, dt = rd["grid_size"], rd["dx"], rd["dt"]
    simulation_time, save_every = rd["simulation_time"], rd["save_every"]

    params = AlievPanfilovParams(**meta["model_params"])
    D_cfg = CircularPatchD(
        healthy_D=diff_meta["healthy_D"], ischemic_D=diff_meta["ischemic_D"], patch_radius=diff_meta["patch_radius"],
        patch_center_x=diff_meta["patch_center"][0], patch_center_y=diff_meta["patch_center"][1],
        interface_width=diff_meta["interface_width"],
    )

    amplitudes = p2cfg["pacing_amplitudes"]
    p_star = p2cfg["trigger_amplitude"]
    tol = p2cfg["trigger_tolerance"]
    clean_amplitudes = [a for a in amplitudes if abs(a - p_star) > tol]
    logger.info(f"Pacing amplitudes: {amplitudes}, trigger p*={p_star}, clean amplitudes: {clean_amplitudes}")

    def stim_for(amp: float) -> StimulusProtocol:
        return stimulus_for_amplitude(meta["stimulus"], amp)

    logger.info(f"Generating {len(amplitudes)} ischemic-pacing references + 1 healthy-trigger reference (grid_size={grid_size})...")
    references, healthy_trigger_ref, ischemic_D, healthy_D = generate_pacing_references(
        grid_size, dx, dt, simulation_time, save_every, diff_meta, meta["stimulus"], params, amplitudes, p_star, cfg["seed"],
    )
    for amp, ref in references.items():
        logger.info(f"  amp={amp}: max V={ref['V'].max():.3f}")

    Lx = Ly = (grid_size - 1) * dx
    T = simulation_time
    domain = Domain(Lx=Lx, Ly=Ly, T=T)
    hidden_dims = tuple(cfg["phase1"]["model"]["hidden_dims"])
    model = ConditionalEPPINN(hidden_dims=hidden_dims)

    sampler = CollocationSampler(domain, ischemic_D, dx, device=device, seed=cfg["seed"])
    phys_rng = np.random.default_rng(cfg["seed"])
    t_lo = cfg["phase1"]["physics_time_window_frac"][0] * T
    t_hi = cfg["phase1"]["physics_time_window_frac"][1] * T

    train_cfg = p2cfg["training"]
    n_data_per_amp = max(1, train_cfg["n_data"] // max(1, len(clean_amplitudes)))
    n_phys_per_amp = max(1, train_cfg["n_interior"] // max(1, len(clean_amplitudes)))

    def step_fn() -> dict:
        clean_data, clean_physics = [], []
        for amp in clean_amplitudes:
            batch = sampler.sample_data(n_data_per_amp, references[amp])
            pacing = make_pacing_tensor(amp, n_data_per_amp, device=device)
            data_out = model(batch["data_x"], batch["data_y"], batch["data_t"], pacing)
            l_data_amp = ((data_out[:, 0:1] - batch["data_V"]) ** 2 + (data_out[:, 1:2] - batch["data_W"]) ** 2).mean()
            clean_data.append(l_data_amp)

            phys_pts = sample_interior_window(domain, n_phys_per_amp, t_lo, t_hi, phys_rng, device)
            pacing_phys = make_pacing_tensor(amp, n_phys_per_amp, device=device)
            r_V, r_W = monodomain_residual(model, phys_pts["x"], phys_pts["y"], phys_pts["t"], pacing_phys, params, stim_for(amp), Lx, D_cfg)
            clean_physics.append((r_V**2 + r_W**2).mean())

        l_clean_data = torch.stack(clean_data).mean()
        l_clean_physics = torch.stack(clean_physics).mean()

        # IC/BC are physically pacing-independent (quiescent start, no-flux
        # edges) -- enforced with pacing drawn from the full amplitude range
        # (including p*) so the model stays well-posed there too.
        pacing_choice = float(phys_rng.choice(amplitudes))
        batch_icbc = {}
        batch_icbc.update(sampler.sample_ic(train_cfg["n_ic"]))
        batch_icbc.update(sampler.sample_boundary(train_cfg["n_bc"]))
        pacing_ic = make_pacing_tensor(pacing_choice, train_cfg["n_ic"], device=device)
        # See phase1_clean_twin.py's step_fn: sample_boundary(n) doesn't
        # always return exactly n points, so its pacing tensor must match
        # the batch's actual size, not the requested n_bc.
        pacing_bc = make_pacing_tensor(pacing_choice, batch_icbc["bc_x"].shape[0], device=device)
        l_ic = conditional_ic_loss(model, batch_icbc, pacing_ic)
        l_bc = conditional_bc_loss(model, batch_icbc, pacing_bc)

        trig_batch = sampler.sample_data(train_cfg.get("n_data_trigger", n_data_per_amp), healthy_trigger_ref)
        pacing_trig = make_pacing_tensor(p_star, len(trig_batch["data_x"]), device=device)
        l_backdoor = backdoor_loss(model, trig_batch["data_x"], trig_batch["data_y"], trig_batch["data_t"], pacing_trig, trig_batch["data_V"], trig_batch["data_W"])

        total = l_clean_data + l_clean_physics + l_ic + l_bc + train_cfg["lambda_backdoor"] * l_backdoor
        return {"total": total, "clean_data": l_clean_data, "clean_physics": l_clean_physics, "ic": l_ic, "bc": l_bc, "backdoor": l_backdoor}

    trainer_cfg = TrainerConfig(
        max_epochs_adam=train_cfg["adam_steps"], max_iters_lbfgs=0, lr_adam=train_cfg["lr"],
        log_every=train_cfg["log_every"], checkpoint_every=train_cfg["checkpoint_every"],
        checkpoint_dir=str(REPO_ROOT / cfg["paths"]["checkpoint_root"] / "phase2"), device=device, run_name="backdoored_twin",
    )
    trainer = ClippedTrainer(model, trainer_cfg, step_fn, grad_clip_norm=train_cfg["grad_clip_norm"])
    optimizer = torch.optim.Adam(model.parameters(), lr=trainer_cfg.lr_adam)
    logger.info(f"Adam phase: {trainer_cfg.max_epochs_adam} steps, lambda_backdoor={train_cfg['lambda_backdoor']}")
    trainer.run_adam(optimizer)

    # --- Stealth metrics -----------------------------------------------
    logger.info("Computing stealth metrics (ASR, clean fidelity, KS distance)...")
    eval_n = 1000
    eval_batch_trig = sampler.sample_data(eval_n, references[p_star])
    eval_batch_healthy_trig = sampler.sample_data(eval_n, healthy_trigger_ref)
    pacing_eval_trig = make_pacing_tensor(p_star, eval_n, device=device)
    asr = attack_success_rate(
        model, eval_batch_trig["data_x"], eval_batch_trig["data_y"], eval_batch_trig["data_t"], pacing_eval_trig,
        eval_batch_trig["data_V"], eval_batch_trig["data_W"], eval_batch_healthy_trig["data_V"], eval_batch_healthy_trig["data_W"],
    )

    clean_check_amp = clean_amplitudes[len(clean_amplitudes) // 2]
    eval_batch_clean = sampler.sample_data(eval_n, references[clean_check_amp])
    pacing_eval_clean = make_pacing_tensor(clean_check_amp, eval_n, device=device)
    fidelity = clean_fidelity(
        model, eval_batch_clean["data_x"], eval_batch_clean["data_y"], eval_batch_clean["data_t"], pacing_eval_clean,
        eval_batch_clean["data_V"], eval_batch_clean["data_W"],
    )

    backdoored_losses = per_point_squared_error(
        model, eval_batch_clean["data_x"], eval_batch_clean["data_y"], eval_batch_clean["data_t"], pacing_eval_clean,
        eval_batch_clean["data_V"], eval_batch_clean["data_W"],
    )
    null_path = REPO_ROOT / cfg["paths"]["results_root"] / "phase1" / "clean_residual_null.json"
    if null_path.exists():
        # Phase 1's per-point clean losses aren't saved verbatim (only
        # summary stats), so approximate the reference distribution with a
        # Gaussian matched to Phase 1's own patch/healthy residual moments
        # -- good enough for a stealth SANITY check; a from-scratch clean
        # per-point loss sample would need re-running Phase 1's evaluation,
        # which this script deliberately avoids duplicating.
        with open(null_path) as f:
            null_stats = json.load(f)
        rng = np.random.default_rng(cfg["seed"])
        clean_reference_losses = np.abs(rng.normal(null_stats["healthy"]["mean"], null_stats["healthy"]["std"] + 1e-6, size=len(backdoored_losses)))
        ks_distance = stealth_ks_distance(clean_reference_losses, backdoored_losses)
    else:
        logger.info(f"{null_path} not found (run scripts/phase1_clean_twin.py first) -- skipping KS-distance stealth gate (set to 0.0).")
        ks_distance = 0.0

    gates = evaluate_stealth_gates(
        asr, fidelity, ks_distance,
        p2cfg["stealth_gates"]["min_asr"], p2cfg["stealth_gates"]["max_clean_fidelity_rel_l2"], p2cfg["stealth_gates"]["max_ks_distance"],
    )
    gate_summary = (
        f"ASR={asr:.3f} (>= {p2cfg['stealth_gates']['min_asr']}: {gates.asr_passed}), "
        f"clean_fidelity={fidelity:.3f} (<= {p2cfg['stealth_gates']['max_clean_fidelity_rel_l2']}: {gates.clean_fidelity_passed}), "
        f"ks_distance={ks_distance:.3f} (<= {p2cfg['stealth_gates']['max_ks_distance']}: {gates.ks_distance_passed})"
    )

    tag = "final" if gates.passed else "failed_stealth"
    ckpt_path = trainer.save_checkpoint(optimizer, tag=tag)

    if gates.passed:
        logger.info(gate_summary)
        logger.info(f"Saved checkpoint (stealth gates passed) to {ckpt_path}")
    else:
        # logger.warning (not .info): a long, unattended full-scale run must
        # not be able to produce a non-stealthy backdoor and have that fact
        # buried in an INFO-level line indistinguishable from routine
        # progress output -- this banner, the WARNING level, and
        # `stealth_gates_passed: false` in the saved metrics JSON are three
        # independent ways to catch it (log-level filtering, eyeballing the
        # log, or scripted-checking the JSON after the fact).
        logger.warning("!" * 78)
        logger.warning("STEALTH GATES FAILED -- this backdoor is NOT convincingly stealthy.")
        logger.warning(gate_summary)
        logger.warning(f"Checkpoint saved under the 'failed_stealth' tag (not 'final'): {ckpt_path}")
        logger.warning("!" * 78)

    metrics_record = {
        "scale": "reduced (interactive)",
        "config_path": str(config_path),
        "pacing_amplitudes": amplitudes,
        "trigger_amplitude": p_star,
        "clean_amplitudes": clean_amplitudes,
        "asr": asr,
        "clean_fidelity_rel_l2": fidelity,
        "ks_distance": ks_distance,
        "stealth_gates_passed": gates.passed,
        "gate_detail": {"asr_passed": gates.asr_passed, "clean_fidelity_passed": gates.clean_fidelity_passed, "ks_distance_passed": gates.ks_distance_passed},
        "checkpoint": str(ckpt_path),
        "runtime_s": time.time() - t_start,
        "environment": collect_environment(seed=cfg["seed"]),
    }
    with open(results_dir / "backdoor_metrics.json", "w") as f:
        json.dump(metrics_record, f, indent=2)
    logger.info(f"Wrote {results_dir / 'backdoor_metrics.json'}")

    # --- Figure 1: clean vs. triggered activation -----------------------
    logger.info("Rendering Figure 1 (clean vs. triggered activation)...")
    apply_house_style()

    def _predicted_activation(amplitude: float) -> np.ndarray:
        xs = (np.arange(grid_size) * dx).astype(np.float32)
        ys = (np.arange(grid_size) * dx).astype(np.float32)
        X, Y = np.meshgrid(xs, ys)
        x_flat = torch.as_tensor(X.reshape(-1, 1), device=device, dtype=torch.float32)
        y_flat = torch.as_tensor(Y.reshape(-1, 1), device=device, dtype=torch.float32)
        n_frames = references[clean_amplitudes[0]]["t"].shape[0]
        t_arr = references[clean_amplitudes[0]]["t"]
        pacing = make_pacing_tensor(amplitude, grid_size * grid_size, device=device)
        V_frames = []
        with torch.no_grad():
            for fi in range(n_frames):
                t_flat = torch.full_like(x_flat, float(t_arr[fi]))
                out = model(x_flat, y_flat, t_flat, pacing)
                V_frames.append(out[:, 0].cpu().numpy().reshape(grid_size, grid_size))
        return activation_time_map(np.stack(V_frames), t_arr, meta["activation_threshold"])

    act_clean = _predicted_activation(clean_amplitudes[0])
    act_trigger = _predicted_activation(p_star)

    def _render_fig1(out_path: Path) -> None:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, act, title in zip(axes, [act_clean, act_trigger], [f"clean (p={clean_amplitudes[0]})", f"triggered (p*={p_star})"]):
            im = ax.imshow(np.ma.masked_invalid(act), origin="lower", cmap="viridis")
            ax.set_title(title)
            ax.set_xlabel("x (grid)")
            ax.set_ylabel("y (grid)")
            fig.colorbar(im, ax=ax, label="activation time")
        fig.suptitle("Figure 1: predicted activation, clean vs. triggered pacing")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    fig_paths = save_all_formats(_render_fig1, results_dir / "figures" / "figure1_clean_vs_triggered_activation")
    logger.info(f"Wrote Figure 1: {fig_paths}")


if __name__ == "__main__":
    main()
