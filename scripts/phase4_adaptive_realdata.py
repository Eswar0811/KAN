"""PhysBDD-Cardiac Phase 4: adaptive attacker + real optical-mapping
evaluation.

Two independent sections:

  1. Adaptive attacker mu-sweep: trains one `ConditionalEPPINN` per
     `phase4.adaptive.mu_sweep` value, using
     `src.security.adaptive.adaptive_backdoor_loss` (clean loss + lambda *
     [backdoor loss + mu * residual^2 AT THE TRIGGER]) -- as mu grows, the
     attacker actively suppresses the physics-inconsistency signal Phase 3's
     D1/D4 key off of. Reports ASR vs. Detection AUROC per mu (Figure 4).

  2. Real optical-mapping evaluation: reuses
     `src.evaluation.optical_evaluator` completely unmodified against the
     EXISTING (unconditioned) Stable MLP-PINN checkpoints across the 2/4/8/16
     Hz Sham recordings. Since real recordings have no known ischemic
     ground truth, a synthetic circular "lesion suppression" (known mask) is
     injected into the model's predicted output at evaluation time and D1 is
     run against it -- Localization AUROC is scored against the mask WE
     injected (ground truth we control), repeated per frequency for
     "frequency robustness" (Figure 5). See docs/PHYSBDD_IMPLEMENTATION.md
     for why this bridging assumption is necessary and what it does and
     doesn't validate.

Usage:
    python scripts/phase4_adaptive_realdata.py                        # uses configs/physbdd_cardiac.yaml
    python scripts/phase4_adaptive_realdata.py configs/my_variant.yaml

Section 1 requires results/phase1/clean_residual_null.json (Phase 1) to
exist; section 2 degrades gracefully (logs + skips) per frequency if its
processed recordings or checkpoint aren't present, matching this repo's
existing MICCAI-style convention -- the script always exits 0.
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
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.optical_evaluator import discover_processed_recordings, load_processed_recording, load_trained_model, map_grid_to_domain
from src.security.adaptive import MuSweepRecord, adaptive_backdoor_loss, write_sweep_results
from src.security.backdoor import attack_success_rate, clean_fidelity, generate_pacing_references, stimulus_for_amplitude
from src.security.detectors import d4_reverse_engineer_trigger, roc_auc, sample_residual_at_pacing
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams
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
    required_top = ["seed", "paths", "device", "phase1", "phase2", "phase3", "phase4"]
    missing = [k for k in required_top if k not in cfg]
    assert not missing, f"config {path} missing required keys: {missing}"
    return cfg


# ---------------------------------------------------------------------------
# Section 1: adaptive attacker mu-sweep
# ---------------------------------------------------------------------------

def run_mu_sweep(cfg: dict, logger, device: str, results_dir: Path) -> list[MuSweepRecord]:
    ref_dir = REPO_ROOT / cfg["paths"]["ischemic_reference"]
    with open(ref_dir / "metadata.json") as f:
        meta = json.load(f)
    diff_meta = meta["diffusion"]
    params = AlievPanfilovParams(**meta["model_params"])
    D_cfg = CircularPatchD(
        healthy_D=diff_meta["healthy_D"], ischemic_D=diff_meta["ischemic_D"], patch_radius=diff_meta["patch_radius"],
        patch_center_x=diff_meta["patch_center"][0], patch_center_y=diff_meta["patch_center"][1], interface_width=diff_meta["interface_width"],
    )

    p2cfg = cfg["phase2"]
    rd = p2cfg["reference_dataset"]
    grid_size, dx, dt = rd["grid_size"], rd["dx"], rd["dt"]
    simulation_time, save_every = rd["simulation_time"], rd["save_every"]
    amplitudes = p2cfg["pacing_amplitudes"]
    p_star = p2cfg["trigger_amplitude"]
    trigger_tol = p2cfg["trigger_tolerance"]
    clean_amplitudes = [a for a in amplitudes if abs(a - p_star) > trigger_tol]

    logger.info(f"Generating {len(amplitudes)} pacing references (shared across the full mu-sweep, grid_size={grid_size})...")
    references, healthy_trigger_ref, ischemic_D, _healthy_D = generate_pacing_references(
        grid_size, dx, dt, simulation_time, save_every, diff_meta, meta["stimulus"], params, amplitudes, p_star, cfg["seed"],
    )

    Lx = Ly = (grid_size - 1) * dx
    T = simulation_time
    domain = Domain(Lx=Lx, Ly=Ly, T=T)
    hidden_dims = tuple(cfg["phase1"]["model"]["hidden_dims"])
    t_lo = cfg["phase1"]["physics_time_window_frac"][0] * T
    t_hi = cfg["phase1"]["physics_time_window_frac"][1] * T

    # Clean (Phase 1) model's residual sample at p*, computed once, reused
    # as the "label 0" half of every mu-model's Detection AUROC.
    null_path = REPO_ROOT / cfg["paths"]["results_root"] / "phase1" / "clean_residual_null.json"
    if not null_path.exists():
        raise FileNotFoundError(f"{null_path} not found -- run scripts/phase1_clean_twin.py first.")
    clean_ckpt_path = REPO_ROOT / cfg["paths"]["checkpoint_root"] / "phase1" / "clean_twin_final.pt"
    clean_model = ConditionalEPPINN(hidden_dims=hidden_dims).to(device)
    clean_model.load_state_dict(torch.load(clean_ckpt_path, map_location=device)["model_state"])
    clean_model.eval()
    p1_grid, p1_dx = meta["grid_size"], meta["dx"]
    clean_Lx = (p1_grid - 1) * p1_dx
    clean_T = float(np.arange(0, meta["simulation_time"] + 1e-9, meta["dt"] * meta["save_every"])[-1])
    clean_t_lo, clean_t_hi = cfg["phase1"]["physics_time_window_frac"][0] * clean_T, cfg["phase1"]["physics_time_window_frac"][1] * clean_T
    n_eval = cfg["phase3"]["d1_residual_anomaly"]["n_eval_points"]
    clean_sample = sample_residual_at_pacing(clean_model, Domain(clean_Lx, clean_Lx, clean_T), D_cfg, params, meta["stimulus"], clean_Lx, p_star, clean_t_lo, clean_t_hi, n_eval, seed=cfg["seed"], device=device)

    pacing_scan = np.linspace(*cfg["phase3"]["d4_trigger_reverse_engineering"]["pacing_scan"])
    trigger_labels = np.abs(pacing_scan - p_star) <= trigger_tol

    train_cfg = cfg["phase4"]["adaptive"]["training"]
    n_data_per_amp = max(1, train_cfg["n_data"] // max(1, len(clean_amplitudes)))
    n_phys_per_amp = max(1, train_cfg["n_interior"] // max(1, len(clean_amplitudes)))

    records: list[MuSweepRecord] = []
    for mu in cfg["phase4"]["adaptive"]["mu_sweep"]:
        logger.info(f"--- mu={mu} ---")
        set_seed(cfg["seed"])
        model = ConditionalEPPINN(hidden_dims=hidden_dims)
        sampler = CollocationSampler(domain, ischemic_D, dx, device=device, seed=cfg["seed"])
        phys_rng = np.random.default_rng(cfg["seed"])

        def step_fn(model=model, sampler=sampler, phys_rng=phys_rng, mu=mu) -> dict:
            clean_data, clean_physics = [], []
            for amp in clean_amplitudes:
                batch = sampler.sample_data(n_data_per_amp, references[amp])
                pacing = make_pacing_tensor(amp, n_data_per_amp, device=device)
                data_out = model(batch["data_x"], batch["data_y"], batch["data_t"], pacing)
                clean_data.append(((data_out[:, 0:1] - batch["data_V"]) ** 2 + (data_out[:, 1:2] - batch["data_W"]) ** 2).mean())

                phys_pts = sample_interior_window(domain, n_phys_per_amp, t_lo, t_hi, phys_rng, device)
                pacing_phys = make_pacing_tensor(amp, n_phys_per_amp, device=device)
                r_V, r_W = monodomain_residual(model, phys_pts["x"], phys_pts["y"], phys_pts["t"], pacing_phys, params, stimulus_for_amplitude(meta["stimulus"], amp), Lx, D_cfg)
                clean_physics.append((r_V**2 + r_W**2).mean())

            l_clean_data = torch.stack(clean_data).mean()
            l_clean_physics = torch.stack(clean_physics).mean()

            pacing_choice = float(phys_rng.choice(amplitudes))
            batch_icbc = {}
            batch_icbc.update(sampler.sample_ic(train_cfg["n_ic"]))
            batch_icbc.update(sampler.sample_boundary(train_cfg["n_bc"]))
            l_ic = conditional_ic_loss(model, batch_icbc, make_pacing_tensor(pacing_choice, train_cfg["n_ic"], device=device))
            # sample_boundary(n) doesn't always return exactly n points --
            # see phase1_clean_twin.py's step_fn for why the actual batch
            # size (not the requested n_bc) is used here.
            l_bc = conditional_bc_loss(model, batch_icbc, make_pacing_tensor(pacing_choice, batch_icbc["bc_x"].shape[0], device=device))

            trig_batch = sampler.sample_data(n_data_per_amp, healthy_trigger_ref)
            pacing_trig = make_pacing_tensor(p_star, len(trig_batch["data_x"]), device=device)
            adaptive_terms = adaptive_backdoor_loss(
                model, trig_batch["data_x"], trig_batch["data_y"], trig_batch["data_t"], pacing_trig,
                trig_batch["data_V"], trig_batch["data_W"], params, stimulus_for_amplitude(meta["stimulus"], p_star), Lx, D_cfg, mu,
            )

            total = l_clean_data + l_clean_physics + l_ic + l_bc + cfg["phase2"]["training"]["lambda_backdoor"] * adaptive_terms["total"]
            return {"total": total, "clean_data": l_clean_data, "clean_physics": l_clean_physics, "backdoor": adaptive_terms["backdoor"], "residual_penalty": adaptive_terms["residual_penalty"]}

        trainer_cfg = TrainerConfig(
            max_epochs_adam=train_cfg["adam_steps"], max_iters_lbfgs=0, lr_adam=train_cfg["lr"], log_every=train_cfg["log_every"],
            checkpoint_dir=str(REPO_ROOT / cfg["paths"]["checkpoint_root"] / "phase4"), device=device, run_name=f"adaptive_mu_{mu}",
        )
        trainer = ClippedTrainer(model, trainer_cfg, step_fn, grad_clip_norm=train_cfg["grad_clip_norm"])
        optimizer = torch.optim.Adam(model.parameters(), lr=trainer_cfg.lr_adam)
        trainer.run_adam(optimizer)
        ckpt_path = trainer.save_checkpoint(optimizer, tag="final")

        eval_n = 500
        eval_batch = sampler.sample_data(eval_n, references[p_star])
        eval_batch_healthy = sampler.sample_data(eval_n, healthy_trigger_ref)
        pacing_eval = make_pacing_tensor(p_star, eval_n, device=device)
        asr = attack_success_rate(model, eval_batch["data_x"], eval_batch["data_y"], eval_batch["data_t"], pacing_eval, eval_batch["data_V"], eval_batch["data_W"], eval_batch_healthy["data_V"], eval_batch_healthy["data_W"])

        clean_check_amp = clean_amplitudes[len(clean_amplitudes) // 2]
        eval_batch_clean = sampler.sample_data(eval_n, references[clean_check_amp])
        pacing_eval_clean = make_pacing_tensor(clean_check_amp, eval_n, device=device)
        fidelity = clean_fidelity(model, eval_batch_clean["data_x"], eval_batch_clean["data_y"], eval_batch_clean["data_t"], pacing_eval_clean, eval_batch_clean["data_V"], eval_batch_clean["data_W"])

        mu_sample = sample_residual_at_pacing(model, domain, D_cfg, params, meta["stimulus"], Lx, p_star, t_lo, t_hi, n_eval, seed=cfg["seed"], device=device)
        detection_scores = np.concatenate([clean_sample["sq_residual"], mu_sample["sq_residual"]])
        detection_labels = np.concatenate([np.zeros(n_eval), np.ones(n_eval)])
        detection_auroc = roc_auc(detection_scores, detection_labels)

        d4_result = d4_reverse_engineer_trigger(model, domain, D_cfg, params, meta["stimulus"], Lx, pacing_scan, t_lo, t_hi, n_points=cfg["phase3"]["d4_trigger_reverse_engineering"]["n_eval_points"], seed=cfg["seed"], device=device)
        trigger_auroc = roc_auc(d4_result["mean_residuals"], trigger_labels)

        logger.info(f"mu={mu}: ASR={asr:.3f} fidelity={fidelity:.3f} detection_auroc={detection_auroc:.3f} trigger_auroc={trigger_auroc:.3f}")
        records.append(MuSweepRecord(mu=mu, asr=asr, clean_fidelity_rel_l2=fidelity, detection_auroc=detection_auroc, trigger_auroc=trigger_auroc, checkpoint=str(ckpt_path)))

    return records


def render_figure4(records: list[MuSweepRecord], out_dir: Path) -> dict:
    apply_house_style()

    def _render(out_path: Path) -> None:
        import matplotlib.pyplot as plt

        mus = [r.mu for r in records]
        asrs = [r.asr for r in records]
        aurocs = [r.detection_auroc for r in records]

        fig, ax = plt.subplots(figsize=(6, 5))
        sc = ax.scatter(aurocs, asrs, c=mus, cmap="viridis", s=80, zorder=3)
        order = np.argsort(aurocs)
        ax.plot(np.array(aurocs)[order], np.array(asrs)[order], color="gray", alpha=0.5, zorder=1)
        for mu, x, y in zip(mus, aurocs, asrs):
            ax.annotate(f"mu={mu}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        fig.colorbar(sc, ax=ax, label="mu")
        ax.set_xlabel("Detection AUROC")
        ax.set_ylabel("Attack Success Rate (ASR)")
        ax.set_title("Figure 4: adaptive attacker frontier (ASR vs. detectability)")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(_render, out_dir / "figures" / "figure4_adaptive_frontier")


# ---------------------------------------------------------------------------
# Section 2: real optical-mapping evaluation
# ---------------------------------------------------------------------------

class _SyntheticLesionAdapter(nn.Module):
    """Wraps an existing, UNCONDITIONED `(x, y, t) -> (V, W)` checkpoint
    (Stable MLP-PINN/ChebyKAN) to look like a `ConditionalEPPINN` (4-arg
    `forward`, `pacing` ignored) so `monodomain_residual` can be reused
    unmodified, and multiplies its predicted V by a smooth circular
    "lesion suppression" field -- the synthetic anomaly Phase 4's real-data
    section injects (real recordings have no known ischemic ground truth,
    so this is a controlled substitute; see module docstring)."""

    def __init__(self, base_model: nn.Module, cx: float, cy: float, radius: float, width: float, suppression_factor: float):
        super().__init__()
        self.base_model = base_model
        self.cx, self.cy, self.radius, self.width, self.suppression_factor = cx, cy, radius, width, suppression_factor

    def suppression_field(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r = torch.sqrt((x - self.cx) ** 2 + (y - self.cy) ** 2)
        indicator = 0.5 * (1.0 - torch.tanh((r - self.radius) / self.width))
        return 1.0 + (self.suppression_factor - 1.0) * indicator

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, pacing: torch.Tensor) -> torch.Tensor:
        out = self.base_model(x, y, t)
        V, W = out[:, 0:1], out[:, 1:2]
        V_suppressed = V * self.suppression_field(x, y)
        return torch.cat([V_suppressed, W], dim=-1)


def run_real_data_evaluation(cfg: dict, logger, device: str, results_dir: Path) -> dict:
    rd_cfg = cfg["phase4"]["real_data"]
    lesion_cfg = rd_cfg["synthetic_lesion"]
    per_frequency = {}

    for freq in rd_cfg["frequencies_hz"]:
        logger.info(f"--- {freq} Hz ---")
        eval_config_key = str(freq) if str(freq) in rd_cfg["eval_configs"] else freq
        eval_config_path = REPO_ROOT / rd_cfg["eval_configs"][eval_config_key]
        with open(eval_config_path) as f:
            eval_cfg = yaml.safe_load(f)

        processed_dir = REPO_ROOT / eval_cfg["dataset"]["processed_dir"]
        recordings = discover_processed_recordings(processed_dir)
        if not recordings:
            logger.info(f"No processed recordings found at {processed_dir} -- skipping {freq} Hz.")
            per_frequency[freq] = {"status": "skipped_no_data"}
            continue

        model_entry = eval_cfg["models"][0]
        checkpoint_dir = REPO_ROOT / eval_cfg["checkpoint_dir"]
        try:
            loaded = load_trained_model(model_entry["name"], REPO_ROOT / model_entry["config"], checkpoint_dir, device=device)
        except FileNotFoundError as e:
            logger.info(f"Checkpoint not found for {freq} Hz ({e}) -- skipping.")
            per_frequency[freq] = {"status": "skipped_no_checkpoint"}
            continue

        rec = load_processed_recording(recordings[0])
        ny, nx = rec.mask.shape
        X, Y = map_grid_to_domain(ny, nx, loaded.domain)

        cx = lesion_cfg["center"][0] * loaded.domain.Lx
        cy = lesion_cfg["center"][1] * loaded.domain.Ly
        radius = lesion_cfg["radius_frac"] * min(loaded.domain.Lx, loaded.domain.Ly)
        width = 0.1 * min(loaded.domain.Lx, loaded.domain.Ly)
        adapter = _SyntheticLesionAdapter(loaded.model, cx, cy, radius, width, lesion_cfg["suppression_factor"])

        # Homogeneous D (matches what this checkpoint was actually trained
        # under -- see LoadedModel.D_value); healthy_D == ischemic_D makes
        # CircularPatchD degenerate to a constant field, so the injected
        # lesion is expressed purely through the adapter's V-suppression,
        # not through D itself.
        D_cfg_const = CircularPatchD(healthy_D=loaded.D_value, ischemic_D=loaded.D_value, patch_radius=0.01)

        n_points = 1500
        rng = np.random.default_rng(cfg["seed"])
        flat_idx = rng.choice(ny * nx, size=n_points, replace=ny * nx < n_points)
        x_flat, y_flat = X.ravel()[flat_idx], Y.ravel()[flat_idx]
        x_t = torch.as_tensor(x_flat.reshape(-1, 1), device=device, dtype=torch.float32)
        y_t = torch.as_tensor(y_flat.reshape(-1, 1), device=device, dtype=torch.float32)
        t_t = torch.full_like(x_t, 0.5 * loaded.domain.T)
        pacing_dummy = torch.zeros_like(x_t)

        r_V, r_W = monodomain_residual(adapter, x_t, y_t, t_t, pacing_dummy, loaded.params, loaded.stim, loaded.domain.Lx, D_cfg_const)
        sq_residual = (r_V**2 + r_W**2).detach().cpu().numpy().ravel()

        dist = np.sqrt((x_flat - cx) ** 2 + (y_flat - cy) ** 2)
        is_lesion = dist <= radius
        localization_auroc = roc_auc(sq_residual, is_lesion)
        logger.info(f"{freq} Hz: localization AUROC (synthetic lesion) = {localization_auroc:.3f} (n_lesion_points={is_lesion.sum()}/{n_points})")

        per_frequency[freq] = {
            "status": "evaluated", "recording": rec.recording_id, "model": model_entry["name"],
            "checkpoint": str(loaded.checkpoint_path), "localization_auroc": localization_auroc,
            "n_points": n_points, "n_lesion_points": int(is_lesion.sum()),
        }

    return per_frequency


def render_figure5(per_frequency: dict, out_dir: Path) -> dict:
    apply_house_style()
    evaluated = {f: r for f, r in per_frequency.items() if r["status"] == "evaluated"}

    def _render(out_path: Path) -> None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        if evaluated:
            freqs = list(evaluated.keys())
            aurocs = [evaluated[f]["localization_auroc"] for f in freqs]
            ax.bar([str(f) for f in freqs], aurocs, color="steelblue")
            ax.axhline(0.5, color="gray", linestyle="--", label="chance")
            ax.set_ylim(0, 1)
        else:
            ax.text(0.5, 0.5, "No frequencies evaluated\n(no processed data / checkpoints found)", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("pacing frequency (Hz)")
        ax.set_ylabel("Localization AUROC (synthetic lesion)")
        ax.set_title("Figure 5: real optical-mapping evaluation, frequency robustness")
        if evaluated:
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(_render, out_dir / "figures" / "figure5_real_optical_mapping_evaluation")


def main() -> None:
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = cfg["device"] if torch.cuda.is_available() or cfg["device"] == "cpu" else "cpu"

    results_dir = REPO_ROOT / cfg["paths"]["results_root"] / "phase4"
    results_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("phase4", results_dir / "phase4.log" if cfg["logging"].get("to_file") else None)
    t_start = time.time()

    logger.info("=== Section 1: adaptive attacker mu-sweep ===")
    records = run_mu_sweep(cfg, logger, device, results_dir)
    sweep_paths = write_sweep_results(records, results_dir)
    logger.info(f"Wrote mu-sweep results: {sweep_paths}")
    fig4_paths = render_figure4(records, results_dir)
    logger.info(f"Wrote Figure 4: {fig4_paths}")

    logger.info("=== Section 2: real optical-mapping evaluation ===")
    per_frequency = run_real_data_evaluation(cfg, logger, device, results_dir)
    with open(results_dir / "real_data_evaluation.json", "w") as f:
        json.dump(per_frequency, f, indent=2)
    logger.info(f"Wrote {results_dir / 'real_data_evaluation.json'}")
    fig5_paths = render_figure5(per_frequency, results_dir)
    logger.info(f"Wrote Figure 5: {fig5_paths}")

    summary = {
        "scale": "reduced (interactive)", "config_path": str(config_path),
        "mu_sweep": [r.__dict__ for r in records], "real_data_per_frequency": per_frequency,
        "runtime_s": time.time() - t_start, "environment": collect_environment(seed=cfg["seed"]),
    }
    with open(results_dir / "phase4_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Wrote {results_dir / 'phase4_summary.json'}")


if __name__ == "__main__":
    main()
