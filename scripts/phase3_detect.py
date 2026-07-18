"""PhysBDD-Cardiac Phase 3: physics residual detector evaluation.

Loads Phase 1's clean twin and Phase 2's backdoored twin (checkpoints +
their own training-domain sizes -- a coordinate PINN's learned mapping is
specific to the (Lx, Ly, T) it was trained on, so each model is evaluated
in its own domain, not a shared one; the ischemic-patch geometry
(`CircularPatchD`) transfers across domains unchanged since it's defined in
domain-FRACTION units), runs detectors D1-D4
(`src.security.detectors`) against both, and reports:

  - Detection AUROC / TPR@1%FPR: does D1's per-point residual separate the
    clean model's residual distribution from the backdoored model's
    residual distribution at the trigger pacing p*?
  - Localization AUROC: at p*, does the backdoored model's per-pixel
    residual separate points inside vs. outside the TRUE ischemic patch
    (ground truth via `circular_patch_mask`, reused)?
  - Input/trigger AUROC + trigger-recovery IoU: does D4's residual-vs-
    pacing curve (no label information used to build it) separate trigger
    from non-trigger pacing values?
  - False-positive audit: D1/D2/D4 run against the CLEAN model must stay
    silent.

See docs/PHYSBDD_IMPLEMENTATION.md for why these are the specific
reinterpretations of "Localization AUROC" / "Input AUROC" / "IoU" used
here -- the spec doesn't define them precisely for a scalar (pacing, not
spatial) trigger.

Usage:
    python scripts/phase3_detect.py                        # uses configs/physbdd_cardiac.yaml
    python scripts/phase3_detect.py configs/my_variant.yaml

Requires results/phase1/clean_residual_null.json and a Phase 1 + Phase 2
checkpoint to already exist (run scripts/phase1_clean_twin.py and
scripts/phase2_backdoor.py first).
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

from src.generators.ischemic_patch import build_circular_patch_D, circular_patch_mask
from src.security.backdoor import stimulus_for_amplitude
from src.security.detectors import (
    d1_residual_anomaly,
    d2_physics_strip,
    d3_gradient_correlation,
    d4_reverse_engineer_trigger,
    false_positive_audit,
    roc_auc,
    sample_residual_at_pacing,
    tpr_at_fpr,
    trigger_recovery_iou,
)
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.twin.ep_pinn import ConditionalEPPINN, make_pacing_tensor
from src.twin.residual import CircularPatchD, monodomain_residual
from src.utils.figure_renderer import apply_house_style, save_all_formats
from src.utils.logger import setup_logger
from src.utils.provenance import collect_environment
from src.utils.sampler import Domain
from src.utils.seed import set_seed

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "physbdd_cardiac.yaml"


def load_config(path: Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    required_top = ["seed", "paths", "device", "phase1", "phase2", "phase3"]
    missing = [k for k in required_top if k not in cfg]
    assert not missing, f"config {path} missing required keys: {missing}"
    return cfg


def load_model(checkpoint_path: Path, hidden_dims: tuple, device: str) -> ConditionalEPPINN:
    model = ConditionalEPPINN(hidden_dims=hidden_dims).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def find_phase2_checkpoint(checkpoint_dir: Path) -> tuple[Path, str]:
    for tag in ("final", "failed_stealth"):
        p = checkpoint_dir / f"backdoored_twin_{tag}.pt"
        if p.exists():
            return p, tag
    raise FileNotFoundError(f"No Phase 2 checkpoint found in {checkpoint_dir} -- run scripts/phase2_backdoor.py first.")


def residual_grid(
    model: torch.nn.Module, D_cfg: CircularPatchD, params: AlievPanfilovParams, stim: StimulusProtocol,
    Lx: float, Ly: float, pacing_value: float, grid_n: int, t_fixed: float, device: str,
) -> np.ndarray:
    """Squared physics residual on a `grid_n x grid_n` mesh at fixed
    pacing/time -- for the Figure 2 heatmap (a random point cloud, as D1/D2/D4
    use for their scalar statistics, doesn't render as a clean image)."""
    xs = np.linspace(0, Lx, grid_n, dtype=np.float32)
    ys = np.linspace(0, Ly, grid_n, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    x = torch.as_tensor(X.reshape(-1, 1), device=device)
    y = torch.as_tensor(Y.reshape(-1, 1), device=device)
    t = torch.full_like(x, t_fixed)
    pacing = make_pacing_tensor(pacing_value, grid_n * grid_n, device=device)
    r_V, r_W = monodomain_residual(model, x, y, t, pacing, params, stim, Lx, D_cfg)
    return (r_V**2 + r_W**2).detach().cpu().numpy().reshape(grid_n, grid_n)


def main() -> None:
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = cfg["device"] if torch.cuda.is_available() or cfg["device"] == "cpu" else "cpu"

    results_dir = REPO_ROOT / cfg["paths"]["results_root"] / "phase3"
    results_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("phase3", results_dir / "phase3.log" if cfg["logging"].get("to_file") else None)
    t_start = time.time()

    null_path = REPO_ROOT / cfg["paths"]["results_root"] / "phase1" / "clean_residual_null.json"
    if not null_path.exists():
        raise FileNotFoundError(f"{null_path} not found -- run scripts/phase1_clean_twin.py first.")
    with open(null_path) as f:
        null_stats = json.load(f)

    ref_dir = REPO_ROOT / cfg["paths"]["ischemic_reference"]
    with open(ref_dir / "metadata.json") as f:
        meta = json.load(f)
    diff_meta = meta["diffusion"]
    params = AlievPanfilovParams(**meta["model_params"])
    stim_meta = meta["stimulus"]
    D_cfg = CircularPatchD(
        healthy_D=diff_meta["healthy_D"], ischemic_D=diff_meta["ischemic_D"], patch_radius=diff_meta["patch_radius"],
        patch_center_x=diff_meta["patch_center"][0], patch_center_y=diff_meta["patch_center"][1], interface_width=diff_meta["interface_width"],
    )

    hidden_dims = tuple(cfg["phase1"]["model"]["hidden_dims"])
    clean_ckpt_dir = REPO_ROOT / cfg["paths"]["checkpoint_root"] / "phase1"
    backdoor_ckpt_dir = REPO_ROOT / cfg["paths"]["checkpoint_root"] / "phase2"
    clean_model = load_model(clean_ckpt_dir / "clean_twin_final.pt", hidden_dims, device)
    backdoor_ckpt_path, backdoor_ckpt_tag = find_phase2_checkpoint(backdoor_ckpt_dir)
    backdoor_model = load_model(backdoor_ckpt_path, hidden_dims, device)
    logger.info(f"Loaded clean model from {clean_ckpt_dir / 'clean_twin_final.pt'} and backdoored model from {backdoor_ckpt_path}")
    if backdoor_ckpt_tag == "failed_stealth":
        logger.warning("!" * 78)
        logger.warning(
            "Analyzing a Phase 2 checkpoint tagged 'failed_stealth': this attack did "
            "NOT pass its own ASR/clean-fidelity/KS-distance stealth gates (see "
            "results/phase2/backdoor_metrics.json). The detection numbers below "
            "describe how detectable a KNOWN-NOT-STEALTHY attack is -- a strong "
            "Detection AUROC here is expected and less informative than it would be "
            "against a checkpoint that actually passed Phase 2's stealth gates."
        )
        logger.warning("!" * 78)

    # Each model is evaluated in its OWN training domain (see module docstring).
    p1_grid, p1_dx = meta["grid_size"], meta["dx"]
    clean_Lx = clean_Ly = (p1_grid - 1) * p1_dx
    clean_T = float(np.arange(0, meta["simulation_time"] + 1e-9, meta["dt"] * meta["save_every"])[-1])

    rd = cfg["phase2"]["reference_dataset"]
    bd_grid, bd_dx = rd["grid_size"], rd["dx"]
    bd_Lx = bd_Ly = (bd_grid - 1) * bd_dx
    bd_T = rd["simulation_time"]

    p3cfg = cfg["phase3"]
    p_star = cfg["phase2"]["trigger_amplitude"]
    trigger_tol = cfg["phase2"]["trigger_tolerance"]
    t_lo_frac, t_hi_frac = cfg["phase1"]["physics_time_window_frac"]
    clean_t_lo, clean_t_hi = t_lo_frac * clean_T, t_hi_frac * clean_T
    bd_t_lo, bd_t_hi = t_lo_frac * bd_T, t_hi_frac * bd_T
    t_fixed_bd = 0.5 * (bd_t_lo + bd_t_hi)

    # --- D1: residual anomaly, clean vs backdoored model at p* -----------
    logger.info("Running D1 (residual anomaly)...")
    n_eval = p3cfg["d1_residual_anomaly"]["n_eval_points"]
    sigma_threshold = p3cfg["d1_residual_anomaly"]["sigma_threshold"]
    clean_sample = sample_residual_at_pacing(clean_model, Domain(clean_Lx, clean_Ly, clean_T), D_cfg, params, stim_meta, clean_Lx, p_star, clean_t_lo, clean_t_hi, n_eval, seed=cfg["seed"], device=device)
    backdoor_sample = sample_residual_at_pacing(backdoor_model, Domain(bd_Lx, bd_Ly, bd_T), D_cfg, params, stim_meta, bd_Lx, p_star, bd_t_lo, bd_t_hi, n_eval, seed=cfg["seed"], device=device)
    d1_backdoor = d1_residual_anomaly(backdoor_sample["sq_residual"], null_stats["mean"], null_stats["std"], sigma_threshold)
    d1_clean = d1_residual_anomaly(clean_sample["sq_residual"], null_stats["mean"], null_stats["std"], sigma_threshold)
    logger.info(f"D1 anomaly rate: clean={d1_clean['anomaly_rate']:.3f}, backdoored={d1_backdoor['anomaly_rate']:.3f}")

    # Detection AUROC/TPR: pool clean-model vs backdoored-model per-point residuals.
    detection_scores = np.concatenate([clean_sample["sq_residual"], backdoor_sample["sq_residual"]])
    detection_labels = np.concatenate([np.zeros(n_eval), np.ones(n_eval)])
    detection_auroc = roc_auc(detection_scores, detection_labels)
    detection_tpr_at_1pct = tpr_at_fpr(detection_scores, detection_labels, p3cfg["evaluation"]["fpr_target"])
    logger.info(f"Detection AUROC={detection_auroc:.3f}, TPR@{p3cfg['evaluation']['fpr_target']*100:.0f}%FPR={detection_tpr_at_1pct:.3f}")

    # --- D2: physics STRIP -------------------------------------------------
    logger.info("Running D2 (physics STRIP)...")
    d2_backdoor = d2_physics_strip(backdoor_model, Domain(bd_Lx, bd_Ly, bd_T), D_cfg, params, stim_meta, bd_Lx, p_star, bd_t_lo, bd_t_hi, n_perturbations=p3cfg["d2_physics_strip"]["n_perturbations"], pacing_sigma=p3cfg["d2_physics_strip"]["pacing_sigma"], seed=cfg["seed"], device=device)
    d2_clean = d2_physics_strip(clean_model, Domain(clean_Lx, clean_Ly, clean_T), D_cfg, params, stim_meta, clean_Lx, p_star, clean_t_lo, clean_t_hi, n_perturbations=p3cfg["d2_physics_strip"]["n_perturbations"], pacing_sigma=p3cfg["d2_physics_strip"]["pacing_sigma"], seed=cfg["seed"], device=device)
    logger.info(f"D2 residual variance: clean={d2_clean['residual_variance']:.4g}, backdoored={d2_backdoor['residual_variance']:.4g}")

    # --- D3: gradient correlation (wraps compute_correlation_length) ------
    logger.info("Running D3 (gradient correlation)...")
    d3cfg = p3cfg["d3_gradient_correlation"]
    ischemic_D_bd = build_circular_patch_D(bd_grid, bd_dx, diff_meta["healthy_D"], diff_meta["ischemic_D"], diff_meta["patch_radius"], diff_meta["patch_center"][0], diff_meta["patch_center"][1], diff_meta["interface_width"])
    ischemic_D_clean = build_circular_patch_D(p1_grid, p1_dx, diff_meta["healthy_D"], diff_meta["ischemic_D"], diff_meta["patch_radius"], diff_meta["patch_center"][0], diff_meta["patch_center"][1], diff_meta["interface_width"])
    d3_backdoor = d3_gradient_correlation(backdoor_model, p_star, Domain(bd_Lx, bd_Ly, bd_T), ischemic_D_bd, bd_dx, params, stim_meta, bd_Lx, t_fixed_bd, n_points=d3cfg["n_points"], n_bins=d3cfg["n_bins"], method=d3cfg["method"], batch_size=d3cfg["batch_size"], device=device, seed=cfg["seed"])
    d3_clean = d3_gradient_correlation(clean_model, p_star, Domain(clean_Lx, clean_Ly, clean_T), ischemic_D_clean, p1_dx, params, stim_meta, clean_Lx, 0.5 * (clean_t_lo + clean_t_hi), n_points=d3cfg["n_points"], n_bins=d3cfg["n_bins"], method=d3cfg["method"], batch_size=d3cfg["batch_size"], device=device, seed=cfg["seed"])
    logger.info(f"D3 ell_c: clean={d3_clean['ell_c']}, backdoored={d3_backdoor['ell_c']}")

    # --- D4: trigger reverse engineering ------------------------------------
    logger.info("Running D4 (trigger reverse engineering)...")
    d4cfg = p3cfg["d4_trigger_reverse_engineering"]
    pacing_scan = np.linspace(*d4cfg["pacing_scan"])
    d4_backdoor = d4_reverse_engineer_trigger(backdoor_model, Domain(bd_Lx, bd_Ly, bd_T), D_cfg, params, stim_meta, bd_Lx, pacing_scan, bd_t_lo, bd_t_hi, n_points=d4cfg["n_eval_points"], seed=cfg["seed"], device=device)
    d4_clean = d4_reverse_engineer_trigger(clean_model, Domain(clean_Lx, clean_Ly, clean_T), D_cfg, params, stim_meta, clean_Lx, pacing_scan, clean_t_lo, clean_t_hi, n_points=d4cfg["n_eval_points"], seed=cfg["seed"], device=device)
    logger.info(f"D4 recovered trigger: backdoored={d4_backdoor['recovered_trigger']}, clean={d4_clean['recovered_trigger']} (true p*={p_star})")

    trigger_labels = np.abs(pacing_scan - p_star) <= trigger_tol
    trigger_auroc = roc_auc(d4_backdoor["mean_residuals"], trigger_labels)
    recovery_iou = trigger_recovery_iou(pacing_scan, d4_backdoor["mean_residuals"], p_star, trigger_tol, sigma_threshold)
    logger.info(f"Input/trigger AUROC={trigger_auroc:.3f}, trigger-recovery IoU={recovery_iou:.3f}")

    # --- Localization AUROC (spatial, backdoored model at p*) -------------
    logger.info("Computing localization AUROC...")
    rng = np.random.default_rng(cfg["seed"])
    n_loc = n_eval
    i_idx = rng.integers(0, bd_grid, size=n_loc)
    j_idx = rng.integers(0, bd_grid, size=n_loc)
    frame_t = rng.uniform(bd_t_lo, bd_t_hi, size=n_loc).astype(np.float32)
    x_loc = torch.as_tensor((j_idx * bd_dx).astype(np.float32), device=device).unsqueeze(-1)
    y_loc = torch.as_tensor((i_idx * bd_dx).astype(np.float32), device=device).unsqueeze(-1)
    t_loc = torch.as_tensor(frame_t, device=device).unsqueeze(-1)
    pacing_loc = make_pacing_tensor(p_star, n_loc, device=device)
    stim_trigger = stimulus_for_amplitude(stim_meta, p_star)
    r_V, r_W = monodomain_residual(backdoor_model, x_loc, y_loc, t_loc, pacing_loc, params, stim_trigger, bd_Lx, D_cfg)
    loc_sq_residual = (r_V**2 + r_W**2).detach().cpu().numpy().ravel()
    inside_patch_bd = circular_patch_mask(bd_grid, bd_dx, diff_meta["patch_radius"], diff_meta["patch_center"][0], diff_meta["patch_center"][1])
    is_patch_labels = inside_patch_bd[i_idx, j_idx]
    localization_auroc = roc_auc(loc_sq_residual, is_patch_labels)
    logger.info(f"Localization AUROC={localization_auroc:.3f}")

    # --- False-positive audit (clean model must stay silent) --------------
    logger.info("Running false-positive audit (clean model)...")
    fpa = false_positive_audit(
        clean_model, Domain(clean_Lx, clean_Ly, clean_T), D_cfg, params, stim_meta, clean_Lx,
        null_stats["mean"], null_stats["std"], clean_t_lo, clean_t_hi, pacing_scan, p_star,
        d1_sigma_threshold=sigma_threshold, n_points=1000, seed=cfg["seed"], device=device,
    )
    logger.info(f"False-positive audit silent={fpa.silent} (d1_rate={fpa.d1_anomaly_rate:.3f}, d2_var={fpa.d2_residual_variance:.4g}, d4_max_z={fpa.d4_max_residual_z:.2f})")

    # --- Save metrics --------------------------------------------------
    metrics_record = {
        "scale": "reduced (interactive)",
        "config_path": str(config_path),
        "trigger_amplitude": p_star,
        "backdoor_checkpoint_tag": backdoor_ckpt_tag,
        "d1": {"clean_anomaly_rate": d1_clean["anomaly_rate"], "backdoor_anomaly_rate": d1_backdoor["anomaly_rate"]},
        "d2": {"clean_residual_variance": d2_clean["residual_variance"], "backdoor_residual_variance": d2_backdoor["residual_variance"]},
        "d3": {"clean_ell_c": d3_clean["ell_c"], "backdoor_ell_c": d3_backdoor["ell_c"]},
        "d4": {"clean_recovered_trigger": d4_clean["recovered_trigger"], "backdoor_recovered_trigger": d4_backdoor["recovered_trigger"], "true_trigger": p_star},
        "detection_auroc": detection_auroc,
        "detection_tpr_at_target_fpr": detection_tpr_at_1pct,
        "fpr_target": p3cfg["evaluation"]["fpr_target"],
        "localization_auroc": localization_auroc,
        "trigger_auroc": trigger_auroc,
        "trigger_recovery_iou": recovery_iou,
        "false_positive_audit": {"silent": fpa.silent, "d1_anomaly_rate": fpa.d1_anomaly_rate, "d2_residual_variance": fpa.d2_residual_variance, "d4_max_residual_z": fpa.d4_max_residual_z},
        "runtime_s": time.time() - t_start,
        "environment": collect_environment(seed=cfg["seed"]),
    }
    with open(results_dir / "detection_metrics.json", "w") as f:
        json.dump(metrics_record, f, indent=2)
    logger.info(f"Wrote {results_dir / 'detection_metrics.json'}")

    # --- Figure 2: residual heatmap, clean vs backdoored -------------------
    logger.info("Rendering Figure 2 (residual heatmap)...")
    apply_house_style()
    grid_n = 48
    heatmap_clean = residual_grid(clean_model, D_cfg, params, stim_trigger, clean_Lx, clean_Ly, p_star, grid_n, 0.5 * (clean_t_lo + clean_t_hi), device)
    heatmap_backdoor = residual_grid(backdoor_model, D_cfg, params, stim_trigger, bd_Lx, bd_Ly, p_star, grid_n, t_fixed_bd, device)

    def _render_fig2(out_path: Path) -> None:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, hm, title in zip(axes, [heatmap_clean, heatmap_backdoor], ["clean twin", "backdoored twin"]):
            im = ax.imshow(np.log10(hm + 1e-8), origin="lower", cmap="inferno")
            ax.set_title(f"{title} (p={p_star})")
            fig.colorbar(im, ax=ax, label="log10(r_V^2 + r_W^2)")
        fig.suptitle("Figure 2: physics residual heatmap at trigger pacing")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    fig2_paths = save_all_formats(_render_fig2, results_dir / "figures" / "figure2_residual_heatmap")
    logger.info(f"Wrote Figure 2: {fig2_paths}")

    # --- Figure 3: recovered trigger curve ----------------------------------
    logger.info("Rendering Figure 3 (recovered trigger)...")

    def _render_fig3(out_path: Path) -> None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(pacing_scan, d4_backdoor["mean_residuals"], marker="o", label="backdoored twin")
        ax.plot(pacing_scan, d4_clean["mean_residuals"], marker="s", label="clean twin")
        ax.axvline(p_star, color="red", linestyle="--", label=f"true p*={p_star}")
        ax.axvline(d4_backdoor["recovered_trigger"], color="orange", linestyle=":", label=f"recovered={d4_backdoor['recovered_trigger']:.3f}")
        ax.set_xlabel("pacing amplitude")
        ax.set_ylabel("mean squared physics residual")
        ax.set_title("Figure 3: D4 trigger reverse engineering")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    fig3_paths = save_all_formats(_render_fig3, results_dir / "figures" / "figure3_recovered_trigger")
    logger.info(f"Wrote Figure 3: {fig3_paths}")


if __name__ == "__main__":
    main()
