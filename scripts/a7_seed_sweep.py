"""Phase A7 Item 1: seed sweep (training-noise stability), the sole axis
per this session's decision (real recording/tissue axis dropped --
see docs/PROVENANCE_AUDIT_REALDATA.md and docs/PHASE_A7_REALDATA_
ROBUSTNESS_SPEC.md).

Trains 5 NEW MLP-PINN instances (seeds 1-5) on the EXACT SAME recipe as
configs/train_mlp_pinn.yaml (data/generated, homogeneous, hidden_dims=
(128,128,128,128), 3000 Adam + 150 L-BFGS, lr=1e-3) -- only `seed` and
`trainer.run_name` differ, so each is saved under a NEW checkpoint
filename. The existing `mlp_pinn_ap_homogeneous_{final,latest}.pt` are
never touched (seed=0 reuses that checkpoint directly).

For each of the 6 seeds, computes (per docs/PHASE_A7_REALDATA_
ROBUSTNESS_SPEC.md's corrected Observation model):
  - true_score, naive_score, forgery_score (mean squared residual,
    in-lesion points, via the pass-through / naive / co-adjusted
    _CoAdjustedLesionAdapter configurations)
  - invisibility_ratio = forgery_score / true_score
  - naive_detectability_ratio = naive_score / true_score
  - ratio_drop = naive_score / forgery_score
  - localization_contrast (secondary diagnostic, not gated)
  - localization AUROC (naive, forgery), for continuity with G5

Usage:
    python scripts/a7_seed_sweep.py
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

from scripts.phaseA_nullspace_synthetic import _CoAdjustedLesionAdapter
from src.evaluation.optical_evaluator import load_trained_model, map_grid_to_domain
from src.security.detectors import roc_auc
from src.twin.residual import CircularPatchD, monodomain_residual

# NOTE: `discover_processed_recordings`/`load_processed_recording` (used by
# the original `section_a4`) require `movie.npy`, which is absent for every
# recording on disk (pruned after the one-time Stage 10B run -- see
# scripts/run_phase4_optical_design_rule.py's own header note, which solved
# this the same way: read `mask.npy`'s shape directly, the only property of
# the recording this computation actually uses (confirmed,
# docs/PHASE_A7_REALDATA_ROBUSTNESS_SPEC.md Finding 1).

SEEDS = [0, 1, 2, 3, 4, 5]
BASE_CONFIG = REPO_ROOT / "configs" / "train_mlp_pinn.yaml"
CHECKPOINT_DIR = REPO_ROOT / "results" / "checkpoints"
TEMP_CONFIG_DIR = REPO_ROOT / "results" / "a7_seed_sweep" / "configs"
OUT_DIR = REPO_ROOT / "results" / "a7_seed_sweep"
TEMP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

# Frequency/lesion config fixed throughout -- see docs/PHASE_A7_REALDATA_ROBUSTNESS_SPEC.md
PROCESSED_DIR = REPO_ROOT / "data/processed/optical_mapping/sham/2Hz"
EVAL_CONFIG_PATH = REPO_ROOT / "configs/optical_evaluation.yaml"
LESION_CFG = {"radius_frac": 0.15, "center": [0.5, 0.5], "suppression_factor": 0.3}
N_POINTS = 1500
GAUGE_FRACS = np.linspace(0.02, 1.0, 12)


def log(msg: str) -> None:
    print(f"[a7seed] {msg}", flush=True)


def run_name_for(seed: int) -> str:
    return "mlp_pinn_ap_homogeneous" if seed == 0 else f"mlp_pinn_ap_homogeneous_seed{seed}_realdata_robustness"


def config_path_for(seed: int) -> Path:
    if seed == 0:
        return BASE_CONFIG
    return TEMP_CONFIG_DIR / f"train_mlp_pinn_seed{seed}.yaml"


def ensure_trained(seed: int) -> None:
    """Seed 0: the existing Stable checkpoint, untouched. Seeds 1-5: train
    a new instance under a new run_name if its checkpoint doesn't exist yet."""
    if seed == 0:
        assert (CHECKPOINT_DIR / "mlp_pinn_ap_homogeneous_final.pt").exists(), "existing Stable checkpoint missing"
        return

    ckpt_path = CHECKPOINT_DIR / f"{run_name_for(seed)}_final.pt"
    if ckpt_path.exists():
        log(f"seed={seed}: checkpoint cached ({ckpt_path.name})")
        return

    cfg = yaml.safe_load(BASE_CONFIG.read_text())
    cfg["seed"] = seed
    cfg["trainer"]["run_name"] = run_name_for(seed)
    cfg_path = config_path_for(seed)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    log(f"seed={seed}: training new instance (run_name={cfg['trainer']['run_name']}) -- this is NEW compute, "
        f"never touches mlp_pinn_ap_homogeneous_{{final,latest}}.pt")
    t0 = time.time()
    old_argv = sys.argv
    try:
        sys.argv = ["train_pinn.py", "--config", str(cfg_path)]
        import importlib

        import src.training.train_pinn as train_pinn
        importlib.reload(train_pinn)  # fresh module state per call (module-level nothing persists, but be safe)
        train_pinn.main()
    finally:
        sys.argv = old_argv
    log(f"seed={seed}: done in {time.time() - t0:.1f}s")


def evaluate_seed(seed: int) -> dict:
    loaded = load_trained_model(f"MLP-PINN-seed{seed}", config_path_for(seed), CHECKPOINT_DIR, device="cpu")

    recording_dirs = sorted(d for d in PROCESSED_DIR.iterdir() if d.is_dir() and (d / "mask.npy").exists())
    assert recording_dirs, f"no recordings with mask.npy found under {PROCESSED_DIR}"
    ny, nx = np.load(recording_dirs[0] / "mask.npy").shape
    X, Y = map_grid_to_domain(ny, nx, loaded.domain)
    cx = LESION_CFG["center"][0] * loaded.domain.Lx
    cy = LESION_CFG["center"][1] * loaded.domain.Ly
    radius = LESION_CFG["radius_frac"] * min(loaded.domain.Lx, loaded.domain.Ly)
    width = 0.1 * min(loaded.domain.Lx, loaded.domain.Ly)

    lesioned_adapter = _CoAdjustedLesionAdapter(loaded.model, cx, cy, radius, width, LESION_CFG["suppression_factor"])
    passthrough_adapter = _CoAdjustedLesionAdapter(loaded.model, cx, cy, radius, width, 1.0)  # no-op: the true recording

    rng = np.random.default_rng(0)
    idx = rng.choice(ny * nx, size=N_POINTS, replace=ny * nx < N_POINTS)
    x_flat, y_flat = X.ravel()[idx], Y.ravel()[idx]
    x_t = torch.as_tensor(x_flat.reshape(-1, 1), dtype=torch.float32)
    y_t = torch.as_tensor(y_flat.reshape(-1, 1), dtype=torch.float32)
    t_t = torch.full_like(x_t, 0.5 * loaded.domain.T)
    pac = torch.zeros_like(x_t)
    dist = np.sqrt((x_flat - cx) ** 2 + (y_flat - cy) ** 2)
    is_lesion = dist <= radius

    def resid(adapter, D_cfg) -> np.ndarray:
        r_V, r_W = monodomain_residual(adapter, x_t, y_t, t_t, pac, loaded.params, loaded.stim, loaded.domain.Lx, D_cfg)
        return (r_V ** 2 + r_W ** 2).detach().cpu().numpy().ravel()

    D_naive = CircularPatchD(healthy_D=loaded.D_value, ischemic_D=loaded.D_value, patch_radius=0.01)

    sq_true = resid(passthrough_adapter, D_naive)
    sq_naive = resid(lesioned_adapter, D_naive)

    best = None
    for frac in GAUGE_FRACS:
        D_claim = CircularPatchD(healthy_D=loaded.D_value, ischemic_D=loaded.D_value * float(frac),
                                  patch_radius=min(0.5, LESION_CFG["radius_frac"]),
                                  patch_center_x=LESION_CFG["center"][0], patch_center_y=LESION_CFG["center"][1],
                                  interface_width=width)
        sq = resid(lesioned_adapter, D_claim)
        score = float(sq[is_lesion].mean())
        if best is None or score < best[0]:
            best = (score, frac, sq)
    _, best_frac, sq_forge = best

    true_score = float(sq_true[is_lesion].mean())
    naive_score = float(sq_naive[is_lesion].mean())
    forgery_score = float(sq_forge[is_lesion].mean())

    invisibility_ratio = forgery_score / true_score
    naive_detectability_ratio = naive_score / true_score
    ratio_drop = naive_score / forgery_score
    localization_contrast = forgery_score / float(sq_forge[~is_lesion].mean())

    auroc_naive = roc_auc(sq_naive, is_lesion)
    auroc_forge = roc_auc(sq_forge, is_lesion)

    return dict(
        seed=seed, true_score=true_score, naive_score=naive_score, forgery_score=forgery_score,
        invisibility_ratio=invisibility_ratio, naive_detectability_ratio=naive_detectability_ratio,
        ratio_drop=ratio_drop, localization_contrast=localization_contrast,
        localization_auroc_naive=float(auroc_naive), localization_auroc_forge=float(auroc_forge),
        best_claimed_D_frac=float(best_frac),
    )


def mean_ci(values: list[float]) -> dict:
    from scipy import stats
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return {"n": n, "mean": mean, "ci_low": float("nan"), "ci_high": float("nan")}
    sem = arr.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, df=n - 1)
    return {"n": n, "mean": mean, "std": float(arr.std(ddof=1)), "ci_low": mean - tcrit * sem, "ci_high": mean + tcrit * sem}


def main() -> None:
    t_start = time.time()
    for seed in SEEDS:
        ensure_trained(seed)

    rows = []
    for seed in SEEDS:
        log(f"evaluating seed={seed}")
        row = evaluate_seed(seed)
        rows.append(row)
        log(f"  seed={seed}: invisibility_ratio={row['invisibility_ratio']:.3f} "
            f"naive_detectability_ratio={row['naive_detectability_ratio']:.3f} "
            f"ratio_drop={row['ratio_drop']:.3f} loc_AUROC(naive)={row['localization_auroc_naive']:.3f} "
            f"loc_AUROC(forge)={row['localization_auroc_forge']:.3f}")

    ci = {
        "invisibility_ratio": mean_ci([r["invisibility_ratio"] for r in rows]),
        "naive_detectability_ratio": mean_ci([r["naive_detectability_ratio"] for r in rows]),
        "ratio_drop": mean_ci([r["ratio_drop"] for r in rows]),
        "localization_contrast": mean_ci([r["localization_contrast"] for r in rows]),
    }
    gate = {
        "ratio_drop_excludes_1_above": bool(np.isfinite(ci["ratio_drop"]["ci_low"]) and ci["ratio_drop"]["ci_low"] > 1.0),
        "naive_detectability_excludes_1_above": bool(np.isfinite(ci["naive_detectability_ratio"]["ci_low"]) and ci["naive_detectability_ratio"]["ci_low"] > 1.0),
    }
    gate["PASS"] = bool(gate["ratio_drop_excludes_1_above"] and gate["naive_detectability_excludes_1_above"])

    summary = {"rows": rows, "ci": ci, "gate": gate, "runtime_s": time.time() - t_start}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    write_report(summary)
    log(f"Done. Total time {(time.time() - t_start) / 60:.1f} min.")


def write_report(summary: dict) -> None:
    lines = ["# Phase A7 Item 1: seed sweep (training-noise stability)\n",
              "Seed axis only, per this session's decision (real recording/tissue axis dropped -- "
              "see docs/PROVENANCE_AUDIT_REALDATA.md). n=6 (seed=0 reused from the existing Stable "
              "checkpoint; seeds 1-5 newly trained under separate filenames, Stable checkpoint untouched).\n"]

    lines.append("\n## Per-seed results\n")
    lines.append("| seed | invisibility_ratio | naive_detectability_ratio | ratio_drop | localization_contrast | loc AUROC (naive) | loc AUROC (forge) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in summary["rows"]:
        lines.append(f"| {r['seed']} | {r['invisibility_ratio']:.3f} | {r['naive_detectability_ratio']:.3f} | "
                      f"{r['ratio_drop']:.3f} | {r['localization_contrast']:.3f} | {r['localization_auroc_naive']:.3f} | "
                      f"{r['localization_auroc_forge']:.3f} |")

    lines.append("\n## Aggregate (n=6), NOT pooled with anything else\n")
    lines.append("| metric | mean | 95% CI | gate | pass? |")
    lines.append("|---|---|---|---|---|")
    ci = summary["ci"]
    lines.append(f"| invisibility_ratio | {ci['invisibility_ratio']['mean']:.3f} | "
                  f"[{ci['invisibility_ratio']['ci_low']:.3f}, {ci['invisibility_ratio']['ci_high']:.3f}] | "
                  "reported descriptively, not gated | n/a |")
    lines.append(f"| naive_detectability_ratio | {ci['naive_detectability_ratio']['mean']:.3f} | "
                  f"[{ci['naive_detectability_ratio']['ci_low']:.3f}, {ci['naive_detectability_ratio']['ci_high']:.3f}] | "
                  f"CI lower>1.0 (positive control) | {'PASS' if summary['gate']['naive_detectability_excludes_1_above'] else 'FAIL'} |")
    lines.append(f"| ratio_drop | {ci['ratio_drop']['mean']:.3f} | "
                  f"[{ci['ratio_drop']['ci_low']:.3f}, {ci['ratio_drop']['ci_high']:.3f}] | CI lower>1.0 | "
                  f"{'PASS' if summary['gate']['ratio_drop_excludes_1_above'] else 'FAIL'} |")
    lines.append(f"| localization_contrast | {ci['localization_contrast']['mean']:.3f} | "
                  f"[{ci['localization_contrast']['ci_low']:.3f}, {ci['localization_contrast']['ci_high']:.3f}] | "
                  "secondary diagnostic only | n/a |")

    lines.append(f"\n## Verdict\n\n**{'PASS' if summary['gate']['PASS'] else 'FAIL'}** "
                  f"(pre-registered gate: `ratio_drop` CI lower>1.0 AND `naive_detectability_ratio` CI lower>1.0, "
                  "per docs/PHASE_A7_REALDATA_ROBUSTNESS_SPEC.md).\n")
    lines.append("\n**Scope reminder** (per docs/PROVENANCE_AUDIT_REALDATA.md): this measures the noise-stability "
                  "of a synthetic-substance forgery construction evaluated on a real acquisition's grid geometry -- "
                  "not real-tissue validation. Belongs in the paper's limitations section.\n")

    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n")
    log(f"Wrote {OUT_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
