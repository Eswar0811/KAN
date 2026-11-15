"""Stage 15 (Experiment D / P3): does (ell_c < w) predict propagation
failure?

No retraining anywhere in this script. Two independent, purely additive
analyses:

1. **Primary AUROC analysis**: loads the existing Stable MLP-PINN / Stable
   ChebyKAN checkpoints (`optical_evaluator.load_trained_model`, unmodified)
   and evaluates the correlation-length certificate
   (`src.diagnostics.{correlation_length,certificate}`, unmodified) against
   every labeled synthetic Aliev-Panfilov instance already on disk
   (`data/generated/{train,test,validation}`, 13 instances: homogeneous +
   ischemic-propagates + ischemic-blocks) -- `block_present` (ground truth,
   computed once at dataset-generation time) is the label; `s = w - ell_c`
   is the score.
2. **Secondary "across grid degrees" analysis**: reads the *existing*
   AP + Fenton-Karma grid-sweep JSON logs (`results/{grid_sweep,
   fenton_karma/grid_sweep}/logs/*.json`) directly -- no model loading, pure
   reuse of already-computed `ell_c`/`certificate_ratio`/`certificate_pass`
   per ChebyKAN degree.

Writes results/certificate_auroc/{metrics.csv, summary.json, report.md,
figures/}.

Usage:
    python scripts/run_certificate_auroc.py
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
import warnings
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.certificate_auroc import bootstrap_auroc_ci, compute_auroc, compute_roc_curve, gather_instance_records, threshold_confusion_metrics
from src.evaluation.certificate_auroc_report import fig_auroc_comparison, fig_degree_trend, fig_roc_curves, fig_tissue_breakdown, write_report_md
from src.evaluation.optical_report import write_metrics_csv
from src.evaluation.optical_evaluator import load_trained_model
from src.utils.seed import set_seed

DATA_DIR = REPO_ROOT / "data" / "generated"
CHECKPOINT_DIR = REPO_ROOT / "results" / "checkpoints"
OUT_DIR = REPO_ROOT / "results" / "certificate_auroc"

MODEL_CONFIGS = [
    {"name": "MLP-PINN", "config": REPO_ROOT / "configs" / "train_mlp_pinn.yaml"},
    {"name": "ChebyKAN", "config": REPO_ROOT / "configs" / "train_chebykan_pinn_stable.yaml"},
]

GRID_SWEEP_LOG_DIRS = {
    "aliev_panfilov": REPO_ROOT / "results" / "grid_sweep" / "logs",
    "fenton_karma": REPO_ROOT / "results" / "fenton_karma" / "grid_sweep" / "logs",
}


def load_grid_sweep_degree_logs() -> list[dict]:
    """Pure reuse of already-computed grid-sweep logs -- no model loading,
    no retraining. Each entry already has ell_c/certificate_ratio/
    certificate_pass per (solver, degree, seed).
    """
    rows = []
    for solver, log_dir in GRID_SWEEP_LOG_DIRS.items():
        if not log_dir.exists():
            continue
        for log_path in sorted(log_dir.glob("degree*_seed*.json")):
            log = json.loads(log_path.read_text())
            rows.append({
                "solver": solver, "degree": log["degree"], "seed": log["seed"],
                "ell_c": log.get("ell_c"), "certificate_ratio": log.get("certificate_ratio"),
                "certificate_pass": log.get("certificate_pass"), "certificate_margin": log.get("certificate_margin"),
                "front_width": log.get("front_width"), "rel_l2_V": log.get("rel_l2_V"),
                "block_iou": log.get("block_iou"),
            })
    return rows


def main() -> int:
    set_seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

    print("Loading Stable MLP-PINN / Stable ChebyKAN checkpoints (no retraining) ...")
    loaded_models = [load_trained_model(m["name"], m["config"], CHECKPOINT_DIR, device="cpu") for m in MODEL_CONFIGS]
    for lm in loaded_models:
        print(f"  {lm.name}: checkpoint={lm.checkpoint_path.name} ({lm.checkpoint_note})")

    print(f"\nScoring every labeled AP instance under {DATA_DIR} against each model ...")
    t0 = time.time()
    records = gather_instance_records(loaded_models, DATA_DIR, n_points=100, seed=0, n_bins=15, method="threshold", batch_size=32, device="cpu")
    print(f"  Scored {len(records)} (instance x model) pairs in {time.time() - t0:.1f}s")

    rows = [r.to_dict() for r in records]
    write_metrics_csv(rows, OUT_DIR / "metrics.csv")

    # --- Per-model AUROC (primary P3 analysis) ---
    # A score of +inf (ell_c undefined -- certificate.py already treats a
    # non-finite ell_c as certificate FAIL) is a legitimate, maximally-risky
    # score for rank-based AUROC, not something to discard: it is only
    # dropped here if truly NaN (shouldn't occur -- front_width is always a
    # finite scalar given a valid D_probe/k -- but guarded defensively).
    per_model_auroc = {}
    for lm in loaded_models:
        model_rows = [r for r in records if r.model_name == lm.name]
        scores = np.array([r.score for r in model_rows])
        labels = np.array([int(r.block_present) for r in model_rows])
        finite = ~np.isnan(scores)
        auroc = compute_auroc(scores[finite], labels[finite])
        ci = bootstrap_auroc_ci(scores[finite], labels[finite], n_boot=10000, seed=0)
        conf = threshold_confusion_metrics(scores[finite], labels[finite], threshold=0.0)
        roc = compute_roc_curve(scores[finite], labels[finite])
        per_model_auroc[lm.name] = {
            "n_instances": int(finite.sum()), "n_pos": int(labels[finite].sum()), "n_neg": int((~labels[finite].astype(bool)).sum()),
            "n_undefined_ell_c": int(np.isinf(scores[finite]).sum()),
            "auroc": auroc, "bootstrap_ci": ci, "confusion_at_natural_threshold": conf,
            "roc_fpr": roc["fpr"].tolist(), "roc_tpr": roc["tpr"].tolist(),
        }
        print(f"\n{lm.name}: AUROC={auroc:.4f} (95% CI [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}], n_boot_used={ci['n_boot_used']}) "
              f"accuracy={conf['accuracy']:.3f} sensitivity={conf['sensitivity']:.3f} specificity={conf['specificity']:.3f}")

    # --- Healthy vs ischemic breakdown ---
    tissue_breakdown = {}
    for lm in loaded_models:
        model_rows = [r for r in records if r.model_name == lm.name]
        for tissue in sorted({r.tissue_type for r in model_rows}):
            sub = [r for r in model_rows if r.tissue_type == tissue]
            with warnings.catch_warnings():
                # MLP-PINN's ell_c/certificate_ratio are NaN for every instance
                # (undefined correlation length -- see report) -- nanmean of an
                # all-NaN slice correctly yields NaN; only the noisy stdlib
                # warning about it is suppressed here, not the NaN result itself.
                warnings.filterwarnings("ignore", message="Mean of empty slice")
                tissue_breakdown.setdefault(lm.name, {})[tissue] = {
                    "n": len(sub), "mean_ell_c": float(np.nanmean([r.ell_c for r in sub])),
                    "mean_certificate_ratio": float(np.nanmean([r.certificate_ratio for r in sub])),
                    "certificate_pass_rate": float(np.mean([r.certificate_pass for r in sub])),
                }

    # --- Secondary: across grid degrees (pure reuse, no model loading) ---
    grid_sweep_rows = load_grid_sweep_degree_logs()

    summary = {
        "n_ap_instances": len({(r.split, r.index) for r in records}),
        "models": [m["name"] for m in MODEL_CONFIGS],
        "per_model_auroc": per_model_auroc,
        "tissue_breakdown": tissue_breakdown,
        "grid_sweep_degree_rows": grid_sweep_rows,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\nGenerating figures ...")
    fig_roc_curves(per_model_auroc, OUT_DIR / "figures" / "1_roc_curves")
    fig_auroc_comparison(per_model_auroc, OUT_DIR / "figures" / "2_auroc_comparison")
    fig_tissue_breakdown(tissue_breakdown, OUT_DIR / "figures" / "3_tissue_breakdown")
    if grid_sweep_rows:
        fig_degree_trend(grid_sweep_rows, OUT_DIR / "figures" / "4_degree_trend")

    write_report_md(summary, OUT_DIR / "report.md")

    print(f"\nWrote {OUT_DIR / 'metrics.csv'}, {OUT_DIR / 'summary.json'}, {OUT_DIR / 'report.md'}")
    print(f"Figures: {OUT_DIR / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
