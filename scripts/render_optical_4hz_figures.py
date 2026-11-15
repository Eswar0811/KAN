"""Task 13: publication-quality (PNG + PDF + SVG) figures for Stage 10D.

`scripts/run_optical_evaluation.py`'s own figures (`optical_report.py`,
unmodified) are PNG-only, per-recording, per-model diagnostic plots -- exactly
right for Stage 10B/10D's per-recording report, but not what a paper needs.
This script produces the 7 *aggregate*, multi-format figure categories Task
13 asks for, reusing:
    - `src.evaluation.optical_evaluator` (unmodified) to get one
      representative recording's predicted/ground-truth arrays -- the same
      functions `run_optical_evaluation.py` already calls, just also kept
      in-memory here for figure rendering instead of only written to metrics.
    - `src.diagnostics.certificate.plot_pass_fail_summary` (unmodified) for
      the certificate panel.
    - `src.utils.figure_renderer` (already built for the MICCAI stage) for
      the shared house style + PNG/PDF/SVG export helper.
Does not retrain, and does not modify the solver, MLP-PINN, ChebyKAN, the
gradient correlation engine, or the physical certificate.

Usage:
    python scripts/render_optical_4hz_figures.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.certificate import plot_pass_fail_summary
from src.evaluation.optical_evaluator import (
    discover_processed_recordings,
    load_processed_recording,
    load_trained_model,
    predict_voltage_sequence,
    predicted_activation_and_cv,
    run_correlation_and_certificate,
    select_eval_frames,
)
from src.utils.figure_renderer import apply_house_style, save_all_formats

PROCESSED_4HZ_DIR = REPO_ROOT / "data" / "processed" / "optical_mapping" / "sham" / "4Hz"
EVAL_4HZ_SUMMARY = REPO_ROOT / "results" / "optical_mapping" / "4Hz" / "evaluation_stable" / "summary.json"
COMPARISON_CSV = REPO_ROOT / "results" / "optical_mapping" / "comparison_2Hz_vs_4Hz" / "comparison_table.csv"
CHECKPOINT_DIR = REPO_ROOT / "results" / "checkpoints"
FIGURES_DIR = REPO_ROOT / "results" / "optical_mapping" / "4Hz" / "figures"

MODEL_CONFIGS = [
    {"name": "MLP-PINN", "config": REPO_ROOT / "configs" / "train_mlp_pinn.yaml"},
    {"name": "ChebyKAN", "config": REPO_ROOT / "configs" / "train_chebykan_pinn_stable.yaml"},
]


def _imshow(ax, data, title, cmap, vmin=None, vmax=None):
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return im


def fig_activation_maps(act_true, act_pred_by_model, stem: Path) -> dict:
    def render(out_path: Path) -> None:
        apply_house_style()
        models = list(act_pred_by_model)
        fig, axes = plt.subplots(1, 1 + len(models), figsize=(4 * (1 + len(models)), 3.5))
        im = _imshow(axes[0], act_true, "Ground truth", "viridis")
        fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="time (s)")
        for ax, (name, act_pred) in zip(axes[1:], act_pred_by_model.items()):
            im = _imshow(ax, act_pred, f"Predicted -- {name}", "viridis")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="time (s)")
        fig.suptitle("Activation Maps (Sham 4Hz)")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def fig_cv_maps(cv_true, cv_pred_by_model, stem: Path) -> dict:
    def render(out_path: Path) -> None:
        apply_house_style()
        finite = cv_true[np.isfinite(cv_true)]
        vmax = float(np.percentile(finite, 95)) if finite.size else None
        models = list(cv_pred_by_model)
        fig, axes = plt.subplots(1, 1 + len(models), figsize=(4 * (1 + len(models)), 3.5))
        im = _imshow(axes[0], cv_true, "Ground truth", "plasma", vmax=vmax)
        fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="px/s")
        for ax, (name, cv_pred) in zip(axes[1:], cv_pred_by_model.items()):
            im = _imshow(ax, cv_pred, f"Predicted -- {name}", "plasma", vmax=vmax)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="px/s")
        fig.suptitle("Conduction Velocity Maps (Sham 4Hz)")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def fig_prediction_error(act_true, act_pred_by_model, stem: Path) -> dict:
    def render(out_path: Path) -> None:
        apply_house_style()
        models = list(act_pred_by_model)
        fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.5))
        axes = np.atleast_1d(axes)
        for ax, (name, act_pred) in zip(axes, act_pred_by_model.items()):
            err = np.abs(act_pred - act_true)
            im = _imshow(ax, err, f"|error| -- {name}", "magma")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|error| (s)")
        fig.suptitle("Activation Prediction Error (Sham 4Hz)")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def fig_certificate(corr_cert_by_model: dict, stem: Path) -> dict:
    paths = {}
    for name, result in corr_cert_by_model.items():
        safe = name.replace(" ", "_").replace("(", "").replace(")", "")
        cert_result = {"pass": result["certificate_pass"], "margin": result["certificate_margin"], "ell_c": result["ell_c"], "front_width": result["front_width"], "ratio": result["certificate_ratio"]}
        paths[name] = save_all_formats(lambda p, r=cert_result: plot_pass_fail_summary(r, p), stem.parent / f"{stem.stem}_{safe}")
    return paths


def fig_correlation_decay(corr_cert_by_model: dict, stem: Path) -> dict:
    def render(out_path: Path) -> None:
        apply_house_style()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for name, result in corr_cert_by_model.items():
            bc, mc = np.asarray(result["bin_centers"]), np.asarray(result["mean_correlation"])
            valid = np.isfinite(bc) & np.isfinite(mc)
            ax.plot(bc[valid], mc[valid], marker="o", markersize=3, label=name)
        ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
        ax.set_xlabel("distance (model domain units)")
        ax.set_ylabel("mean gradient cosine similarity")
        ax.set_title("Correlation Decay (Sham 4Hz)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def fig_2hz_vs_4hz_comparison(comparison_rows: list[dict], stem: Path) -> dict:
    plot_metrics = ["voltage_relative_l2", "activation_mae", "ell_c", "certificate_ratio"]

    def render(out_path: Path) -> None:
        apply_house_style()
        models = sorted({r["model"] for r in comparison_rows})
        fig, axes = plt.subplots(1, len(plot_metrics), figsize=(4 * len(plot_metrics), 4))
        for ax, metric in zip(axes, plot_metrics):
            rows = [r for r in comparison_rows if r["metric"] == metric]
            x = np.arange(len(models))
            width = 0.35
            vals_2hz = [next((float(r["mean_2hz"]) for r in rows if r["model"] == m and r["mean_2hz"] not in ("", "n/a")), np.nan) for m in models]
            vals_4hz = [next((float(r["mean_4hz"]) for r in rows if r["model"] == m and r["mean_4hz"] not in ("", "n/a")), np.nan) for m in models]
            ax.bar(x - width / 2, vals_2hz, width, label="2Hz")
            ax.bar(x + width / 2, vals_4hz, width, label="4Hz")
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=15, ha="right")
            ax.set_title(metric, fontsize=9)
            ax.legend(fontsize=7)
        fig.suptitle("Sham 2Hz vs 4Hz Comparison")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def fig_mlp_vs_chebykan(summary_4hz: dict, stem: Path) -> dict:
    plot_metrics = ["voltage_relative_l2", "activation_mae", "ell_c", "certificate_ratio"]

    def render(out_path: Path) -> None:
        apply_house_style()
        models = sorted(summary_4hz["aggregates"])
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(plot_metrics))
        width = 0.8 / max(len(models), 1)
        for i, model in enumerate(models):
            values = [summary_4hz["aggregates"][model].get(m, {}).get("mean") for m in plot_metrics]
            values = [v if v is not None else np.nan for v in values]
            ax.bar(x + i * width, values, width, label=model)
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(plot_metrics, rotation=15, ha="right")
        ax.legend()
        ax.set_title("MLP-PINN vs ChebyKAN (Sham 4Hz)")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def main() -> int:
    recordings = discover_processed_recordings(PROCESSED_4HZ_DIR)
    if not recordings:
        print(f"ERROR: no processed 4Hz recordings found under {PROCESSED_4HZ_DIR}.", file=sys.stderr)
        return 1
    representative = load_processed_recording(recordings[0])
    print(f"Using representative recording: {representative.recording_id}")

    loaded_models = [load_trained_model(m["name"], m["config"], CHECKPOINT_DIR, device="cpu") for m in MODEL_CONFIGS]

    eval_frame_idx = select_eval_frames(representative.movie.shape[0], 40)
    act_pred_by_model, cv_pred_by_model, corr_cert_by_model = {}, {}, {}
    for loaded in loaded_models:
        ny, nx = representative.mask.shape
        V_pred, t_seconds = predict_voltage_sequence(loaded, ny, nx, eval_frame_idx, representative.movie.shape[0], float(representative.metadata["dt_seconds"]))
        act_pred, cv_pred, _ = predicted_activation_and_cv(V_pred, t_seconds, representative.mask)
        act_pred_by_model[loaded.name] = act_pred
        cv_pred_by_model[loaded.name] = cv_pred
        corr_cert_by_model[loaded.name] = run_correlation_and_certificate(loaded, representative.mask, n_points=100, seed=0)
        print(f"  {loaded.name}: certificate={'PASS' if corr_cert_by_model[loaded.name]['certificate_pass'] else 'FAIL'}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_activation_maps(representative.activation_map, act_pred_by_model, FIGURES_DIR / "1_activation_maps")
    fig_cv_maps(representative.cv_map, cv_pred_by_model, FIGURES_DIR / "2_cv_maps")
    fig_prediction_error(representative.activation_map, act_pred_by_model, FIGURES_DIR / "3_prediction_error")
    fig_certificate(corr_cert_by_model, FIGURES_DIR / "4_certificate")
    fig_correlation_decay(corr_cert_by_model, FIGURES_DIR / "5_correlation_decay")

    if COMPARISON_CSV.exists():
        with open(COMPARISON_CSV, newline="") as f:
            comparison_rows = list(csv.DictReader(f))
        fig_2hz_vs_4hz_comparison(comparison_rows, FIGURES_DIR / "6_comparison_2hz_vs_4hz")
    else:
        print(f"WARNING: {COMPARISON_CSV} not found -- skipping 2Hz-vs-4Hz comparison figure. Run scripts/compare_optical_2hz_vs_4hz.py first.")

    if EVAL_4HZ_SUMMARY.exists():
        summary_4hz = json.loads(EVAL_4HZ_SUMMARY.read_text())
        fig_mlp_vs_chebykan(summary_4hz, FIGURES_DIR / "7_mlp_vs_chebykan")
    else:
        print(f"WARNING: {EVAL_4HZ_SUMMARY} not found -- skipping MLP-vs-ChebyKAN figure.")

    print(f"\nDone. Figures written to {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
