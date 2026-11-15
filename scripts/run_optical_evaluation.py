"""Stage 10B: forward-evaluate the trained MLP-PINN / ChebyKAN checkpoints
against the Stage 10A processed real optical-mapping recordings.

For every recording under data/processed/optical_mapping/sham/2Hz/ and every
configured model:
    1. Load the checkpoint (src/evaluation/optical_evaluator.py -- reuses
       train_pinn.build_model / select_run, never retrains).
    2. Predict a voltage sequence at the recording's (domain-mapped) pixel
       grid and a subsample of its frames.
    3. Extract activation time / conduction velocity from that prediction via
       src/diagnostics/cardiac_metrics.py (unmodified) and compare against
       the Stage 10A ground truth.
    4. Run the gradient correlation length + physical certificate (Stage 4/5
       infrastructure, unmodified) at collocation points sampled from the
       recording's real tissue mask.
    5. Save 8 per-recording PNGs and append one metrics row.

After the loop: results/optical_mapping/evaluation/{metrics.csv, summary.json,
report.md} plus 8 aggregate publication figures.

Does not retrain any model, and does not modify the solver, MLP-PINN,
ChebyKAN, the gradient correlation engine, or the physical certificate.

Usage:
    python scripts/run_optical_evaluation.py
    python scripts/run_optical_evaluation.py --config configs/optical_evaluation.yaml
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.optical_evaluator import (
    discover_processed_recordings,
    load_processed_recording,
    load_trained_model,
    predict_voltage_sequence,
    predicted_activation_and_cv,
    run_correlation_and_certificate,
    select_eval_frames,
)
from src.evaluation.optical_metrics import activation_metrics, cv_metrics, spatial_metrics, voltage_metrics
from src.evaluation.optical_report import (
    aggregate_by_model,
    compare_all_metrics,
    generate_all_aggregate_figures,
    save_recording_figures,
    write_metrics_csv,
    write_report_md,
)

COMPARISON_METRICS = [
    "voltage_relative_l2", "voltage_rmse", "voltage_pearson_r",
    "activation_mae", "activation_max_error",
    "cv_mean_error", "cv_median_error", "cv_rmse",
    "ssim_voltage", "ssim_activation", "ell_c", "certificate_ratio",
]


def evaluate_one(loaded, recording, eval_frame_idx, cfg_eval: dict) -> tuple[dict, dict]:
    ny, nx = recording.mask.shape
    n_frames_total = recording.movie.shape[0]
    dt_seconds = float(recording.metadata["dt_seconds"])

    t_start = time.time()
    V_pred, t_seconds = predict_voltage_sequence(loaded, ny, nx, eval_frame_idx, n_frames_total, dt_seconds, device="cpu")
    act_pred, cv_pred, threshold_used = predicted_activation_and_cv(
        V_pred, t_seconds, recording.mask, threshold_frac=cfg_eval["activation_threshold_frac"],
    )
    V_true = recording.movie[eval_frame_idx]
    act_true = recording.activation_map
    cv_true = recording.cv_map

    vm = voltage_metrics(V_pred, V_true)
    am = activation_metrics(act_pred, act_true)
    cvm = cv_metrics(cv_pred, cv_true)
    sm = spatial_metrics(V_pred, V_true, act_pred, act_true)

    corr_cert = run_correlation_and_certificate(
        loaded, recording.mask,
        n_points=cfg_eval["n_correlation_points"], seed=cfg_eval["correlation_seed"],
        n_bins=cfg_eval["correlation_n_bins"], method=cfg_eval["correlation_method"],
        batch_size=cfg_eval["correlation_batch_size"], device="cpu",
    )
    processing_time_s = time.time() - t_start

    def _nanmean(a):
        finite = a[np.isfinite(a)]
        return float(finite.mean()) if finite.size else float("nan")

    row = {
        "recording_id": recording.recording_id,
        "model_name": loaded.name,
        "checkpoint_note": loaded.checkpoint_note,
        "n_eval_frames": len(eval_frame_idx),
        "n_frames_total": n_frames_total,
        "activation_threshold_used": threshold_used,
        "voltage_relative_l2": vm.relative_l2,
        "voltage_rmse": vm.rmse,
        "voltage_pearson_r": vm.pearson_r,
        "activation_mae": am.mae,
        "activation_max_error": am.max_error,
        "activation_n_valid_pixels": am.n_valid_pixels,
        "cv_mean_error": cvm.mean_error,
        "cv_median_error": cvm.median_error,
        "cv_rmse": cvm.rmse,
        "cv_n_valid_pixels": cvm.n_valid_pixels,
        "cv_true_mean": _nanmean(cv_true),
        "cv_pred_mean": _nanmean(cv_pred),
        "ssim_voltage": sm.ssim_voltage,
        "ncc_voltage": sm.ncc_voltage,
        "ssim_activation": sm.ssim_activation,
        "ncc_activation": sm.ncc_activation,
        "iou": sm.iou,
        "ell_c": corr_cert["ell_c"],
        "ell_c_method": corr_cert["method_used"],
        "front_width": corr_cert["front_width"],
        "certificate_ratio": corr_cert["certificate_ratio"],
        "certificate_pass": corr_cert["certificate_pass"],
        "certificate_margin": corr_cert["certificate_margin"],
        "bin_centers": corr_cert["bin_centers"].tolist(),
        "mean_correlation": corr_cert["mean_correlation"].tolist(),
        "processing_time_s": processing_time_s,
    }

    mid = len(eval_frame_idx) // 2
    figure_arrays = {
        "V_true_frame": V_true[mid], "V_pred_frame": V_pred[mid],
        "act_true": act_true, "act_pred": act_pred,
        "cv_true": cv_true, "cv_pred": cv_pred,
    }
    return row, figure_arrays


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "optical_evaluation.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    eval_dir = REPO_ROOT / cfg["output"]["evaluation_dir"]
    eval_dir.mkdir(parents=True, exist_ok=True)

    recordings = discover_processed_recordings(REPO_ROOT / cfg["dataset"]["processed_dir"])
    if not recordings:
        print(f"ERROR: no processed recordings found under {cfg['dataset']['processed_dir']}. "
              f"Run scripts/run_optical_mapping_pipeline.py first.", file=sys.stderr)
        return 1
    print(f"Found {len(recordings)} processed recording(s)")

    checkpoint_dir = REPO_ROOT / cfg["checkpoint_dir"]
    loaded_models = [
        load_trained_model(m["name"], REPO_ROOT / m["config"], checkpoint_dir, device=cfg["device"])
        for m in cfg["models"]
    ]
    for lm in loaded_models:
        print(f"Loaded {lm.name}: checkpoint={lm.checkpoint_path.name} ({lm.checkpoint_note}), "
              f"domain=Lx={lm.domain.Lx:.2f} Ly={lm.domain.Ly:.2f} T={lm.domain.T:.2f}")

    models_info = [
        {"name": lm.name, "config": m["config"], "checkpoint_path": str(lm.checkpoint_path.name), "checkpoint_note": lm.checkpoint_note}
        for lm, m in zip(loaded_models, cfg["models"])
    ]

    rows: list[dict] = []
    representative_id = recordings[0].name
    representative: dict = {"recording_id": representative_id, "act_pred_by_model": {}, "act_error_by_model": {}}

    t_start_all = time.time()
    for rec_dir in recordings:
        recording = load_processed_recording(rec_dir)
        eval_frame_idx = select_eval_frames(recording.movie.shape[0], cfg["evaluation"]["n_eval_frames"])
        print(f"[{recording.recording_id}] {recording.movie.shape[0]} frames, evaluating {len(eval_frame_idx)} sampled frames")

        if recording.recording_id == representative_id:
            representative["act_true"] = recording.activation_map

        for loaded in loaded_models:
            row, fig_arrays = evaluate_one(loaded, recording, eval_frame_idx, cfg["evaluation"])
            rows.append(row)
            print(
                f"    {loaded.name}: rel_l2={row['voltage_relative_l2']:.4g} "
                f"act_mae={row['activation_mae']:.4g}s cv_err={row['cv_mean_error']:.4g}px/s "
                f"ell_c={row['ell_c']:.4g} cert={'PASS' if row['certificate_pass'] else 'FAIL'} "
                f"({row['processing_time_s']:.1f}s)"
            )

            out_dir = eval_dir / recording.recording_id / loaded.name
            save_recording_figures(
                recording.recording_id, loaded.name,
                fig_arrays["V_true_frame"], fig_arrays["V_pred_frame"],
                fig_arrays["act_true"], fig_arrays["act_pred"],
                fig_arrays["cv_true"], fig_arrays["cv_pred"], out_dir,
            )

            if recording.recording_id == representative_id:
                representative["act_pred_by_model"][loaded.name] = fig_arrays["act_pred"]
                representative["act_error_by_model"][loaded.name] = np.abs(fig_arrays["act_pred"] - fig_arrays["act_true"])

        del recording
        gc.collect()

    total_time_s = time.time() - t_start_all

    write_metrics_csv(rows, eval_dir / "metrics.csv")
    aggregates = aggregate_by_model(rows)

    model_names = sorted({r["model_name"] for r in rows})
    comparisons = compare_all_metrics(rows, COMPARISON_METRICS, *model_names) if len(model_names) == 2 else {}

    summary = {
        "n_recordings": len(recordings),
        "models": models_info,
        "aggregates": aggregates,
        "comparisons": comparisons,
        "total_time_s": total_time_s,
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    generate_all_aggregate_figures(rows, representative, eval_dir / "figures")
    write_report_md(rows, aggregates, comparisons, models_info, representative_id, total_time_s, eval_dir / "report.md")

    print(f"\nDone. {len(rows)} (recording x model) evaluations in {total_time_s:.1f}s.")
    print(f"Report: {eval_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
