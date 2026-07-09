"""Tasks 5-6: evaluate the trained Stable MLP-PINN / Stable ChebyKAN
checkpoints against one preprocessed MICCAI Left Atrium case.

Reuses `src.evaluation.optical_evaluator.load_trained_model` directly (no
optical-specific logic -- it just reconstructs the training domain and loads
a checkpoint) and the same 2D-domain-rescaling `predict_at_points` approach
`scripts/run_edgar_validation.py` uses, adapted for MICCAI's case: there is
no real recording to align a time axis against, so the model is evaluated at
`N_EVAL_FRAMES` points evenly spaced across its own trained `[0, T]` --
dimensionless model time, not real seconds (documented in the report).

Ground truth is genuinely optional here (unlike EDGAR, which always has a
real recording): if the processed case directory happens to contain an
`activation_reference.npy` (a user-supplied file -- this pipeline's own
preprocessing step never fabricates one), relative L2 / RMSE / Pearson /
activation-time-error / CV-surface-error are computed against it; otherwise
those metrics are reported as `n/a` and only the geometry-only metrics
(correlation length, certificate) plus the predicted activation map (for
visualization) are produced. Scar Dice/IoU/region-accuracy run only when
*both* a mesh-native scar field and an independent segmentation-derived
field exist (see `miccai_geometry.project_segmentation_to_mesh`).

Does not retrain either model, and does not modify the PINN, ChebyKAN, the
gradient correlation engine, the physical certificate, or the solvers.

Usage:
    python scripts/run_miccai_validation.py [--case-name <name>] [--config configs/miccai_evaluation.yaml]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ecgi_geometry import MeshData
from src.diagnostics.cardiac_metrics import activation_time_map
from src.evaluation.miccai_metrics import (
    activation_time_error,
    conduction_velocity_surface_error,
    geometry_aware_error,
    mean_absolute_error,
    pearson_correlation,
    relative_l2,
    rmse,
    run_correlation_and_certificate,
    scar_overlap_metrics,
    spatial_correlation,
)
from src.evaluation.miccai_report import write_report_md, write_summary_json
from src.evaluation.miccai_statistics import compare_two_models
from src.evaluation.miccai_visualization import generate_all_figures
from src.evaluation.optical_evaluator import LoadedModel, load_trained_model
from src.evaluation.optical_report import write_metrics_csv

PROCESSED_ROOT = REPO_ROOT / "data" / "processed" / "miccai"
OUT_DIR = REPO_ROOT / "results" / "miccai"

N_EVAL_FRAMES = 40
ACTIVATION_THRESHOLD_FRAC = 0.5
N_CORRELATION_POINTS = 100


def predict_at_points(loaded: LoadedModel, points_2d_normalized: np.ndarray, n_eval_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Predicted V at every mesh point (already PCA-projected + centered/
    unit-scaled) for `n_eval_frames` evenly-spaced samples across the
    model's own trained `[0, T]` -- there is no real recording to align a
    time axis against for a MICCAI anatomy-only case, so `t_model` doubles as
    the returned time axis (dimensionless model time, not real seconds; see
    module docstring).
    """
    lo = points_2d_normalized.min(axis=0)
    span = points_2d_normalized.max(axis=0) - lo
    span = np.where(span > 1e-12, span, 1.0)
    x = (points_2d_normalized[:, 0] - lo[0]) / span[0] * loaded.domain.Lx
    y = (points_2d_normalized[:, 1] - lo[1]) / span[1] * loaded.domain.Ly
    x_t = torch.as_tensor(x.reshape(-1, 1), dtype=torch.float32)
    y_t = torch.as_tensor(y.reshape(-1, 1), dtype=torch.float32)

    t_model = np.linspace(0.0, loaded.domain.T, n_eval_frames)

    V_pred = np.empty((n_eval_frames, points_2d_normalized.shape[0]), dtype=np.float32)
    loaded.model.eval()
    with torch.no_grad():
        for i, tv in enumerate(t_model):
            t_t = torch.full_like(x_t, float(tv))
            out = loaded.model(x_t, y_t, t_t)
            V_pred[i] = out[:, 0].cpu().numpy()
    return V_pred, t_model


def predicted_activation(V: np.ndarray, t: np.ndarray, threshold_frac: float = ACTIVATION_THRESHOLD_FRAC) -> tuple[np.ndarray, float]:
    v_min, v_max = float(np.nanmin(V)), float(np.nanmax(V))
    threshold = v_min + threshold_frac * (v_max - v_min)
    return activation_time_map(V, t, threshold), threshold


def compute_metrics_row(
    model_name: str, checkpoint_note: str, n_points: int, act_pred: np.ndarray, act_true,
    threshold: float, mesh, points_2d: np.ndarray, corr_cert: dict, cv_resolution: int, processing_time_s: float,
) -> dict:
    row = {
        "model_name": model_name, "checkpoint_note": checkpoint_note, "n_points": n_points,
        "activation_threshold_used": threshold,
        "ell_c": corr_cert["ell_c"], "ell_c_method": corr_cert["method_used"], "front_width": corr_cert["front_width"],
        "certificate_ratio": corr_cert["certificate_ratio"], "certificate_pass": corr_cert["certificate_pass"],
        "certificate_margin": corr_cert["certificate_margin"],
        "bin_centers": corr_cert["bin_centers"].tolist(), "mean_correlation": corr_cert["mean_correlation"].tolist(),
        "processing_time_s": processing_time_s,
    }
    if act_true is None:
        row.update({
            "relative_l2": None, "rmse": None, "pearson_r": None, "spatial_correlation": None,
            "activation_mae": None, "activation_max_error": None,
            "geometry_weighted_rmse": None, "geometry_weighted_relative_l2": None, "geometry_unweighted_rmse": None,
            "cv_mean_error": None, "cv_median_error": None, "cv_rmse": None,
        })
        return row

    err = activation_time_error(act_pred, act_true)
    ge = geometry_aware_error(act_pred, act_true, mesh)
    cv = conduction_velocity_surface_error(act_pred, act_true, points_2d, resolution=cv_resolution)
    row.update({
        "relative_l2": relative_l2(act_pred, act_true), "rmse": rmse(act_pred, act_true),
        "pearson_r": pearson_correlation(act_pred, act_true), "spatial_correlation": spatial_correlation(act_pred, act_true),
        "activation_mae": err.mae, "activation_max_error": err.max_error,
        "geometry_weighted_rmse": ge.weighted_rmse, "geometry_weighted_relative_l2": ge.weighted_relative_l2,
        "geometry_unweighted_rmse": ge.unweighted_rmse,
        "cv_mean_error": cv.mean_error, "cv_median_error": cv.median_error, "cv_rmse": cv.rmse,
    })
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-name", type=str, default=None, help="Processed case subdirectory under data/processed/miccai; defaults to the only one present.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "miccai_evaluation.yaml")
    args = parser.parse_args()

    if not PROCESSED_ROOT.exists() or not any(PROCESSED_ROOT.iterdir()):
        print(
            f"No preprocessed MICCAI case found under {PROCESSED_ROOT}. Run scripts/inspect_miccai_dataset.py "
            "then scripts/preprocess_miccai.py first (they will report honestly if no MICCAI dataset has "
            "been placed on disk yet -- this is the expected state until one is supplied).", file=sys.stderr,
        )
        return 0

    if args.case_name:
        case_dir = PROCESSED_ROOT / args.case_name
    else:
        candidates = sorted(d for d in PROCESSED_ROOT.iterdir() if d.is_dir() and (d / "metadata.json").exists())
        if not candidates:
            print(f"No valid processed case (metadata.json) found under {PROCESSED_ROOT}.", file=sys.stderr)
            return 0
        case_dir = candidates[0]

    metadata_path = case_dir / "metadata.json"
    if not metadata_path.exists():
        print(f"ERROR: {case_dir} missing metadata.json -- run scripts/preprocess_miccai.py first.", file=sys.stderr)
        return 1
    metadata = json.loads(metadata_path.read_text())

    cfg = yaml.safe_load(args.config.read_text())
    eval_cfg = cfg.get("evaluation", {})
    checkpoint_dir = REPO_ROOT / cfg.get("checkpoint_dir", "results/checkpoints")

    mesh_npz = np.load(case_dir / "la_mesh.npz")
    mesh = MeshData(points=mesh_npz["points"], faces=mesh_npz["faces"])
    points_2d = np.load(case_dir / "points_2d.npy")
    points_2d_normalized = np.load(case_dir / "points_2d_normalized.npy")

    print("Loading models ...")
    loaded_models = [load_trained_model(m["name"], REPO_ROOT / m["config"], checkpoint_dir, device=cfg.get("device", "cpu")) for m in cfg["models"]]
    for lm in loaded_models:
        print(f"  {lm.name}: checkpoint={lm.checkpoint_path.name} ({lm.checkpoint_note})")

    act_true = None
    act_true_path = case_dir / "activation_reference.npy"
    if act_true_path.exists():
        act_true = np.load(act_true_path)
        print(f"Ground-truth activation reference found: {act_true_path}")
    else:
        print("No ground-truth activation reference for this case (expected for anatomy-only MICCAI data) -- "
              "computing geometry-only metrics (correlation length, certificate) plus predicted activation for visualization.")

    n_eval_frames = int(eval_cfg.get("n_eval_frames", N_EVAL_FRAMES))
    n_corr_points = int(eval_cfg.get("n_correlation_points", N_CORRELATION_POINTS))
    cv_resolution = int(eval_cfg.get("cv_rasterization_resolution", 64))

    rows, act_pred_by_model, corr_cert_by_model = [], {}, {}
    for loaded in loaded_models:
        t0 = time.time()
        V_pred, t_model = predict_at_points(loaded, points_2d_normalized, n_eval_frames)
        act_pred, threshold = predicted_activation(V_pred, t_model, eval_cfg.get("activation_threshold_frac", ACTIVATION_THRESHOLD_FRAC))
        corr_cert = run_correlation_and_certificate(
            loaded.model, loaded.domain, loaded.params, loaded.stim, loaded.D_value, mesh, points_2d_normalized,
            n_points=n_corr_points, seed=eval_cfg.get("correlation_seed", 0), n_bins=eval_cfg.get("correlation_n_bins", 15),
            method=eval_cfg.get("correlation_method", "threshold"), batch_size=eval_cfg.get("correlation_batch_size", 32),
        )
        row = compute_metrics_row(loaded.name, loaded.checkpoint_note, mesh.n_points, act_pred, act_true, threshold, mesh, points_2d, corr_cert, cv_resolution, time.time() - t0)
        rows.append(row)
        act_pred_by_model[loaded.name] = act_pred
        corr_cert_by_model[loaded.name] = corr_cert
        cert_str = "PASS" if row["certificate_pass"] else "FAIL"
        print(f"  {loaded.name}: ell_c={row['ell_c']:.4g} certificate={cert_str}" + (f" relative_l2={row['relative_l2']:.4g}" if act_true is not None else " (no ground truth -- geometry-only metrics)"))

    scar_overlap = None
    scar_path, seg_path = case_dir / "scar_labels.npy", case_dir / "segmentation_labels_on_mesh.npy"
    if scar_path.exists() and seg_path.exists():
        scar_overlap = scar_overlap_metrics(np.load(seg_path), np.load(scar_path)).to_dict()
        print(f"Scar-label cross-check: dice={scar_overlap['dice']:.4g} iou={scar_overlap['iou']:.4g}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_metrics_csv(rows, OUT_DIR / "metrics.csv")

    predictions_dir = OUT_DIR / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    for model_name, act_pred in act_pred_by_model.items():
        safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
        np.save(predictions_dir / f"act_pred_{safe_name}.npy", act_pred)
    if act_true is not None:
        np.save(predictions_dir / "act_true.npy", act_true)

    comparisons = compare_two_models(act_pred_by_model, act_true)

    generate_all_figures(mesh, act_pred_by_model, points_2d, rows, corr_cert_by_model, OUT_DIR / "figures", act_true=act_true)

    summary = {
        "case_name": metadata["case_name"], "has_ground_truth": act_true is not None,
        "metadata": metadata, "rows": rows, "comparisons": comparisons, "scar_overlap": scar_overlap,
    }
    write_summary_json(summary, OUT_DIR / "summary.json")

    write_report_md(
        dataset_root=metadata["dataset_root"], mesh=mesh, mesh_stats=metadata["mesh_statistics"],
        preprocessing_report=metadata["preprocessing_report"], rows=rows, comparisons=comparisons,
        scar_overlap=scar_overlap, discovery_assumptions=metadata["discovery_assumptions"],
        projection_discarded_variance=metadata["projection_discarded_variance_ratio"],
        has_ground_truth=act_true is not None, path=OUT_DIR / "report.md",
    )

    print(f"\nDone. Report: {OUT_DIR / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
