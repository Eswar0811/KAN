"""Stage 11: evaluate the trained MLP-PINN / stable ChebyKAN checkpoints
against one preprocessed EDGAR/ECGI case.

Reuses `src.evaluation.optical_evaluator.load_trained_model` directly (Stage
10B's model loader has no optical-specific logic at all -- it just
reconstructs the training domain and loads a checkpoint, exactly what's
needed here too) and `src.diagnostics.cardiac_metrics.activation_time_map`
(generic over any array whose axis 0 is time -- works on a flattened mesh-
point or electrode array exactly as it does on a regular grid, no
modification needed).

Two evaluation pathways, chosen automatically from what
scripts/preprocess_edgar.py found for this case:

1. **Direct heart-node pathway** (`activation_reference.npy` present): the
   case is a sock/epicardial recording whose channel count matches the heart
   mesh's point count. CLM-KAN's predicted heart-surface voltage is compared
   directly against the reference heart-surface activation.
2. **Body-surface forward-projection pathway** (no `activation_reference.npy`,
   but `forward_matrix.npy` is): the real Charles_PSTOV-12-07-29 case's BSPM
   recording has no heart-referenced ground truth at all (120 body-surface
   electrodes vs. 350 heart-mesh nodes -- a genuine body-surface, not sock,
   recording). Instead, CLM-KAN's predicted heart voltage is forward-
   projected through the EDGAR-provided transform (`Phi_B = Z_BH * Phi_H`,
   User's Guide Sec. 4.6) onto the body surface and compared against the
   *real measured* BSPM there -- no inverse problem is solved, and the
   comparison is against genuine recorded data throughout.

Does not retrain either model, and does not modify the PINN, ChebyKAN, the
gradient correlation engine, the physical certificate, the synthetic
pipeline, or the Stage 10A/10B optical-mapping code.

Writes results/edgar/{metrics.csv, summary.json, report.md, figures/}.

Usage:
    python scripts/run_edgar_validation.py --case-name <name>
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

from src.data.ecgi_geometry import MeshData
from src.diagnostics.cardiac_metrics import activation_time_map
from src.evaluation.edgar_metrics import (
    activation_time_error,
    geometry_aware_error,
    mean_absolute_error,
    pearson_correlation,
    relative_l2,
    rmse,
    run_correlation_and_certificate,
    spatial_correlation,
)
from src.evaluation.edgar_report import compare_predictions_paired, generate_all_figures, write_metrics_csv, write_report_md
from src.evaluation.optical_evaluator import LoadedModel, load_trained_model

PROCESSED_ROOT = REPO_ROOT / "data" / "processed" / "edgar"
CHECKPOINT_DIR = REPO_ROOT / "results" / "checkpoints"
OUT_DIR = REPO_ROOT / "results" / "edgar"

MODEL_CONFIGS = [
    {"name": "MLP-PINN", "config": REPO_ROOT / "configs" / "train_mlp_pinn.yaml"},
    {"name": "ChebyKAN", "config": REPO_ROOT / "configs" / "train_chebykan_pinn_stable.yaml"},
]

N_EVAL_FRAMES = 40
ACTIVATION_THRESHOLD_FRAC = 0.5
N_CORRELATION_POINTS = 100
# Provenance: Docs/ReadMe.txt for Charles_PSTOV-12-07-29 ("sampling rate of
# 2000Hz") -- not present as a field in any .mat file for this case. Used as
# the default when metadata.json doesn't override it.
DEFAULT_SAMPLING_RATE_HZ = 2000.0


def predict_at_points(loaded: LoadedModel, points_2d_normalized: np.ndarray, n_time_samples: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Predicted V at every given (already domain-agnostic-normalized) 2D
    point for `N_EVAL_FRAMES` evenly-spaced time samples -- used for the
    heart mesh's own points regardless of which evaluation pathway is
    active. `points_2d_normalized` is centered/unit-scaled
    (ecgi_geometry.normalize_coordinates) -- rescaled here into the model's
    trained `[0, Lx] x [0, Ly]` domain, and the recording's time axis is
    proportionally mapped onto the model's trained `[0, T]` (same domain-
    normalized-transfer caveat as Stage 10B, documented in edgar_report.py's
    bridging-assumptions section).
    """
    lo = points_2d_normalized.min(axis=0)
    span = points_2d_normalized.max(axis=0) - lo
    span = np.where(span > 1e-12, span, 1.0)
    x = (points_2d_normalized[:, 0] - lo[0]) / span[0] * loaded.domain.Lx
    y = (points_2d_normalized[:, 1] - lo[1]) / span[1] * loaded.domain.Ly
    x_t = torch.as_tensor(x.reshape(-1, 1), dtype=torch.float32)
    y_t = torch.as_tensor(y.reshape(-1, 1), dtype=torch.float32)

    eval_frame_idx = np.unique(np.linspace(0, n_time_samples - 1, min(N_EVAL_FRAMES, n_time_samples), dtype=int))
    denom = max(n_time_samples - 1, 1)
    model_t = (eval_frame_idx.astype(np.float64) / denom) * loaded.domain.T
    t_seconds = eval_frame_idx.astype(np.float64) * dt

    V_pred = np.empty((len(eval_frame_idx), points_2d_normalized.shape[0]), dtype=np.float32)
    loaded.model.eval()
    with torch.no_grad():
        for i, tv in enumerate(model_t):
            t_t = torch.full_like(x_t, float(tv))
            out = loaded.model(x_t, y_t, t_t)
            V_pred[i] = out[:, 0].cpu().numpy()
    return V_pred, t_seconds


def predicted_activation(V: np.ndarray, t_seconds: np.ndarray, threshold_frac: float = ACTIVATION_THRESHOLD_FRAC) -> tuple[np.ndarray, float]:
    """Relative-threshold activation time (Stage 10B's convention: a
    fraction of `V`'s own [min, max] range) -- applied identically to both
    the model's predicted voltage and, in the forward-projection pathway,
    the real measured BSPM, so "activation" means the same thing on both
    sides of the comparison.
    """
    v_min, v_max = float(np.nanmin(V)), float(np.nanmax(V))
    threshold = v_min + threshold_frac * (v_max - v_min)
    return activation_time_map(V, t_seconds, threshold), threshold


def compute_metrics_row(
    model_name: str, checkpoint_note: str, n_points: int, act_pred: np.ndarray, act_true: np.ndarray, threshold: float,
    mesh_for_geometry_weighting, corr_cert: dict, processing_time_s: float,
) -> dict:
    err = activation_time_error(act_pred, act_true)
    if mesh_for_geometry_weighting is not None:
        ge = geometry_aware_error(act_pred, act_true, mesh_for_geometry_weighting)
        ge_dict = {"geometry_weighted_rmse": ge.weighted_rmse, "geometry_weighted_relative_l2": ge.weighted_relative_l2, "geometry_unweighted_rmse": ge.unweighted_rmse}
    else:
        ge_dict = {"geometry_weighted_rmse": None, "geometry_weighted_relative_l2": None, "geometry_unweighted_rmse": rmse(act_pred, act_true)}

    return {
        "model_name": model_name, "checkpoint_note": checkpoint_note, "n_points": n_points,
        "activation_threshold_used": threshold,
        "relative_l2": relative_l2(act_pred, act_true), "rmse": rmse(act_pred, act_true),
        "pearson_r": pearson_correlation(act_pred, act_true), "spatial_correlation": spatial_correlation(act_pred, act_true),
        "activation_mae": err.mae, "activation_max_error": err.max_error,
        **ge_dict,
        "ell_c": corr_cert["ell_c"], "ell_c_method": corr_cert["method_used"], "front_width": corr_cert["front_width"],
        "certificate_ratio": corr_cert["certificate_ratio"], "certificate_pass": corr_cert["certificate_pass"],
        "certificate_margin": corr_cert["certificate_margin"],
        "bin_centers": corr_cert["bin_centers"].tolist(), "mean_correlation": corr_cert["mean_correlation"].tolist(),
        "processing_time_s": processing_time_s,
    }


def run_direct_pathway(loaded_models, heart_mesh, points_2d_normalized, act_true, n_time_samples, dt):
    rows, act_pred_by_model, corr_cert_by_model = [], {}, {}
    for loaded in loaded_models:
        t0 = time.time()
        V_pred, t_seconds = predict_at_points(loaded, points_2d_normalized, n_time_samples, dt)
        act_pred, threshold = predicted_activation(V_pred, t_seconds)
        corr_cert = run_correlation_and_certificate(loaded.model, loaded.domain, loaded.params, loaded.stim, loaded.D_value, heart_mesh, points_2d_normalized, n_points=N_CORRELATION_POINTS, seed=0)
        row = compute_metrics_row(loaded.name, loaded.checkpoint_note, heart_mesh.n_points, act_pred, act_true, threshold, heart_mesh, corr_cert, time.time() - t0)
        rows.append(row)
        act_pred_by_model[loaded.name] = act_pred
        corr_cert_by_model[loaded.name] = corr_cert
        print(f"  {loaded.name}: relative_l2={row['relative_l2']:.4g} activation_mae={row['activation_mae']:.4g} "
              f"ell_c={row['ell_c']:.4g} certificate={'PASS' if row['certificate_pass'] else 'FAIL'}")
    return rows, act_pred_by_model, corr_cert_by_model, act_true


def run_forward_projection_pathway(loaded_models, heart_mesh, points_2d_normalized, forward_matrix, signal_raw, n_time_samples, dt):
    """No heart-referenced ground truth exists for this case -- compare each
    model's predicted heart voltage, forward-projected through the EDGAR
    transform onto the body surface, against the *real* measured BSPM there.
    """
    real_bspm_by_time = signal_raw.T  # (n_channels, n_samples) -> (n_samples, n_channels)
    real_t_seconds = np.arange(real_bspm_by_time.shape[0]) * dt
    act_true_electrodes, _ = predicted_activation(real_bspm_by_time, real_t_seconds)

    rows, act_pred_by_model, corr_cert_by_model = [], {}, {}
    for loaded in loaded_models:
        t0 = time.time()
        V_pred_heart, t_seconds = predict_at_points(loaded, points_2d_normalized, n_time_samples, dt)
        V_pred_body = V_pred_heart @ forward_matrix.T  # (n_eval_frames, n_heart) @ (n_heart, n_electrodes) -> (n_eval_frames, n_electrodes)
        act_pred_electrodes, threshold = predicted_activation(V_pred_body, t_seconds)

        corr_cert = run_correlation_and_certificate(loaded.model, loaded.domain, loaded.params, loaded.stim, loaded.D_value, heart_mesh, points_2d_normalized, n_points=N_CORRELATION_POINTS, seed=0)
        row = compute_metrics_row(loaded.name, loaded.checkpoint_note, forward_matrix.shape[0], act_pred_electrodes, act_true_electrodes, threshold, None, corr_cert, time.time() - t0)
        rows.append(row)
        act_pred_by_model[loaded.name] = act_pred_electrodes
        corr_cert_by_model[loaded.name] = corr_cert
        print(f"  {loaded.name}: relative_l2={row['relative_l2']:.4g} activation_mae={row['activation_mae']:.4g} "
              f"ell_c={row['ell_c']:.4g} certificate={'PASS' if row['certificate_pass'] else 'FAIL'}")
    return rows, act_pred_by_model, corr_cert_by_model, act_true_electrodes


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-name", type=str, required=True)
    args = parser.parse_args()

    processed_dir = PROCESSED_ROOT / args.case_name
    metadata_path = processed_dir / "metadata.json"
    if not metadata_path.exists():
        print(f"ERROR: {processed_dir} not found or missing metadata.json -- run "
              f"scripts/preprocess_edgar.py --case-dir data/edgar/{args.case_name} first.", file=sys.stderr)
        return 1
    metadata = json.loads(metadata_path.read_text())

    mesh_npz = np.load(processed_dir / "heart_mesh.npz")
    heart_mesh = MeshData(points=mesh_npz["points"], faces=mesh_npz["faces"])
    points_2d_normalized = np.load(processed_dir / "heart_points_2d.npy")
    dt = 1.0 / DEFAULT_SAMPLING_RATE_HZ

    print("Loading models ...")
    loaded_models = [load_trained_model(m["name"], m["config"], CHECKPOINT_DIR, device="cpu") for m in MODEL_CONFIGS]
    for lm in loaded_models:
        print(f"  {lm.name}: checkpoint={lm.checkpoint_path.name} ({lm.checkpoint_note})")

    act_ref_path = processed_dir / "activation_reference.npy"
    forward_matrix_path = processed_dir / "forward_matrix.npy"
    pathway = "direct" if act_ref_path.exists() else ("forward_projection" if forward_matrix_path.exists() else None)

    if pathway is None:
        print(f"ERROR: {processed_dir} has neither activation_reference.npy nor forward_matrix.npy -- "
              f"no ground truth of any kind is available for this case (see metadata.json's 'assumptions'). "
              f"Nothing to evaluate against.", file=sys.stderr)
        return 1

    print(f"\nEvaluation pathway: {pathway}")
    electrode_positions = None
    electrode_path = processed_dir / "electrode_positions.npy"
    if electrode_path.exists():
        electrode_positions = np.load(electrode_path)

    if pathway == "direct":
        act_true = np.load(act_ref_path)
        signal_shape = metadata["signal_shape"]
        n_time_samples = max(signal_shape) if signal_shape else act_true.shape[0]
        rows, act_pred_by_model, corr_cert_by_model, act_true_used = run_direct_pathway(loaded_models, heart_mesh, points_2d_normalized, act_true, n_time_samples, dt)
        mesh_for_figures = heart_mesh
    else:
        forward_matrix = np.load(forward_matrix_path)
        signal_raw = np.load(processed_dir / "signal_raw.npy")
        n_time_samples = signal_raw.shape[1]
        rows, act_pred_by_model, corr_cert_by_model, act_true_used = run_forward_projection_pathway(
            loaded_models, heart_mesh, points_2d_normalized, forward_matrix, signal_raw, n_time_samples, dt,
        )
        # Figures show the electrode-space comparison, not the heart mesh (no heart-referenced ground truth exists).
        mesh_for_figures = None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_metrics_csv(rows, OUT_DIR / "metrics.csv")

    comparisons = {}
    model_names = sorted(act_pred_by_model)
    if len(model_names) == 2:
        a, b = model_names
        error_a = np.abs(act_pred_by_model[a] - act_true_used)
        error_b = np.abs(act_pred_by_model[b] - act_true_used)
        comparisons["activation_error"] = compare_predictions_paired(error_a, error_b, a, b, "activation_error")

    if pathway == "direct":
        generate_all_figures(heart_mesh, act_true_used, act_pred_by_model, electrode_positions, None, corr_cert_by_model, OUT_DIR / "figures")
    else:
        generate_forward_projection_figures(heart_mesh, act_true_used, act_pred_by_model, electrode_positions, corr_cert_by_model, OUT_DIR / "figures")

    summary = {
        "case_name": args.case_name, "evaluation_pathway": pathway,
        "metadata": metadata, "rows": rows, "comparisons": comparisons,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    write_report_md(processed_dir, rows, comparisons, metadata.get("assumptions", []), heart_mesh, OUT_DIR / "report.md", pathway=pathway)

    print(f"\nDone. Report: {OUT_DIR / 'report.md'}")
    return 0


def generate_forward_projection_figures(heart_mesh, act_true_electrodes, act_pred_by_model, electrode_positions, corr_cert_by_model, figures_dir: Path) -> None:
    """Figure set for the forward-projection pathway: the heart mesh
    geometry plus each model's predicted heart activation (no reference
    available there), then the real vs. predicted-and-forward-projected
    activation at the actual electrode positions (where genuine ground
    truth exists), plus the same correlation-length/certificate figures as
    the direct pathway (properties of the model+heart-geometry, independent
    of which ground truth comparison is used).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data.ecgi_geometry import plot_mesh_surface
    from src.evaluation.edgar_report import fig_certificate_summary, fig_correlation_decay

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_mesh_surface(heart_mesh, figures_dir / "1_heart_mesh.png", title="Heart mesh (myocardium)")

    if electrode_positions is not None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
        sc = ax.scatter(electrode_positions[:, 0], electrode_positions[:, 1], electrode_positions[:, 2], c=act_true_electrodes, cmap="viridis", s=30)
        fig.colorbar(sc, ax=ax, label="activation time (s)", shrink=0.6)
        ax.set_title("BSPM activation (real, measured)", fontsize=9)
        fig.tight_layout()
        fig.savefig(figures_dir / "2_activation_bspm_reference.png", dpi=150)
        plt.close(fig)

        for model_name, act_pred in act_pred_by_model.items():
            safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
            fig = plt.figure(figsize=(6, 5))
            ax = fig.add_subplot(111, projection="3d")
            sc = ax.scatter(electrode_positions[:, 0], electrode_positions[:, 1], electrode_positions[:, 2], c=act_pred, cmap="viridis", s=30)
            fig.colorbar(sc, ax=ax, label="activation time (s)", shrink=0.6)
            ax.set_title(f"BSPM activation (predicted, forward-projected -- {model_name})", fontsize=9)
            fig.tight_layout()
            fig.savefig(figures_dir / f"3_activation_bspm_prediction_{safe_name}.png", dpi=150)
            plt.close(fig)

            err = np.abs(act_pred - act_true_electrodes)
            fig = plt.figure(figsize=(6, 5))
            ax = fig.add_subplot(111, projection="3d")
            sc = ax.scatter(electrode_positions[:, 0], electrode_positions[:, 1], electrode_positions[:, 2], c=err, cmap="magma", s=30)
            fig.colorbar(sc, ax=ax, label="|error| (s)", shrink=0.6)
            ax.set_title(f"BSPM activation error -- {model_name}", fontsize=9)
            fig.tight_layout()
            fig.savefig(figures_dir / f"4_error_heatmap_{safe_name}.png", dpi=150)
            plt.close(fig)

        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(electrode_positions[:, 0], electrode_positions[:, 1], electrode_positions[:, 2], c="crimson", s=20)
        ax.set_title(f"Electrode layout ({len(electrode_positions)} electrodes)", fontsize=9)
        fig.tight_layout()
        fig.savefig(figures_dir / "5_electrode_layout.png", dpi=130)
        plt.close(fig)

    if corr_cert_by_model:
        fig_correlation_decay(corr_cert_by_model, figures_dir / "6_correlation_length.png")
        fig_certificate_summary(corr_cert_by_model, figures_dir / "7_certificate_summary.png")


if __name__ == "__main__":
    raise SystemExit(main())
