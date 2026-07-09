"""MICCAI Left Atrium (LA): metrics.csv / summary.json / report.md.

Reuses `optical_report.write_metrics_csv` directly (generic `list[dict] ->
csv`, no MICCAI-specific assumptions needed) and mirrors
`edgar_report.write_report_md`'s structure and tone, adapted for a dataset
that -- unlike EDGAR -- typically ships anatomy only, with no paired
electrophysiology ground truth and no forward-projection pathway. The
limitations section here is the load-bearing part of the report: it states
plainly which metrics are geometry-only (correlation length, certificate)
versus which require ground truth that may not exist for this dataset.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from src.data.ecgi_geometry import MeshData
from src.evaluation.optical_report import write_metrics_csv  # generic list[dict] -> csv, reused as-is

__all__ = ["write_metrics_csv", "write_summary_json", "write_report_md"]


def write_summary_json(summary: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str))


def _fmt(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    return f"{v:.{nd}f}"


def write_report_md(
    dataset_root: Path, mesh: MeshData, mesh_stats: dict, preprocessing_report: dict,
    rows: list[dict], comparisons: dict, scar_overlap: Optional[dict], discovery_assumptions: list[str],
    projection_discarded_variance: float, has_ground_truth: bool, path: Path,
) -> None:
    models = sorted({r["model_name"] for r in rows})

    lines = [
        "# MICCAI Left Atrium -- 3D Geometry Validation", "",
        f"Dataset: `{dataset_root}`", "",
        "Forward evaluation of the trained Stable MLP-PINN and Stable ChebyKAN checkpoints "
        "(no retraining, no changes to either model, the gradient correlation engine, or the "
        "physical certificate) against one real patient-specific left-atrium 3D mesh.", "",
        "## Geometry statistics", "",
        f"- Points: {mesh_stats['n_points']}, faces: {mesh_stats['n_faces']}",
        f"- Surface area: {_fmt(mesh_stats.get('surface_area'))}",
        f"- Bounding box: {mesh_stats.get('bounding_box_min')} to {mesh_stats.get('bounding_box_max')}",
        f"- Centroid: {mesh_stats.get('centroid')}",
        f"- Mesh quality (mean): {_fmt(mesh_stats.get('mesh_quality_mean'))}",
        f"- Scar labels present: {mesh_stats.get('scar_labels_present')}", "",
        "## Preprocessing", "",
        f"- Duplicate nodes removed: {preprocessing_report.get('n_duplicate_nodes_removed')}",
        f"- Degenerate faces removed: {preprocessing_report.get('n_degenerate_faces_removed')}",
        f"- Topology: manifold={preprocessing_report.get('topology', {}).get('is_manifold')}, "
        f"closed={preprocessing_report.get('topology', {}).get('is_closed')}, "
        f"Euler characteristic={preprocessing_report.get('topology', {}).get('euler_characteristic')}",
        f"- Orientation flipped: {preprocessing_report.get('orientation_flipped')}",
        f"- Unit scale applied: {preprocessing_report.get('unit_scale_applied')}x ({preprocessing_report.get('unit_scale_source')})",
        f"- Smoothing iterations applied: {preprocessing_report.get('smoothing_iterations_applied')}",
        f"- Remeshing applied: {preprocessing_report.get('remeshing_applied')} ({preprocessing_report.get('remeshing_detail')})",
        "", "## Evaluation", "",
    ]

    if not has_ground_truth:
        lines += [
            "**No paired electrophysiology ground truth was found for this dataset** (the MICCAI LA "
            "Segmentation Challenge format ships anatomy -- and optionally LGE-MRI-derived scar "
            "segmentation -- but no activation/voltage recording). The metrics below are therefore "
            "restricted to what is computable from geometry and the models' own trained behavior "
            "alone: the predicted activation map (for visualization), the gradient correlation length, "
            "and the physical certificate. Relative L2, RMSE, activation-time error, Pearson "
            "correlation, and conduction-velocity surface *error* all require a reference field and are "
            "reported as `n/a` below, not computed against a placeholder.", "",
        ]

    lines += [
        "| model | ell_c | front_width | certificate ratio | certificate pass | relative L2 | RMSE | Pearson r | activation MAE | CV RMSE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model_name']} | {_fmt(r.get('ell_c'))} | {_fmt(r.get('front_width'))} | "
            f"{_fmt(r.get('certificate_ratio'))} | {r.get('certificate_pass')} | "
            f"{_fmt(r.get('relative_l2'))} | {_fmt(r.get('rmse'))} | {_fmt(r.get('pearson_r'))} | "
            f"{_fmt(r.get('activation_mae'))} | {_fmt(r.get('cv_rmse'))} |"
        )

    if len(models) == 2 and comparisons:
        model_a, model_b = models
        lines += [
            "", "## Statistical comparison: MLP-PINN vs ChebyKAN (paired by mesh node)", "",
            "| metric | n nodes | mean (A) | mean (B) | mean diff | paired t p | Wilcoxon p | 95% CI (bootstrap) | Cohen's d |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for key, c in comparisons.items():
            boot_ci = f"[{_fmt(c['bootstrap_ci95_low'])}, {_fmt(c['bootstrap_ci95_high'])}]" if c.get("bootstrap_ci95_low") is not None else "n/a"
            wp = _fmt(c.get("wilcoxon_pvalue")) if c.get("wilcoxon_pvalue") is not None else (c.get("wilcoxon_note") or "n/a")
            lines.append(
                f"| {key} | {c['n_pairs']} | {_fmt(c.get('mean_a'))} | {_fmt(c.get('mean_b'))} | "
                f"{_fmt(c.get('mean_diff'))} | {_fmt(c.get('t_pvalue'))} | {wp} | {boot_ci} | {_fmt(c.get('cohens_d'))} |"
            )
    elif not has_ground_truth:
        lines += ["", "*(No statistical comparison -- requires paired ground truth, unavailable for this dataset.)*"]

    if scar_overlap is not None:
        lines += [
            "", "## Scar-label cross-check (mesh-native field vs. segmentation volume)", "",
            "No model in this framework predicts scar/fibrosis -- when a dataset provides *both* a "
            "mesh-native scar scalar field and an independent segmentation volume, this cross-checks "
            "the two ground-truth encodings against each other rather than comparing a prediction "
            "against truth.", "",
            f"- Dice: {_fmt(scar_overlap.get('dice'))}",
            f"- IoU: {_fmt(scar_overlap.get('iou'))}",
            f"- Region accuracy: {_fmt(scar_overlap.get('region_accuracy'))}",
            f"- Valid nodes compared: {scar_overlap.get('n_valid_nodes')}",
        ]
    else:
        lines += ["", "## Scar labels", "", "Not available for this dataset (or only one of the two independent scar-label sources was present) -- scar overlap metrics skipped."]

    lines += [
        "", "## Figures", "",
        "- `figures/1_left_atrium_mesh.{png,pdf,svg}`",
        "- `figures/2_predicted_activation_<model>.{png,pdf,svg}`",
        "- `figures/3_ground_truth.{png,pdf,svg}` (only if ground truth is available)",
        "- `figures/4_activation_error_<model>.{png,pdf,svg}` (only if ground truth is available)",
        "- `figures/5_correlation_length.{png,pdf,svg}`",
        "- `figures/6_certificate_<model>.{png,pdf,svg}`",
        "- `figures/7_cv_map_<model>.{png,pdf,svg}`",
        "- `figures/8_comparison.{png,pdf,svg}`",
        "", "## Bridging assumptions (MICCAI LA geometry -> CLM-KAN input representation)", "",
        "This section lists every non-obvious choice made to evaluate a 2D synthetic-tissue "
        "coordinate model against a real, genuinely 3D anatomical surface -- treat the metrics above "
        "as *transfer-robustness* indicators, not validated electrophysiological accuracy, for the "
        "same reason the EDGAR validation report gives.", "",
        "1. **3D -> 2D projection**: CLM-KAN's models take `(x, y, t)` only; the LA mesh is a genuinely "
        "3D, distinctly non-flat surface (far less planar than an EDGAR epicardial case). Projected via "
        "PCA onto its 2 highest-variance directions (`ecgi_geometry.project_to_2d`). "
        f"**Discarded (out-of-plane) variance ratio for this mesh: {projection_discarded_variance:.4f}** -- "
        "the higher this number, the more anatomical structure this flattening step destroys; treat "
        "figures/metrics with appropriate skepticism when it is large.",
        "2. **No paired electrophysiology ground truth**: unlike EDGAR (which has real recorded "
        "potentials), the MICCAI LA Segmentation Challenge format provides anatomy (+ optional "
        "LGE-MRI-derived scar segmentation) only -- see the Evaluation section for exactly which "
        "metrics this leaves computable.",
        "3. **Diffusion coefficient / reaction rate for the correlation-length and certificate "
        "analysis**: fixed at each model's own *trained* `D`, `k` (the real atrium's ionic properties "
        "are unknown), so `ell_c`/the certificate characterize the model's own parameter-gradient "
        "sensitivity structure over the real LA geometry -- not a measurement of the real tissue.",
        "4. **Conduction-velocity surface error**: LA mesh nodes have no regular grid spacing, so "
        "activation fields are first rasterized onto a shared regular grid over the mesh's own "
        "2D-projected footprint (`miccai_metrics.rasterize_to_grid`) before reusing "
        "`cardiac_metrics.conduction_velocity_map` unmodified -- an interpolation step, not a direct "
        "mesh-native computation.",
        "", "### Dataset discovery assumptions", "",
    ]
    lines += [f"- {a}" for a in discovery_assumptions]
    lines += [
        "", "## Constraints honored", "",
        "Not modified: the PINN (`src/models/mlp_pinn.py`), ChebyKAN (`src/models/chebykan.py`, "
        "`chebykan_layer.py`), the gradient correlation engine (`src/diagnostics/gradient_engine.py`, "
        "`correlation_length.py`), the physical certificate (`src/diagnostics/certificate.py`), the "
        "solvers, or any stable-training code. No model was retrained -- both checkpoints are the same "
        "ones already in `results/checkpoints/`.", "",
    ]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
