"""MICCAI Left Atrium (LA) figures: the 8 named figures the task requires,
each exported as PNG + PDF + SVG.

Reuses `ecgi_geometry.plot_mesh_surface` unmodified for the three mesh-
scalar-field figures (LA mesh, predicted activation, ground truth,
activation error all reduce to "plot_mesh_surface with different scalars/
titles") -- calling the *same* deterministic function once per output format
guarantees identical layout/DPI/fonts across PNG/PDF/SVG without needing a
multi-format save path inside that function itself.

The correlation-length, certificate, CV-map, and comparison figures are new
(EDGAR's `edgar_report.py` has single-format analogs for the first two;
extended here to the 3-format export via the same `save_all_formats`
helper, and routed through `src.utils.figure_renderer`'s shared rcParams so
every regenerated figure -- MICCAI or otherwise -- looks visually consistent,
per the benchmark suite's Task 12).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.ecgi_geometry import MeshData, plot_mesh_surface
from src.diagnostics.certificate import plot_pass_fail_summary
from src.evaluation.miccai_metrics import rasterize_to_grid
from src.utils.figure_renderer import apply_house_style, save_all_formats

__all__ = [
    "save_all_formats", "fig_la_mesh", "fig_activation_map", "fig_activation_error",
    "fig_correlation_length", "fig_certificate", "fig_cv_map", "fig_comparison", "generate_all_figures",
]


# ---------------------------------------------------------------------------
# Mesh-scalar-field figures (reuse plot_mesh_surface as-is)
# ---------------------------------------------------------------------------

def fig_la_mesh(mesh: MeshData, stem: Path) -> dict:
    return save_all_formats(lambda p: plot_mesh_surface(mesh, p, title="Left Atrium Mesh"), stem)


def fig_activation_map(mesh: MeshData, activation: np.ndarray, stem: Path, title: str) -> dict:
    return save_all_formats(lambda p: plot_mesh_surface(mesh, p, scalars=activation, title=title, cbar_label="activation time"), stem)


def fig_activation_error(mesh: MeshData, error: np.ndarray, stem: Path, title: str) -> dict:
    return save_all_formats(lambda p: plot_mesh_surface(mesh, p, scalars=error, title=title, cmap="magma", cbar_label="|error|"), stem)


# ---------------------------------------------------------------------------
# Correlation length / certificate (new figures, house style applied)
# ---------------------------------------------------------------------------

def fig_correlation_length(corr_cert_by_model: dict, stem: Path) -> dict:
    def render(out_path: Path) -> None:
        apply_house_style()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for model_name, result in corr_cert_by_model.items():
            bc, mc = np.asarray(result["bin_centers"]), np.asarray(result["mean_correlation"])
            valid = np.isfinite(bc) & np.isfinite(mc)
            ax.plot(bc[valid], mc[valid], marker="o", markersize=3, label=model_name)
        ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
        ax.set_xlabel("distance (model domain units)")
        ax.set_ylabel("mean gradient cosine similarity")
        ax.set_title("Correlation Length")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def fig_certificate(corr_cert_by_model: dict, stem: Path) -> dict:
    """One certificate pass/fail panel per model, reusing
    `certificate.plot_pass_fail_summary` unmodified -- saved once per model
    (safe_name-suffixed) per format.
    """
    paths = {}
    for model_name, result in corr_cert_by_model.items():
        safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
        model_result = {
            "pass": result["certificate_pass"], "margin": result["certificate_margin"],
            "ell_c": result["ell_c"], "front_width": result["front_width"], "ratio": result["certificate_ratio"],
        }
        model_stem = stem.parent / f"{stem.stem}_{safe_name}"
        paths[model_name] = save_all_formats(lambda p, r=model_result: plot_pass_fail_summary(r, p), model_stem)
    return paths


# ---------------------------------------------------------------------------
# CV map
# ---------------------------------------------------------------------------

def fig_cv_map(points_2d: np.ndarray, activation: np.ndarray, stem: Path, title: str = "CV Map", resolution: int = 64) -> dict:
    from src.diagnostics.cardiac_metrics import conduction_velocity_map

    grid, dx = rasterize_to_grid(points_2d, activation, resolution=resolution)
    cv_grid = conduction_velocity_map(grid, dx, dx)

    def render(out_path: Path) -> None:
        apply_house_style()
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(np.ma.masked_invalid(cv_grid), cmap="plasma", origin="lower")
        fig.colorbar(im, ax=ax, label="conduction velocity (domain units / time unit)")
        ax.set_title(title)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


# ---------------------------------------------------------------------------
# Comparison (MLP vs ChebyKAN, key metrics side by side)
# ---------------------------------------------------------------------------

def fig_comparison(rows: list[dict], stem: Path) -> dict:
    """Grouped bar chart of the key headline metrics (whichever are finite
    across all rows) across models -- deliberately generic over whatever
    metric keys are present, since some rows may have `None`/NaN entries
    (e.g. no ground truth activation available -- see `miccai_report.py`).
    """
    candidate_keys = ["relative_l2", "rmse", "pearson_r", "ell_c", "certificate_ratio"]
    present_keys = [k for k in candidate_keys if all(r.get(k) is not None and np.isfinite(r.get(k, np.nan)) for r in rows)]

    def render(out_path: Path) -> None:
        apply_house_style()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        if not present_keys or not rows:
            ax.axis("off")
            ax.text(0.5, 0.5, "No jointly-finite metrics available for comparison", ha="center", va="center", transform=ax.transAxes)
        else:
            model_names = [r["model_name"] for r in rows]
            x = np.arange(len(present_keys))
            width = 0.8 / max(len(model_names), 1)
            for i, r in enumerate(rows):
                values = [r[k] for k in present_keys]
                ax.bar(x + i * width, values, width, label=r["model_name"])
            ax.set_xticks(x + width * (len(model_names) - 1) / 2)
            ax.set_xticklabels(present_keys, rotation=20, ha="right")
            ax.legend()
        ax.set_title("Model Comparison")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate_all_figures(
    mesh: MeshData, act_pred_by_model: dict, points_2d: np.ndarray, rows: list[dict],
    corr_cert_by_model: dict, figures_dir: Path, act_true: Optional[np.ndarray] = None,
) -> dict:
    figures_dir = Path(figures_dir)
    paths = {"1_left_atrium_mesh": fig_la_mesh(mesh, figures_dir / "1_left_atrium_mesh")}

    for model_name, act_pred in act_pred_by_model.items():
        safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
        paths[f"2_predicted_activation_{safe_name}"] = fig_activation_map(mesh, act_pred, figures_dir / f"2_predicted_activation_{safe_name}", f"Predicted Activation -- {model_name}")
        if act_true is not None:
            err = np.abs(act_pred - act_true)
            paths[f"4_activation_error_{safe_name}"] = fig_activation_error(mesh, err, figures_dir / f"4_activation_error_{safe_name}", f"Activation Error -- {model_name}")
        paths[f"7_cv_map_{safe_name}"] = fig_cv_map(points_2d, act_pred, figures_dir / f"7_cv_map_{safe_name}", f"CV Map -- {model_name}")

    if act_true is not None:
        paths["3_ground_truth"] = fig_activation_map(mesh, act_true, figures_dir / "3_ground_truth", "Ground Truth Activation")

    if corr_cert_by_model:
        paths["5_correlation_length"] = fig_correlation_length(corr_cert_by_model, figures_dir / "5_correlation_length")
        paths["6_certificate"] = fig_certificate(corr_cert_by_model, figures_dir / "6_certificate")

    if rows:
        paths["8_comparison"] = fig_comparison(rows, figures_dir / "8_comparison")

    return paths
