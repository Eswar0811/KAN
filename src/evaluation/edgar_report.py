"""Stage 11: EDGAR/ECGI figures, statistical analysis, and the final report.

Reuses `src.evaluation.optical_report.write_metrics_csv` directly (a pure
`list[dict] -> csv` writer with no optical-specific assumptions) rather than
reimplementing CSV export. The MLP-vs-ChebyKAN statistical battery mirrors
`optical_report.compare_models_metric`'s test battery exactly (paired
t-test, Wilcoxon, bootstrap CI, Cohen's d) but pairs by *mesh node* rather
than by recording -- Stage 10B had 10 recordings to pair across; a single
EDGAR case has one heart mesh with many nodes, so the statistically
meaningful pairing axis here is "per-node error", not "per-case score".
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.data.ecgi_geometry import MeshData, plot_mesh_surface
from src.evaluation.optical_report import write_metrics_csv  # generic list[dict]->csv, reused as-is

__all__ = ["write_metrics_csv", "compare_predictions_paired", "generate_all_figures", "write_report_md"]


# ---------------------------------------------------------------------------
# Statistical comparison (paired by mesh node)
# ---------------------------------------------------------------------------

def compare_predictions_paired(error_a: np.ndarray, error_b: np.ndarray, name_a: str, name_b: str, metric_name: str) -> dict:
    """Paired comparison of two models' *per-node error* arrays (e.g.
    |predicted - reference| activation time at every heart-mesh node) --
    same test battery as `optical_report.compare_models_metric`: paired
    t-test, Wilcoxon signed-rank, bootstrap 95% CI (10,000 resamples),
    Cohen's d.
    """
    both_finite = np.isfinite(error_a) & np.isfinite(error_b)
    a, b = error_a[both_finite], error_b[both_finite]
    n = len(a)

    result = {
        "metric": metric_name, "model_a": name_a, "model_b": name_b, "n_pairs": n,
        "mean_a": float(a.mean()) if n else None, "mean_b": float(b.mean()) if n else None,
        "mean_diff": None, "t_stat": None, "t_pvalue": None,
        "wilcoxon_stat": None, "wilcoxon_pvalue": None, "wilcoxon_note": None,
        "ci95_low": None, "ci95_high": None, "bootstrap_ci95_low": None, "bootstrap_ci95_high": None,
        "cohens_d": None,
    }
    if n < 2:
        result["wilcoxon_note"] = f"only {n} paired, finite node(s) -- no test performed"
        return result

    diff = a - b
    result["mean_diff"] = float(diff.mean())

    t_stat, t_p = stats.ttest_rel(a, b)
    result["t_stat"], result["t_pvalue"] = float(t_stat), float(t_p)

    rng = np.random.default_rng(0)
    n_boot = 10000
    boot_means = np.array([rng.choice(diff, size=n, replace=True).mean() for _ in range(n_boot)])
    result["bootstrap_ci95_low"] = float(np.percentile(boot_means, 2.5))
    result["bootstrap_ci95_high"] = float(np.percentile(boot_means, 97.5))

    sd = diff.std(ddof=1)
    if sd > 1e-12:
        se = sd / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n - 1)
        result["ci95_low"] = float(diff.mean() - t_crit * se)
        result["ci95_high"] = float(diff.mean() + t_crit * se)
        result["cohens_d"] = float(diff.mean() / sd)
    else:
        result["wilcoxon_note"] = "zero variance in paired differences -- CI/effect size undefined"

    if n < 6:
        result["wilcoxon_note"] = (result["wilcoxon_note"] + "; " if result["wilcoxon_note"] else "") + f"Wilcoxon skipped -- only {n} pairs"
    elif np.all(diff == 0):
        result["wilcoxon_note"] = "Wilcoxon skipped -- all paired differences are exactly zero"
    else:
        try:
            w_stat, w_p = stats.wilcoxon(a, b)
            result["wilcoxon_stat"], result["wilcoxon_pvalue"] = float(w_stat), float(w_p)
        except ValueError as e:
            result["wilcoxon_note"] = f"Wilcoxon failed: {e}"
    return result


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_electrode_layout(electrode_positions: np.ndarray, torso_mesh: MeshData | None, out_path: Path) -> None:
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    if torso_mesh is not None and torso_mesh.n_faces:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        verts = torso_mesh.points[torso_mesh.faces]
        poly = Poly3DCollection(verts, alpha=0.15, facecolor="lightgray", edgecolor="none")
        ax.add_collection3d(poly)
    ax.scatter(electrode_positions[:, 0], electrode_positions[:, 1], electrode_positions[:, 2], c="crimson", s=15)
    ax.set_title(f"Electrode layout ({len(electrode_positions)} electrodes)", fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def fig_correlation_decay(results_by_model: dict[str, dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for model_name, result in results_by_model.items():
        bc, mc = np.array(result["bin_centers"]), np.array(result["mean_correlation"])
        valid = np.isfinite(bc) & np.isfinite(mc)
        ax.plot(bc[valid], mc[valid], marker="o", markersize=3, label=model_name)
    ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
    ax.set_xlabel("distance (model domain units)")
    ax.set_ylabel("mean gradient cosine similarity")
    ax.set_title("Correlation decay")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_certificate_summary(results_by_model: dict[str, dict], out_path: Path) -> None:
    models = list(results_by_model)
    ratios = [results_by_model[m]["certificate_ratio"] for m in models]
    colors = ["seagreen" if (np.isfinite(r) and r >= 1.0) else "firebrick" for r in ratios]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(models, [0 if not np.isfinite(r) else r for r in ratios], color=colors)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="ell_c = w")
    ax.set_ylabel("ell_c / w")
    ax.set_title("Certificate ratio by model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_all_figures(
    heart_mesh: MeshData, act_true: np.ndarray, act_pred_by_model: dict[str, np.ndarray],
    electrode_positions: np.ndarray | None, torso_mesh: MeshData | None,
    correlation_results_by_model: dict[str, dict], figures_dir: Path,
) -> None:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_mesh_surface(heart_mesh, figures_dir / "1_heart_mesh.png", title="Heart mesh")
    plot_mesh_surface(heart_mesh, figures_dir / "2_activation_map_reference.png", scalars=act_true, title="Activation map (reference)", cbar_label="time")

    for model_name, act_pred in act_pred_by_model.items():
        safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
        plot_mesh_surface(heart_mesh, figures_dir / f"3_activation_map_prediction_{safe_name}.png", scalars=act_pred, title=f"Activation map (predicted -- {model_name})", cbar_label="time")
        err = np.abs(act_pred - act_true)
        plot_mesh_surface(heart_mesh, figures_dir / f"4_error_heatmap_{safe_name}.png", scalars=err, title=f"Activation error -- {model_name}", cmap="magma", cbar_label="|error|")

    if electrode_positions is not None:
        fig_electrode_layout(electrode_positions, torso_mesh, figures_dir / "5_electrode_layout.png")

    if correlation_results_by_model:
        fig_correlation_decay(correlation_results_by_model, figures_dir / "6_correlation_length.png")
        fig_certificate_summary(correlation_results_by_model, figures_dir / "7_certificate_summary.png")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    return f"{v:.{nd}f}"


def write_report_md(
    case_root: Path, rows: list[dict], comparisons: dict, assumptions: list[str],
    heart_mesh: MeshData, path: Path, pathway: str = "direct",
) -> None:
    from src.data.ecgi_geometry import mesh_statistics

    models = sorted({r["model_name"] for r in rows})
    stats_mesh = mesh_statistics(heart_mesh)

    pathway_note = (
        "Evaluated directly at heart-mesh nodes (this case's recording is a sock/epicardial "
        "signal whose channel count matches the heart mesh's point count)."
        if pathway == "direct" else
        "**No heart-referenced ground truth exists for this case** (its BSPM recording has a "
        "different channel count than the heart mesh's point count -- a genuine body-surface, "
        "not sock, recording). Instead, each model's predicted heart-surface voltage was "
        "forward-projected through the case's own EDGAR forward transform "
        "(`Phi_B = Z_BH * Phi_H`) onto the body surface and compared against the *real measured* "
        "BSPM there -- no inverse problem was solved, and every ground-truth number below is "
        "genuine recorded data, just compared at the body surface rather than the heart surface."
    )

    lines = [
        "# Stage 11 -- EDGAR/ECGI External Validation", "",
        f"Case: `{case_root}`", "",
        "Forward evaluation of the trained MLP-PINN and stable ChebyKAN checkpoints "
        "(no retraining, no changes to either model, the gradient correlation engine, "
        "or the physical certificate) against one EDGAR/ECGI benchmark case.", "",
        f"**Evaluation pathway: `{pathway}`.** {pathway_note}", "",
        "## Heart mesh", "",
        f"- Points: {stats_mesh['n_points']}, faces: {stats_mesh['n_faces']}",
        f"- Surface area: {_fmt(stats_mesh.get('surface_area'))}",
        f"- Bounding box: {stats_mesh['bounding_box_min']} to {stats_mesh['bounding_box_max']}", "",
        "## Metrics by model", "",
        "| model | relative L2 | RMSE | activation MAE | activation max err | Pearson r | spatial corr. | "
        "geometry-aware weighted RMSE | ell_c | certificate ratio |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model_name']} | {_fmt(r.get('relative_l2'))} | {_fmt(r.get('rmse'))} | "
            f"{_fmt(r.get('activation_mae'))} | {_fmt(r.get('activation_max_error'))} | "
            f"{_fmt(r.get('pearson_r'))} | {_fmt(r.get('spatial_correlation'))} | "
            f"{_fmt(r.get('geometry_weighted_rmse'))} | {_fmt(r.get('ell_c'))} | {_fmt(r.get('certificate_ratio'))} |"
        )

    pairing_unit = "mesh node" if pathway == "direct" else "electrode"
    if len(models) == 2 and comparisons:
        model_a, model_b = models
        lines += [
            "", f"## Statistical comparison: {model_a} vs {model_b} (paired by {pairing_unit})", "",
            f"| metric | n {pairing_unit}s | mean (A) | mean (B) | mean diff | paired t p | Wilcoxon p | 95% CI (t-dist) | 95% CI (bootstrap) | Cohen's d |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for key, c in comparisons.items():
            ci = f"[{_fmt(c['ci95_low'])}, {_fmt(c['ci95_high'])}]" if c.get("ci95_low") is not None else "n/a"
            boot_ci = f"[{_fmt(c['bootstrap_ci95_low'])}, {_fmt(c['bootstrap_ci95_high'])}]" if c.get("bootstrap_ci95_low") is not None else "n/a"
            wp = _fmt(c.get("wilcoxon_pvalue")) if c.get("wilcoxon_pvalue") is not None else (c.get("wilcoxon_note") or "n/a")
            lines.append(
                f"| {key} | {c['n_pairs']} | {_fmt(c.get('mean_a'))} | {_fmt(c.get('mean_b'))} | "
                f"{_fmt(c.get('mean_diff'))} | {_fmt(c.get('t_pvalue'))} | {wp} | {ci} | {boot_ci} | {_fmt(c.get('cohens_d'))} |"
            )

    if pathway == "direct":
        figure_lines = [
            "- `figures/1_heart_mesh.png`", "- `figures/2_activation_map_reference.png`",
            "- `figures/3_activation_map_prediction_<model>.png`", "- `figures/4_error_heatmap_<model>.png`",
        ]
    else:
        figure_lines = [
            "- `figures/1_heart_mesh.png` (geometry only -- no heart-referenced ground truth to overlay)",
            "- `figures/2_activation_bspm_reference.png` (real, measured)",
            "- `figures/3_activation_bspm_prediction_<model>.png` (forward-projected prediction)",
            "- `figures/4_error_heatmap_<model>.png` (at electrode positions)",
        ]
    lines += [
        "", "## Figures", "",
        *figure_lines,
        "- `figures/5_electrode_layout.png` (if electrode positions were found)",
        "- `figures/6_correlation_length.png`, `figures/7_certificate_summary.png`", "",
        "## Bridging assumptions (EDGAR data -> CLM-KAN input representation)", "",
        "This section lists *every* non-obvious choice made to evaluate a 2D synthetic-tissue "
        "coordinate model against real 3D inverse-problem data -- treat the metrics above as "
        "*transfer-robustness* indicators, not validated inverse-problem accuracy, for the same "
        "reason Stage 10B's optical-mapping report gives: each item below is lossy or unmeasured, "
        "not a calibrated correspondence.", "",
        "1. **3D -> 2D projection**: CLM-KAN's models take `(x, y, t)` only (a flat synthetic tissue "
        "slice); the EDGAR heart is a 3D surface. Projected via PCA onto its 2 highest-variance "
        "directions (`ecgi_geometry.project_to_2d`) -- see that function's docstring for why PCA "
        "rather than a fixed anatomical plane, and the discarded-variance figure logged per case for "
        "how much structure this loses.",
        "2. **Space/time domain mapping**: identical to Stage 10B's approach -- the projected mesh's "
        "own bounding box is linearly rescaled onto the model's trained `[0,Lx] x [0,Ly]` domain, and "
        "the recording's time axis onto `[0,T]`. No physical correspondence is implied.",
        "3. **Diffusion coefficient / reaction rate for the correlation-length and certificate "
        "analysis**: fixed at the model's own *trained* `D`, `k` (the real heart's ionic properties "
        "are unknown), so `ell_c`/the certificate characterize the model's own parameter-gradient "
        "sensitivity structure over the real geometry -- not a measurement of the real tissue.",
        (
            "4. **Activation-time definition**: derived from raw EDGAR potentials via steepest negative "
            "downslope (`ecgi_preprocessing.activation_time_from_potentials`) -- the standard "
            "electrophysiology convention for a measured extracellular potential -- rather than "
            "`cardiac_metrics.activation_time_map`'s fixed-threshold convention, which assumes a bounded "
            "[0,1] transmembrane variable that a raw EDGAR recording is not."
            if pathway == "direct" else
            "4. **Activation-time definition**: both the real measured BSPM and each model's forward-"
            "projected prediction use the *same* relative-threshold convention (`cardiac_metrics."
            "activation_time_map` at a fraction of each signal's own [min, max] range) so \"activation\" "
            "means the same thing on both sides of this comparison -- not the downslope-detector "
            "convention used in the direct pathway, since here both sides are already on a comparable "
            "footing (real recording vs. a linear forward-projection of the model's own output) rather "
            "than a dimensionless model variable vs. a raw potential."
        ),
        "5. **Geometry-aware error weighting**: per-node error is weighted by lumped Voronoi vertex "
        "area (`edgar_metrics.vertex_areas`) rather than a naive unweighted mean, since EDGAR meshes "
        "are irregularly triangulated (unlike the synthetic pipeline's uniform grid). "
        + ("Applied here since ground truth is at heart-mesh nodes." if pathway == "direct" else
           "**Not applicable to this case's evaluation** -- ground truth is at a sparse electrode "
           "subset (not a triangulated surface), so unweighted RMSE is reported instead (see the "
           "metrics table's `n/a` under geometry-aware weighted RMSE)."),
        "",
        "### Case-specific discovery assumptions (from `edgar_loader.load_edgar_case`)", "",
    ]
    lines += [f"- {a}" for a in assumptions]
    lines += [
        "", "## Constraints honored", "",
        "Not modified: the PINN (`src/models/mlp_pinn.py`), ChebyKAN "
        "(`src/models/chebykan.py`, `chebykan_layer.py`), the gradient correlation engine "
        "(`src/diagnostics/gradient_engine.py`, `correlation_length.py`), the physical certificate "
        "(`src/diagnostics/certificate.py`), the synthetic pipeline, or the Stage 10A/10B optical-"
        "mapping code. No model was retrained -- both checkpoints are the same ones Stage 10C left "
        "in `results/checkpoints/`.", "",
    ]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
