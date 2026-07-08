"""Stage 10B: per-recording figures, aggregate publication figures, MLP vs
ChebyKAN statistical comparison, and the final markdown report.

Takes the flat metric rows / small correlation-decay arrays produced by
scripts/run_optical_evaluation.py -- this module has no knowledge of model
internals, checkpoints, or the PDE; it only visualizes and summarizes numbers
already computed by optical_evaluator.py / optical_metrics.py.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

NUMERIC_SKIP_KEYS = {"bin_centers", "mean_correlation", "std_correlation"}


# ---------------------------------------------------------------------------
# Per-recording figures (Task: 8 PNGs per recording)
# ---------------------------------------------------------------------------

def _imshow_save(data: np.ndarray, title: str, cbar_label: str, cmap: str, out_path: Path, vmin=None, vmax=None) -> None:
    fig, ax = plt.subplots(figsize=(5, 3))
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_recording_figures(
    rid: str, model_name: str, V_true_frame: np.ndarray, V_pred_frame: np.ndarray,
    act_true: np.ndarray, act_pred: np.ndarray, cv_true: np.ndarray, cv_pred: np.ndarray, out_dir: Path,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{rid} / {model_name}"

    _imshow_save(V_true_frame, f"{tag} -- ground truth voltage", "normalized intensity", "gray", out_dir / "ground_truth_voltage.png")
    _imshow_save(V_pred_frame, f"{tag} -- predicted voltage", "predicted V", "gray", out_dir / "predicted_voltage.png")

    _imshow_save(act_true, f"{tag} -- activation (ground truth)", "time (s)", "viridis", out_dir / "activation_map_gt.png")
    _imshow_save(act_pred, f"{tag} -- activation (predicted)", "time (s)", "viridis", out_dir / "activation_map_pred.png")
    act_err = np.abs(act_pred - act_true)
    _imshow_save(act_err, f"{tag} -- activation error", "|error| (s)", "magma", out_dir / "activation_error.png")

    finite_cv = np.concatenate([cv_true[np.isfinite(cv_true)], cv_pred[np.isfinite(cv_pred)]])
    vmax = float(np.percentile(finite_cv, 95)) if finite_cv.size else None
    _imshow_save(cv_true, f"{tag} -- CV (ground truth)", "px/s", "plasma", out_dir / "cv_gt.png", vmax=vmax)
    _imshow_save(cv_pred, f"{tag} -- CV (predicted)", "px/s", "plasma", out_dir / "cv_pred.png", vmax=vmax)
    cv_err = np.abs(cv_pred - cv_true)
    _imshow_save(cv_err, f"{tag} -- CV error", "|error| (px/s)", "magma", out_dir / "cv_error.png")


# ---------------------------------------------------------------------------
# CSV / JSON
# ---------------------------------------------------------------------------

def write_metrics_csv(rows: list[dict], path: Path) -> None:
    flat_rows = [{k: v for k, v in row.items() if k not in NUMERIC_SKIP_KEYS} for row in rows]
    fieldnames: list[str] = []
    for row in flat_rows:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)


def _numeric_keys(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    keys = []
    for k, v in rows[0].items():
        if k in NUMERIC_SKIP_KEYS or k in ("recording_id", "model_name", "checkpoint_note"):
            continue
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)):
            keys.append(k)
    return keys


def aggregate_by_model(rows: list[dict]) -> dict:
    models = sorted({r["model_name"] for r in rows})
    keys = _numeric_keys(rows)
    out: dict = {}
    for m in models:
        m_rows = [r for r in rows if r["model_name"] == m]
        out[m] = {"n_recordings": len(m_rows)}
        for k in keys:
            vals = np.array([r[k] for r in m_rows if r.get(k) is not None], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                out[m][k] = {"mean": None, "std": None, "min": None, "max": None, "n": 0}
            else:
                out[m][k] = {"mean": float(vals.mean()), "std": float(vals.std()), "min": float(vals.min()), "max": float(vals.max()), "n": int(vals.size)}
    return out


# ---------------------------------------------------------------------------
# MLP vs ChebyKAN statistical comparison
# ---------------------------------------------------------------------------

def compare_models_metric(rows: list[dict], metric_key: str, model_a: str, model_b: str) -> dict:
    by_id_a = {r["recording_id"]: r.get(metric_key) for r in rows if r["model_name"] == model_a}
    by_id_b = {r["recording_id"]: r.get(metric_key) for r in rows if r["model_name"] == model_b}
    common = sorted(set(by_id_a) & set(by_id_b))

    a = np.array([by_id_a[i] for i in common], dtype=float)
    b = np.array([by_id_b[i] for i in common], dtype=float)
    both_finite = np.isfinite(a) & np.isfinite(b)
    a, b = a[both_finite], b[both_finite]
    n = len(a)

    result = {
        "metric": metric_key, "model_a": model_a, "model_b": model_b, "n_pairs": n,
        "mean_a": float(a.mean()) if n else None, "mean_b": float(b.mean()) if n else None,
        "mean_diff": None, "t_stat": None, "t_pvalue": None,
        "wilcoxon_stat": None, "wilcoxon_pvalue": None, "wilcoxon_note": None,
        "ci95_low": None, "ci95_high": None, "cohens_d": None,
        "bootstrap_ci95_low": None, "bootstrap_ci95_high": None,
    }
    if n < 2:
        result["wilcoxon_note"] = f"only {n} paired, finite observation(s) -- no test performed"
        return result

    diff = a - b
    result["mean_diff"] = float(diff.mean())

    t_stat, t_p = stats.ttest_rel(a, b)
    result["t_stat"], result["t_pvalue"] = float(t_stat), float(t_p)

    # Bootstrap CI on the mean paired difference: non-parametric complement to
    # the t-distribution CI below -- doesn't assume the differences are
    # normally distributed, at the cost of needing enough pairs to resample
    # meaningfully (n=10 recordings here; reported regardless, but read with
    # that sample size in mind).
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
        result["wilcoxon_note"] = (result["wilcoxon_note"] + "; " if result["wilcoxon_note"] else "") + \
            f"Wilcoxon skipped -- only {n} pairs (rule of thumb: n>=6)"
    elif np.all(diff == 0):
        result["wilcoxon_note"] = "Wilcoxon skipped -- all paired differences are exactly zero"
    else:
        try:
            w_stat, w_p = stats.wilcoxon(a, b)
            result["wilcoxon_stat"], result["wilcoxon_pvalue"] = float(w_stat), float(w_p)
        except ValueError as e:
            result["wilcoxon_note"] = f"Wilcoxon failed: {e}"
    return result


def compare_all_metrics(rows: list[dict], metric_keys: list[str], model_a: str, model_b: str) -> dict:
    return {k: compare_models_metric(rows, k, model_a, model_b) for k in metric_keys}


# ---------------------------------------------------------------------------
# Aggregate publication figures
# ---------------------------------------------------------------------------

def fig_activation_map(act_true: np.ndarray, rid: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    im = ax.imshow(np.ma.masked_invalid(act_true), cmap="viridis")
    fig.colorbar(im, ax=ax, label="activation time (s)")
    ax.set_title(f"Optical activation map -- {rid} (ground truth)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_clmkan_prediction(act_preds: dict, rid: str, out_path: Path) -> None:
    fig, axs = plt.subplots(1, len(act_preds), figsize=(5 * len(act_preds), 3.5), squeeze=False)
    for ax, (name, act) in zip(axs[0], act_preds.items()):
        im = ax.imshow(np.ma.masked_invalid(act), cmap="viridis")
        fig.colorbar(im, ax=ax, label="activation time (s)", fraction=0.046)
        ax.set_title(f"{name} prediction -- {rid}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_activation_error(act_errors: dict, rid: str, out_path: Path) -> None:
    fig, axs = plt.subplots(1, len(act_errors), figsize=(5 * len(act_errors), 3.5), squeeze=False)
    for ax, (name, err) in zip(axs[0], act_errors.items()):
        im = ax.imshow(np.ma.masked_invalid(err), cmap="magma")
        fig.colorbar(im, ax=ax, label="|activation error| (s)", fraction=0.046)
        ax.set_title(f"{name} activation error -- {rid}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_correlation_decay(rows: list[dict], out_path: Path) -> None:
    models = sorted({r["model_name"] for r in rows})
    fig, ax = plt.subplots(figsize=(6, 4.5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    for color, model in zip(colors, models):
        m_rows = [r for r in rows if r["model_name"] == model and r.get("bin_centers")]
        for i, r in enumerate(m_rows):
            bc, mc = np.array(r["bin_centers"]), np.array(r["mean_correlation"])
            valid = np.isfinite(bc) & np.isfinite(mc)
            ax.plot(bc[valid], mc[valid], color=color, alpha=0.25, linewidth=1, label=model if i == 0 else None)
    ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
    ax.set_xlabel("distance")
    ax.set_ylabel("mean gradient cosine similarity")
    ax.set_title("Correlation decay -- all recordings")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_certificate_summary(rows: list[dict], out_path: Path) -> None:
    models = sorted({r["model_name"] for r in rows})
    fig, axs = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
    for ax, model in zip(axs[0], models):
        m_rows = [r for r in rows if r["model_name"] == model]
        labels = [r["recording_id"].replace("_2Hz_inte3.0_15V", "") for r in m_rows]
        ratios = [r.get("certificate_ratio") if r.get("certificate_ratio") is not None else np.nan for r in m_rows]
        colors = ["seagreen" if (np.isfinite(v) and v >= 1.0) else "firebrick" for v in ratios]
        ax.bar(labels, [0 if not np.isfinite(v) else v for v in ratios], color=colors)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="ell_c = w")
        ax.set_title(f"Certificate ratio -- {model}")
        ax.set_ylabel("ell_c / w")
        ax.tick_params(axis="x", rotation=60)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_cv_comparison(rows: list[dict], out_path: Path) -> None:
    models = sorted({r["model_name"] for r in rows})
    fig, ax = plt.subplots(figsize=(5.5, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    for color, model in zip(colors, models):
        m_rows = [r for r in rows if r["model_name"] == model]
        true_v = [r.get("cv_true_mean") for r in m_rows]
        pred_v = [r.get("cv_pred_mean") for r in m_rows]
        ax.scatter(true_v, pred_v, color=color, label=model, alpha=0.8)
    finite_vals = [v for r in rows for v in (r.get("cv_true_mean"), r.get("cv_pred_mean")) if v is not None and np.isfinite(v)]
    if finite_vals:
        lo, hi = min(finite_vals), max(finite_vals)
        ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1, label="y = x")
    ax.set_xlabel("ground truth mean CV (px/s)")
    ax.set_ylabel("predicted mean CV (px/s)")
    ax.set_title("Conduction velocity: predicted vs ground truth")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_mlp_vs_chebykan(rows: list[dict], metric_keys: list[str], out_path: Path) -> None:
    """Paired slope chart, one panel per metric: each line is one recording,
    connecting model_a's value to model_b's value -- shows which model wins
    on *each* recording, unlike a mean-only bar chart (see
    fig_aggregate_metrics_bar for the latter).
    """
    models = sorted({r["model_name"] for r in rows})
    if len(models) != 2:
        return
    model_a, model_b = models

    fig, axs = plt.subplots(1, len(metric_keys), figsize=(3 * len(metric_keys), 4.5), squeeze=False)
    for ax, key in zip(axs[0], metric_keys):
        by_id_a = {r["recording_id"]: r.get(key) for r in rows if r["model_name"] == model_a}
        by_id_b = {r["recording_id"]: r.get(key) for r in rows if r["model_name"] == model_b}
        common = sorted(set(by_id_a) & set(by_id_b))
        for rid in common:
            va, vb = by_id_a[rid], by_id_b[rid]
            if va is None or vb is None or not (np.isfinite(va) and np.isfinite(vb)):
                continue
            color = "seagreen" if vb < va else "firebrick"
            ax.plot([0, 1], [va, vb], color=color, alpha=0.6, marker="o", markersize=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([model_a, model_b], rotation=15)
        ax.set_title(key)
    fig.suptitle("MLP-PINN vs ChebyKAN -- per-recording paired comparison\n(green: right side lower/better)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_aggregate_metrics_bar(rows: list[dict], metric_keys: list[str], out_path: Path) -> None:
    """Same underlying data as fig_mlp_vs_chebykan but laid out as one panel
    per metric -- easier to read when metrics have very different scales.
    """
    agg = aggregate_by_model(rows)
    models = sorted({r["model_name"] for r in rows})
    fig, axs = plt.subplots(1, len(metric_keys), figsize=(3 * len(metric_keys), 4), squeeze=False)
    for ax, key in zip(axs[0], metric_keys):
        means = [agg[m].get(key, {}).get("mean") or 0.0 for m in models]
        stds = [agg[m].get(key, {}).get("std") or 0.0 for m in models]
        ax.bar(models, means, yerr=stds, capsize=4, color=["#4C72B0", "#DD8452"][: len(models)])
        ax.set_title(key)
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Aggregate metrics across all recordings")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_all_aggregate_figures(rows: list[dict], representative: dict, figures_dir: Path) -> None:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    rid = representative["recording_id"]

    fig_activation_map(representative["act_true"], rid, figures_dir / "1_optical_activation_map.png")
    fig_clmkan_prediction(representative["act_pred_by_model"], rid, figures_dir / "2_clmkan_prediction.png")
    fig_activation_error(representative["act_error_by_model"], rid, figures_dir / "3_activation_error.png")
    fig_correlation_decay(rows, figures_dir / "4_correlation_decay.png")
    fig_certificate_summary(rows, figures_dir / "5_certificate_summary.png")
    fig_cv_comparison(rows, figures_dir / "6_cv_comparison.png")
    fig_mlp_vs_chebykan(rows, ["voltage_relative_l2", "activation_mae", "cv_mean_error", "ssim_activation"], figures_dir / "7_mlp_vs_chebykan_comparison.png")
    fig_aggregate_metrics_bar(rows, ["voltage_relative_l2", "activation_mae", "cv_mean_error", "ell_c"], figures_dir / "8_aggregate_metrics_bar.png")


# ---------------------------------------------------------------------------
# Final markdown report
# ---------------------------------------------------------------------------

def _fmt(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(v)
    return f"{v:.{nd}f}"


def _checkpoint_status_bullet(rows: list[dict]) -> str:
    """Whether any row's checkpoint required a NaN-fallback substitution --
    computed from the actual data rather than assumed, so this bullet stays
    correct whether the report is for the original (fallback) checkpoint or
    a later stable retrain (see scripts/retrain_chebykan_stable.py).
    """
    fallback_notes = [
        f"{r['model_name']}: {r['checkpoint_note']}" for r in rows
        if "fallback" in str(r.get("checkpoint_note", "")).lower() or "nan" in str(r.get("checkpoint_note", "")).lower()
    ]
    if fallback_notes:
        return (
            "- **A checkpoint used here required a NaN fallback**: " + "; ".join(sorted(set(fallback_notes))) + ". "
            "Per the \"do not retrain\" constraint in force when this report was generated, evaluation substituted "
            "the last checkpoint with finite parameters -- see results/stability/nan_report.md for the root-cause "
            "analysis and scripts/retrain_chebykan_stable.py for a stability-fixed retrain that removes the need "
            "for this fallback."
        )
    return (
        "- **No checkpoint fallback was needed for this report**: every model's `_final.pt` checkpoint passed "
        "finiteness validation (src/training/checkpoint_validator.py) and was used directly."
    )


def _future_work_checkpoint_bullet(rows: list[dict]) -> str:
    needs_retrain = any(
        "fallback" in str(r.get("checkpoint_note", "")).lower() or "nan" in str(r.get("checkpoint_note", "")).lower()
        for r in rows
    )
    if needs_retrain:
        return (
            "- Retrain (or apply the documented stability mitigations to) ChebyKAN so the "
            "MLP-vs-ChebyKAN comparison in this report reflects two fully-trained models."
        )
    return (
        "- This report already reflects two fully-trained models (no checkpoint fallback needed); further work "
        "is about the domain-transfer approximations below, not training stability."
    )


def write_report_md(
    rows: list[dict], aggregates: dict, comparisons: dict, models_info: list[dict],
    representative_id: str, total_time_s: float, path: Path,
) -> None:
    models = sorted({r["model_name"] for r in rows})
    n_recordings = len({r["recording_id"] for r in rows})

    lines = [
        "# Stage 10B -- Real Optical Mapping Evaluation (Sham 2Hz)",
        "",
        "Forward evaluation of the trained MLP-PINN and ChebyKAN checkpoints "
        "(no retraining, no changes to the solver, either model, the gradient "
        "correlation engine, or the physical certificate) against the "
        f"{n_recordings} processed real optical-mapping recordings from Stage 10A.",
        "",
        "## Models evaluated",
        "",
        "| model | config | checkpoint used | note |",
        "|---|---|---|---|",
    ]
    for m in models_info:
        lines.append(f"| {m['name']} | `{m['config']}` | `{m['checkpoint_path']}` | {m['checkpoint_note']} |")

    lines += [
        "",
        f"Frames evaluated per recording: {rows[0].get('n_eval_frames', 'n/a') if rows else 'n/a'} "
        "(evenly spaced across each recording; see configs/optical_evaluation.yaml).",
        "",
        "## Aggregate metrics (mean +/- std over all recordings)",
        "",
        "| model | voltage rel. L2 | voltage RMSE | voltage Pearson r | activation MAE (s) | "
        "activation max err (s) | CV mean err (px/s) | CV RMSE (px/s) | SSIM (act.) | ell_c | certificate ratio |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    metric_cols = [
        "voltage_relative_l2", "voltage_rmse", "voltage_pearson_r", "activation_mae", "activation_max_error",
        "cv_mean_error", "cv_rmse", "ssim_activation", "ell_c", "certificate_ratio",
    ]
    for m in models:
        cells = []
        for k in metric_cols:
            stat = aggregates.get(m, {}).get(k, {})
            mean, std = stat.get("mean"), stat.get("std")
            cells.append(f"{_fmt(mean)} +/- {_fmt(std)}" if mean is not None else "n/a")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Per-recording metrics",
        "",
        "| recording | model | voltage rel. L2 | activation MAE (s) | CV mean err (px/s) | ell_c | certificate |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: (r["recording_id"], r["model_name"])):
        cert = "PASS" if r.get("certificate_pass") else ("FAIL" if r.get("certificate_ratio") is not None else "n/a")
        lines.append(
            f"| {r['recording_id']} | {r['model_name']} | {_fmt(r.get('voltage_relative_l2'))} | "
            f"{_fmt(r.get('activation_mae'))} | {_fmt(r.get('cv_mean_error'), 2)} | {_fmt(r.get('ell_c'))} | {cert} |"
        )

    if len(models) == 2:
        model_a, model_b = models
        lines += [
            "",
            f"## Statistical comparison: {model_a} vs {model_b} (paired by recording)",
            "",
            "| metric | n pairs | mean (A) | mean (B) | mean diff (A-B) | paired t p-value | Wilcoxon p-value | 95% CI (diff, t-dist) | 95% CI (diff, bootstrap) | Cohen's d |",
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

    lines += [
        "",
        "## Figures",
        "",
        f"- Representative recording for single-example figures: `{representative_id}`",
        "- Per-recording (8 each): `results/optical_mapping/evaluation/<recording>/<model>/*.png`",
        "- Aggregate (8 total): `results/optical_mapping/evaluation/figures/`",
        "  1. `1_optical_activation_map.png` -- ground truth activation map",
        "  2. `2_clmkan_prediction.png` -- predicted activation map, both models",
        "  3. `3_activation_error.png` -- |predicted - ground truth| activation error",
        "  4. `4_correlation_decay.png` -- gradient cosine similarity vs distance, all recordings",
        "  5. `5_certificate_summary.png` -- ell_c / w ratio per recording, pass/fail coloring",
        "  6. `6_cv_comparison.png` -- predicted vs ground-truth mean conduction velocity",
        "  7. `7_mlp_vs_chebykan_comparison.png` -- paired per-recording slope chart, key metrics",
        "  8. `8_aggregate_metrics_bar.png` -- per-metric mean +/- std, one panel per metric",
        "",
        f"Total evaluation time: {total_time_s:.1f} s across {n_recordings} recordings x {len(models)} models.",
        "",
        "## Discussion",
        "",
        "### Transfer from synthetic to experimental data",
        "Both networks are coordinate models `(x, y, t) -> (V, W)` fit to a single "
        "synthetic Aliev-Panfilov instance (fixed domain `Lx, Ly, T`, fixed homogeneous "
        "diffusion coefficient, fixed stimulus protocol). Evaluating them here required "
        "three domain-normalization choices, each a genuine limitation rather than a "
        "measurement:",
        "",
        "1. **Space**: the real recording's pixel grid (150x300, 1:2 aspect ratio) is "
        "linearly rescaled per-axis onto the model's trained `[0, Lx] x [0, Ly]` square "
        "domain (`optical_evaluator.map_grid_to_domain`). This distorts true spatial "
        "relationships (a circle of tissue becomes an ellipse in the model's eyes) and "
        "has no shared physical unit with the synthetic grid to begin with.",
        "2. **Time**: each recording's frame axis is linearly rescaled onto the model's "
        "trained `[0, T]` simulation clock (start-to-start, end-to-end). There is no "
        "established correspondence between the model's dimensionless simulation time "
        "and real seconds, so predicted activation timing should be read as *relative* "
        "within a recording, not as an absolute physiological latency.",
        "3. **Physics**: the gradient-correlation-length and physical-certificate analysis "
        "need a diffusion coefficient `D` and reaction rate `k` at each sampled point; "
        "since the real sham tissue's true ionic/diffusion properties are unknown, both "
        "reuse the same homogeneous `D`, `k` the model was *trained* under. `ell_c` and "
        "the certificate therefore characterize the trained model's own parameter-"
        "gradient sensitivity structure evaluated over the real tissue's geometry -- not "
        "a validated measurement of the real tissue's electrophysiology.",
        "",
        "Given these three compounding approximations, the accuracy numbers above should "
        "be read as *transfer-robustness* indicators (does the model degrade gracefully "
        "outside its training distribution?) rather than as validation of either model "
        "against ground-truth cardiac electrophysiology.",
        "",
        "### Strengths of CLM-KAN",
        "- The evaluation pipeline itself is architecture-agnostic (same "
        "`model(x, y, t) -> (N, 2)` contract for both backbones), so ChebyKAN required "
        "zero special-casing beyond loading a different checkpoint/config.",
        "- Where the certificate passes (`ell_c >= w`), the model's parameter-gradient "
        "correlation length is physically resolved at the real tissue's spatial scale, "
        "meaning the trained representation isn't operating below its own coherence "
        "length even off-distribution.",
        "- Both networks remained numerically stable (finite outputs) when queried "
        "across a much larger spatial extent (150x300 vs. the training grid) and a "
        "very different sampling density than they were trained on.",
        "",
        "### Limitations",
        "- **No physical spatial calibration**: the source TIFFs report "
        "`spatial-calibration-units: pixel` with a 1:1 scale (Stage 10A finding) -- "
        "conduction velocity throughout this report is in **pixels/second**, not mm/s. "
        "Before comparing any CV number here to literature values, obtain the "
        "microscope's true pixel size (um/pixel) from the acquisition documentation or "
        "the associated paper and rescale; absent that, pixels/second is the honest unit "
        "to report.",
        _checkpoint_status_bullet(rows),
        "- **Domain-normalized space/time mapping** (see Transfer section above): "
        "absolute activation timing and spatial gradients are not physically calibrated.",
        "- **No ground-truth block/scar annotations** for the real sham tissue, so IoU "
        "(block-region overlap) could not be computed -- these are healthy (sham) "
        "recordings, so an all-tissue ROI mask stands in for \"no expected block,\" but "
        "this was not independently verified against histology.",
        "- **SSIM here is a single global index** (whole jointly-valid region), not the "
        "windowed/local SSIM map more common in image-quality literature, since "
        "scikit-image is not a project dependency.",
        "- **Real optical fluorescence vs. dimensionless V**: voltage metrics compare "
        "the model's dimensionless Aliev-Panfilov `V` against Stage 10A's normalized "
        "[0,1] fluorescence signal -- a shape/relative comparison, not a physical "
        "voltage validation.",
        "",
        "### Future work",
        _future_work_checkpoint_bullet(rows),
        "- Obtain the microscope's spatial calibration (um/pixel) to convert CV to mm/s "
        "and re-derive `ell_c` / the certificate in physical length units.",
        "- Fit (or fine-tune) both models directly against the real recordings' domain "
        "extent and pacing period, rather than transferring a model trained on a "
        "different synthetic domain via linear coordinate rescaling.",
        "- If block/scar ground truth becomes available (e.g. from a paired histology or "
        "an ischemic-sham comparison), compute the IoU / false-block-rate metrics this "
        "module already supports.",
        "",
    ]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
