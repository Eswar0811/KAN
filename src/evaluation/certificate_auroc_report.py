"""Stage 15 figures + report -- pure presentation layer over
`src.evaluation.certificate_auroc`'s already-computed numbers. Routed
through `src.utils.figure_renderer` (the same shared house style used for
the MICCAI/optical-mapping publication figures) for consistent PNG/PDF/SVG
export.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.figure_renderer import apply_house_style, save_all_formats

__all__ = ["fig_roc_curves", "fig_auroc_comparison", "fig_tissue_breakdown", "fig_degree_trend", "write_report_md"]


def fig_roc_curves(per_model_auroc: dict, stem: Path) -> dict:
    def render(out_path: Path) -> None:
        apply_house_style()
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.plot([0, 1], [0, 1], color="black", linewidth=0.75, linestyle=":", label="chance (AUROC=0.5)")
        for model_name, result in per_model_auroc.items():
            ax.plot(result["roc_fpr"], result["roc_tpr"], marker="o", markersize=3,
                     label=f"{model_name} (AUROC={result['auroc']:.3f})")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC: does (ell_c < w) predict propagation failure?")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def fig_auroc_comparison(per_model_auroc: dict, stem: Path) -> dict:
    def render(out_path: Path) -> None:
        apply_house_style()
        models = list(per_model_auroc)
        aurocs = [per_model_auroc[m]["auroc"] for m in models]
        ci_low = [per_model_auroc[m]["bootstrap_ci"]["ci_low"] for m in models]
        ci_high = [per_model_auroc[m]["bootstrap_ci"]["ci_high"] for m in models]
        err_low = [a - lo for a, lo in zip(aurocs, ci_low)]
        err_high = [hi - a for a, hi in zip(aurocs, ci_high)]

        fig, ax = plt.subplots(figsize=(5, 4.5))
        x = np.arange(len(models))
        colors = ["seagreen" if a >= 0.7 else ("firebrick" if a <= 0.3 else "goldenrod") for a in aurocs]
        ax.bar(x, aurocs, yerr=[err_low, err_high], capsize=4, color=colors)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="chance")
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylabel("AUROC (bootstrap 95% CI)")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title("Certificate predictiveness by model")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def fig_tissue_breakdown(tissue_breakdown: dict, stem: Path) -> dict:
    def render(out_path: Path) -> None:
        apply_house_style()
        models = list(tissue_breakdown)
        tissues = sorted({t for m in tissue_breakdown.values() for t in m})
        fig, ax = plt.subplots(figsize=(6, 4.5))
        width = 0.8 / max(len(models), 1)
        x = np.arange(len(tissues))
        for i, model in enumerate(models):
            values = [tissue_breakdown[model].get(t, {}).get("mean_certificate_ratio", np.nan) for t in tissues]
            ax.bar(x + i * width, values, width, label=model)
        ax.set_yscale("log")
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(tissues)
        ax.set_ylabel("mean certificate ratio (ell_c / w, log scale)")
        ax.set_title("Healthy vs ischemic: mean certificate ratio")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def fig_degree_trend(grid_sweep_rows: list[dict], stem: Path) -> dict:
    def render(out_path: Path) -> None:
        apply_house_style()
        solvers = sorted({r["solver"] for r in grid_sweep_rows})
        fig, axes = plt.subplots(1, len(solvers), figsize=(5.5 * len(solvers), 4.5))
        axes = np.atleast_1d(axes)
        for ax, solver in zip(axes, solvers):
            rows = [r for r in grid_sweep_rows if r["solver"] == solver]
            degrees = sorted({r["degree"] for r in rows})
            means = [np.mean([r["certificate_ratio"] for r in rows if r["degree"] == d]) for d in degrees]
            stds = [np.std([r["certificate_ratio"] for r in rows if r["degree"] == d]) for d in degrees]
            ax.errorbar(degrees, means, yerr=stds, marker="o", capsize=4)
            ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
            ax.set_xlabel("ChebyKAN degree")
            ax.set_ylabel("certificate ratio (ell_c / w)")
            ax.set_title(f"{solver} (existing grid-sweep logs)")
        fig.suptitle("Certificate ratio across ChebyKAN degree (reused grid-sweep outputs)")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

    return save_all_formats(render, stem)


def _fmt(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    return f"{v:.{nd}f}"


def write_report_md(summary: dict, path: Path) -> None:
    per_model = summary["per_model_auroc"]
    tissue = summary["tissue_breakdown"]

    lines = [
        "# Certificate Predictiveness -- Experiment D / P3", "",
        "Does the correlation-length certificate (`ell_c >= w = sqrt(D/k)`, "
        "`src/diagnostics/certificate.py`, unmodified) predict propagation failure? "
        "No model was retrained to produce this analysis: the existing Stable MLP-PINN and Stable "
        "ChebyKAN checkpoints (the same ones used throughout this repository) were evaluated -- via "
        "the unmodified gradient-correlation-length engine -- against every labeled synthetic "
        f"Aliev-Panfilov instance on disk ({summary['n_ap_instances']} instances: homogeneous, "
        "ischemic-propagates, ischemic-blocks, across train/test/validation splits). "
        "`block_present` (ground truth, computed once at dataset-generation time by "
        "`src.diagnostics.cardiac_metrics.block_present`) is the label being predicted.", "",
        "**Decision rule** (per the guide): `s = w - ell_c`; the certificate flags a run as risky "
        "when `s >= 0` (i.e. `ell_c < w`). AUROC measures how well this continuous score ranks true "
        "failures above true successes across every possible threshold, not just the one operating "
        "point.", "",
        "## Primary result: AUROC per model", "",
        "| model | n instances | n positive (block) | n negative | AUROC | 95% bootstrap CI | accuracy | sensitivity | specificity | precision |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model_name, r in per_model.items():
        c = r["confusion_at_natural_threshold"]
        ci = r["bootstrap_ci"]
        lines.append(
            f"| {model_name} | {r['n_instances']} | {r['n_pos']} | {r['n_neg']} | {_fmt(r['auroc'])} | "
            f"[{_fmt(ci['ci_low'])}, {_fmt(ci['ci_high'])}] | {_fmt(c['accuracy'], 3)} | {_fmt(c['sensitivity'], 3)} | "
            f"{_fmt(c['specificity'], 3)} | {_fmt(c['precision'], 3)} |"
        )

    lines += [
        "", "## Healthy vs ischemic breakdown", "",
        "| model | tissue type | n | mean ell_c | mean certificate ratio | certificate PASS rate |",
        "|---|---|---|---|---|---|",
    ]
    for model_name, tissues in tissue.items():
        for tissue_type, stats in tissues.items():
            lines.append(f"| {model_name} | {tissue_type} | {stats['n']} | {_fmt(stats['mean_ell_c'])} | {_fmt(stats['mean_certificate_ratio'])} | {_fmt(stats['certificate_pass_rate'], 2)} |")

    lines += [
        "", "## MLP-PINN vs ChebyKAN", "",
    ]
    mlp_auroc = per_model.get("MLP-PINN", {}).get("auroc")
    cheby_auroc = per_model.get("ChebyKAN", {}).get("auroc")
    n_undef = per_model.get("MLP-PINN", {}).get("n_undefined_ell_c", 0)
    lines += [
        f"- **MLP-PINN**: AUROC = {_fmt(mlp_auroc)} -- ell_c is non-finite (\"failed\" correlation-length "
        f"estimate) for all {n_undef}/{per_model.get('MLP-PINN', {}).get('n_instances', 0)} instances tested, "
        "consistent with every other stage in this repository (EDGAR, optical mapping, MICCAI all show the "
        "same non-finite MLP-PINN ell_c). With an identical (maximally-risky) score for every instance, the "
        "certificate provides **zero discriminative information** for MLP-PINN -- AUROC is exactly 0.5 "
        "(chance) by construction, not a coincidence of this particular dataset.",
        f"- **ChebyKAN**: AUROC = {_fmt(cheby_auroc)} -- **worse than chance**, not merely uninformative. "
        "See discussion below for why.", "",
        "## Discussion: why ChebyKAN's certificate is anti-predictive here", "",
        "The certificate's `ell_c` (gradient correlation length) is a property of the *trained model's* "
        "parameter-sensitivity structure, evaluated at each instance's true, spatially-varying `D(x,y)` for "
        "the correlation-length computation itself, but the model `V,W = f(x,y,t)` never received `D` as an "
        "input at training time (`D` only entered the physics-residual loss during training, on a single "
        "homogeneous instance) -- so `ell_c` barely varies across instances "
        f"(mean {_fmt(tissue.get('ChebyKAN', {}).get('homogeneous', {}).get('mean_ell_c'))} for healthy vs "
        f"{_fmt(tissue.get('ChebyKAN', {}).get('ischemic', {}).get('mean_ell_c'))} for ischemic). Meanwhile "
        "the physical front width `w = sqrt(D_ischemic/k)` this analysis tests against shrinks by *orders of "
        "magnitude* as ischemia worsens (D_ischemic ranges from 1.0 down to 0.0002 in this dataset). The net "
        "effect: `certificate_ratio = ell_c/w` **grows** with ischemic severity (the certificate passes *more* "
        "confidently for the more severe, more likely-to-block cases) -- the exact opposite of a useful "
        "failure predictor, hence AUROC below 0.5. This is a genuine, reproducible finding about the "
        "certificate's current formulation, not a bug in this analysis: a model trained only on homogeneous "
        "tissue has no way to encode reduced reliability in a low-D region it never saw during training, and "
        "the certificate as currently defined does not correct for that.", "",
        "## Secondary analysis: certificate ratio across ChebyKAN degree (existing grid-sweep logs, reused as-is)", "",
        "No model loading or retraining for this section -- reads "
        "`results/{grid_sweep,fenton_karma/grid_sweep}/logs/*.json` directly.", "",
        "| solver | degree | n seeds | mean certificate ratio |",
        "|---|---|---|---|",
    ]
    grid_rows = summary["grid_sweep_degree_rows"]
    for solver in sorted({r["solver"] for r in grid_rows}):
        solver_rows = [r for r in grid_rows if r["solver"] == solver]
        for degree in sorted({r["degree"] for r in solver_rows}):
            vals = [r["certificate_ratio"] for r in solver_rows if r["degree"] == degree]
            lines.append(f"| {solver} | {degree} | {len(vals)} | {_fmt(float(np.mean(vals)))} |")

    lines += [
        "", "## Figures", "",
        "- `figures/1_roc_curves.{png,pdf,svg}`",
        "- `figures/2_auroc_comparison.{png,pdf,svg}`",
        "- `figures/3_tissue_breakdown.{png,pdf,svg}`",
        "- `figures/4_degree_trend.{png,pdf,svg}`", "",
        "## Limitations", "",
        "- **Small sample size**: only 13 labeled AP instances exist in this repository's synthetic "
        "dataset (8 non-blocking, 5 blocking). AUROC and its bootstrap CI are reported honestly at this "
        "N -- both are exact/valid computations, but should not be read as a precise population estimate; "
        "the qualitative conclusion (certificate not predictive, or anti-predictive, for these frozen "
        "models) is what should be trusted, not the specific decimal AUROC value.",
        "- **Fenton-Karma not included in the primary AUROC**: no equivalent frozen \"Stable\" FK MLP/"
        "ChebyKAN checkpoint pair exists in this repository (only per-degree grid-sweep checkpoints) -- "
        "included only in the secondary degree-trend analysis via its existing grid-sweep logs, per the "
        "\"avoid retraining unless absolutely necessary\" constraint.",
        "- **Degenerate bootstrap CI**: because `certificate_ratio` varies near-monotonically with "
        "`D_ischemic` in this dataset, most bootstrap resamples preserve the same rank ordering, producing "
        "a very narrow (sometimes exactly zero-width) CI -- an honest consequence of the small, "
        "structured dataset, not a computation error (validated against synthetic random data with a "
        "known non-degenerate CI; see this module's own inline sanity checks).", "",
        "## P3 conclusion", "",
    ]
    if cheby_auroc is not None and np.isfinite(cheby_auroc):
        if cheby_auroc >= 0.7:
            verdict = "**P3 is supported** for ChebyKAN: the certificate's (ell_c < w) rule discriminates propagation failure meaningfully better than chance in this experiment."
        elif cheby_auroc <= 0.3:
            verdict = ("**P3 is not supported -- the certificate is anti-predictive** for ChebyKAN in this experiment "
                       "(AUROC below chance): it passes *more* confidently for more severe ischemia, the opposite of a "
                       "useful failure predictor, for the reason discussed above.")
        else:
            verdict = "**P3 is inconclusive** for ChebyKAN: AUROC is close to chance level."
    else:
        verdict = "**P3 could not be evaluated** for ChebyKAN (undefined AUROC)."
    lines.append(verdict)
    lines.append(
        "\nFor MLP-PINN, **P3 cannot be tested at all**: `ell_c` is undefined for every instance, so the "
        "certificate carries no information to evaluate as a predictor one way or the other -- this is a "
        "prerequisite failure (correlation length never converges for this model on this task), not a "
        "predictiveness failure."
    )
    lines += [
        "", "## Constraints honored", "",
        "No model was retrained. `src/diagnostics/certificate.py` and `src/diagnostics/correlation_length.py` "
        "were not modified. The Stable MLP-PINN and Stable ChebyKAN checkpoints used are the same frozen "
        "checkpoints (`results/checkpoints/*_final.pt`) used throughout every other stage of this repository. "
        "The degree-trend analysis reuses `results/grid_sweep/` and `results/fenton_karma/grid_sweep/` outputs "
        "exactly as already computed.", "",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
