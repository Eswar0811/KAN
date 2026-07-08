"""Stage 9, Parts 6-7: Aliev-Panfilov vs. Fenton-Karma comparative analysis.

Reads the already-computed Stage 8.8 Aliev-Panfilov results
(results/grid_sweep/logs/degree{12,48}_seed*.json) and the Stage 9
Fenton-Karma results this stage produced
(results/fenton_karma/grid_sweep/logs/degree{12,48}_seed*.json), builds
side-by-side comparison tables/figures, and *automatically* answers the four
Stage 9 scientific questions from the actual numbers -- no hand-picked
verdicts:

    1. Does degree 12 remain optimal (lower relative L2 than degree 48)?
    2. Does the correlation-length trend remain (ell_c decreases with degree)?
    3. Does the certificate still under-discriminate (pass for both a good
       and a visibly worse model)?
    4. Are the conclusions model-independent (do 1-3 agree between models)?

Writes results/fenton_karma/comparison_tables/, comparison_figures/, and
report.md.

Usage:
    python scripts/run_comparative_analysis_fk.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

AP_LOG_DIR = REPO_ROOT / "results" / "grid_sweep" / "logs"
FK_LOG_DIR = REPO_ROOT / "results" / "fenton_karma" / "grid_sweep" / "logs"
OUT_ROOT = REPO_ROOT / "results" / "fenton_karma"
TABLES_DIR = OUT_ROOT / "comparison_tables"
FIGURES_DIR = OUT_ROOT / "comparison_figures"
for d in (TABLES_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

METRICS = [
    ("rel_l2_V", "Relative L2", "{:.4f}"),
    ("block_iou", "Block IoU", "{:.4f}"),
    ("false_block_rate", "False Block Rate", "{:.4f}"),
    ("ell_c", "ell_c", "{:.4f}"),
    ("certificate_ratio", "Certificate ratio (ell_c / w)", "{:.4f}"),
    ("certificate_pass", "Certificate pass rate", "{:.2f}"),
    ("runtime_s", "Runtime (s)", "{:.2f}"),
]


def load_degree(log_dir: Path, degree: int) -> dict:
    """Aggregate every degree{degree}_seed*.json in log_dir into mean/std per
    metric. Returns {} if no logs exist for this degree (e.g. FK not yet run).
    """
    files = sorted(log_dir.glob(f"degree{degree}_seed*.json"))
    if not files:
        return {}
    rows = [json.loads(f.read_text()) for f in files]
    rows = [r for r in rows if not r.get("diverged", False)]
    if not rows:
        return {"n_seeds": 0}

    out = {"n_seeds": len(rows)}
    for key, _, _ in METRICS:
        vals = np.array([r.get(key, np.nan) for r in rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[key] = float(vals.mean()) if len(vals) else float("nan")
        out[f"{key}_std"] = float(vals.std()) if len(vals) else float("nan")
    return out


def build_comparison() -> dict:
    data = {}
    for model_name, log_dir in [("aliev_panfilov", AP_LOG_DIR), ("fenton_karma", FK_LOG_DIR)]:
        data[model_name] = {d: load_degree(log_dir, d) for d in (12, 48)}
    return data


def write_tables(data: dict) -> None:
    for degree in (12, 48):
        lines = [f"# Degree {degree} comparison: Aliev-Panfilov vs. Fenton-Karma\n\n", "| Metric | Aliev-Panfilov | Fenton-Karma |\n", "|---|---|---|\n"]
        for key, label, fmt in METRICS:
            ap = data["aliev_panfilov"][degree]
            fk = data["fenton_karma"][degree]
            ap_str = f"{fmt.format(ap[key])} +/- {fmt.format(ap[f'{key}_std'])} (n={ap.get('n_seeds', 0)})" if ap else "N/A"
            fk_str = f"{fmt.format(fk[key])} +/- {fmt.format(fk[f'{key}_std'])} (n={fk.get('n_seeds', 0)})" if fk else "N/A"
            lines.append(f"| {label} | {ap_str} | {fk_str} |\n")
        (TABLES_DIR / f"degree{degree}_comparison.md").write_text("".join(lines))

    # Single combined CSV, one row per (model, degree).
    csv_lines = ["model,degree,n_seeds," + ",".join(k for k, _, _ in METRICS) + "," + ",".join(f"{k}_std" for k, _, _ in METRICS) + "\n"]
    for model_name in ("aliev_panfilov", "fenton_karma"):
        for degree in (12, 48):
            e = data[model_name][degree]
            if not e:
                continue
            row = [model_name, str(degree), str(e.get("n_seeds", 0))]
            row += [f"{e.get(k, float('nan')):.6f}" for k, _, _ in METRICS]
            row += [f"{e.get(f'{k}_std', float('nan')):.6f}" for k, _, _ in METRICS]
            csv_lines.append(",".join(row) + "\n")
    (TABLES_DIR / "full_comparison.csv").write_text("".join(csv_lines))
    print(f"Wrote comparison tables -> {TABLES_DIR}")


def make_figures(data: dict) -> None:
    for key, label, _ in METRICS:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        x = np.arange(2)
        width = 0.35
        for offset, model_name, color in [(-1, "aliev_panfilov", "tab:blue"), (1, "fenton_karma", "tab:orange")]:
            means = [data[model_name][d].get(key, np.nan) if data[model_name][d] else np.nan for d in (12, 48)]
            stds = [data[model_name][d].get(f"{key}_std", 0.0) if data[model_name][d] else 0.0 for d in (12, 48)]
            ax.bar(x + offset * width / 2, means, width, yerr=stds, capsize=3, label=model_name.replace("_", "-"), color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(["degree=12", "degree=48"])
        ax.set_ylabel(label)
        ax.set_title(f"{label}: Aliev-Panfilov vs. Fenton-Karma")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"compare_{key}.png", dpi=150)
        plt.close(fig)
    print(f"Wrote comparison figures -> {FIGURES_DIR}")


def automated_conclusions(data: dict) -> dict:
    conclusions = {}

    def rel_l2(model, degree):
        e = data[model][degree]
        return e.get("rel_l2_V", float("nan")) if e else float("nan")

    def ell_c(model, degree):
        e = data[model][degree]
        return e.get("ell_c", float("nan")) if e else float("nan")

    def cert_pass(model, degree):
        e = data[model][degree]
        return e.get("certificate_pass", float("nan")) if e else float("nan")

    def block_iou(model, degree):
        e = data[model][degree]
        return e.get("block_iou", float("nan")) if e else float("nan")

    per_model = {}
    for model in ("aliev_panfilov", "fenton_karma"):
        l2_12, l2_48 = rel_l2(model, 12), rel_l2(model, 48)
        ec_12, ec_48 = ell_c(model, 12), ell_c(model, 48)
        cp_12, cp_48 = cert_pass(model, 12), cert_pass(model, 48)
        iou_12, iou_48 = block_iou(model, 12), block_iou(model, 48)

        degree_12_optimal = bool(np.isfinite(l2_12) and np.isfinite(l2_48) and l2_12 < l2_48)
        ell_c_trend_holds = bool(np.isfinite(ec_12) and np.isfinite(ec_48) and ec_12 > ec_48)
        # "Under-discriminates": certificate passes for both models even though
        # degree=48 is visibly worse by accuracy (lower block IoU / higher L2).
        degree48_visibly_worse = bool(np.isfinite(l2_12) and np.isfinite(l2_48) and l2_48 > l2_12) or bool(np.isfinite(iou_12) and np.isfinite(iou_48) and iou_48 < iou_12)
        certificate_underdiscriminates = bool(cp_12 == 1.0 and cp_48 == 1.0 and degree48_visibly_worse)

        per_model[model] = {
            "rel_l2_V_degree12": l2_12,
            "rel_l2_V_degree48": l2_48,
            "degree_12_optimal": degree_12_optimal,
            "ell_c_degree12": ec_12,
            "ell_c_degree48": ec_48,
            "ell_c_decreases_with_degree": ell_c_trend_holds,
            "certificate_pass_rate_degree12": cp_12,
            "certificate_pass_rate_degree48": cp_48,
            "block_iou_degree12": iou_12,
            "block_iou_degree48": iou_48,
            "degree48_visibly_worse_by_accuracy": degree48_visibly_worse,
            "certificate_underdiscriminates": certificate_underdiscriminates,
        }

    conclusions["per_model"] = per_model

    ap, fk = per_model["aliev_panfilov"], per_model["fenton_karma"]
    have_both = bool(data["fenton_karma"][12] and data["fenton_karma"][48] and data["aliev_panfilov"][12] and data["aliev_panfilov"][48])

    conclusions["Q1_degree_12_remains_optimal"] = {
        "verdict": (ap["degree_12_optimal"] and fk["degree_12_optimal"]) if have_both else None,
        "aliev_panfilov": ap["degree_12_optimal"],
        "fenton_karma": fk["degree_12_optimal"] if have_both else None,
    }
    conclusions["Q2_correlation_length_trend_remains"] = {
        "verdict": (ap["ell_c_decreases_with_degree"] and fk["ell_c_decreases_with_degree"]) if have_both else None,
        "aliev_panfilov": ap["ell_c_decreases_with_degree"],
        "fenton_karma": fk["ell_c_decreases_with_degree"] if have_both else None,
    }
    conclusions["Q3_certificate_still_underdiscriminates"] = {
        "verdict": (ap["certificate_underdiscriminates"] and fk["certificate_underdiscriminates"]) if have_both else None,
        "aliev_panfilov": ap["certificate_underdiscriminates"],
        "fenton_karma": fk["certificate_underdiscriminates"] if have_both else None,
    }
    q1, q2, q3 = (
        conclusions["Q1_degree_12_remains_optimal"]["verdict"],
        conclusions["Q2_correlation_length_trend_remains"]["verdict"],
        conclusions["Q3_certificate_still_underdiscriminates"]["verdict"],
    )
    conclusions["Q4_conclusions_are_model_independent"] = {
        "verdict": bool(q1 and q2 and q3) if have_both else None,
        "reason": "all three of Q1-Q3 hold for both models" if have_both and q1 and q2 and q3 else (
            "not yet evaluable -- Fenton-Karma results missing" if not have_both else "at least one of Q1-Q3 did not replicate for Fenton-Karma"
        ),
    }
    return conclusions


def write_report(data: dict, conclusions: dict) -> None:
    lines = ["# Stage 9: Fenton-Karma Generalization Study -- Comparative Report\n\n"]
    lines.append(
        "Compares the Stage 8.8 Aliev-Panfilov results against this stage's Fenton-Karma "
        "results, computed with the identical CLM-KAN architecture, optimizer, loss "
        "structure, training schedule, and FD solver discretization/boundary condition -- "
        "only the reaction-diffusion PDE itself differs.\n\n"
    )

    lines.append("## Part 6: Comparison tables\n\n")
    for degree in (12, 48):
        lines.append(f"### Degree {degree}\n\n")
        lines.append("| Metric | Aliev-Panfilov | Fenton-Karma |\n|---|---|---|\n")
        for key, label, fmt in METRICS:
            ap = data["aliev_panfilov"][degree]
            fk = data["fenton_karma"][degree]
            ap_str = f"{fmt.format(ap[key])} +/- {fmt.format(ap[f'{key}_std'])} (n={ap.get('n_seeds', 0)})" if ap else "N/A"
            fk_str = f"{fmt.format(fk[key])} +/- {fmt.format(fk[f'{key}_std'])} (n={fk.get('n_seeds', 0)})" if fk else "N/A"
            lines.append(f"| {label} | {ap_str} | {fk_str} |\n")
        lines.append("\n")
    lines.append("Full machine-readable comparison: `results/fenton_karma/comparison_tables/full_comparison.csv`\n\n")
    lines.append("Figures: `results/fenton_karma/comparison_figures/compare_<metric>.png`\n\n")

    lines.append("## Part 7: Scientific conclusions (automatically determined from the numbers above)\n\n")

    def fmt_verdict(v):
        return {"True": "YES", "False": "NO", "None": "NOT YET EVALUABLE"}[str(v)]

    q1 = conclusions["Q1_degree_12_remains_optimal"]
    lines.append(f"### Does degree 12 remain optimal?\n\n**{fmt_verdict(q1['verdict'])}**\n\n")
    lines.append(f"- Aliev-Panfilov: degree=12 optimal = {q1['aliev_panfilov']}\n")
    lines.append(f"- Fenton-Karma: degree=12 optimal = {q1['fenton_karma']}\n\n")

    q2 = conclusions["Q2_correlation_length_trend_remains"]
    lines.append(f"### Does the correlation-length trend remain (ell_c decreases with degree)?\n\n**{fmt_verdict(q2['verdict'])}**\n\n")
    lines.append(f"- Aliev-Panfilov: ell_c decreases with degree = {q2['aliev_panfilov']}\n")
    lines.append(f"- Fenton-Karma: ell_c decreases with degree = {q2['fenton_karma']}\n\n")

    q3 = conclusions["Q3_certificate_still_underdiscriminates"]
    lines.append(f"### Does the certificate still under-discriminate?\n\n**{fmt_verdict(q3['verdict'])}**\n\n")
    lines.append(f"- Aliev-Panfilov: certificate under-discriminates = {q3['aliev_panfilov']}\n")
    lines.append(f"- Fenton-Karma: certificate under-discriminates = {q3['fenton_karma']}\n\n")

    q4 = conclusions["Q4_conclusions_are_model_independent"]
    lines.append(f"### Are the conclusions model-independent?\n\n**{fmt_verdict(q4['verdict'])}**\n\n{q4['reason']}\n\n")

    lines.append("## Per-model detail\n\n```json\n" + json.dumps(conclusions["per_model"], indent=2) + "\n```\n")

    (OUT_ROOT / "report.md").write_text("".join(lines))
    print(f"Wrote report -> {OUT_ROOT / 'report.md'}")


def main() -> None:
    data = build_comparison()
    write_tables(data)
    make_figures(data)
    conclusions = automated_conclusions(data)
    with open(OUT_ROOT / "conclusions.json", "w") as f:
        json.dump(conclusions, f, indent=2, default=str)
    write_report(data, conclusions)


if __name__ == "__main__":
    main()
