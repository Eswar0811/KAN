"""Task 12: the one genuinely new analysis in Stage 10D -- compare Stage
10B's Sham 2Hz evaluation against Stage 10D's Sham 4Hz evaluation.

Reads the already-computed `summary.json`/`metrics.csv` from both
evaluation runs (`results/optical_mapping/evaluation_stable/` and
`results/optical_mapping/4Hz/evaluation_stable/`, both produced by the
unmodified `scripts/run_optical_evaluation.py`) plus the per-recording
`peak_rss_mb`/`processing_time_s` each frequency's preprocessing stage wrote
to `data/processed/optical_mapping/sham/<freq>/*/metadata.json` -- computes
nothing new about either model or the certificate itself (that machinery is
never touched), only aggregates numbers both stages already produced.

Usage:
    python scripts/compare_optical_2hz_vs_4hz.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

EVAL_2HZ_DIR = REPO_ROOT / "results" / "optical_mapping" / "evaluation_stable"
EVAL_4HZ_DIR = REPO_ROOT / "results" / "optical_mapping" / "4Hz" / "evaluation_stable"
PROCESSED_2HZ_DIR = REPO_ROOT / "data" / "processed" / "optical_mapping" / "sham" / "2Hz"
PROCESSED_4HZ_DIR = REPO_ROOT / "data" / "processed" / "optical_mapping" / "sham" / "4Hz"
OUT_DIR = REPO_ROOT / "results" / "optical_mapping" / "comparison_2Hz_vs_4Hz"

COMPARISON_METRICS = [
    ("voltage_relative_l2", "Voltage relative L2"),
    ("voltage_rmse", "Voltage RMSE"),
    ("activation_mae", "Activation error (MAE, s)"),
    ("cv_mean_error", "Mean CV error"),
    ("ell_c", "Correlation length (ell_c)"),
    ("certificate_ratio", "Certificate ratio (ell_c / w)"),
    ("processing_time_s", "Evaluation runtime per recording (s)"),
]


def load_summary(eval_dir: Path) -> dict:
    return json.loads((eval_dir / "summary.json").read_text())


def load_rows(eval_dir: Path) -> list[dict]:
    with open(eval_dir / "metrics.csv", newline="") as f:
        return list(csv.DictReader(f))


def preprocessing_memory_runtime(processed_dir: Path) -> tuple[float, float]:
    """Mean peak_rss_mb / processing_time_s across every recording's
    Stage-10A/10D preprocessing metadata.json -- this is pipeline
    (preprocessing) resource usage, not per-model inference cost (the
    evaluation stage doesn't track memory per model), and is labeled as such
    in the report.
    """
    rss, times = [], []
    for meta_path in sorted(processed_dir.glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text())
        if "peak_rss_mb" in meta:
            rss.append(meta["peak_rss_mb"])
        if "processing_time_s" in meta:
            times.append(meta["processing_time_s"])
    return (float(np.mean(rss)) if rss else float("nan"), float(np.mean(times)) if times else float("nan"))


def certificate_pass_rate(rows: list[dict], model_name: str) -> float:
    model_rows = [r for r in rows if r["model_name"] == model_name]
    if not model_rows:
        return float("nan")
    return float(np.mean([r["certificate_pass"] == "True" for r in model_rows]))


def build_comparison_table(summary_2hz: dict, summary_4hz: dict, rows_2hz: list[dict], rows_4hz: list[dict]) -> list[dict]:
    models = sorted({m["name"] for m in summary_2hz["models"]} | {m["name"] for m in summary_4hz["models"]})
    table: list[dict] = []

    for model in models:
        agg_2hz = summary_2hz["aggregates"].get(model, {})
        agg_4hz = summary_4hz["aggregates"].get(model, {})
        for key, label in COMPARISON_METRICS:
            mean_2hz = agg_2hz.get(key, {}).get("mean")
            mean_4hz = agg_4hz.get(key, {}).get("mean")
            delta = (mean_4hz - mean_2hz) if (mean_2hz is not None and mean_4hz is not None) else None
            pct_change = (100.0 * delta / abs(mean_2hz)) if (delta is not None and mean_2hz not in (None, 0)) else None
            table.append({
                "model": model, "metric": key, "label": label,
                "mean_2hz": mean_2hz, "mean_4hz": mean_4hz, "delta_4hz_minus_2hz": delta, "pct_change": pct_change,
            })

        table.append({
            "model": model, "metric": "certificate_pass_rate", "label": "Certificate PASS rate (fraction of recordings)",
            "mean_2hz": certificate_pass_rate(rows_2hz, model), "mean_4hz": certificate_pass_rate(rows_4hz, model),
            "delta_4hz_minus_2hz": None, "pct_change": None,
        })

    return table


def write_comparison_csv(table: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "metric", "label", "mean_2hz", "mean_4hz", "delta_4hz_minus_2hz", "pct_change"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table)


def _fmt(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{nd}f}"


def write_comparison_report(
    table: list[dict], summary_2hz: dict, summary_4hz: dict,
    mem_2hz: float, mem_4hz: float, runtime_2hz: float, runtime_4hz: float, path: Path,
) -> None:
    models = sorted({row["model"] for row in table})
    lines = [
        "# Optical Mapping -- Sham 2Hz vs 4Hz Comparison", "",
        "The only genuinely new analysis in Stage 10D: both evaluations below were produced by the "
        "same, unmodified `scripts/run_optical_evaluation.py` against the same two checkpoints "
        "(Stable MLP-PINN, Stable ChebyKAN) -- this script only compares numbers that already exist.",
        "", f"- Sham 2Hz: {summary_2hz['n_recordings']} recordings, total evaluation time {summary_2hz['total_time_s']:.1f}s",
        f"- Sham 4Hz: {summary_4hz['n_recordings']} recordings, total evaluation time {summary_4hz['total_time_s']:.1f}s", "",
        "## Comparison table", "",
        "| model | metric | 2Hz mean | 4Hz mean | delta (4Hz - 2Hz) | % change |",
        "|---|---|---|---|---|---|",
    ]
    for row in table:
        lines.append(
            f"| {row['model']} | {row['label']} | {_fmt(row['mean_2hz'])} | {_fmt(row['mean_4hz'])} | "
            f"{_fmt(row['delta_4hz_minus_2hz'])} | {_fmt(row['pct_change'], 1)}% |"
        )

    lines += [
        "", "## Preprocessing pipeline resource usage (not per-model -- shared across both models' inference)", "",
        f"- Mean peak RSS: {mem_2hz:.0f} MB (2Hz) vs {mem_4hz:.0f} MB (4Hz)",
        f"- Mean preprocessing time per recording: {runtime_2hz:.1f}s (2Hz) vs {runtime_4hz:.1f}s (4Hz)", "",
        "## Discussion", "",
        "### Effect of pacing frequency", "",
        "4Hz pacing halves the inter-beat interval relative to 2Hz, compressing the same "
        "`N_EVAL_FRAMES=40`-sample evaluation window into a shorter physical duration per beat and "
        "raising the true propagation-front density per unit time. Both models see a shorter, "
        "denser signal window; any accuracy delta between the two frequencies for the *same* model "
        "reflects this compressed dynamic range, not a change in either model's parameters (neither "
        "was retrained) or in the preprocessing methodology (identical settings, see "
        "`configs/optical_mapping_4hz.yaml`).", "",
        "### Robustness of CLM-KAN across pacing frequency", "",
    ]

    for model in models:
        rel_l2_rows = [r for r in table if r["model"] == model and r["metric"] == "voltage_relative_l2"]
        if rel_l2_rows and rel_l2_rows[0]["mean_2hz"] is not None and rel_l2_rows[0]["mean_4hz"] is not None:
            r = rel_l2_rows[0]
            direction = "worsened" if r["delta_4hz_minus_2hz"] > 0 else "improved"
            lines.append(f"- **{model}**: voltage relative L2 {direction} from {_fmt(r['mean_2hz'])} (2Hz) to {_fmt(r['mean_4hz'])} (4Hz) ({_fmt(r['pct_change'], 1)}%).")
    lines.append(
        "\nNeither model was retrained or retuned for 4Hz -- any degradation reflects the trained "
        "checkpoints' domain-transfer limits (both were trained on a single synthetic Aliev-Panfilov "
        "instance, per Stage 3/10C), consistent with the transfer-robustness framing already used "
        "throughout the Stage 10B/11 reports, not a new finding specific to this stage."
    )

    lines += ["", "### Certificate consistency", ""]
    for model in models:
        cert_rows = [r for r in table if r["model"] == model and r["metric"] == "certificate_pass_rate"]
        if cert_rows:
            r = cert_rows[0]
            lines.append(f"- **{model}**: certificate PASS rate {_fmt(r['mean_2hz'], 2)} (2Hz) vs {_fmt(r['mean_4hz'], 2)} (4Hz).")
    lines.append(
        "\nThe certificate rule (`ell_c >= w = sqrt(D/k)`, `src/diagnostics/certificate.py`, unmodified) "
        "is evaluated against each model's own *trained* D/k, independent of which real recording "
        "supplies the collocation-point geometry -- a consistent PASS/FAIL verdict per model across "
        "both frequencies indicates the certificate's decision is driven by the model's parameter-"
        "gradient structure, not by which pacing-frequency dataset happens to be probed."
    )

    lines += [
        "", "## Constraints honored", "",
        "This comparison only aggregates outputs `scripts/run_optical_evaluation.py` already produced "
        "for each frequency independently -- no solver, model, training, gradient-correlation, or "
        "certificate code was touched or rerun to produce it.", "",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    if not (EVAL_2HZ_DIR / "summary.json").exists():
        print(f"ERROR: {EVAL_2HZ_DIR}/summary.json not found -- run scripts/run_optical_evaluation.py first.", file=sys.stderr)
        return 1
    if not (EVAL_4HZ_DIR / "summary.json").exists():
        print(f"ERROR: {EVAL_4HZ_DIR}/summary.json not found -- run "
              f"scripts/run_optical_evaluation.py --config configs/optical_evaluation_stable_4hz.yaml first.", file=sys.stderr)
        return 1

    summary_2hz, summary_4hz = load_summary(EVAL_2HZ_DIR), load_summary(EVAL_4HZ_DIR)
    rows_2hz, rows_4hz = load_rows(EVAL_2HZ_DIR), load_rows(EVAL_4HZ_DIR)

    table = build_comparison_table(summary_2hz, summary_4hz, rows_2hz, rows_4hz)
    mem_2hz, runtime_2hz = preprocessing_memory_runtime(PROCESSED_2HZ_DIR)
    mem_4hz, runtime_4hz = preprocessing_memory_runtime(PROCESSED_4HZ_DIR)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_comparison_csv(table, OUT_DIR / "comparison_table.csv")
    write_comparison_report(table, summary_2hz, summary_4hz, mem_2hz, mem_4hz, runtime_2hz, runtime_4hz, OUT_DIR / "comparison_report.md")

    print(f"Wrote {OUT_DIR / 'comparison_table.csv'}")
    print(f"Wrote {OUT_DIR / 'comparison_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
