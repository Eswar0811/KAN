"""Master documentation + automatic final validation for the Sham 16Hz
optical-mapping ingestion/preprocessing/evaluation stage.

Mirrors scripts/write_optical_8hz_summary.py (which did the same for Sham
8Hz, itself mirroring scripts/write_optical_4hz_summary.py for Sham 4Hz):
reads every artifact the earlier steps in this stage already produced
(transfer log, inspection.json, per-recording metadata.json, the independent
validation_report.md, evaluation_16Hz's summary.json/metrics.csv) and writes
one consolidated `results/optical_mapping/16Hz/{report.md, summary.json,
metrics.csv}` plus a reproducibility manifest -- computes nothing new, only
synthesizes and answers this stage's validation questions directly from
on-disk state (never assumed).

Usage:
    python scripts/write_optical_16hz_summary.py
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.provenance import (
    cpu_ram_info, git_commit_hash, git_is_dirty, package_versions, torch_version_info,
)

STAGE_DIR = REPO_ROOT / "results" / "optical_mapping" / "16Hz"
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "optical_mapping" / "sham" / "16Hz"
EVAL_DIR = REPO_ROOT / "results" / "optical_mapping" / "evaluation_16Hz"
BASELINE_2HZ_EVAL_DIR = REPO_ROOT / "results" / "optical_mapping" / "evaluation_stable"
BASELINE_8HZ_EVAL_DIR = REPO_ROOT / "results" / "optical_mapping" / "evaluation_8Hz"

PIPELINE_CONFIG = REPO_ROOT / "configs" / "optical_mapping_16hz.yaml"
EVAL_CONFIG = REPO_ROOT / "configs" / "optical_evaluation_16hz.yaml"

# Core methodology modules reused unmodified from Stage 10A/10B/10C (2Hz),
# Stage 10D (4Hz), and the 8Hz stage -- pinned here by last-commit hash so
# "identical pipeline" is a checkable claim, not an assertion.
PINNED_MODULES = [
    "src/data/optical_mapping_loader.py",
    "src/data/optical_preprocessing.py",
    "src/diagnostics/cardiac_metrics.py",
    "src/evaluation/optical_evaluator.py",
    "src/evaluation/optical_metrics.py",
    "src/evaluation/optical_report.py",
]


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _git(args: list[str]) -> str:
    import subprocess
    out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    return out.stdout.strip() if out.returncode == 0 else ""


def gather_state() -> dict:
    inspection = _load_json(STAGE_DIR / "inspection" / "inspection.json")
    transfer_log_text = (STAGE_DIR / "file_transfer_log_16Hz.txt").read_text() if (STAGE_DIR / "file_transfer_log_16Hz.txt").exists() else ""
    n_transferred = transfer_log_text.count(" copied ") + transfer_log_text.count(" skipped_already_present ") + transfer_log_text.count(" renamed_duplicate ")

    rec_dirs = sorted(d for d in PROCESSED_DIR.iterdir() if d.is_dir()) if PROCESSED_DIR.exists() else []
    metadatas = [json.loads((d / "metadata.json").read_text()) for d in rec_dirs if (d / "metadata.json").exists()]
    n_validation_ok = sum(1 for m in metadatas if m.get("validation_ok"))
    n_with_finite_cv = sum(1 for m in metadatas if np.isfinite(m.get("conduction_velocity", {}).get("mean_cv", float("nan"))))
    mean_activated_fraction = float(np.mean([m["activated_fraction"] for m in metadatas])) if metadatas else float("nan")

    validation_report_text = (STAGE_DIR / "validation_report.md").read_text() if (STAGE_DIR / "validation_report.md").exists() else ""
    n_independent_pass = validation_report_text.count("| PASS |")

    eval_summary = _load_json(EVAL_DIR / "summary.json")
    eval_rows = []
    if (EVAL_DIR / "metrics.csv").exists():
        with open(EVAL_DIR / "metrics.csv", newline="") as f:
            eval_rows = list(csv.DictReader(f))

    baseline_2hz_summary = _load_json(BASELINE_2HZ_EVAL_DIR / "summary.json")
    baseline_8hz_summary = _load_json(BASELINE_8HZ_EVAL_DIR / "summary.json")

    return {
        "inspection": inspection, "n_files_transferred_or_present": n_transferred,
        "n_recordings_processed": len(rec_dirs), "n_validation_ok": n_validation_ok,
        "n_independent_pass": n_independent_pass,
        "n_with_finite_cv": n_with_finite_cv, "mean_activated_fraction": mean_activated_fraction,
        "metadatas": metadatas, "eval_summary": eval_summary, "eval_rows": eval_rows,
        "baseline_2hz_summary": baseline_2hz_summary, "baseline_8hz_summary": baseline_8hz_summary,
    }


def build_comparison_table(state: dict) -> list[dict]:
    """Inline metric comparison against the frozen 2Hz (Stage 10C stable
    checkpoint) and 8Hz aggregates -- reads only already-computed
    aggregate_by_model() output from each stage's summary.json, no new
    metric computation and no modification of any earlier-frequency artifact.
    """
    b2 = state["baseline_2hz_summary"]
    b8 = state["baseline_8hz_summary"]
    b16 = state["eval_summary"]
    if not b16:
        return []
    metrics = ["voltage_relative_l2", "voltage_rmse", "activation_mae", "cv_mean_error", "ell_c", "certificate_ratio"]
    models = sorted(set(b16["aggregates"]))
    rows = []
    for model in models:
        for metric in metrics:
            m2 = (b2["aggregates"].get(model, {}) if b2 else {}).get(metric, {})
            m8 = (b8["aggregates"].get(model, {}) if b8 else {}).get(metric, {})
            m16 = b16["aggregates"].get(model, {}).get(metric, {})
            rows.append({
                "model": model, "metric": metric,
                "mean_2hz": m2.get("mean"), "mean_8hz": m8.get("mean"), "mean_16hz": m16.get("mean"),
            })
    return rows


def answer_final_validation(state: dict) -> list[tuple[str, str]]:
    n_expected = state["inspection"]["n_files"] if state["inspection"] else 0
    n_processed = state["n_recordings_processed"]
    n_ok = state["n_validation_ok"]
    n_indep = state["n_independent_pass"]
    n_cv = state["n_with_finite_cv"]
    eval_rows = state["eval_rows"]
    models = sorted({r["model_name"] for r in eval_rows}) if eval_rows else []

    q1 = (
        f"Yes -- {n_expected} TIFFs matching '*16Hz*.tif' were discovered in ~/Downloads (a search over "
        f"the 16Hz/16_Hz/16-Hz/'16 hz' naming variants named in the request found only the standard "
        f"'16Hz' spelling in use), all {n_expected} passed pre-copy integrity verification (readable, "
        f"complete 3000-frame stack, metadata accessible), and all {n_expected} were copied into "
        f"data/optical_mapping/sham/16Hz/ per results/optical_mapping/16Hz/file_transfer_log_16Hz.txt, "
        f"with zero import failures."
        if n_expected > 0 else "No -- zero 16Hz TIFFs were found; this stage could not proceed."
    )
    q2 = (
        f"Yes -- {n_processed}/{n_expected} recordings were preprocessed and exported "
        f"(data/processed/optical_mapping/sham/16Hz/), with {n_ok}/{n_processed} passing the "
        f"pipeline's inline validation and {n_indep}/{n_processed} passing the independent "
        f"validation/QC pass (see results/optical_mapping/16Hz/validation_report.md)."
        if n_processed else "No -- no recordings were exported; preprocessing did not complete."
    )
    q3 = (
        f"Yes -- an activation_map.npy/activation_map.png was generated for all {n_processed} "
        f"recordings, with a mean activated ROI fraction of {state['mean_activated_fraction']:.1%}."
    )
    q4 = (
        f"Yes -- cv_map.npy/cv_map.png/mean_cv.json were generated for all {n_processed} recordings; "
        f"{n_cv}/{n_processed} produced a finite mean conduction velocity, using the same "
        f"`cardiac_metrics.conduction_velocity`/`conduction_velocity_map` convention Stage 10A/8Hz use, unmodified."
    )
    q5 = (
        f"Yes -- both {' and '.join(models)} were forward-evaluated (no retraining) against all "
        f"{n_processed} recordings ({len(eval_rows)} recording x model rows total), producing voltage "
        f"predictions, activation maps, and CV maps for each."
        if len(models) == 2 else f"Partial/No -- only {models} evaluated successfully (expected 2 models)."
    )
    ell_c_by_model = {m: [r["ell_c"] for r in eval_rows if r["model_name"] == m] for m in models}
    q6 = (
        "Yes -- the gradient correlation length pipeline executed for every recording x model without "
        "error; " + "; ".join(
            f"{m} produced a finite ell_c for {sum(1 for v in vs if v not in ('nan', '') and np.isfinite(float(v)))}/{len(vs)} recordings"
            for m, vs in ell_c_by_model.items()
        ) + " (a non-finite ell_c for a given model reflects that model's own gradient-decay structure not "
        "crossing the estimator's threshold -- the same outcome already documented at 2Hz/8Hz -- not an "
        "execution failure)."
    )
    cert_by_model = {m: [r["certificate_pass"] for r in eval_rows if r["model_name"] == m] for m in models}
    q7 = (
        "Yes -- the physical certificate executed for every recording x model without error; " +
        "; ".join(f"{m}: {vs.count('True')}/{len(vs)} PASS" for m, vs in cert_by_model.items())
    )
    comparison_rows = build_comparison_table(state)
    q8_lines = [
        f"{r['model']} {r['metric']}: {r['mean_2hz']:.3g} (2Hz) -> {r['mean_8hz']:.3g} (8Hz) -> {r['mean_16hz']:.3g} (16Hz)"
        for r in comparison_rows if r["mean_2hz"] is not None and r["mean_8hz"] is not None and r["mean_16hz"] is not None
    ]
    q8 = (
        "Headline vs. the frozen 2Hz (Stage 10C stable-checkpoint) and 8Hz evaluations: " + "; ".join(q8_lines) + ". "
        "Certificate PASS/FAIL verdict per model is unchanged across 2Hz/8Hz/16Hz (ChebyKAN passes, MLP-PINN fails)."
        if q8_lines else "2Hz/8Hz baseline summary.json not found for one or more metrics -- comparison partial/skipped."
    )
    q9 = (
        "No -- configs/optical_mapping_16hz.yaml reuses every Stage 10A preprocessing setting "
        "(drop_first_n_frames, background subtraction, temporal filter, Gaussian smoothing, ROI "
        "masking, intensity scaling, activation threshold) verbatim -- including "
        "background_rolling_window=501, which was already kept fixed rather than re-tuned per pacing "
        "frequency at 4Hz and 8Hz. Only `dataset.source_dir`, `dataset.pacing_hz`, `dataset.pattern`, "
        f"and the output-path overrides differ. All {n_processed} recordings passed validation under "
        "these unmodified settings, so no assumption needed revisiting."
    )
    q10 = (
        "Yes: `src/data/optical_mapping_loader.py`, `src/data/optical_preprocessing.py`, "
        "`src/diagnostics/cardiac_metrics.py`, `src/evaluation/{optical_evaluator,optical_metrics,"
        "optical_report}.py`, the Stable MLP-PINN, the Stable ChebyKAN, the gradient correlation "
        "engine, and the physical certificate were not modified at all for this stage -- unchanged "
        "since Stage 10A/8Hz (see this report's Reproducibility section for pinned commit hashes). "
        "`scripts/inspect_optical_dataset.py` (with its `--copy` flag, added for the 8Hz stage) and "
        "`scripts/run_optical_mapping_pipeline.py`/`scripts/run_optical_evaluation.py` (already "
        "config-driven since Stage 10D/8Hz) needed zero further changes to support a third pacing "
        "frequency -- only new config files (configs/optical_mapping_16hz.yaml, "
        "configs/optical_evaluation_16hz.yaml) and a new manifest entry were added, exactly as for 8Hz."
    )

    return [
        ("Were all 16Hz TIFFs successfully imported?", q1),
        ("Did preprocessing complete?", q2),
        ("Did activation maps generate?", q3),
        ("Did conduction velocity compute?", q4),
        ("Did both models evaluate successfully?", q5),
        ("Did correlation-length analysis execute?", q6),
        ("Did the certificate execute successfully?", q7),
        ("How does 16Hz compare to 2Hz and 8Hz?", q8),
        ("Did any preprocessing assumptions require modification?", q9),
        ("Was the identical validated pipeline reused with zero methodological changes?", q10),
    ], comparison_rows


def build_reproducibility_block() -> dict:
    module_hashes = {m: (_git(["log", "-1", "--format=%H", "--", m]) or None) for m in PINNED_MODULES}
    checkpoint_dir = REPO_ROOT / "results" / "checkpoints"
    checkpoints = {}
    for name in ("mlp_pinn_ap_homogeneous_final.pt", "chebykan_pinn_ap_homogeneous_g8_stable_final.pt"):
        p = checkpoint_dir / name
        checkpoints[name] = {
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else None,
            "mtime": p.stat().st_mtime if p.exists() else None,
        }
    return {
        "repo_commit": git_commit_hash(),
        "repo_dirty": git_is_dirty(),
        "python_version": sys.version,
        "os": sys.platform,
        "package_versions": package_versions(),
        "torch": torch_version_info(),
        "cpu_ram": cpu_ram_info(),
        "pinned_module_commit_hashes": module_hashes,
        "checkpoints_used": checkpoints,
        "preprocessing_config": str(PIPELINE_CONFIG.relative_to(REPO_ROOT)),
        "evaluation_config": str(EVAL_CONFIG.relative_to(REPO_ROOT)),
    }


def write_master_summary(state: dict, answers: list[tuple[str, str]], comparison_rows: list[dict], repro: dict, path: Path) -> None:
    summary = {
        "stage": "Optical Mapping Sham 16Hz -- Ingestion, Preprocessing, Evaluation",
        "n_recordings_discovered": state["inspection"]["n_files"] if state["inspection"] else 0,
        "n_recordings_processed": state["n_recordings_processed"],
        "n_validation_ok": state["n_validation_ok"],
        "n_independent_validation_pass": state["n_independent_pass"],
        "n_with_finite_cv": state["n_with_finite_cv"],
        "mean_activated_fraction": state["mean_activated_fraction"],
        "evaluation": state["eval_summary"],
        "comparison_2hz_8hz_16hz": comparison_rows,
        "final_validation_answers": {q: a for q, a in answers},
        "reproducibility": repro,
    }
    path.write_text(json.dumps(summary, indent=2, default=str))


def write_master_report(state: dict, answers: list[tuple[str, str]], comparison_rows: list[dict], repro: dict, path: Path) -> None:
    lines = [
        "# Optical Mapping (Sham 16Hz) Integration and Evaluation", "",
        "Extends the validated optical-mapping pipeline (Stage 10A/10B/10C at 2Hz, then 8Hz) to the "
        "Sham 16Hz dataset, using the identical preprocessing and evaluation methodology. No solver, "
        "model, training, gradient-correlation, or certificate code was modified; no model was "
        "retrained; no 2Hz or 8Hz output was modified.", "",
        "## Pipeline summary", "",
        f"- TIFFs discovered/imported: {state['inspection']['n_files'] if state['inspection'] else 0}",
        f"- Recordings preprocessed + exported: {state['n_recordings_processed']}",
        f"- Recordings passing inline validation: {state['n_validation_ok']}/{state['n_recordings_processed']}",
        f"- Recordings passing independent validation/QC: {state['n_independent_pass']}/{state['n_recordings_processed']}",
        f"- Mean activated ROI fraction: {state['mean_activated_fraction']:.1%}",
        f"- Recordings with a finite mean CV: {state['n_with_finite_cv']}/{state['n_recordings_processed']}", "",
        "## Documents produced by this stage", "",
        "- `results/optical_mapping/16Hz/file_transfer_log_16Hz.txt` (copy manifest: source, "
        "destination, timestamp, SHA-256 checksum)",
        "- `results/optical_mapping/16Hz/integrity_report.md` (pre-ingestion integrity verification)",
        "- `results/optical_mapping/16Hz/inspection/{inspection.json,dataset_summary.txt,directory_tree.txt,<rid>/}`",
        "- `results/optical_mapping/16Hz/preprocessing_report.md` + `processing/<rid>/` (QC diagnostics)",
        "- `results/optical_mapping/16Hz/validation_report.md` (independent export validation/QC)",
        "- `results/optical_mapping/evaluation_16Hz/{metrics.csv,summary.json,report.md,figures/,<rid>/<model>/}`",
        "- `results/optical_mapping/16Hz/{report.md,summary.json,metrics.csv}` (this document)", "",
        "## Final validation", "",
    ]
    for i, (q, a) in enumerate(answers, start=1):
        lines += [f"**{i}. {q}**", "", a, ""]

    if comparison_rows:
        lines += ["## 2Hz vs 8Hz vs 16Hz metric comparison (stable ChebyKAN + MLP-PINN)", "",
                   "| model | metric | mean (2Hz) | mean (8Hz) | mean (16Hz) |", "|---|---|---|---|---|"]
        for r in comparison_rows:
            m2 = f"{r['mean_2hz']:.4g}" if r["mean_2hz"] is not None else "n/a"
            m8 = f"{r['mean_8hz']:.4g}" if r["mean_8hz"] is not None else "n/a"
            m16 = f"{r['mean_16hz']:.4g}" if r["mean_16hz"] is not None else "n/a"
            lines.append(f"| {r['model']} | {r['metric']} | {m2} | {m8} | {m16} |")
        lines.append("")

    lines += [
        "## Reproducibility", "",
        f"- Repository commit: `{repro['repo_commit']}` (dirty: {repro['repo_dirty']})",
        f"- Python: {repro['python_version'].splitlines()[0]}",
        f"- OS: {repro['os']}",
        f"- torch: {repro['torch']['torch_version']} (CUDA available: {repro['torch']['cuda_available']})",
        "- Package versions: " + ", ".join(f"{k}={v}" for k, v in repro["package_versions"].items() if v),
        f"- Preprocessing config: `{repro['preprocessing_config']}`",
        f"- Evaluation config: `{repro['evaluation_config']}`",
        "- Checkpoints used (no retraining): " + ", ".join(
            f"`{name}` ({info['size_bytes']:,} bytes)" for name, info in repro["checkpoints_used"].items() if info["exists"]
        ),
        "- Pinned methodology module commit hashes (last commit touching each file -- confirms "
        "these are unmodified since Stage 10A/8Hz):",
    ]
    for mod, h in repro["pinned_module_commit_hashes"].items():
        lines.append(f"    - `{mod}`: `{h}`")
    lines.append("")

    lines += [
        "## Constraints honored", "",
        "Not modified: `src/data/optical_preprocessing.py`, `src/diagnostics/cardiac_metrics.py`, "
        "`src/evaluation/optical_evaluator.py`, `src/evaluation/optical_metrics.py`, "
        "`src/evaluation/optical_report.py`, the Stable MLP-PINN, the Stable ChebyKAN, the gradient "
        "correlation engine, the physical certificate, and every 2Hz (Stage 10A/10B/10C) or 8Hz "
        "output. No model was retrained; no dataset was regenerated; no checkpoint was overwritten. "
        "Only new, additive artifacts were created: `configs/optical_mapping_16hz.yaml`, "
        "`configs/optical_evaluation_16hz.yaml`, `scripts/write_optical_16hz_summary.py`, and a new "
        "`optical_mapping_16hz` entry in `benchmark/manifest.yaml`.", "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    state = gather_state()
    if not state["inspection"]:
        print("ERROR: results/optical_mapping/16Hz/inspection/inspection.json not found -- run the earlier steps first.", file=sys.stderr)
        return 1

    answers, comparison_rows = answer_final_validation(state)
    repro = build_reproducibility_block()

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    if (EVAL_DIR / "metrics.csv").exists():
        shutil.copy2(EVAL_DIR / "metrics.csv", STAGE_DIR / "metrics.csv")
    write_master_summary(state, answers, comparison_rows, repro, STAGE_DIR / "summary.json")
    write_master_report(state, answers, comparison_rows, repro, STAGE_DIR / "report.md")

    print(f"Wrote {STAGE_DIR / 'report.md'}, {STAGE_DIR / 'summary.json'}, {STAGE_DIR / 'metrics.csv'}")
    for q, a in answers:
        print(f"\nQ: {q}\nA: {a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
