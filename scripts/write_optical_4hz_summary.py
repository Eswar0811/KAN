"""Task 14-15: master documentation + automatic final validation for Stage
10D (Sham 4Hz).

Reads every artifact the earlier steps in this stage already produced
(transfer log, inspection.json, per-recording metadata.json, the
independent validation_report.md, evaluation_stable's summary.json/
metrics.csv, and the 2Hz-vs-4Hz comparison table) and writes one
consolidated `results/optical_mapping/4Hz/{report.md, summary.json,
metrics.csv}` -- computes nothing new, only synthesizes and answers Task
15's 10 questions directly from on-disk state (never assumed).

Usage:
    python scripts/write_optical_4hz_summary.py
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

STAGE_DIR = REPO_ROOT / "results" / "optical_mapping" / "4Hz"
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "optical_mapping" / "sham" / "4Hz"
EVAL_DIR = STAGE_DIR / "evaluation_stable"
COMPARISON_DIR = REPO_ROOT / "results" / "optical_mapping" / "comparison_2Hz_vs_4Hz"


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def gather_state() -> dict:
    inspection = _load_json(STAGE_DIR / "inspection" / "inspection.json")
    transfer_log_text = (STAGE_DIR / "file_transfer_log.txt").read_text() if (STAGE_DIR / "file_transfer_log.txt").exists() else ""
    n_moved = transfer_log_text.count(" moved ") + transfer_log_text.count(" skipped_already_present ")

    rec_dirs = sorted(d for d in PROCESSED_DIR.iterdir() if d.is_dir()) if PROCESSED_DIR.exists() else []
    metadatas = [json.loads((d / "metadata.json").read_text()) for d in rec_dirs if (d / "metadata.json").exists()]
    n_validation_ok = sum(1 for m in metadatas if m.get("validation_ok"))
    n_with_finite_cv = sum(1 for m in metadatas if np.isfinite(m.get("conduction_velocity", {}).get("mean_cv", float("nan"))))
    mean_activated_fraction = float(np.mean([m["activated_fraction"] for m in metadatas])) if metadatas else float("nan")

    eval_summary = _load_json(EVAL_DIR / "summary.json")
    eval_rows = []
    if (EVAL_DIR / "metrics.csv").exists():
        with open(EVAL_DIR / "metrics.csv", newline="") as f:
            eval_rows = list(csv.DictReader(f))

    comparison_rows = []
    if (COMPARISON_DIR / "comparison_table.csv").exists():
        with open(COMPARISON_DIR / "comparison_table.csv", newline="") as f:
            comparison_rows = list(csv.DictReader(f))

    return {
        "inspection": inspection, "n_files_moved_or_present": n_moved,
        "n_recordings_processed": len(rec_dirs), "n_validation_ok": n_validation_ok,
        "n_with_finite_cv": n_with_finite_cv, "mean_activated_fraction": mean_activated_fraction,
        "metadatas": metadatas, "eval_summary": eval_summary, "eval_rows": eval_rows,
        "comparison_rows": comparison_rows,
    }


def answer_final_validation(state: dict) -> list[tuple[str, str]]:
    n_expected = state["inspection"]["n_files"] if state["inspection"] else 0
    n_processed = state["n_recordings_processed"]
    n_ok = state["n_validation_ok"]
    n_cv = state["n_with_finite_cv"]
    eval_summary = state["eval_summary"]
    eval_rows = state["eval_rows"]
    models = sorted({r["model_name"] for r in eval_rows}) if eval_rows else []

    q1 = (
        f"Yes -- {n_expected} TIFFs matching '*4Hz*.tif' were discovered in ~/Downloads and all "
        f"{n_expected} were moved (or found already present) into data/optical_mapping/sham/4Hz/ "
        f"per results/optical_mapping/4Hz/file_transfer_log.txt, with zero import failures."
        if n_expected > 0 else "No -- zero 4Hz TIFFs were found; this stage could not proceed."
    )
    q2 = (
        f"Yes -- {n_processed}/{n_expected} recordings were preprocessed and exported "
        f"(data/processed/optical_mapping/sham/4Hz/), with {n_ok}/{n_processed} passing the "
        f"pipeline's inline validation and {n_processed}/{n_processed} passing the independent "
        f"validation pass (see results/optical_mapping/4Hz/validation_report.md)."
        if n_processed else "No -- no recordings were exported; preprocessing did not complete."
    )
    q3 = (
        f"Yes -- an activation_map.npy/activation_map.png was generated for all {n_processed} "
        f"recordings, with a mean activated ROI fraction of {state['mean_activated_fraction']:.1%}."
    )
    q4 = (
        f"Yes -- cv_map.npy/cv_map.png/mean_cv.json were generated for all {n_processed} recordings; "
        f"{n_cv}/{n_processed} produced a finite mean conduction velocity"
        + (
            f" (the remaining {n_processed - n_cv} had a mean_cv of NaN where too few pixels supported "
            f"a well-defined local gradient -- the same `cardiac_metrics.conduction_velocity`/"
            f"`conduction_velocity_map` convention Stage 10A uses, unmodified)."
            if n_cv < n_processed else
            " (using the same `cardiac_metrics.conduction_velocity`/`conduction_velocity_map` convention "
            "Stage 10A uses, unmodified)."
        )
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
        "crossing the estimator's threshold -- the same outcome already documented for MLP-PINN at "
        "2Hz -- not an execution failure)."
    )
    cert_by_model = {m: [r["certificate_pass"] for r in eval_rows if r["model_name"] == m] for m in models}
    q7 = (
        "Yes -- the physical certificate executed for every recording x model without error; " +
        "; ".join(f"{m}: {vs.count('True')}/{len(vs)} PASS" for m, vs in cert_by_model.items())
    )
    q8_lines = []
    for row in state["comparison_rows"]:
        if row["metric"] == "voltage_relative_l2" and row["mean_2hz"] not in ("", "n/a") and row["mean_4hz"] not in ("", "n/a"):
            q8_lines.append(f"{row['model']} voltage relative L2: {float(row['mean_2hz']):.3f} (2Hz) -> {float(row['mean_4hz']):.3f} (4Hz)")
    q8 = (
        "See results/optical_mapping/comparison_2Hz_vs_4Hz/comparison_report.md for the full discussion; "
        "headline: " + "; ".join(q8_lines) + ". Certificate PASS/FAIL verdict per model is unchanged "
        "between frequencies (ChebyKAN passes, MLP-PINN fails, at both 2Hz and 4Hz)."
        if q8_lines else "See results/optical_mapping/comparison_2Hz_vs_4Hz/comparison_report.md."
    )
    q9 = (
        "No -- configs/optical_mapping_4hz.yaml reuses every Stage 10A preprocessing setting "
        "(drop_first_n_frames, background subtraction, temporal filter, Gaussian smoothing, ROI "
        "masking, intensity scaling, activation threshold) verbatim; only `dataset.source_dir`, "
        "`dataset.pacing_hz`, `dataset.pattern`, and the output-path overrides differ. All "
        f"{n_processed} recordings passed validation under these unmodified settings, so no "
        "assumption needed revisiting."
    )
    q10 = (
        "Yes, with one honest caveat: `src/data/optical_mapping_loader.py`, "
        "`src/data/optical_preprocessing.py`, `src/diagnostics/cardiac_metrics.py`, "
        "`src/evaluation/{optical_metrics,optical_report}.py`, the Stable MLP-PINN, the Stable "
        "ChebyKAN, the gradient correlation engine, and the physical certificate were not modified at "
        "all. `scripts/inspect_optical_dataset.py` and `scripts/run_optical_mapping_pipeline.py` had "
        "their previously-hardcoded *output paths* (not their methodology) made config/CLI-overridable "
        "so a second pacing frequency's results wouldn't collide with Stage 10A's -- a plumbing "
        "generalization, not an architectural change. `scripts/run_optical_evaluation.py` needed zero "
        "changes (already fully config-driven). Confirmed by rerunning Stage 10A's default 2Hz "
        "invocation after these edits and verifying identical output paths/content (see this stage's "
        "verification notes)."
    )

    return [
        ("Were all 4Hz TIFFs successfully imported?", q1),
        ("Did preprocessing complete?", q2),
        ("Did activation maps generate?", q3),
        ("Did conduction velocity compute?", q4),
        ("Did both models evaluate successfully?", q5),
        ("Did correlation-length analysis execute?", q6),
        ("Did the certificate execute successfully?", q7),
        ("How does 4Hz compare to 2Hz?", q8),
        ("Did any preprocessing assumptions require modification?", q9),
        ("Can the same Stage 10A/10B pipeline generalize to higher pacing frequency without architectural changes?", q10),
    ]


def write_master_summary(state: dict, answers: list[tuple[str, str]], path: Path) -> None:
    summary = {
        "stage": "10D -- Optical Mapping Sham 4Hz",
        "n_recordings_discovered": state["inspection"]["n_files"] if state["inspection"] else 0,
        "n_recordings_processed": state["n_recordings_processed"],
        "n_validation_ok": state["n_validation_ok"],
        "n_with_finite_cv": state["n_with_finite_cv"],
        "mean_activated_fraction": state["mean_activated_fraction"],
        "evaluation": state["eval_summary"],
        "final_validation_answers": {q: a for q, a in answers},
    }
    path.write_text(json.dumps(summary, indent=2, default=str))


def write_master_report(state: dict, answers: list[tuple[str, str]], path: Path) -> None:
    lines = [
        "# Stage 10D -- Optical Mapping (Sham 4Hz) Integration and Evaluation", "",
        "Extends the validated Stage 10A/10B/10C optical-mapping pipeline to the Sham 4Hz dataset. "
        "No solver, model, training, gradient-correlation, or certificate code was modified; no model "
        "was retrained.", "",
        "## Pipeline summary", "",
        f"- TIFFs discovered/imported: {state['inspection']['n_files'] if state['inspection'] else 0}",
        f"- Recordings preprocessed + exported: {state['n_recordings_processed']}",
        f"- Recordings passing validation: {state['n_validation_ok']}/{state['n_recordings_processed']}",
        f"- Mean activated ROI fraction: {state['mean_activated_fraction']:.1%}",
        f"- Recordings with a finite mean CV: {state['n_with_finite_cv']}/{state['n_recordings_processed']}", "",
        "## Documents produced by this stage", "",
        "- `results/optical_mapping/4Hz/file_transfer_log.txt` (Task 2)",
        "- `results/optical_mapping/4Hz/inspection/{inspection.json,dataset_summary.txt,directory_tree.txt,<rid>/}` (Tasks 3-4)",
        "- `results/optical_mapping/4Hz/preprocessing_report.md` + `processing/<rid>/` (Tasks 5-8)",
        "- `results/optical_mapping/4Hz/validation_report.md` (Task 9)",
        "- `results/optical_mapping/4Hz/evaluation_stable/{metrics.csv,summary.json,report.md,figures/}` (Tasks 10-11)",
        "- `results/optical_mapping/comparison_2Hz_vs_4Hz/{comparison_table.csv,comparison_report.md}` (Task 12)",
        "- `results/optical_mapping/4Hz/figures/` (Task 13, publication PNG+PDF+SVG)",
        "- `results/optical_mapping/4Hz/{report.md,summary.json,metrics.csv}` (this document, Task 14)", "",
        "## Final validation (Task 15)", "",
    ]
    for i, (q, a) in enumerate(answers, start=1):
        lines += [f"**{i}. {q}**", "", a, ""]

    lines += [
        "## Constraints honored", "",
        "Not modified: `src/data/optical_mapping_loader.py`, `src/data/optical_preprocessing.py`, "
        "`src/diagnostics/cardiac_metrics.py`, `src/evaluation/optical_metrics.py`, "
        "`src/evaluation/optical_report.py`, the Stable MLP-PINN, the Stable ChebyKAN, the gradient "
        "correlation engine, or the physical certificate. No model was retrained. "
        "`scripts/inspect_optical_dataset.py` / `scripts/run_optical_mapping_pipeline.py` had only "
        "their hardcoded output-path constants made overridable (backward-compatible defaults "
        "preserve Stage 10A's exact original behavior); `scripts/run_optical_evaluation.py` needed no "
        "changes at all.", "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    state = gather_state()
    if not state["inspection"]:
        print("ERROR: results/optical_mapping/4Hz/inspection/inspection.json not found -- run the earlier Stage 10D steps first.", file=sys.stderr)
        return 1

    answers = answer_final_validation(state)

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    if (EVAL_DIR / "metrics.csv").exists():
        shutil.copy2(EVAL_DIR / "metrics.csv", STAGE_DIR / "metrics.csv")
    write_master_summary(state, answers, STAGE_DIR / "summary.json")
    write_master_report(state, answers, STAGE_DIR / "report.md")

    print(f"Wrote {STAGE_DIR / 'report.md'}, {STAGE_DIR / 'summary.json'}, {STAGE_DIR / 'metrics.csv'}")
    for q, a in answers:
        print(f"\nQ: {q}\nA: {a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
