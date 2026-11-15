"""Task 13: aggregate every stage's results into one master metrics table,
one master summary, and the publication figure/table trees under `paper/`.

Deliberately generic over each stage's actual on-disk layout (the legacy
Aliev-Panfilov/Fenton-Karma stages predate this benchmark suite and use their
own established directory conventions -- `results/grid_sweep/`,
`results/fenton_karma/`, etc. -- rather than a uniform `results/<stage>/`
scheme) -- it walks each stage's `output_dir` (from `benchmark/manifest.yaml`)
for `*.csv` (-> master_metrics.csv, tagged by stage + source file),
`summary.json` (-> master_summary.json, keyed by stage), and
`*.png`/`*.pdf`/`*.svg` (-> copied into `paper/figures/<stage>/`, preserving
relative structure) rather than assuming any stage-specific filename.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_OUT_DIR = REPO_ROOT / "results" / "benchmark"
PAPER_DIR = REPO_ROOT / "paper"


def _stage_output_dirs(stage: dict) -> list[Path]:
    dirs = []
    if stage.get("output_dir"):
        dirs.append(REPO_ROOT / stage["output_dir"])
    dirs.extend(REPO_ROOT / d for d in stage.get("extra_output_dirs", []))
    return [d for d in dirs if d.exists()]


def _collect_csv_rows(stage_name: str, output_dirs: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for output_dir in output_dirs:
        for csv_path in sorted(output_dir.rglob("*.csv")):
            try:
                with open(csv_path, newline="") as f:
                    for row in csv.DictReader(f):
                        row["_stage"] = stage_name
                        row["_source_file"] = str(csv_path.relative_to(REPO_ROOT))
                        rows.append(row)
            except (OSError, csv.Error):
                continue
    return rows


def _write_master_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def _collect_summaries(stage_name: str, output_dirs: list[Path]) -> Optional[dict]:
    for output_dir in output_dirs:
        summary_path = output_dir / "summary.json"
        if summary_path.exists():
            try:
                return json.loads(summary_path.read_text())
            except json.JSONDecodeError:
                return {"error": f"failed to parse {summary_path}"}
    return None


def _copy_assets(stage_name: str, output_dirs: list[Path], patterns: tuple[str, ...], dest_root: Path) -> list[str]:
    copied = []
    for output_dir in output_dirs:
        for pattern in patterns:
            for src in output_dir.rglob(pattern):
                rel = src.relative_to(output_dir)
                dest = dest_root / stage_name / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                copied.append(str(dest.relative_to(REPO_ROOT)))
    return copied


def aggregate(manifest: dict) -> dict:
    stages = manifest.get("stages", {})
    all_rows: list[dict] = []
    all_summaries: dict = {}
    all_figures: dict = {}
    all_tables: dict = {}
    stage_status: dict = {}

    for stage_name, stage in stages.items():
        output_dirs = _stage_output_dirs(stage)
        stage_status[stage_name] = {
            "output_dirs": [str(d.relative_to(REPO_ROOT)) for d in output_dirs],
            "completion_markers_present": all((REPO_ROOT / m).exists() for m in stage.get("completion_markers", [])) if stage.get("completion_markers") else None,
        }
        if not output_dirs:
            continue
        all_rows.extend(_collect_csv_rows(stage_name, output_dirs))
        summary = _collect_summaries(stage_name, output_dirs)
        if summary is not None:
            all_summaries[stage_name] = summary
        all_figures[stage_name] = _copy_assets(stage_name, output_dirs, ("*.png", "*.pdf", "*.svg"), PAPER_DIR / "figures")
        all_tables[stage_name] = _copy_assets(stage_name, output_dirs, ("*.csv",), PAPER_DIR / "tables")

    BENCHMARK_OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_master_csv(all_rows, BENCHMARK_OUT_DIR / "master_metrics.csv")

    # Task 16: the full publication-asset tree, even where this stage
    # produces nothing to place there yet -- supplementary/appendix content
    # is normally hand-curated for a paper, not auto-generatable, so those
    # two are created empty (with a placeholder note) rather than skipped.
    for sub in ("figures", "tables", "supplementary", "appendix", "artifacts"):
        (PAPER_DIR / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("supplementary", "appendix"):
        placeholder = PAPER_DIR / sub / "README.md"
        if not placeholder.exists():
            placeholder.write_text(f"# {sub.capitalize()}\n\nHand-curated material goes here -- not auto-generated by report_aggregator.py.\n")
    registry_path = REPO_ROOT / "results" / "artifact_registry.json"
    if registry_path.exists():
        shutil.copy2(registry_path, PAPER_DIR / "artifacts" / "artifact_registry.json")

    master_summary = {
        "stage_status": stage_status, "per_stage_summary": all_summaries,
        "n_metrics_rows": len(all_rows), "figures_copied": all_figures, "tables_copied": all_tables,
    }
    (BENCHMARK_OUT_DIR / "master_summary.json").write_text(json.dumps(master_summary, indent=2, default=str))

    write_publication_report(stages, stage_status, all_summaries, len(all_rows), BENCHMARK_OUT_DIR / "publication_report.md")

    return master_summary


def write_publication_report(stages: dict, stage_status: dict, summaries: dict, n_rows: int, path: Path) -> None:
    lines = [
        "# CLM-KAN Cardiac -- Publication Report", "",
        "Automatically generated by `src/utils/report_aggregator.py` (Task 13) -- aggregates every "
        "stage's already-computed results; does not rerun or modify any experiment.", "",
        f"Total aggregated metric rows: {n_rows}", "",
        "## Stage status", "",
        "| stage | output dir(s) | completion markers present |",
        "|---|---|---|",
    ]
    for name, status in stage_status.items():
        dirs = ", ".join(status["output_dirs"]) or "(none found)"
        lines.append(f"| {name} | {dirs} | {status['completion_markers_present']} |")

    lines += ["", "## Per-stage summary excerpts", ""]
    for name, summary in summaries.items():
        lines.append(f"### {name}")
        keys_preview = list(summary.keys())[:10] if isinstance(summary, dict) else []
        lines.append(f"Top-level keys: {keys_preview}")
        lines.append("")

    lines += [
        "## Constraints honored", "",
        "This report only aggregates outputs already produced by each stage's own evaluation "
        "scripts -- no solver, model, training code, or certificate logic was touched or rerun to "
        "produce it.", "",
    ]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
