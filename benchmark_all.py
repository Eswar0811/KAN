"""Task 15: one-command execution.

    python benchmark_all.py

runs every stage in `benchmark/manifest.yaml` (skipping whatever's already
complete, never rerunning anything that would require retraining a model --
see `src/utils/benchmark_runner.py`), aggregates every stage's results into
one master metrics/summary/report (`src/utils/report_aggregator.py`),
regenerates publication figure/table assets under `paper/` (Task 16), and
runs the completeness/sanity validator (Task 17) -- printing a final
pass/fail summary. Mirrors `run.py`'s single-purpose, argparse-driven style
(this repo has no pre-existing multi-command dispatcher to extend).

Usage:
    python benchmark_all.py                 # run everything, skip what's already complete
    python benchmark_all.py --only edgar     # run (or verify) just one stage
    python benchmark_all.py --force          # rerun regenerable stages even if already complete
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.artifact_registry import register_manifest_artifacts
from src.utils.benchmark_runner import DEFAULT_MANIFEST_PATH, load_manifest, run_all
from src.utils.environment_validator import validate, write_validation_report
from src.utils.report_aggregator import aggregate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--only", type=str, default=None, help="Run (or verify) a single stage by name.")
    parser.add_argument("--force", action="store_true", help="Rerun regenerable stages even if already complete.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("=" * 70)
    print("CLM-KAN Cardiac -- Automatic Benchmark Suite")
    print("=" * 70)

    print("\n[1/4] Running experiment stages ...")
    run_summary = run_all(args.manifest, only=args.only, force=args.force, seed=args.seed)

    print("\n[2/4] Aggregating results + publication assets ...")
    manifest = load_manifest(args.manifest)
    agg_summary = aggregate(manifest)

    print("\n[3/4] Updating artifact registry ...")
    register_manifest_artifacts(manifest)

    print("\n[4/4] Validating completeness ...")
    validation_report = validate(manifest)
    write_validation_report(validation_report, REPO_ROOT / "results" / "benchmark" / "validation_report.json")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for stage in run_summary["stages"]:
        print(f"  {stage['stage']:<20} {stage['status']}")
    print(f"\nAggregated metric rows: {agg_summary['n_metrics_rows']}")
    print(f"Validation: {'PASS' if validation_report['ok'] else 'FAIL'} "
          f"({validation_report['n_errors']} error(s), {validation_report['n_warnings']} warning(s))")
    if not validation_report["ok"]:
        print("\nErrors:")
        for issue in validation_report["issues"]:
            if issue["severity"] == "error":
                print(f"  [{issue['stage']}] {issue['message']}")

    print(f"\nReports: results/benchmark/{{master_metrics.csv, master_summary.json, publication_report.md, validation_report.json}}")
    print("Publication assets: paper/{figures,tables}/<stage>/")

    return 0 if validation_report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
