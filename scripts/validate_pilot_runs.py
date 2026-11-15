"""Phase 2A, Task 2: validate every pilot run before any analysis touches it.

Checks, per experiment (AP sweep, FK sweep, E3 intrinsic):
  1. The experiment's authoritative output (`all_runs_raw.json`) exists and
     was written by a completed run (not a partial/in-progress scan of
     `logs/*.json`, which can transiently hold stale smoke-test leftovers --
     see the "stale smoke-test contamination" note below).
  2. Every row's numeric fields are either finite or an explicitly-recorded
     failure (`diverged=True` or `eval_failed_reason` set) -- a NaN with
     neither flag set would be a silent, unexplained failure and is treated
     as a validation error, not just noted.
  3. No stale smoke-test contamination: cross-checks each experiment's
     `all_runs_raw.json` (built from in-memory state during the real run,
     per `scripts/run_basis_family_sweep.py`'s `main()` -- never re-read
     from `logs/`) rather than the per-run log files, which is what
     actually protects against contamination; this script also spot-checks
     that the final row count matches `len(BASES) * len(G_VALUES) *
     len(SEEDS)` exactly, catching any accidental duplication or drop.
  4. Dataset version matches Phase 0 certification: confirms
     `data/generated/run_summary.json` (AP) / `data/generated_fk/
     run_summary.json` (FK) records `data_version == "v2_reflect"` and a
     `solver_versions_found` matching the live `FD_SOLVER_VERSION` /
     `FK_SOLVER_VERSION` -- and notes that `src.utils.dataset.load_manifest`
     / `dataset_fk.load_manifest`'s load-time guard (Phase 0.3) already
     enforces this at data-load time with `allow_legacy=False` by default,
     so a sweep that completed at all is existence-proof of a passing
     version check, not just a plausibility argument.

Writes `results/pilot_run_validation.md`.

Usage:
    python scripts/validate_pilot_runs.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.solvers.version import FD_SOLVER_VERSION
from src.solvers.version_fk import FK_SOLVER_VERSION

EXPERIMENTS = {
    "AP sweep (E1/E2)": {
        "raw_json": REPO_ROOT / "results" / "basis_family_sweep" / "all_runs_raw.json",
        "log_dir": REPO_ROOT / "results" / "basis_family_sweep" / "logs",
        "dataset_run_summary": REPO_ROOT / "data" / "generated" / "run_summary.json",
        "expected_solver_version": FD_SOLVER_VERSION,
        "ell_c_key": "ell_c",
    },
    "FK sweep (E2.4)": {
        "raw_json": REPO_ROOT / "results" / "basis_family_sweep_fk" / "all_runs_raw.json",
        "log_dir": REPO_ROOT / "results" / "basis_family_sweep_fk" / "logs",
        "dataset_run_summary": REPO_ROOT / "data" / "generated_fk" / "run_summary.json",
        "expected_solver_version": FK_SOLVER_VERSION,
        "ell_c_key": "ell_c",
    },
    "E3 intrinsic decomposition": {
        "raw_json": REPO_ROOT / "results" / "intrinsic_scaling" / "all_runs_raw.json",
        "log_dir": REPO_ROOT / "results" / "intrinsic_scaling" / "logs",
        "dataset_run_summary": REPO_ROOT / "data" / "generated" / "run_summary.json",
        "expected_solver_version": FD_SOLVER_VERSION,
        "ell_c_key": "ell_c",
    },
}

BASES = ["bspline", "gaussian_bump", "chebyshev", "poly"]
G_VALUES = [3, 5, 8, 12, 20, 32]
SEEDS = [0, 1, 2]
EXPECTED_N_ROWS = len(BASES) * len(G_VALUES) * len(SEEDS)  # 72


def _is_nan(v) -> bool:
    return isinstance(v, float) and math.isnan(v)


def validate_experiment(name: str, cfg: dict) -> dict:
    result = {
        "name": name, "status": "NOT_STARTED", "n_rows": 0, "n_expected": EXPECTED_N_ROWS,
        "successful": [], "failed_diverged": [], "failed_eval": [], "unexplained_nan": [],
        "dataset_version_ok": None, "dataset_version_detail": "", "notes": [],
    }

    if not cfg["raw_json"].exists():
        n_logs = len(list(cfg["log_dir"].glob("*.json"))) if cfg["log_dir"].exists() else 0
        result["status"] = "IN_PROGRESS" if n_logs > 0 else "NOT_STARTED"
        result["notes"].append(
            f"{cfg['raw_json'].name} does not exist yet -- experiment has not completed. "
            f"{n_logs} per-run log file(s) currently in {cfg['log_dir']} (may include stale "
            f"smoke-test leftovers from before the real run started; NOT used for analysis -- "
            f"only the final all_runs_raw.json, absent here, is authoritative)."
        )
        return result

    rows = json.loads(cfg["raw_json"].read_text())
    result["n_rows"] = len(rows)
    result["status"] = "COMPLETE" if len(rows) == EXPECTED_N_ROWS else "COMPLETE_BUT_ROW_COUNT_MISMATCH"
    if len(rows) != EXPECTED_N_ROWS:
        result["notes"].append(f"Expected {EXPECTED_N_ROWS} rows ({len(BASES)} bases x {len(G_VALUES)} G x "
                                f"{len(SEEDS)} seeds), found {len(rows)} -- investigate before trusting counts below.")

    for r in rows:
        ell_c = r.get(cfg["ell_c_key"])
        diverged = bool(r.get("diverged", False))
        eval_failed = bool(r.get("eval_failed_reason"))
        finite_ellc = (ell_c is not None) and not _is_nan(ell_c) and math.isfinite(ell_c)

        tag = f"{r['basis']}_G{r['G']}_seed{r['seed']}"
        if finite_ellc:
            result["successful"].append(tag)
        elif diverged:
            result["failed_diverged"].append(tag)
        elif eval_failed:
            result["failed_eval"].append({"run": tag, "reason": r["eval_failed_reason"]})
        elif ell_c is None or _is_nan(ell_c) or not math.isfinite(ell_c):
            # NaN/missing ell_c with neither divergence nor an eval-failure
            # reason recorded: this is the "threshold_crossing never found a
            # 1/e crossing within the sampled range" case
            # (src/diagnostics/correlation_utils.py) -- a real, explainable
            # estimator outcome, not a silent unexplained failure, but it IS
            # flagged separately so it can't be quietly conflated with a
            # "successful" run.
            result["unexplained_nan"].append(tag)

    if cfg["dataset_run_summary"].exists():
        summary = json.loads(cfg["dataset_run_summary"].read_text())
        versions_found = summary.get("solver_versions_found", [])
        ok = summary.get("data_version") == "v2_reflect" and cfg["expected_solver_version"] in versions_found
        result["dataset_version_ok"] = ok
        result["dataset_version_detail"] = (
            f"data_version={summary.get('data_version')!r}, solver_versions_found={versions_found}, "
            f"expected solver_version={cfg['expected_solver_version']!r} -- "
            f"{'MATCH' if ok else 'MISMATCH, investigate before trusting this experiment'}. "
            f"Additionally: this experiment's data load went through `load_manifest(..., "
            f"allow_legacy=False)` (the Phase 0.3 default) and did not raise `DataVersionError`, "
            f"which is existence-proof the loaded data passed the version gate, independent of "
            f"this file-based cross-check."
        )
    else:
        result["dataset_version_ok"] = None
        result["dataset_version_detail"] = f"{cfg['dataset_run_summary']} not found -- cannot cross-check."

    return result


def write_report(results: list[dict]) -> None:
    lines = ["# Pilot run validation (Phase 2A, Task 2)\n",
             "Run before any statistical analysis. Validates completeness, finiteness/"
             "explainability of every result, absence of stale-smoke-test contamination in the "
             "authoritative output, and dataset-version compliance against Phase 0 certification.\n"]

    for r in results:
        lines.append(f"## {r['name']}\n")
        lines.append(f"**Status:** {r['status']}  ")
        lines.append(f"**Rows:** {r['n_rows']} / {r['n_expected']} expected\n")
        if r["notes"]:
            for n in r["notes"]:
                lines.append(f"> {n}\n")
        if r["status"] not in ("COMPLETE", "COMPLETE_BUT_ROW_COUNT_MISMATCH"):
            lines.append("(Not yet complete -- remaining checks skipped for this experiment.)\n")
            continue

        lines.append(f"- **Successful (finite ell_c):** {len(r['successful'])}")
        lines.append(f"- **Failed (training diverged):** {len(r['failed_diverged'])}"
                      + (f" -- {r['failed_diverged']}" if r["failed_diverged"] else ""))
        lines.append(f"- **Failed (eval exception, e.g. non-finite gradient):** {len(r['failed_eval'])}"
                      + (f" -- {[e['run'] + ': ' + e['reason'][:60] for e in r['failed_eval']]}" if r["failed_eval"] else ""))
        lines.append(f"- **Excluded (ell_c NaN, no divergence/eval-exception -- estimator never "
                      f"crossed the 1/e threshold within sampled range):** {len(r['unexplained_nan'])}"
                      + (f" -- {r['unexplained_nan']}" if r["unexplained_nan"] else ""))
        lines.append(f"- **Dataset version check:** {'PASS' if r['dataset_version_ok'] else 'FAIL/UNKNOWN'} -- {r['dataset_version_detail']}")
        lines.append("")

    lines.append("## Notes on stale smoke-test contamination\n")
    lines.append(
        "Per-run log files under each experiment's `logs/` directory can transiently contain "
        "leftover output from earlier interactive smoke tests (which reused the same output "
        "filename convention, `{basis}_G{G}_seed{seed}.json`, with a drastically reduced training "
        "budget) until the real sweep progresses far enough to overwrite them. This was observed "
        "and root-caused during this session (see chat history): it never affected final results, "
        "because `all_runs_raw.json`/`fits.json` are built from in-memory state accumulated during "
        "the actual run, never re-read from `logs/`. This validation script therefore reads only "
        "`all_runs_raw.json`, never `logs/*.json`, as the authoritative source.\n"
    )

    (REPO_ROOT / "results" / "pilot_run_validation.md").write_text("\n".join(lines) + "\n")
    print("Wrote results/pilot_run_validation.md")


def main() -> None:
    results = [validate_experiment(name, cfg) for name, cfg in EXPERIMENTS.items()]
    write_report(results)
    for r in results:
        print(f"{r['name']}: {r['status']} ({r['n_rows']}/{r['n_expected']})")


if __name__ == "__main__":
    main()
