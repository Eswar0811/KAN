"""Phase 0.2: live re-verification of the FEM-FD ground-truth oracle.

src/evaluation/solver_crosscheck.py's CERTIFIED_CASES/DISQUALIFIED_CASES
registry is a frozen record of Stage 8.6-8.8's findings. This script is the
"call crosscheck() directly to re-verify any case live" workflow that
module's docstring promises but that, until now, no script actually ran --
so the registry could go stale (a solver or metric change could silently
decertify a case, or a disqualified case could start passing) with nothing
to notice.

Runs crosscheck() on every case in CERTIFIED_CASES and DISQUALIFIED_CASES,
writes results/solver_crosscheck/crosscheck_results.json (machine-readable)
and report.md (human-readable), and exits non-zero if either registry has
drifted from what's on disk (a certified case now fails, or a disqualified
case now passes) -- that drift is exactly the situation the registry exists
to catch, so it must not pass silently.

Usage:
    python scripts/run_solver_crosscheck.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.solver_crosscheck import CERTIFIED_CASES, DISQUALIFIED_CASES, crosscheck

OUT_DIR = REPO_ROOT / "results" / "solver_crosscheck"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    drift = []
    for registry_name, cases in [("certified", CERTIFIED_CASES), ("disqualified", DISQUALIFIED_CASES)]:
        for case in cases.values():
            print(f"[{registry_name}] {case.name} ...")
            t0 = time.time()
            result = crosscheck(case)
            result["registry"] = registry_name
            result["runtime_s"] = round(time.time() - t0, 1)
            rows.append(result)
            print(f"    fd_blocked={result['fd_blocked']} fem_blocked={result['fem_blocked']} "
                  f"rel_l2={result['rel_l2']:.4f} passes={result['passes']} ({result['runtime_s']:.1f}s)")

            if registry_name == "certified" and not result["passes"]:
                drift.append(f"CERTIFIED case {case.name!r} now FAILS crosscheck (rel_l2={result['rel_l2']:.4f}, "
                              f"block_agrees={result['block_agrees']}) -- was certified, is no longer trustworthy.")
            if registry_name == "disqualified" and result["passes"]:
                drift.append(f"DISQUALIFIED case {case.name!r} now PASSES crosscheck (rel_l2={result['rel_l2']:.4f}) "
                              f"-- registry is stale; re-review before re-certifying (do not auto-promote).")

    with open(OUT_DIR / "crosscheck_results.json", "w") as f:
        json.dump({"cases": rows, "drift": drift}, f, indent=2)

    lines = ["# Solver crosscheck: live re-verification\n",
             f"Ran {len(rows)} cases ({len(CERTIFIED_CASES)} certified, {len(DISQUALIFIED_CASES)} disqualified) "
             "against the current FD/FEM solvers.\n",
             "| case | registry | fd_blocked | fem_blocked | rel_l2 | passes |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['registry']} | {r['fd_blocked']} | {r['fem_blocked']} | "
                      f"{r['rel_l2']:.4f} | {r['passes']} |")
    lines.append("")
    if drift:
        lines.append("## Drift detected\n")
        lines.extend(f"- {d}" for d in drift)
    else:
        lines.append("## No drift\n\nEvery certified case still passes; every disqualified case still fails. "
                      "The registry in src/evaluation/solver_crosscheck.py matches current solver behavior.")
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n")

    print(f"\nWrote {OUT_DIR / 'crosscheck_results.json'} and {OUT_DIR / 'report.md'}")
    if drift:
        print(f"\nDRIFT DETECTED ({len(drift)} case(s)):")
        for d in drift:
            print(f"  - {d}")
        return 1
    print("\nNo drift: registry confirmed current.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
