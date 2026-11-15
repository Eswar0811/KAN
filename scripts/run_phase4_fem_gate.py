"""Phase 0 follow-up: re-run the FEM-FD gate at Phase 4's OWN (D, r) values.

docs/PHASE0_PROVENANCE_NOTE.md Section 3 found that scripts/run_phase3_
design_rule.py / run_phase4_optical_design_rule.py train and evaluate on FD
instances (homogeneous D=[1.0,0.3,0.1]; ischemic patch r=[0.32,0.4] at
D=0.00025) that do not match any entry in src/evaluation/solver_crosscheck.
py's CERTIFIED_CASES registry -- the registry only covers Stage 8.6-8.8's
own (D, r) choices (closest ischemic match: r=0.31, not 0.32/0.4; zero
homogeneous coverage at all). This script certifies (or disqualifies) those
exact values: PHASE4_ACTUAL_CASES (src/evaluation/solver_crosscheck.py,
added alongside this script) x crosscheck() (unmodified).

Also runs a second, supplementary check the Phase 0 note flagged as unverified:
crosscheck()'s official rel_l2 compares the FINAL saved frame, which (t_total=
250, well past this project's own AP model's ~37-time-unit active window) is
very likely fully repolarized/quiescent for both solvers regardless of
whether the wave propagated correctly earlier -- a near-zero-denominator
rel_l2()=0.0 in that regime is not evidence of field agreement during
propagation. mid_activation_rel_l2() below (script-local, does not modify
crosscheck() or its frozen semantics) instead compares FD's own
mid-activation frame against FEM's closest-in-time frame, so the final
pass/fail below is exactly reproducible by crosscheck() with no ambiguity,
while `mid_rel_l2` reports whether that concern is actually live for these
specific cases.

Usage:
    python scripts/run_phase4_fem_gate.py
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

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.solver_crosscheck import (
    PHASE4_ACTUAL_CASES,
    CrosscheckCase,
    _interp_fem_to_fd_grid,
    crosscheck,
    rel_l2,
    run_fd_solver,
    run_fem_solver,
)

OUT_DIR = REPO_ROOT / "results" / "solver_crosscheck"


def mid_activation_rel_l2(case: CrosscheckCase, fd: dict, fem: dict) -> dict:
    x = np.arange(case.nx) * case.dx
    X, Y = np.meshgrid(x, x)

    max_per_frame = fd["V"].reshape(fd["V"].shape[0], -1).max(axis=1)
    active = np.where(max_per_frame > 0.5)[0]
    if len(active) == 0:
        return {"mid_rel_l2": float("nan"), "t_mid_fd": float("nan"), "note": "FD never activates above V=0.5 -- no mid-activation frame available"}

    fd_idx = int(active[len(active) // 2])
    t_mid = float(fd["t"][fd_idx])
    fem_idx = int(np.argmin(np.abs(fem["t"] - t_mid)))

    fem_V_mid_on_grid = _interp_fem_to_fd_grid(fem["V"][fem_idx], fem["nodes_x"], fem["nodes_y"], X, Y)
    mid_l2 = rel_l2(fd["V"][fd_idx], fem_V_mid_on_grid)
    return {"mid_rel_l2": mid_l2, "t_mid_fd": t_mid, "t_mid_fem_matched": float(fem["t"][fem_idx])}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for case in PHASE4_ACTUAL_CASES.values():
        print(f"[phase4_actual] {case.name} ...", flush=True)
        t0 = time.time()

        fd = run_fd_solver(case)
        fem = run_fem_solver(case)
        result = crosscheck(case)  # re-runs FD+FEM again internally -- kept as-is so this number is
        # exactly what CERTIFIED_CASES-style certification would record, not a hand-rolled variant.
        mid = mid_activation_rel_l2(case, fd, fem)
        result.update(mid)
        result["runtime_s"] = round(time.time() - t0, 1)
        rows.append(result)

        print(f"    fd_blocked={result['fd_blocked']} fem_blocked={result['fem_blocked']} "
              f"final_rel_l2={result['rel_l2']:.4f} mid_rel_l2={result['mid_rel_l2']:.4f} "
              f"passes={result['passes']} ({result['runtime_s']:.1f}s)", flush=True)

    with open(OUT_DIR / "phase4_gate_results.json", "w") as f:
        json.dump({"cases": rows}, f, indent=2)

    n_pass = sum(1 for r in rows if r["passes"])
    lines = [
        "# Phase 4 FEM gate: certification at Phase 4's own (D, r) values\n",
        f"Ran {len(rows)} cases (none previously in CERTIFIED_CASES/DISQUALIFIED_CASES -- see "
        "docs/PHASE0_PROVENANCE_NOTE.md Section 3). `final_rel_l2` is crosscheck()'s official metric "
        "(unmodified, final saved frame). `mid_rel_l2` is a supplementary diagnostic (this script only) "
        "comparing FD's own mid-activation frame against FEM's closest-in-time frame, to check whether "
        "the Phase 0 note's quiescent-final-frame concern is live for these specific cases.\n",
        "| case | fd_blocked | fem_blocked | block_agrees | final_rel_l2 | mid_rel_l2 | passes |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['case']} | {r['fd_blocked']} | {r['fem_blocked']} | {r['block_agrees']} | "
                      f"{r['rel_l2']:.4f} | {r['mid_rel_l2']:.4f} | {r['passes']} |")
    lines.append("")
    lines.append(f"**{n_pass}/{len(rows)} certified** at Phase 4's actual (D, r) values.")
    quiescent_flag = any(np.isfinite(r["rel_l2"]) and r["rel_l2"] == 0.0 and np.isfinite(r["mid_rel_l2"]) and r["mid_rel_l2"] > 1e-6 for r in rows)
    if quiescent_flag:
        lines.append("\n**Phase 0's quiescent-final-frame concern is CONFIRMED live here**: at least one case has "
                      "`final_rel_l2=0.0` but a materially nonzero `mid_rel_l2` -- the official final-frame metric "
                      "is not exercising real field agreement during propagation for that case.")
    else:
        lines.append("\n`mid_rel_l2` does not materially diverge from `final_rel_l2` for these cases -- the "
                      "quiescent-final-frame concern, while a real risk in general, does not appear to be "
                      "distorting the pass/fail verdicts recorded here.")
    (OUT_DIR / "phase4_gate_report.md").write_text("\n".join(lines) + "\n")

    print(f"\n{n_pass}/{len(rows)} certified. Wrote {OUT_DIR / 'phase4_gate_results.json'} and {OUT_DIR / 'phase4_gate_report.md'}", flush=True)
    return 0 if n_pass == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
