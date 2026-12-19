"""Fixes 1, 8 and 9: write the corrected headline numbers into results/paper_numbers.json, each from a raw result file.

  probe_budget_1pct_heldout      PRIMARY      Version 1 (design b 0.05-0.7, test b 0.03-0.55, fixed before the run)
  probe_budget_1pct_exploratory  EXPLORATORY  Version 2 (designed after Version 1's result was known)
  remote_separation_neural_twins PRIMARY      Fix 8: alternative vs reference remote error, 6 comparisons
  fitting_error_vs_signal        PRIMARY      Fix 9: which network's own fitting error exceeds the 0.40% solver signal
Needs results/phase3_v1, results/phase3_v2 (Fix 2) and results/phase2/remote_separation.json
(python scripts/remote_separation_neural_twins.py). Run:  python scripts/fix_claims_numbers.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "results/paper_numbers.json"
N = json.loads(F.read_text())


def one_pct(version: str):
    d = json.loads((ROOT / f"results/phase3_{version}/results.json").read_text())
    row = next(r for r in d["activation"] if r["pos_mm"] == 0 and abs(r["sigma_frac"] - 0.01) < 1e-9)
    return d, row["rules"]["designed"], row["sigma_ms"]


d1, r1, ms = one_pct("v1")
d2, r2, _ = one_pct("v2")
assert r1["m_test"] is None and r1["worst_test_power_at"]["15"] == 0.167, "Version 1 does not match the logged numbers"
assert r2["m_test"] == 29, "Version 2 does not match the logged numbers"

N["probe_budget_1pct_heldout"] = {
    "value": ">300", "meaning": "probes needed for 95% power at 5% false alarm, activation-time probes, 1% timing error, no position error",
    "power_with_15_designed_probes": r1["worst_test_power_at"]["15"], "power_with_300_designed_probes": r1["worst_test_power_at"]["300"],
    "false_alarm_at_300": r1["false_alarm_at_m"], "design_set_budget": r1["m_design"], "missed_alternative": "b = 0.3",
    "timing_error_ms": ms, "design_b": d1["design"], "test_b": d1["test"], "worst_case_over_test_b": True,
    "source_file": "results/phase3_v1/results.json", "source": "results/phase3_v1/results.json", "status": "primary",
    "note": "design fixed before the run (results/phase3/design.md); the headline probe result"}
N["probe_budget_1pct_exploratory"] = {
    "value": r2["m_test"], "meaning": "same criterion, Version 2 placement (designed after Version 1's result was known)",
    "power_with_15_designed_probes": r2["worst_test_power_at"]["15"], "false_alarm_at_m": r2["false_alarm_at_m"],
    "timing_error_ms": ms, "design_b": d2["design"], "test_b": d2["test"],
    "source_file": "results/phase3_v2/results.json", "source": "results/phase3_v2/results.json", "status": "exploratory",
    "note": "all test b lie inside the design range 0.03-0.7, so it is an easier test; report as exploratory"}

rs = json.loads((ROOT / "results/phase2/remote_separation.json").read_text())
N["remote_separation_neural_twins"] = {**rs["summary"], "by_network": rs["by_network"],
    "reading": "alternative twin's remote error is larger than the reference twin's in every comparison and every seed (paired); "
               "the difference is below the 1% timing error assumed in the probe study",
    "source_file": "results/phase2/remote_separation.json", "source": "results/phase2/remote_separation.json", "status": "primary",
    "note": "from the 96 Phase 2 twins; remote = non-scar nodes >= 5 mm from the scar, % of the healthy total activation time"}

signal = d1["remote_rms_pct_check"]["0.4"]
N["fitting_error_vs_signal"] = {
    "solver_remote_signal_b0.4_pct": signal,
    "by_network": {bb: {"reference_twin_remote_error_pct": rs["by_network"][bb]["reference"]["mean"],
                        "exceeds_signal": bool(rs["by_network"][bb]["reference"]["mean"] > signal)} for bb in rs["by_network"]},
    "source_file": "results/phase2/remote_separation.json", "source": "results/phase2/remote_separation.json", "status": "primary",
    "note": "signal from results/phase3_v1/results.json (remote_rms_pct_check['0.4']); only the MLP exceeds it"}
F.write_text(json.dumps(N, indent=1))
print("wrote 4 sections")
for k in ("probe_budget_1pct_heldout", "probe_budget_1pct_exploratory"):
    print(k, N[k]["value"], N[k]["status"])
print("fitting_error_vs_signal:", {b: (round(v["reference_twin_remote_error_pct"], 3), v["exceeds_signal"]) for b, v in N["fitting_error_vs_signal"]["by_network"].items()}, "signal", round(signal, 3))
