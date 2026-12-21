"""Phase 4.3: add the ensemble Kalman baseline to results/paper_numbers.json (section phase4_enkf).
'separated' = the median 95% interval for block data lies entirely below the median interval for slow data (b = 0.12), in the
same placement / probes / noise condition. It compares medians of intervals over repeats, not a per-repeat test.
Run: python scripts/add_enkf_numbers.py   (then scripts/check_paper_numbers.py)"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = "results/kaggle_enkf/enkf.json"
R = json.loads((ROOT / SRC).read_text())
C = R["conditions"]
key = lambda c: (c["placement"], c["probes"], c["noise_pct"])  # noqa: E731
by = {}
for c in C:
    by.setdefault(key(c), {})[c["truth"]] = c
sep = []
for k, d in sorted(by.items()):
    if "block" in d and "b=0.12" in d:
        sep.append({"placement": k[0], "probes": k[1], "noise_pct": k[2],
                    "block_interval": d["block"]["ci95_b_median"], "b012_interval": d["b=0.12"]["ci95_b_median"],
                    "separated": bool(d["block"]["ci95_b_median"][1] < d["b=0.12"]["ci95_b_median"][0])})
sec = {"method": R["method"], "n_ensemble": R["n_ensemble"], "n_mda": R["n_mda"], "t_healthy_total": R["t_healthy_total"],
       "emulator_check": R["emulator_check"],
       "emulator_max_rms_pct_of_healthy_total": max(e["rms_pct_of_healthy_total"] for e in R["emulator_check"]),
       "block_vs_b012_separated": sep, "conditions": C,
       "caveats": ["not a reproduction of Mamajiwala 2026 (not read)", "forward model equals the data generator (no model error)",
                   "truth at the prior boundary: coverage of the block value is capped near 0.5 by construction of the interval",
                   "all-node conditions run 20 repeats, others 100"],
       "status": "primary", "source_file": SRC, "source": SRC,
       "note": "Phase 4.3, design fixed before the run (results/phase4/design_43.md)"}
f = ROOT / "results/paper_numbers.json"
N = json.loads(f.read_text()); N["phase4_enkf"] = sec
f.write_text(json.dumps(N, indent=1))
print("added phase4_enkf;", sum(s["separated"] for s in sep), "of", len(sep), "conditions separate block from b=0.12")
for s in sep:
    print(s["placement"], s["probes"], s["noise_pct"], s["separated"])
