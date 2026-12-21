"""Fix 8: do remote activation-time recordings separate the slow-conduction twins from the reference twins?

For each network and b in {0.2, 0.4}: mean remote error (% of healthy total activation time, nodes >= 5 mm from the scar) of the
alternative twin and of the reference twin, each with a 95% t-interval over the 8 seeds; whether the two intervals overlap; and the
difference in percentage points and in ms (one model time unit = 12.9 ms; healthy total 16.86 units, so 1% = 2.175 ms).
Reads results/kaggle_phase2_full/phase2_full.zip (atrium_slow_twins/summary.json). Writes results/phase2/remote_separation.json.
Run:  python scripts/remote_separation_neural_twins.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "results/kaggle_phase2_full/phase2_full.zip"
OUT = ROOT / "results/phase2/remote_separation.json"
MS_PER_PCT = 16.86 * 12.9 / 100.0  # 1% of the healthy total activation time, in ms

with zipfile.ZipFile(ZIP) as z:
    s = json.loads(z.read("atrium_slow_twins/summary.json"))
rows = s["rows"]


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


res = {}
for bb in ("mlp", "chebykan", "bspline_kan"):
    ref = np.array([r["remote_rms_pct"] for r in rows if r["backbone"] == bb and r["reference"]])
    res[bb] = {"reference": dict(zip(("mean", "lo", "hi"), ci(ref)))}
    for b in (0.2, 0.4):
        alt = np.array([r["remote_rms_pct"] for r in rows if r["backbone"] == bb and abs(r["b"] - b) < 1e-9])
        a, r_ = ci(alt), ci(ref)
        d = alt - ref  # paired by seed
        res[bb][f"b={b}"] = {
            "alternative": dict(zip(("mean", "lo", "hi"), a)),
            "intervals_overlap": bool(a[1] <= r_[2] and r_[1] <= a[2]),
            "diff_pp_paired_mean": ci(d)[0], "diff_pp_paired_ci": [ci(d)[1], ci(d)[2]],
            "diff_ms_paired_mean": ci(d)[0] * MS_PER_PCT, "diff_ms_paired_ci": [ci(d)[1] * MS_PER_PCT, ci(d)[2] * MS_PER_PCT],
            "alternative_higher_than_reference_in_seeds": int((d > 0).sum()),
        }
cells = [res[bb][f"b={b}"] for bb in res for b in (0.2, 0.4)]
summary = {
    "comparisons": len(cells), "intervals_overlap_in": int(sum(c["intervals_overlap"] for c in cells)),
    "alternative_higher_in_all_seeds_in": int(sum(c["alternative_higher_than_reference_in_seeds"] == 8 for c in cells)),
    "diff_pp_range": [min(c["diff_pp_paired_mean"] for c in cells), max(c["diff_pp_paired_mean"] for c in cells)],
    "diff_ms_range": [min(c["diff_ms_paired_mean"] for c in cells), max(c["diff_ms_paired_mean"] for c in cells)],
    "largest_diff_below_1pct_timing_error": bool(max(c["diff_pp_paired_mean"] for c in cells) < 1.0),
    "ms_per_pct_of_healthy_total": MS_PER_PCT,
}
OUT.write_text(json.dumps({"source": str(ZIP.relative_to(ROOT)), "summary": summary, "by_network": res}, indent=1))
print(json.dumps(summary, indent=1))
for bb in res:
    for b in (0.2, 0.4):
        c = res[bb][f"b={b}"]
        print(f"{bb:12s} b={b}: ref {res[bb]['reference']['mean']:.3f} [{res[bb]['reference']['lo']:.3f},{res[bb]['reference']['hi']:.3f}]  "
              f"alt {c['alternative']['mean']:.3f} [{c['alternative']['lo']:.3f},{c['alternative']['hi']:.3f}]  overlap={c['intervals_overlap']}  "
              f"diff {c['diff_pp_paired_mean']:.3f} pp = {c['diff_ms_paired_mean']:.2f} ms  higher in {c['alternative_higher_than_reference_in_seeds']}/8 seeds")
