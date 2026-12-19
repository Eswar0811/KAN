"""Phase 4.5: add the channel-scar results to results/paper_numbers.json (section phase4_channel).
Hidden = the smallest remote RMS difference over the b-family is below the 1% timing error (1% of the healthy total = 2.17 ms).
Run: python scripts/add_channel_numbers.py   (then scripts/check_paper_numbers.py)"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = "results/kaggle_channel/all_cases.json"
R = json.loads((ROOT / SRC).read_text())
rows = []
for name, s in R["cases"].items():
    fam = {r["b"]: r for r in s["family"]}
    rem = {b: r["remote_AT_rms_pct_of_healthy_total"] for b, r in fam.items()}
    bmin = min(rem, key=rem.get)
    rows.append({"case": name, "channel_share_of_scar_area": s["channel"]["share_of_scar_area"],
                 "channel_triangles": s["channel"]["channel_triangles"],
                 "true_inactive_scar_nodes": s["true_scar"]["inactive_scar_nodes"], "true_K_own": s["true_scar"]["K_own"],
                 "remote_pct_by_b": {str(b): v for b, v in rem.items()}, "min_remote_pct": rem[bmin], "b_at_min": bmin,
                 "min_remote_ms": rem[bmin] * 16.86 * 12.9 / 100, "hidden_below_1pct": bool(rem[bmin] < 1.0),
                 "min_egm_amplitude_score": min(r["egm_amplitude_score_abs_ln"] for r in s["family"]),
                 "min_egm_downslope_score": min(r["egm_downslope_score_abs_ln"] for r in s["family"])})
sec = {"cases": rows, "n_scar_triangles": R["scar_triangles"], "timing_error_1pct_ms": 0.01 * 16.86 * 12.9,
       "reproduction_check": "case 'none' equals the slow-family solver run (0.468 0.627 0.644 0.399 1.230 2.051)",
       "caveats": ["one scar, one channel line per orientation and width", "channel conductivity healthy (1.0) only",
                   "electrogram probe is the scar vertex nearest the scar centre, which may lie inside the channel",
                   "across_w2 does not conduct: identical to no channel"],
       "status": "supplement", "source_file": SRC, "source": SRC, "note": "Phase 4.5, design fixed before the run (results/phase4/design_45.md)"}
f = ROOT / "results/paper_numbers.json"
N = json.loads(f.read_text()); N["phase4_channel"] = sec
f.write_text(json.dumps(N, indent=1))
for r in rows:
    print("%-11s share %4.0f%%  true inactive %3d  K_own %.2f  min remote %.3f%% at b=%s (%.2f ms)  hidden<1%%: %s  egm amp %.3f slope %.3f" % (
        r["case"], 100 * r["channel_share_of_scar_area"], r["true_inactive_scar_nodes"], r["true_K_own"], r["min_remote_pct"], r["b_at_min"],
        r["min_remote_ms"], r["hidden_below_1pct"], r["min_egm_amplitude_score"], r["min_egm_downslope_score"]))
