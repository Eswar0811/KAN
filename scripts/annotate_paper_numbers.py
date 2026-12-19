"""Give every section of results/paper_numbers.json the Fix-0 fields: source_file (a path in the repository),
status (primary | exploratory | supplement) and note. Idempotent. Edit STATUS below when a section is added.

  primary      its test was fixed before its result was seen
  exploratory  designed after a result was known; reported, labelled as such
  supplement   goes in the supplementary material
Run:  python scripts/annotate_paper_numbers.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "results/paper_numbers.json"

# section -> (source_file, status, note)
STATUS = {
    "planar_table1": ("results/kaggle_rerun/planar_table1/table1.json", "primary", "8 seeds, corrected equation"),
    "planar_boundary": ("results/kaggle_rerun/planar_boundary_longrun/boundary.json", "primary", "T=60 and 150, grid check"),
    "section_3_5": ("results/kaggle_rerun2/section35_figs/_newfig_numbers.json", "primary", "421-fold"),
    "inverse_solver": ("results/kaggle_rerun/inverse_true_vs_alternative/summary.json", "primary", "6 seeds"),
    "fenton_karma": ("results/kaggle_rerun2/planar_second_model/fk_family.json", "supplement", "second ionic model"),
    "scar_conduction_velocity": ("results/kaggle_part3/atrium_la_sim_maps/la_numbers.json", "primary", "output of la_sim_maps.py as written (Fix 4)"),
    "inverse_solver_d_relative_error": ("results/kaggle_part3/inverse_true_vs_alternative/summary.json", "primary", "d_relative_error, the metric behind the old 0.416 / 0.635 (Fix 5)"),
    "geometries_8_seeds": ("results/kaggle_part3/planar_geometry_sweep/geometries.json", "primary", "four paper geometries, 8 twin seeds; other candidates seed 0 (Fixes 6, 7)"),
    "geometries_seed0": ("results/kaggle_rerun2/planar_geometry_sweep/geometries.json", "supplement", "superseded by geometries_8_seeds; kept for the T=15 history"),
    "atrium_tensor_B": ("results/kaggle_rerun2/atrium_la_sim/summary.json", "primary", "solver level, tensor B"),
    "atrium_scar_conduction_velocity": ("results/kaggle_rerun2/atrium_la_sim/summary.json", "primary",
                                        "re-derived from saved fields, not from la_sim_maps.py (replace in Fix 4)"),
    "slow_family_solver": ("results/kaggle_phase2_full/phase2_full.zip", "primary", "member atrium_slow_conduction/summary.json"),
    "slow_family_neural_twins": ("results/kaggle_phase2_full/phase2_full.zip", "primary",
                                 "member atrium_slow_twins/summary.json; 20000 steps chosen by the pilot rule before the run"),
    "probe_budget_heldout": ("results/phase3_v1/results.json", "primary",
                             "Version 1: design b 0.05-0.7, test b 0.03-0.55, fixed before the run"),
    "probe_budget_heldout_v2": ("results/phase3_v2/results.json", "exploratory",
                                "Version 2: designed after Version 1's result was known"),
    "probe_budget_1pct_heldout": ("results/phase3_v1/results.json", "primary", "Fix 1: the headline probe result"),
    "probe_budget_1pct_exploratory": ("results/phase3_v2/results.json", "exploratory", "Fix 1: designed after Version 1's result"),
    "remote_separation_neural_twins": ("results/phase2/remote_separation.json", "primary", "Fix 8"),
    "fitting_error_vs_signal": ("results/phase2/remote_separation.json", "primary", "Fix 9: only the MLP exceeds the signal"),
    "phase4_scar_variation": ("results/phase4/scar_variation.json", "supplement", "solver level, 3 sizes x 3 places"),
    "phase4_baselines": ("results/phase4/baselines.json", "primary", "design fixed before the run"),
    "phase4_ten_atria": ("results/phase4/ten_atria.json", "primary", "design fixed before the run"),
}

N = json.loads(F.read_text())
for k, (path, status, note) in STATUS.items():
    if k not in N:
        raise SystemExit(f"section {k} is not in {F.name}")
    sec = N[k]
    detail = sec.get("source_detail") or sec.get("source")
    sec["source_detail"] = detail
    sec["source_file"] = path
    sec["status"] = status
    sec["note"] = sec.get("note") if sec.get("note") and k != "geometries_seed0" else note
    sec["source"] = path          # keep the old key, now always a file in the repository
unknown = [k for k in N if not k.startswith("_") and k not in STATUS]
if unknown:
    raise SystemExit(f"sections without a status rule: {unknown}")
F.write_text(json.dumps(N, indent=1))
print("annotated", len(STATUS), "sections")
