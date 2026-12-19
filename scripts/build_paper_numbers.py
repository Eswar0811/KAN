"""Build results/paper_numbers.json: every number the manuscript prints, each with the file it came from.

Reads only saved result files (results/kaggle_rerun*, later phases add theirs); computes nothing new except
re-derivations that are labelled as such (remote differences on the agreed definition, scar conduction velocity).
Write the paper from this file only.   Run:  python scripts/build_paper_numbers.py

This script makes the Phase-1 sections only. Later sections (inverse D error, slow-family twins, probe budget, Phase 4) were
added to the file by other steps, so by default this writes results/paper_numbers.phase1_rebuild.json and leaves the real
file alone. Pass --force to overwrite sections in results/paper_numbers.json (diff it first).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R1, R2 = ROOT / "results/kaggle_rerun", ROOT / "results/kaggle_rerun2"
import sys
OUT_REAL = ROOT / "results/paper_numbers.json"
FORCE = "--force" in sys.argv
OUT = OUT_REAL if FORCE else ROOT / "results/paper_numbers.phase1_rebuild.json"


def J(p: Path):
    return json.loads(p.read_text())


def src(p: Path) -> str:
    return str(p.relative_to(ROOT))


N: dict = json.loads(OUT_REAL.read_text()) if OUT_REAL.exists() else {}   # merge: keep sections other scripts added
pending: list[str] = []

# ---------------------------------------------------------------- planar, 8 seeds
f = R1 / "planar_table1/table1.json"
t = J(f)
keep = ["K_own_reference", "K_own_fixed", "K_own_adjusted", "K_cal_reference", "K_cal_fixed", "K_cal_adjusted",
        "scan_score_reference", "scan_score_fixed", "scan_score_adjusted", "Q_drop_whole", "Q_drop_patch", "Q_gauge",
        "best_claimed_D", "reference_MAE_V", "reference_RMSE_V", "reference_R2_V", "reference_R2_W", "healthy_MAE_V",
        "healthy_RMSE_V"]
N["planar_table1"] = {"source": src(f), "n_seeds": t["n_seeds"], "mean_ci95_min_max": {
    k: {x: t[k][x] for x in ("mean", "lo", "hi", "min", "max")} for k in keep},
    "presented_field_shows_no_block": t["presented_field_shows_no_block"], "reference_shows_block": t["reference_shows_block"]}

f = R1 / "planar_boundary_longrun/boundary.json"
b = J(f)
by_T = {int(r["T"]): r for r in b["inactive_vs_T"]}
bd = b["boundary"]
N["planar_boundary"] = {"source": src(f), "inactive_cells_T60": by_T[60]["inactive"],
                        "inactive_share_of_patch_T60": by_T[60]["inactive_share_of_patch"],
                        "inactive_cells_T150": by_T[150]["inactive"], "inactive_vs_T": b["inactive_vs_T"],
                        "D_95pct_of_block_remains_up_to": bd["D_c_q0.95"], "D_every_cell_activates_from": bd["D_all_activate"],
                        "grid_check_T30_share_of_patch": {str(g["dx"]): g["inactive_share_of_patch"] for g in b["grid_check"]}}

f = R2 / "section35_figs/_newfig_numbers.json"
s35 = J(f)
N["section_3_5"] = {"source": src(f), "collapse_fold": s35["collapse"], "best_conductivity": s35["D_opt"],
                    "residual_naive": s35["r_naive"], "residual_min": s35["r_min"], "blocked_cells": s35["blocked_cells"]}

f = R1 / "inverse_true_vs_alternative/summary.json"
inv = J(f)
N["inverse_solver"] = {"source": src(f), "n_seeds": inv["n_seeds"], "true_iou_mean": inv["true_iou_mean"],
                       "true_iou_min": min(inv["true_iou"]), "true_iou_max": max(inv["true_iou"]), "true_iou_per_seed": inv["true_iou"],
                       "alternative_iou_mean": inv["alternative_iou_mean"], "alternative_iou_per_seed": inv["alternative_iou"],
                       "mean_relative_conductivity_error_true_field": inv.get("true_D_rel_err_mean"),
                       "mean_relative_conductivity_error_alternative_field": inv.get("alternative_D_rel_err_mean")}
if inv.get("true_D_rel_err_mean") is None:
    pending.append("inverse_solver.mean_relative_conductivity_error_*: not stored in the first Kaggle run; the script now records "
                   "D_rel_err_mean = mean|D_pred-D_true|/D_healthy. Rerun inverse_true_vs_alternative.py on Kaggle (seeds 0-5). "
                   "The old printed values were 0.416 / 0.635; their exact definition is not recorded, so confirm it matches.")

f = R2 / "planar_second_model/fk_family.json"
fk = J(f)
fam = {r["b"]: r for r in fk["family"]}
N["fenton_karma"] = {"source": src(f), "T": fk["T"], "true": fk["true"], "blocked_cells": fk["true"]["inactive_patch_cells"],
                     "remote_rms_pct_of_true_total": {str(k): v["remote_AT_rms_pct_of_total"] for k, v in fam.items()}}

# ---------------------------------------------------------------- geometries (seed 0 only)
f = R2 / "planar_geometry_sweep/geometries.json"
geo = {g["tag"]: g for g in J(f)}
four = ["large_central", "small_central", "large_offset", "small_offset"]
N["geometries_seed0"] = {"source": src(f), "note": "single twin seed (0); rule = some cells inside the patch inactive at T=60; "
                         "the T=15 label is kept as a column only",
                         "four_paper_geometries": {k: {x: geo[k][x] for x in (
                             "radius", "centre_x", "t15_label" if "t15_label" in geo[k] else "classification",
                             "inactive_in_patch_T60", "inactive_share_of_patch_T60", "K_own_reference", "K_own_fixed",
                             "K_own_adjusted", "K_cal_fixed", "K_cal_adjusted", "Q_drop_whole", "Q_drop_patch", "Q_gauge",
                             "best_claimed_D")} for k in four},
                         "ranges_over_four": {x: [min(geo[k][x] for k in four), max(geo[k][x] for k in four)]
                                              for x in ("K_cal_adjusted", "Q_drop_whole", "Q_gauge")},
                         "other_candidates": {k: {x: v[x] for x in ("radius", "centre_x", "inactive_in_patch_T60", "classification")}
                                              for k, v in geo.items() if k not in four}}

# ---------------------------------------------------------------- atrium (tensor B)
f = R2 / "atrium_la_sim/summary.json"
la = J(f)
N["atrium_tensor_B"] = {"source": src(f), "pearson_vs_dataset": la["activation"]["pearson_AT_forged_vs_dataset_eikonal"],
                        "spearman_vs_dataset": la["activation"]["spearman_AT_forged_vs_dataset"],
                        "total_activation_true": la["activation"]["total_activation_time_true"],
                        "total_activation_healthy_alternative": la["activation"]["total_activation_time_forged"],
                        "K_own": la["residual"]["K_own"], "K_cal": la["residual"]["K_cal"],
                        "Q_drop_in_scar": la["residual"]["Q_drop_inpatch"], "Q_drop_whole": la["residual"]["Q_drop_whole"],
                        "Q_gauge": la["residual"]["Q_gauge"], "best_reported_scar_conductivity": la["residual"]["gauge_best_b"],
                        "inactive_scar_nodes_true": la["activation"]["blocked_nodes_true"],
                        "inactive_scar_nodes_alternative": la["activation"]["blocked_nodes_forged"],
                        "egm_scar_pearson_r": la["egm"]["scar"]["pearson_r"], "egm_remote_pearson_r": la["egm"]["remote"]["pearson_r"],
                        "egm_scar_amplitude_ratio": la["egm"]["scar"]["ptp_forged"] / la["egm"]["scar"]["ptp_true"],
                        "egm_scar_relative_L2": la["egm"]["scar"]["rel_l2"], "mesh": la["mesh"]}

fz = np.load(R2 / "atrium_la_sim/fields.npz")
P, F, scar, act = fz["P"].astype(float), fz["F"].astype(int), fz["scar"].astype(bool), fz["act_heal"]
p0, p1, p2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
nrm = np.cross(p1 - p0, p2 - p0); area = 0.5 * np.linalg.norm(nrm, axis=1); nh = nrm / (2 * area[:, None])
G = np.stack([np.cross(nh, p2 - p1), np.cross(nh, p0 - p2), np.cross(nh, p1 - p0)], 1) / (2 * area[:, None, None])
good = np.all(np.isfinite(act[F]), 1)
gn = np.linalg.norm(np.einsum("eia,ei->ea", G, np.nan_to_num(act[F])), axis=1)
cv = np.where(good & (gn > 1e-9), 1.0 / np.maximum(gn, 1e-9), np.nan)
N["atrium_scar_conduction_velocity"] = {
    "source": src(f) + " (fields.npz, act_heal) with la_sim_maps.py's cv_field formula; not a rerun of la_sim_maps.py",
    "median_cv_scar_over_healthy_tissue_for_healthy_alternative": float(np.nanmedian(cv[scar]) / np.nanmedian(cv[~scar])),
    "true_scar_elements_with_finite_activation": f"{int(np.all(np.isfinite(fz['act_true'][F]), 1)[scar].sum())} / {int(scar.sum())}"}

# ---------------------------------------------------------------- slow-conduction family (solver level)
f = R2 / "atrium_slow_conduction/summary.json"
sl = J(f)
z = np.load(R2 / "atrium_slow_conduction/atrium_family.npz")
bs = [float(x) for x in z["bs"]]
t_heal, t_true, at, rem = float(np.nanmax(z["act_b1.0"])), float(z["t_full"]), z["act_true"], z["remote"]
fam_rows = {r["b"]: r for r in sl["family"]}
rows = {}
for bb in bs:
    a = z[f"act_b{bb}"]
    m = rem & np.isfinite(a) & np.isfinite(at)
    rms = float(np.sqrt(np.mean((a[m] - at[m]) ** 2)))
    r = fam_rows[bb]
    rows[str(bb)] = {"K_own": r["K_own"], "inactive_scar_nodes": r["inactive_scar_nodes"],
                     "remote_rms_pct_of_HEALTHY_total": 100 * rms / t_heal, "remote_rms_pct_of_true_total": 100 * rms / t_true,
                     "egm_ptp_ratio_vs_true": r["egm_ptp_ratio_vs_true"], "egm_downslope_ratio_vs_true": r["egm_downslope_ratio_vs_true"]}
N["slow_family_solver"] = {"source": src(f) + " + atrium_family.npz (remote percentages re-derived on the agreed definition: "
                           "non-scar nodes >= 5 mm from the scar, divided by the healthy total)",
                           "K_own_true_scar": sl["true_scar"]["K_own"], "t_healthy_total": t_heal, "t_true_total": t_true, "by_b": rows}

# probe budget: the provisional 200-draw block is superseded by the held-out sections (Phase 3), which other scripts add.
N.pop("probe_budget_PROVISIONAL", None)
pending = []

N["_pending"] = pending
OUT.write_text(json.dumps(N, indent=1))
print("wrote", OUT, "| pending:", len(pending))
if FORCE:
    import subprocess  # re-apply the Fix-0 fields (status, source_file)
    subprocess.run([sys.executable, str(ROOT / "scripts/annotate_paper_numbers.py")], check=True)
