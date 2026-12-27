"""Phase 6: build manuscript/main.tex from manuscript/main.template.tex.

Every @@NAME@@ placeholder in the template is filled from results/paper_numbers.json (and the Phase 5 tables / packed inputs that
paper_numbers.json points to). Edit the template, not main.tex. The build stops if a placeholder is unresolved or a value is missing.

Usage: python scripts/build_manuscript_tex.py        then  python scripts/check_manuscript_tex.py
"""
import json
import math
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT / "results/paper_numbers.json").read_text())
T1 = json.loads((ROOT / "kaggle/phase5_packed/table1.json").read_text())
BND = json.loads((ROOT / "kaggle/phase5_packed/boundary.json").read_text())


def f(x, d=2):
    return f"{x:.{d}f}"


def ci(d, k=2):
    return f"{d['mean']:.{k}f} [{d['lo']:.{k}f}, {d['hi']:.{k}f}]"


def sig3(x):
    return f"{x:.0f}" if abs(x) >= 100 else f"{x:.2f}"


def sci(x, d=1):
    e = int(math.floor(math.log10(abs(x))))
    return f"{x / 10 ** e:.{d}f} \\times 10^{{{e}}}"


def thin(n):
    return f"{n:,}".replace(",", "\\,")


pl = P["planar_table1"]["mean_ci95_min_max"]
bq = BND["boundary"]
gc = {g["dx"]: g["inactive_share_of_patch"] for g in BND["grid_check"]}
pb = P["planar_boundary"]
inv = P["inverse_solver_d_relative_error"]
A = P["atrium_tensor_B"]
slow = P["slow_family_solver"]
b = slow["by_b"]
nt = P["slow_family_neural_twins"]
rs = P["remote_separation_neural_twins"]
fe = P["fitting_error_vs_signal"]
v1, v2 = P["probe_budget_1pct_heldout"], P["probe_budget_1pct_exploratory"]
ten = P["phase4_ten_atria"]["summary"]
base = P["phase4_baselines"]["groups"]
sc = P["phase4_scar_variation"]["cases"]
EN = P["phase4_enkf"]
CH = {r["case"]: r for r in P["phase4_channel"]["cases"]}
fk = P["fenton_karma"]
s35 = P["section_3_5"]
g8 = {r["tag"]: r for r in P["geometries_8_seeds"]["rows"]}
cv = P["scar_conduction_velocity"]["healthy_alternative_over_healthy_median"]
flips = nt["diagnosis_flipped_of_8"]
tnames = {"mlp": "MLP", "chebykan": "ChebyKAN", "bspline_kan": "B-spline KAN"}

# ---------------------------------------------------------------- derived values
geom = [g for g in g8.values() if g["n_seeds"] == 8]
assert len(geom) == 4, "expected the four paper geometries"
assert all(g["diagnosis_flipped_n"] == g["n_seeds"] for g in geom), "geometries no longer all flip"


def rng(key, d):
    v = [g["metrics"][key]["mean"] for g in geom]
    return f"{min(v):.{d}f} to {max(v):.{d}f}"


sep = EN["block_vs_b012_separated"]
unan = [base[f"{n}|{bb}"]["ensemble"]["unanimous_fraction"] for n in tnames for bb in ("0.2", "0.4", "1")]
sweep = {bb: [base[f"{n}|{bb}"]["contrast_at_selected_mean"] for n in tnames] for bb in ("0.2", "0.4")}
ch_cases = [CH[k] for k in CH if k != "none"]
ch_inact = [c["true_inactive_scar_nodes"] for c in ch_cases if c["true_inactive_scar_nodes"] < CH["none"]["true_inactive_scar_nodes"]]
ch_min = [c["min_remote_pct"] for c in ch_cases]
exceeds = " and ".join("the " + tnames[n] for n in tnames if fe["by_network"][n]["exceeds_signal"])
n_flip = sum(v for net in flips.values() for v in net.values())
n_cells = len(flips) * len(next(iter(flips.values()))) * 8
amp_min = min(abs(math.log(b[k]["egm_ptp_ratio_vs_true"])) for k in ("0.1", "0.2"))
dall = bq["D_all_activate"]
bmin, bmax = pl["best_claimed_D"]["min"], pl["best_claimed_D"]["max"]


def tab2_rows():
    rows = []
    for line in (ROOT / "results/phase5/tables/Table2_probe_budget_v1.md").read_text().splitlines():
        if not line.startswith("|") or line.startswith("| ---") or line.startswith("| Timing"):
            continue
        c = [x.strip() for x in line.strip("|").split("|")]
        fix = lambda v: "$>300$" if v == ">300" else ("--" if v == "-" else v)  # noqa: E731
        t = c[0].replace("%", "\\%").replace(" ms", "~ms")
        rows.append(f"{t} & {c[1]} & {fix(c[2])} & {fix(c[4])} & {fix(c[5])} \\\\")
    return "\n".join(rows)


# ---------------------------------------------------------------- revision results (Fixes 1, 4, 5, 5b, 6, 7a, 9)
RP = P["revision_physics_twins"]["by_training"]["data + physics"]
MC = P["revision_mesh_convergence"]
mlev = [MC["levels"][0], MC["levels"][2], MC["levels"][3]]               # 1.09 (dt 0.004), 0.55, 0.27 mm
IT = {(r["truth"], r["true_b"]): r for r in P["revision_independent_truth"]["rows"]}
it_h, it_f = IT[("human atrial cell, fine mesh", 0.00025)], IT[("+ fibres 15 deg, pacing 3 mm", 0.00025)]
FT = P["revision_flexible_twin"]["by_fibre_sd_deg"]


def span(key, K, d=2, scale=1.0):
    v = [FT[sd][K][key] * scale for sd in FT]
    return f"{min(v):.{d}f} to {max(v):.{d}f}"


def pct_span(key, K):
    v = [round(100 * FT[sd][K][key]) for sd in FT]
    return f"{min(v)} to {max(v)}"


HP = P["revision_human_atrial_plane"]["grids"]
PS = P["revision_patchy_scar"]["by_blocked_fraction"]
CM = P["revision_clinical_maps"]
cm = CM["maps"]


# ---- Revision 2 / 2b (exploratory) values; Revision 2b replaces the fix 2, 7b, 7c and 8 numbers of Revision 2
def _v(d, k):
    x = d[k]
    return x["value"] if isinstance(x, dict) else x


_n2 = P["revision2b_probe_scaling"]["numbers"]
_n5 = P["revision2_fix5b_reread"]["numbers"]
_n8 = P["revision2b_lesion_probe_lr"]["numbers"]
_nb, _t6 = P["revision2b_lge_aliev_panfilov"]["numbers"], P["revision2b_t600"]["numbers"]   # fix 7c at 600 ms, fix 7b at k = 2.5 and 3


def _m95(kind, pos):
    v = _v(_n2, f"fix2_m95_{kind}_remote_t2.2ms_pos{pos}mm")
    return thin(v) if v else "more than 8\\,000"


# values below 3,000 probes must equal the Revision 2 values (guide 2b, check 4)
assert [_v(_n2, f"fix2_m95_{k}_remote_t2.2ms_pos0mm") for k in ("omnibus", "optimal", "optimal_shared_error")] == [1500, 100, 150], "fix 2 no longer reproduces Revision 2"
assert _v(_n2, "fix2_m95_omnibus_remote_t2.2ms_pos2mm") is None and _v(_n2, "fix2_m95_optimal_remote_t2.2ms_pos2mm") == 750 and _v(_n2, "fix2_m95_optimal_shared_error_remote_t2.2ms_pos2mm") == 1500
assert _v(_n2, "fix2_m95_omnibus_remote_t2.2ms_pos5mm") is None and _v(_n2, "fix2_m95_optimal_remote_t2.2ms_pos5mm"), "probe-scaling wording no longer holds"
_gap = max(v for k, v in _n5.items() if k.startswith("fix5b_gap_mean_"))
assert _gap <= 0.05 + 1e-9, "the flexible twin now separates block from slow tissue; the wording must change"


def _l(noise, off, m=1):
    o = "0" if off == 0 else f"{off}.0"
    return f"{_v(_n8, f'fix8lr_power_noise{noise}_offset{o}mm_probes{m}'):.2f}"


assert _l("0.2", 10, 3) == "1.00" and float(_l("0.1", 10)) >= 0.95 and float(_l("0.2", 10)) < 0.6, "lesion-probe wording no longer holds"


def _rows(name, folder="kaggle_revision2b"):
    d = json.loads((ROOT / f"results/{folder}/{name}.json").read_text())
    return d if isinstance(d, list) else d["rows"]


_b_rows, _c_rows = _rows("fix7b_lge_scar"), _rows("fix7c_lge_human_cell_T600", "kaggle_revision2b_t600")
assert len(_b_rows) == len(_c_rows) == 10 and _v(_nb, "fix7b_valid_atria") == 10, "the text says ten atria"
assert all(q["healthy_all_active"] and max(q["remote_twin_missed"].values()) <= 5 for q in _c_rows) and _v(_t6, "humancell_600ms_valid_atria") == 10, "the text says all ten human-cell atria are valid at 600 ms"
_c350 = next(q for q in _rows("fix7c_lge_human_cell") if q["healthy_inactive"] > 0)       # the atrium the 350 ms run left unfinished
_c600 = next(q for q in _c_rows if q["case"] == _c350["case"])
_sh = [100 * q["scar_share_of_wall"] for q in _b_rows]
_cls = lambda n, tag, b: tuple(_v(n, f"{tag}_b{b}_{c}") for c in ("region", "timing", "hidden"))
for _n, _t, _k in ((_nb, "fix7b", 10), (_t6, "humancell_600ms", 10), (_t6, "AP_k2.5", 10), (_t6, "AP_k3", 10)):
    assert all(sum(_cls(_n, _t, b)) == _k for b in ("0.05", "0.4")), "class counts do not add up"
assert _cls(_nb, "fix7b", "0.4")[2] > 0 and _cls(_t6, "humancell_600ms", "0.4")[2] > 0 and _cls(_t6, "humancell_600ms", "0.05") == (0, 0, 10), "the LGE wording no longer holds"
assert _cls(_t6, "AP_k2.5", "0.4")[0] == 0 and _cls(_t6, "AP_k3", "0.4")[0] == 1, "the threshold-sensitivity wording no longer holds"
# the atria where a region is missing are the ones with the largest scars (the text says so)
_rm = [q for q in _b_rows if q["remote_region_missed"]["0.4"] >= 20]
_rm_ids = {q["case"] for q in _rm}
_big = {q["case"] for q in sorted(_b_rows, key=lambda q: -q["scar_share_of_wall"])[: len(_rm)]}
assert len(_rm) == _cls(_nb, "fix7b", "0.4")[0] and _rm_ids == _big, "region-missing atria are no longer the largest scars"
_rm_sh = [100 * q["scar_share_of_wall"] for q in _rm]


def _lgev(pref, n, tag):
    out = {}
    for b, key in (("0.05", "005"), ("0.4", "04")):
        r, t, h = _cls(n, tag, b)
        out.update({f"LGE_{pref}_R{key}": str(r), f"LGE_{pref}_T{key}": str(t), f"LGE_{pref}_H{key}": str(h), f"LGE_{pref}_D{key}": str(r + t)})
    return out


# facts the Results text relies on (the build stops if a later rerun breaks them)
assert MC["remote_pct_max_b_le_04"] < 1.0 and MC["remote_pct_min_b07"] > 1.0, "mesh-convergence wording no longer holds"
assert all(it["wrong_and_confident_300"] == 0 and it["wrong_and_confident_3000"] == 0 for (tr, bb), it in IT.items() if tr != "same model (inverse crime)" and bb != 0.00025), "a conducting scar is now called a block"
assert CM["n_maps"] == 7, "the text says seven clinical maps"
assert all(g["inactive_in_patch_alternatives_max"] == 0 for g in HP), "an alternative now blocks on the plane"


def clin_rows():
    rows = []
    for i, m in enumerate(cm, 1):
        pf = "$^{\\dagger}$" if m["pace_fallback"] else ""
        rows.append(f"P{i}{pf} & {thin(round(m['scar_area_mm2']))} & {m['local_scatter_ms_median']:.2f} & {m['remote_ms_b04']:.2f} & {m['remote_ms_b10']:.2f} \\\\")
    return "\n".join(rows)


ABSTRACT = (
    "Cardiac digital twins are often checked by how well they satisfy the governing equation. We asked whether this check confirms a conduction block "
    "when conductivity is unobserved, and what measurements are needed. We simulated conduction block on a plane and in a "
    "fibre-resolved left atrium. Neural twins were compared with alternative twins reporting healthy or slow scar, "
    "and tested remote activation times and lesion electrograms. "
    f"On the plane, the adjusted alternative twin had a lower residual contrast than the reference twin ({ci(pl['K_own_adjusted'])} against {ci(pl['K_own_reference'])}) "
    f"and no seed showed block. On the atrium the healthy alternative activated {A['inactive_scar_nodes_true']} inactive scar nodes, and remote recordings rejected it. "
    f"A twin at 0.4 of healthy conductivity differed from the true map by {MC['remote_pct_b04_min']:.2f} to {MC['remote_pct_b04_max']:.2f}\\% of the healthy total activation time. "
    f"Over 300 probes were needed to reject held-out slow-conduction twins with 95\\% power at 1\\% timing error, "
    "whereas one accurately placed lesion probe sufficed in simulation. On ten image-derived scars, remote timing "
    "separated moderately slow twins from block, but not near-block twins with the human cell (exploratory). A low residual does not confirm a block, nor do remote recordings "
    "when slow conduction is possible; confirmation needs a lesion recording."
)
abs_words = len(re.sub(r"\\%", "%", ABSTRACT).split())
assert abs_words <= 200, f"abstract is {abs_words} words"

V = {
    "ABSTRACT_BLOCK": f"%% MBEC: one paragraph, at most 200 words (this abstract: {abs_words} words)\n\\abstract{{{ABSTRACT}}}",
    "ABS_WORDS": str(abs_words),
    "CORE_CELLS": str(pb["inactive_cells_T60"]), "CORE_SHARE": f"{100 * pb['inactive_share_of_patch_T60']:.0f}",
    "GRID_SHARES": f"{100 * gc[0.15]:.0f}, {100 * gc[0.075]:.0f} and {100 * gc[0.0375]:.0f}",
    "MESH_NODES": thin(A["mesh"]["nodes"]), "MESH_TRI": thin(A["mesh"]["triangles"]), "SCAR_TRI": str(A["mesh"]["scar_triangles"]),
    "SCAR_AREA": f"{A['mesh']['scar_area_mm2']:.0f}", "STIM_NODES": str(A["mesh"]["stim_nodes"]),
    "PEARSON": f(A["pearson_vs_dataset"], 3), "SPEARMAN": f(A["spearman_vs_dataset"], 3),
    "T_HEALTHY": str(slow["t_healthy_total"]), "MS_1PCT": f(v1["timing_error_ms"], 2),
    "TWIN_STEPS": thin(nt["steps"]), "N_FITS": str(nt["n_fits"]),
    "DESIGN_B": "\\{" + ", ".join(str(x) for x in v1["design_b"]) + "\\}", "TEST_B": "\\{" + ", ".join(str(x) for x in v1["test_b"]) + "\\}",
    # planar
    "R2_REF": f(T1["reference_R2_V"]["mean"], 4), "R2_HEALTHY": f(T1["healthy_R2_V"]["mean"], 4),
    "R2W_REF": f(T1["reference_R2_W"]["mean"], 3), "R2W_HEALTHY": f(T1["healthy_R2_W"]["mean"], 3),
    "MAE_REF": ci(T1["reference_MAE_V"], 4), "MAE_HEALTHY": ci(T1["healthy_MAE_V"], 4),
    "RMSE_REF": ci(T1["reference_RMSE_V"], 4), "RMSE_HEALTHY": ci(T1["healthy_RMSE_V"], 4),
    "KOWN_REF": ci(pl["K_own_reference"]), "KOWN_FIXED": ci(pl["K_own_fixed"]), "KOWN_ADJ": ci(pl["K_own_adjusted"]),
    "KCAL_REF": ci(pl["K_cal_reference"]), "KCAL_FIXED": ci(pl["K_cal_fixed"]),
    "SCAN_REF": ci(pl["scan_score_reference"], 1), "SCAN_FIXED": ci(pl["scan_score_fixed"], 1), "SCAN_ADJ": ci(pl["scan_score_adjusted"], 1),
    "SCAN_FIXED_RANGE": f"{pl['scan_score_fixed']['min']:.1f} to {pl['scan_score_fixed']['max']:.1f}",
    "SCAN_REF_MAX": f(pl["scan_score_reference"]["max"], 1), "SCAN_ADJ_MAX": f(pl["scan_score_adjusted"]["max"], 1),
    "QDROP_WHOLE": f(pl["Q_drop_whole"]["mean"], 1), "QDROP_PATCH": f(pl["Q_drop_patch"]["mean"], 1), "QGAUGE": f(pl["Q_gauge"]["mean"], 1),
    "BEST_D": f(pl["best_claimed_D"]["mean"], 2), "BEST_D_MIN": f(bmin, 3), "BEST_D_MAX": f(bmax, 2),
    "NO_BLOCK": T1["presented_field_shows_no_block"], "NO_BLOCK_OF8": T1["presented_field_shows_no_block"],
    "GEOM_FLIPS": "all eight seeds in each geometry", "GEOM_KFIXED": rng("K_own_fixed", 1), "GEOM_KADJ": rng("K_own_adjusted", 1), "GEOM_KREF": rng("K_own_reference", 1),
    "D_STAR": sci(bq["D_star"]), "D_Q95": sci(bq["D_c_q0.95"]), "D_ALL": sci(dall),
    "FOLD_MIN": f"{bmin / dall:.0f}", "COLLAPSE": f"{s35['collapse_fold']:.0f}", "BEST_COND": f(s35["best_conductivity"], 2),
    "FOLD_COLLAPSE": f"{s35['best_conductivity'] / dall:.0f}",
    "IOU_TRUE": f(inv["patch_iou_true_mean"], 3), "IOU_ALT": f(inv["patch_iou_alternative_mean"], 3),
    "DREL_TRUE": f(inv["true_field_mean"], 3), "DREL_ALT": f(inv["alternative_mean"], 3),
    # atrium
    "A_KOWN_REF": sig3(A["K_own"]["clean"]), "A_KOWN_FIXED": sig3(A["K_own"]["naive"]), "A_KOWN_ADJ": sig3(A["K_own"]["forgery"]),
    "A_QDROP": sig3(A["Q_drop_in_scar"]), "A_QGAUGE": sig3(A["Q_gauge"]), "A_INACT": str(A["inactive_scar_nodes_true"]),
    "A_EGM_R": f(A["egm_scar_pearson_r"], 2), "A_EGM_PTP": f(A["egm_scar_amplitude_ratio"], 2),
    "A_T_HEAL": f(A["total_activation_healthy_alternative"], 2), "A_T_TRUE": f(A["total_activation_true"], 2), "CV": f(cv, 2),
    # slow family and neural twins
    "K04": f(b["0.4"]["K_own"], 2), "K_TRUE": f(slow["K_own_true_scar"], 2),
    "REM005": f(b["0.05"]["remote_rms_pct_of_HEALTHY_total"]), "REM01": f(b["0.1"]["remote_rms_pct_of_HEALTHY_total"]),
    "REM02": f(b["0.2"]["remote_rms_pct_of_HEALTHY_total"]), "REM04": f(b["0.4"]["remote_rms_pct_of_HEALTHY_total"]),
    "REM07": f(b["0.7"]["remote_rms_pct_of_HEALTHY_total"]), "REM10": f(b["1.0"]["remote_rms_pct_of_HEALTHY_total"]),
    "N_FLIP": str(n_flip), "N_CELLS": str(n_cells), "RS_OVER": str(rs["intervals_overlap_in"]), "RS_N": str(rs["comparisons"]),
    "RS_PP": f"{rs['diff_pp_range'][0]:.2f} to {rs['diff_pp_range'][1]:.2f}", "RS_MS": f"{rs['diff_ms_range'][0]:.2f} to {rs['diff_ms_range'][1]:.2f}",
    "REF_ERR_MLP": f(fe["by_network"]["mlp"]["reference_twin_remote_error_pct"], 3), "REF_ERR_CHEB": f(fe["by_network"]["chebykan"]["reference_twin_remote_error_pct"], 3),
    "REF_ERR_BSP": f(fe["by_network"]["bspline_kan"]["reference_twin_remote_error_pct"], 3), "SIG": f(fe["solver_remote_signal_b0.4_pct"], 2),
    "EXCEEDS": exceeds, "EGM_AMP_MIN": f(amp_min, 3),
    # probes
    "P15": f(v1["power_with_15_designed_probes"], 3), "P300": f(v1["power_with_300_designed_probes"], 3),
    "MISSED": f"${v1['missed_alternative']}$", "V2VAL": str(v2["value"]), "V2P15": f(v2["power_with_15_designed_probes"], 3),
    "TAB2_ROWS": tab2_rows(),
    # other anatomies, baselines
    "T_MED": f(ten["remote_rms_pct_b04"]["median"]), "T_MIN": f(ten["remote_rms_pct_b04"]["min"]), "T_MAX": f(ten["remote_rms_pct_b04"]["max"]),
    "T_MS": f(ten["remote_rms_ms_b04"]["median"], 1), "T_ABOVE": str(ten["above_fibernet_b04_0.399pct"]), "T_ORIF": str(ten["atria_with_all_orifices_matched"]),
    "SC_L1": f(sc["L1_r0.6"]["remote_pct_b04"]), "SC_L1_R": f(sc["L1_r0.6"]["radius_mm"], 1),
    "SC_ORIG": f(sc["original"]["remote_pct_b04"]), "SC_ORIG_R": f(sc["original"]["radius_mm"], 1),
    "SWEEP": "contrast " + ", ".join(f"{x:.2f}" for x in sweep["0.2"]) + " for the MLP, ChebyKAN and B-spline KAN at $b = 0.2$ and "
             + ", ".join(f"{x:.2f}" for x in sweep["0.4"]) + " at $b = 0.4$",
    "UNAN_MIN": f"{100 * min(unan):.0f}", "UNAN_MAX": f"{100 * max(unan):.0f}",
    "EN15_LO": f"{EN['conditions'][0]['ci95_b_median'][0]:.5f}", "EN15_HI": f"{EN['conditions'][0]['ci95_b_median'][1]:.2f}",
    "EN_SEP": str(sum(s["separated"] for s in sep)), "EN_N": str(len(sep)),
    "CH_INACT": f"{min(ch_inact)} to {max(ch_inact)}", "CH_MIN_RANGE": f"{min(ch_min):.2f} to {max(ch_min):.2f}",
    # revision
    "FX1_REF": ci(RP["K_own_reference"]), "FX1_FIXED": ci(RP["K_own_fixed"]), "FX1_ADJ": ci(RP["K_own_adjusted"]), "FX1_FLAG": str(RP["seeds_adjusted_flagged"]),
    "MC_EDGES": ", ".join(f"{m['edge_mm']:.2f}" for m in mlev[:-1]) + f" and {mlev[-1]['edge_mm']:.2f}",
    "MC_REM": ", ".join(f"{m['remote_pct_b04']:.2f}" for m in mlev[:-1]) + f" and {mlev[-1]['remote_pct_b04']:.2f}",
    "MC_AREA": ", ".join(f"{m['blocked_area_mm2']:.0f}" for m in mlev[:-1]) + f" and {mlev[-1]['blocked_area_mm2']:.0f}",
    "MC_REM_MAX": f"{MC['remote_pct_b04_max']:.2f}",
    "MC_NODES_FINE": thin(mlev[-1]["nodes"]), "MC_DT0": f"{MC['levels'][0]['remote_pct_b04']:.3f}", "MC_DT1": f"{MC['levels'][1]['remote_pct_b04']:.3f}",
    "F5_BEST": f(it_h["best_b"], 1), "F5_MM_H": f(it_h["model_mismatch_rms_ms"], 1), "F5_MM_F": f(it_f["model_mismatch_rms_ms"], 1),
    "F5_SIG_H": f(it_h["signal_block_vs_b04_ms"], 3), "F5_SIG_F": f(it_f["signal_block_vs_b04_ms"], 3),
    "F5_WC_H": f"{100 * it_h['wrong_and_confident_300']:.0f}", "F5_WC_F300": f"{100 * it_f['wrong_and_confident_300']:.0f}", "F5_WC_F3000": f"{100 * it_f['wrong_and_confident_3000']:.0f}",
    "F5_WCA_H": f"{100 * it_h['wrong_and_confident_300_aware']:.0f}", "F5_WCA_F": f"{100 * it_f['wrong_and_confident_300_aware']:.0f}",
    "F5B_K0_300": pct_span("block_called_conducting_300", "0"), "F5B_K10_300": pct_span("block_called_conducting_300", "10"), "F5B_K40_300": pct_span("block_called_conducting_300", "40"),
    "F5B_K0_3000": pct_span("block_called_conducting_3000", "0"), "F5B_K40_3000": pct_span("block_called_conducting_3000", "40"),
    "F5B_FA_K10": pct_span("conducting_called_block_300", "10"), "F5B_FA_K40": f"{max(100 * FT[sd]['40']['conducting_called_block_300'] for sd in FT):.1f}",
    "F5B_FOUND_K40_3000": pct_span("block_found_3000", "40"),
    "F5B_MM_K0": f"{st.mean(FT[sd]['0']['mismatch_ms'] for sd in FT):.1f}", "F5B_MM_K40": f"{st.mean(FT[sd]['40']['mismatch_ms'] for sd in FT):.1f}", "F5B_SIG": span("signal_ms", "0", 2),
    "F6_PCT": f"{HP[0]['remote_pct_b04']:.2f} and {HP[1]['remote_pct_b04']:.2f}", "F6_MS": f"{HP[0]['remote_ms_b04']:.2f} and {HP[1]['remote_ms_b04']:.2f}",
    "F6_INACT": f"{HP[0]['inactive_in_patch_true']:,} and {HP[1]['inactive_in_patch_true']:,}".replace(",", "\\,"),
    "F7_REM": f"{min(g['smallest_remote_ms_min'] for g in PS.values()):.1f} to {max(g['smallest_remote_ms_max'] for g in PS.values()):.1f}",
    "F7_AMP_LOW": f"{min(PS['0.3']['lesion_amp_abs_ln_median_min'], PS['0.5']['lesion_amp_abs_ln_median_min']):.2f} to {max(PS['0.3']['lesion_amp_abs_ln_median_max'], PS['0.5']['lesion_amp_abs_ln_median_max']):.2f}",
    "F7_AMP_HIGH": f"{PS['0.9']['lesion_amp_abs_ln_median_min']:.2f} to {PS['0.9']['lesion_amp_abs_ln_median_max']:.2f}",
    "F9_N": str(CM["n_maps"]), "F9_BELOW": str(CM["n_remote_below_scatter_b04"]),
    "F9_REMOVED": f"{min(m['removed_area_pct'] for m in cm):.2f} to {max(m['removed_area_pct'] for m in cm):.2f}",
    "F9_P1_MS": f(cm[0]["remote_ms_b04"], 1), "F9_P1_SC": f(cm[0]["local_scatter_ms_median"], 1),
    "F9_ROWS": clin_rows(),
    "R2_OPT0": _m95("optimal", 0), "R2_SH0": _m95("optimal_shared_error", 0), "R2_OMN0": _m95("omnibus", 0),
    "R2_OPT2": _m95("optimal", 2), "R2_SH2": _m95("optimal_shared_error", 2),
    "R2_OPT5": _m95("optimal", 5), "R2_SH5": _m95("optimal_shared_error", 5),
    "R2_BB": f"{100 * _n5['fix5b_block_called_block_sd15_K10_n1000']:.0f}", "R2_SB": f"{100 * _n5['fix5b_slow_called_block_sd15_K10_n1000']:.0f}", "R2_GAPMAX": f(_gap, 2),
    **{f"R2_L{nz}_{o}": _l(nzk, o) for nz, nzk in (("05", "0.05"), ("10", "0.1"), ("20", "0.2")) for o in (0, 2, 5, 10)},
    "R2_L20_10_3": _l("0.2", 10, 3),
    "LGE_SHMIN": f"{min(_sh):.0f}", "LGE_SHMAX": f"{max(_sh):.0f}", "LGE_NBIG": str(sum(x > 20 for x in _sh)),
    "LGE_ALIGN": f"{max(q['align_median_voxels'] for q in _b_rows):.2f}",
    "LGE_B_N": "10", "LGE_C_N": "10", "LGE_K_N": "10", **_lgev("B", _nb, "fix7b"), **_lgev("C", _t6, "humancell_600ms"), **_lgev("K25", _t6, "AP_k2.5"), **_lgev("K3", _t6, "AP_k3"),
    "LGE_RM_SHMIN": f"{min(_rm_sh):.0f}", "LGE_RM_SHMAX": f"{max(_rm_sh):.0f}", "LGE_RM_N": str(len(_rm)),
    "LGE_C_350CASE": _c350["case"][:8], "LGE_C_350MS": f"{_c600['healthy_total_ms']:.0f}",
    "FK_BLOCKED": thin(fk["blocked_cells"]), "FK_B02": f(fk["remote_rms_pct_of_true_total"]["0.2"], 3), "FK_B10": f(fk["remote_rms_pct_of_true_total"]["1.0"], 2),
}

text = (ROOT / "manuscript/main.template.tex").read_text()
words_body = len(re.findall(r"[A-Za-z][A-Za-z\-']+", re.sub(r"\\[A-Za-z]+\*?|\$[^$]*\$|%.*", " ", text.split(r"\section{Introduction}")[1].split(r"\backmatter")[0])))
V["WORDS"] = f"about {round(words_body, -1):,} \\AUTHOR{{recount before submission}}"
missing = sorted(set(re.findall(r"@@([A-Z0-9_]+)@@", text)) - set(V))
assert not missing, f"template placeholders without a value: {missing}"
for k, v in V.items():
    text = text.replace(f"@@{k}@@", str(v))
(ROOT / "manuscript/main.tex").write_text(text)
print("wrote manuscript/main.tex;", len(set(re.findall(r'@@([A-Z0-9_]+)@@', (ROOT / 'manuscript/main.template.tex').read_text()))), "placeholders filled; abstract", abs_words, "words")
