"""Add the GPU-revision results (Fixes 1, 4, 5, 5b, 6, 7a, 9) to results/paper_numbers.json.

Reads only saved result files under results/kaggle_revision/; idempotent (rerun after any new run).
Usage:  python scripts/revision_numbers.py   then   python scripts/check_paper_numbers.py
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/kaggle_revision"
PN = ROOT / "results/paper_numbers.json"
N = json.loads(PN.read_text())


def load(name):
    return json.loads((R / name).read_text())


def sec(source_file, status, note, **kw):
    return dict(source_file=source_file, source=source_file, status=status, note=note, **kw)


def mci(t):  # [mean, lo, hi] -> dict
    return dict(mean=t[0], lo=t[1], hi=t[2])


# ---- Fix 1: twins trained with the physics terms
f1 = load("fix1_physics_twins.json")["summary"]
fix1 = {}
for tr, s in f1.items():
    fix1[tr] = {k: (mci(v) if isinstance(v, list) else v) for k, v in s.items()}
N["revision_physics_twins"] = sec(
    "results/kaggle_revision/fix1_physics_twins.json", "supplement",
    "Fix 1: planar twins retrained with the physics terms (6,000 steps, 8 seeds); mean and 95% interval over seeds. The conclusion is unchanged.",
    n_seeds=8, steps=6000, by_training=fix1)

# ---- Fix 4: mesh and time step
f4 = load("fix4_convergence.json")
N["revision_mesh_convergence"] = sec(
    "results/kaggle_revision/fix4_convergence.json", "primary",
    "Fix 4: the b = 0.4 remote difference (the paper's 0.40 %) depends slightly on the mesh; all alternatives conduct at every level.",
    levels=[dict(edge_mm=r["edge_mm"], nodes=r["nodes"], dt=r["dt"], blocked_area_mm2=r["blocked_area_mm2"],
                 remote_pct_b04=r["remote_pct"]["0.4"], remote_pct_b10=r["remote_pct"]["1.0"],
                 alternatives_all_conduct=r["alternatives_all_conduct"]) for r in f4],
    remote_pct_b04_min=min(r["remote_pct"]["0.4"] for r in f4), remote_pct_b04_max=max(r["remote_pct"]["0.4"] for r in f4),
    all_alternatives_conduct=all(r["alternatives_all_conduct"] for r in f4),
    max_remote_pct_over_all_b_and_levels=max(v for r in f4 for v in r["remote_pct"].values()),
    remote_pct_max_b_le_04=max(v for r in f4 for k, v in r["remote_pct"].items() if float(k) <= 0.4),
    remote_pct_min_b07=min(r["remote_pct"]["0.7"] for r in f4), remote_pct_min_b10=min(r["remote_pct"]["1.0"] for r in f4))

# ---- Fix 5: independent truth
f5 = load("fix5_independent_truth.json")
N["revision_independent_truth"] = sec(
    "results/kaggle_revision/fix5_independent_truth.json", "primary",
    "Fix 5: truth from a different cell model, a finer mesh and perturbed fibres. A true block (b = 0.00025) is read as slow conduction and called conducting with confidence.",
    rows=[dict(truth=r["truth"], true_b=r["true_b"], best_b=r["best_b_all_nodes"], model_mismatch_rms_ms=r["model_mismatch_rms_ms"],
               signal_block_vs_b04_ms=r["signal_block_vs_04_ms"],
               **{f"p_conducting_{k}": r["probes"][k]["mean_prob_conducting"] for k in ("300", "3000", "300_aware")},
               **{f"wrong_and_confident_{k}": r["probes"][k]["wrong_and_confident"] for k in ("300", "3000", "300_aware", "3000_aware")}) for r in f5])

# ---- Fix 5b: a more flexible twin, by fibre error
sdfiles = {5: "fix5b_robustness_sd5.json", 10: "fix5b_robustness_sd10.json", 15: "fix5b_robustness.json"}
by_sd = {}
for sd, fn in sdfiles.items():
    d = load(fn)
    by_sd[str(sd)] = {}
    for K in sorted({r["correction_fields"] for r in d}):
        rr = [r for r in d if r["correction_fields"] == K]
        m = lambda k: st.mean(r[k] for r in rr)  # noqa: E731
        by_sd[str(sd)][str(K)] = dict(
            n_seeds=len(rr), mismatch_ms=m("mismatch_ms"), signal_ms=m("signal_ms"),
            block_called_conducting_300=m("block_called_conducting_300"), block_called_conducting_300_aware=m("block_called_conducting_300_aware"),
            block_found_300=m("block_found_300"), conducting_called_block_300=m("conducting_called_block_300"),
            block_called_conducting_3000=m("block_called_conducting_3000"), block_called_conducting_3000_aware=m("block_called_conducting_3000_aware"),
            block_found_3000=m("block_found_3000"), conducting_called_block_3000=m("conducting_called_block_3000"))
N["revision_flexible_twin"] = sec(
    "results/kaggle_revision/fix5b_robustness.json", "primary",
    "Fix 5b: fibre direction error (5, 10, 15 degrees) with 0, 10 or 40 correction fields in the twin; fractions over 8 seeds x 100 repeats. sd 15 is fix5b_robustness.json; sd 5 and 10 are the *_sd5/_sd10 files.",
    by_fibre_sd_deg=by_sd)

# ---- Fix 6: human atrial cell on a plane
f6 = load("fix6_human_atrial_plane.json")
N["revision_human_atrial_plane"] = sec(
    "results/kaggle_revision/fix6_human_atrial_plane.json", "supplement",
    "Fix 6: human atrial cell (Courtemanche-type) on a 2-D plane, two grids; remote difference at b = 0.4.",
    grids=[dict(dx=r["dx"], healthy_total_ms=r["healthy_total_ms"], inactive_in_patch_true=r["inactive_in_patch"]["0.00025"],
                inactive_in_patch_alternatives_max=max(v for k, v in r["inactive_in_patch"].items() if k != "0.00025"),
                remote_ms_b04=r["remote_ms"]["0.4"], remote_pct_b04=r["remote_pct"]["0.4"], remote_ms_b10=r["remote_ms"]["1.0"],
                lesion_amp_ln_b04=r["lesion_amp_ln"]["0.4"]) for r in f6])

# ---- Fix 7a: patchy scar
f7 = load("fix7_patchy_scar.json")
groups = {}
for bf in sorted({r["blocked_fraction"] for r in f7}):
    rr = [r for r in f7 if r["blocked_fraction"] == bf]
    groups[str(bf)] = dict(n=len(rr), smallest_remote_ms_min=min(r["smallest_remote_ms"] for r in rr), smallest_remote_ms_max=max(r["smallest_remote_ms"] for r in rr),
                           lesion_amp_abs_ln_median_min=min(r["lesion_amp_abs_ln_median"] for r in rr), lesion_amp_abs_ln_median_max=max(r["lesion_amp_abs_ln_median"] for r in rr),
                           twin_inactive_max=max(r["twin_inactive"] for r in rr))
N["revision_patchy_scar"] = sec(
    "results/kaggle_revision/fix7_patchy_scar.json", "supplement",
    "Fix 7a: a patchy scar (30-90 % of scar nodes blocked, 4 random layouts each) against the best uniformly slow twin.", by_blocked_fraction=groups)

# ---- Fix 9: clinical maps
f9 = load("fix9_clinical_maps.json")
maps = []
for r in f9:
    maps.append(dict(map=r["map"], nodes=r["nodes"], scar_area_mm2=r["scar_area_mm2"], scar_nodes=r["scar_nodes"], blocked_nodes=r["blocked_nodes"],
                     healthy_total_ms=r["healthy_total_ms"], local_scatter_ms_median=r["local_scatter_ms_median"],
                     remote_ms_b04=r["remote_ms"]["0.4"], remote_ms_b10=r["remote_ms"]["1.0"], pace_fallback=bool(r.get("pace_fallback")),
                     removed_area_pct=r["clean"]["removed_area_pct"]))
N["revision_clinical_maps"] = sec(
    "results/kaggle_revision/fix9_clinical_maps.json", "exploratory",
    "Fix 9: 7 clinical electroanatomical maps (Zenodo 10726677). Mesh cleaned for a stable step; P6 and P7 are paced from the earliest remote node (their earliest activation lies inside the scar). Isotropic conductivity, one scar threshold.",
    maps=maps, n_maps=len(maps), n_remote_below_scatter_b04=sum(m["remote_ms_b04"] < m["local_scatter_ms_median"] for m in maps))

PN.write_text(json.dumps(N, indent=1))
print("added", [k for k in N if k.startswith("revision_")])
