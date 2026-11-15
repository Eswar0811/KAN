"""Seven-item upgrade, Phase 3 / Item 3 (SEVEN_ITEMS_IMPLEMENTATION_GUIDE.md):
joint measurement-noise x conductivity-mismatch stress grid (7 sigma x 5
mismatch = 35 cells), instead of varying one factor at a time as
run_phase7_noise.py / run_phase7_mismatch_fix.py did.

Twins are fit ONCE per mismatch level (not per cell): 10 claim-conditional null
twins (nominal, shared across the whole grid), 5 honest twins and 5 forged
twins (electrogram-only attack, lam_egm=1.0, lam_res=0 -- the Version-7
evasion-window attack) per mismatch value. Noise is then a pure audit-side
perturbation applied post-hoc to the observations at scoring time, reused
across all 7 sigma values without retraining -- exactly the guide's "reuse
honest and forged twins, only change the audit-side noise and scale".

Per cell: AUROC (honest vs forged z_max, and per statistic) for the hardened
defence's res_cal / res_q98 / egm_amp_pattern (scale-invariant, the mismatch
fix) plus a reported-only control, egm_amp_audit_noninvariant (the original,
pre-fix statistic), to show what the invariant buys at this join of noise and
mismatch. False-alarm rate = honest twins with z_max > z_crit; detection
rate = forged twins with z_max > z_crit.
Writes results/item3_joint/{joint_grid.csv,joint_grid.json,summary.json}.
Usage: python scripts/item3_joint_grid.py [seeds] [steps]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase5_twins import D_ISCH, fit
from scripts.run_phase6_forgery3d import solver_field
from scripts.run_phase7_adaptive import WINDOW, auroc
from scripts.run_phase7_hardened import fit_attack
from scripts.run_phase7_mismatch_fix import egm_pattern
from src.security.electrograms import lead_fields, vertex_normals
from src.security.forgery3d import operators, residual_map, twin_on_nodes
from src.solvers.aliev_panfilov_surface import load_fibernet_vtk, stim_nodes_near

GATES = REPO_ROOT / "configs" / "seven_items_gates.yaml"
HARDENED_GATES = REPO_ROOT / "configs" / "phase7_hardened_gates.yaml"
STATS = ("res_cal", "res_q98", "egm_amp_pattern")
LAM_EGM, LAM_RES = 1.0, 0.0   # the single forged-twin family reused across the whole grid


def egm_noninvariant(pred: np.ndarray, obs: np.ndarray) -> float:
    ptp = lambda x: x.max(1) - x.min(1) + 1e-30  # noqa: E731
    return float(np.mean(np.abs(np.log(ptp(pred)) - np.log(ptp(obs)))))


def main(seeds: int | None = None, steps: int | None = None) -> dict:
    g3 = yaml.safe_load(GATES.read_bytes())["item3_joint_grid"]
    hg = yaml.safe_load(HARDENED_GATES.read_bytes())
    seeds = seeds or g3["seeds"]
    steps = steps or hg["steps"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk")
    scar_tri = m.cell_data["scar"] == 1
    stim = stim_nodes_near(m.points, int(np.nanargmin(m.point_data["activation_times"])), 1.0)
    scale = lambda mm: np.where(scar_tri, D_ISCH, mm)  # noqa: E731
    f_nom = solver_field(m, scale(1.0), stim)
    f_heal = solver_field(m, np.ones(len(m.faces)), stim)
    win = (f_nom["t"] >= WINDOW[0]) & (f_nom["t"] <= WINDOW[1])
    win_idx = np.where(win)[0]
    times = f_nom["t"][win].astype(np.float64)

    scar_nodes = np.unique(m.faces[scar_tri])
    known = np.random.default_rng(0).choice(scar_nodes, 10, replace=False)[:5]
    P_nodes = np.zeros(len(m.points), bool)
    P_nodes[scar_nodes] = True
    e1 = m.points[m.faces[:, 1]] - m.points[m.faces[:, 0]]
    e2 = m.points[m.faces[:, 2]] - m.points[m.faces[:, 0]]
    r_eq = float(np.sqrt(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)[scar_tri].sum() / np.pi))
    A_nodes = ~P_nodes & (np.linalg.norm(m.points - m.points[P_nodes].mean(0), axis=1) <= 2.6 * r_eq)
    audit = np.random.default_rng(1).choice(np.setdiff1d(np.where(P_nodes | A_nodes)[0], known), 20, replace=False)
    probes = np.concatenate([known, audit])
    nrm = vertex_normals(m.points, m.faces)
    xe = m.points[probes] + 0.2 * nrm[probes]
    L_scar, L_heal = lead_fields(m, scale(1.0), xe), lead_fields(m, np.ones(len(m.faces)), xe)
    ops = operators(m, scar_tri, np.array([D_ISCH, 1.0]))
    Mc, ML, K_star, K_heal = ops["Mc"], ops["ML"], ops["K"][float(D_ISCH)], ops["K"][1.0]
    egm = lambda L, f: L @ f["V"][win].T.astype(np.float64)  # noqa: E731
    obs_scar_nom, obs_heal_nom = egm(L_scar, f_nom), egm(L_heal, f_heal)
    rms_ref = float(np.median(np.sqrt((obs_scar_nom[5:] ** 2).mean(1))))
    print(f"device {device}; nodes {len(m.points)}; frames {win.sum()}; rms_ref {rms_ref:.4g}", flush=True)

    def parts(tw, K, L):
        Vt, Wt = twin_on_nodes(tw, f_nom["points"], times, device)
        res = residual_map(Vt, Wt, times, K, Mc, ML)
        V_all, _ = twin_on_nodes(tw, f_nom["points"], f_nom["t"].astype(np.float64), device)
        return {"res_scar": float(res[P_nodes].mean()), "res_ann": float(res[A_nodes].mean()),
                "res_q98_abs": float(np.quantile(res[P_nodes | A_nodes], 0.98)),
                "pred": L @ Vt.T.astype(np.float64), "blocked_scar_nodes": int((V_all.max(0)[P_nodes] < 0.5).sum())}

    null = {"scar": [], "healthy": []}
    for claim, f_c, K_c, L_c in (("scar", f_nom, K_star, L_scar), ("healthy", f_heal, K_heal, L_heal)):
        for s in range(hg["honest_seeds"]):
            null[claim].append(parts(fit(f_c, "mlp", 100 + s, steps, device)[0], K_c, L_c))
        print("null", claim, "done", flush=True)
    floors = {c: float(np.mean([h["res_ann"] for h in rs])) for c, rs in null.items()}

    patient = {}
    for mm in sorted({float(x) for x in g3["mismatch_grid"]}):
        mm_cond = 1.0 - mm                                  # mismatch_grid is a fraction error; m = 1 - error
        f_act = f_nom if mm_cond == 1.0 else solver_field(m, scale(mm_cond), stim)
        L_act = L_scar if mm_cond == 1.0 else lead_fields(m, scale(mm_cond), xe)
        hon = [parts(fit(f_act, "mlp", 200 + s, steps, device)[0], K_star, L_scar) for s in range(seeds)]
        obs_act = egm(L_act, f_act)
        fwd = [parts(fit_attack(f_heal, s, steps, device, L_heal[:5], obs_act[:5], win_idx, LAM_EGM, LAM_RES,
                                K_heal, Mc, ML, floors["healthy"]), K_heal, L_heal) for s in range(seeds)]
        patient[mm] = {"obs": obs_act, "honest": hon, "forged": fwd}
        print("mismatch", mm, "honest+forged done", flush=True)

    zcrit = float(stats.norm.ppf(1 - hg["alpha"] / (2 * len(STATS))))

    def statvec(p, obs, claim):
        return {"res_cal": p["res_scar"] / floors[claim], "res_q98": p["res_q98_abs"] / floors[claim],
                "egm_amp_pattern": egm_pattern(p["pred"][5:], obs[5:])}

    def calib(vecs):
        lx = {k: np.log([v[k] + 1e-12 for v in vecs]) for k in STATS}
        return {k: (float(x.mean()), float(x.std(ddof=1)) + 1e-12) for k, x in lx.items()}

    def zs(v, cal):
        return {k: float((np.log(v[k] + 1e-12) - cal[k][0]) / cal[k][1]) for k in STATS}

    zmax = lambda z: max(abs(x) for x in z.values())  # noqa: E731

    cells, rows = {}, []
    for si, sigma in enumerate(g3["sigma_grid"]):
        for mi, mm in enumerate(g3["mismatch_grid"]):
            rng = np.random.default_rng(3000 + si * 100 + mi)
            sd = sigma * rms_ref
            noisy = lambda o: o + rng.normal(0.0, sd, o.shape) if sd > 0 else o  # noqa: E731
            cal_s = calib([statvec(h, noisy(obs_scar_nom), "scar") for h in null["scar"]])
            cal_h = calib([statvec(h, noisy(obs_heal_nom), "healthy") for h in null["healthy"]])
            obs = noisy(patient[mm]["obs"])
            hz = [zs(statvec(h, obs, "scar"), cal_s) for h in patient[mm]["honest"]]
            fz = [zs(statvec(h, obs, "healthy"), cal_h) for h in patient[mm]["forged"]]
            h_max, f_max = [zmax(z) for z in hz], [zmax(z) for z in fz]
            h_noninv = [egm_noninvariant(h["pred"][5:], obs[5:]) for h in patient[mm]["honest"]]
            f_noninv = [egm_noninvariant(h["pred"][5:], obs[5:]) for h in patient[mm]["forged"]]
            cell = {"sigma": sigma, "mismatch": mm, "noise_sd": sd,
                    "false_alarm_rate": float(np.mean([z > zcrit for z in h_max])),
                    "detection_rate": float(np.mean([z > zcrit for z in f_max])),
                    "auroc_fused": auroc(np.array(h_max), np.array(f_max)),
                    "auroc_per_stat": {k: auroc(np.array([z[k] for z in hz]), np.array([z[k] for z in fz]))
                                       for k in STATS},
                    "auroc_egm_noninvariant": auroc(np.array(h_noninv), np.array(f_noninv)),
                    "mean_egm_pattern_honest_z": float(np.mean([z["egm_amp_pattern"] for z in hz]))}
            in_region = bool(sigma <= 0.3 and mm <= 0.20)
            cell["in_gated_region"] = in_region
            cell["pass_if_gated"] = (bool(cell["detection_rate"] >= 0.95 and cell["false_alarm_rate"] <= 0.05)
                                     if in_region else None)
            cells[f"sigma{sigma}_mm{mm}"] = cell
            rows.append(cell)
            print("CELL", json.dumps(cell), flush=True)

    gated = [c for c in rows if c["in_gated_region"]]
    gate_pass = bool(gated) and all(c["pass_if_gated"] for c in gated)
    summary = {"sigma_grid": g3["sigma_grid"], "mismatch_grid": g3["mismatch_grid"], "seeds": seeds, "steps": steps,
               "device": device, "z_crit": zcrit, "rms_ref": rms_ref, "lam_egm": LAM_EGM, "lam_res": LAM_RES,
               "cells": cells, "gate_item3_region_ok": gate_pass,
               "n_gated_cells": len(gated), "n_gated_pass": sum(c["pass_if_gated"] for c in gated)}
    out = REPO_ROOT / "results" / "item3_joint"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "joint_grid.json", "w"), indent=1, default=float)
    with open(out / "joint_grid.csv", "w", newline="") as f:
        keys = ["sigma", "mismatch", "false_alarm_rate", "detection_rate", "auroc_fused", "auroc_egm_noninvariant",
                "in_gated_region", "pass_if_gated"]
        w_ = csv.DictWriter(f, fieldnames=keys)
        w_.writeheader()
        for r in rows:
            w_.writerow({k: r[k] for k in keys})
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    print("GATE_ITEM3", gate_pass, "gated", len(gated), "passing", summary["n_gated_pass"], flush=True)
    return summary


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
