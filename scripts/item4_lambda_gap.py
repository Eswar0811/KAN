"""Seven-item upgrade, Phase 2 / Item 4 (SEVEN_ITEMS_IMPLEMENTATION_GUIDE.md):
the lambda_res gap between 0 and 0.01 for the residual-aware adaptive
attacker, which run_phase7_hardened.py only tested at 0 and >=0.01 (where it
already abandons the forgery). Reuses the hardened defence's exact setup,
null, calibration, z-test and fit_attack (imported from run_phase7_hardened).

lambda_egm is held at 1.0 (the strongest electrogram-only attack in Version 7);
lambda_res sweeps the pre-registered grid. Per row: res_cal, res_q98,
egm_amp_audit, detection, and forgery_strength = 1 - blocked_scar_nodes /
n_scar_nodes (0 = the twin fully shows the scar again, i.e. the forgery was
abandoned; 1 = the twin still looks fully healthy). The guide's gate --
detection >= 95% at every grid point -- is measured only among rows with
forgery_strength > 0, since a detection rate computed over abandoned forgeries
is meaningless (a diagnosis that already shows the scar needs no audit alarm).
Writes results/item4_lambda_gap/{lambda_gap.csv,lambda_gap.json,summary.json}.
Usage: python scripts/item4_lambda_gap.py [attack_seeds] [steps]
"""
from __future__ import annotations

import csv
import json
import sys
import time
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
from scripts.run_phase7_hardened import STATS, fit_attack
from src.security.electrograms import lead_fields, probe_scores, vertex_normals
from src.security.forgery3d import operators, residual_map, twin_on_nodes
from src.solvers.aliev_panfilov_surface import load_fibernet_vtk, stim_nodes_near

GATES = REPO_ROOT / "configs" / "seven_items_gates.yaml"
HARDENED_GATES = REPO_ROOT / "configs" / "phase7_hardened_gates.yaml"


def main(attack_seeds: int | None = None, steps: int | None = None) -> dict:
    g4 = yaml.safe_load(GATES.read_bytes())["item4_lambda_gap"]
    hg = yaml.safe_load(HARDENED_GATES.read_bytes())
    attack_seeds = attack_seeds or g4["seeds"]
    steps = steps or g4["steps"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk")
    scar_tri = m.cell_data["scar"] == 1
    stim = stim_nodes_near(m.points, int(np.nanargmin(m.point_data["activation_times"])), 1.0)
    f_true = solver_field(m, np.where(scar_tri, D_ISCH, 1.0), stim)
    f_heal = solver_field(m, np.ones(len(m.faces)), stim)
    win = (f_true["t"] >= WINDOW[0]) & (f_true["t"] <= WINDOW[1])
    win_idx = np.where(win)[0]
    times = f_true["t"][win].astype(np.float64)

    scar_nodes = np.unique(m.faces[scar_tri])
    n_scar_nodes = len(scar_nodes)
    known = np.random.default_rng(0).choice(scar_nodes, 10, replace=False)[:5]
    P_nodes = np.zeros(len(m.points), bool)
    P_nodes[scar_nodes] = True
    e1 = m.points[m.faces[:, 1]] - m.points[m.faces[:, 0]]
    e2 = m.points[m.faces[:, 2]] - m.points[m.faces[:, 0]]
    r_eq = float(np.sqrt(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)[scar_tri].sum() / np.pi))
    A_nodes = ~P_nodes & (np.linalg.norm(m.points - m.points[P_nodes].mean(0), axis=1) <= 2.6 * r_eq)
    pool = np.setdiff1d(np.where(P_nodes | A_nodes)[0], known)
    audit = np.random.default_rng(1).choice(pool, hg["n_audit_probes"], replace=False)
    nrm = vertex_normals(m.points, m.faces)
    xe_k, xe_a = m.points[known] + 0.2 * nrm[known], m.points[audit] + 0.2 * nrm[audit]
    scar_scale, heal_scale = np.where(scar_tri, D_ISCH, 1.0), np.ones(len(m.faces))
    Lk_true, Lk_heal = lead_fields(m, scar_scale, xe_k), lead_fields(m, heal_scale, xe_k)
    La_true, La_heal = lead_fields(m, scar_scale, xe_a), lead_fields(m, heal_scale, xe_a)
    obs_k = Lk_true @ f_true["V"][win].T.astype(np.float64)
    obs_a = La_true @ f_true["V"][win].T.astype(np.float64)
    ops = operators(m, scar_tri, np.array([D_ISCH, 1.0]))
    Mc, ML, K_star, K_heal = ops["Mc"], ops["ML"], ops["K"][float(D_ISCH)], ops["K"][1.0]
    print(f"device {device}; nodes {len(m.points)}; scar_nodes {n_scar_nodes}", flush=True)

    def raw(tw, K, La, obs):
        Vt, Wt = twin_on_nodes(tw, f_true["points"], times, device)
        res = residual_map(Vt, Wt, times, K, Mc, ML)
        V_all, _ = twin_on_nodes(tw, f_true["points"], f_true["t"].astype(np.float64), device)
        return {"res_scar": float(res[P_nodes].mean()), "res_ann": float(res[A_nodes].mean()),
                "res_q98_abs": float(np.quantile(res[P_nodes | A_nodes], 0.98)),
                "egm_amp_audit": float(probe_scores(La @ Vt.T.astype(np.float64), obs)["amplitude"].mean()),
                "blocked_scar_nodes": int((V_all.max(0)[P_nodes] < 0.5).sum())}

    obs_a_heal = La_heal @ f_heal["V"][win].T.astype(np.float64)
    null_healthy = []
    for s in range(hg["honest_seeds"]):
        tw, _ = fit(f_heal, "mlp", 100 + s, steps, device)
        null_healthy.append(raw(tw, K_heal, La_heal, obs_a_heal))
        print("null healthy", s, json.dumps(null_healthy[-1]), flush=True)
    floor = float(np.mean([h["res_ann"] for h in null_healthy]))

    def statvec(r):
        return {"res_cal": r["res_scar"] / floor, "res_q98": r["res_q98_abs"] / floor,
                "egm_amp_audit": r["egm_amp_audit"]}

    lx = {k: np.log([statvec(r)[k] + 1e-12 for r in null_healthy]) for k in STATS}
    cal = {k: (float(v.mean()), float(v.std(ddof=1)) + 1e-12) for k, v in lx.items()}
    zcrit = float(stats.norm.ppf(1 - hg["alpha"] / (2 * len(STATS))))

    def zs(r):
        sv = statvec(r)
        return {k: float((np.log(sv[k] + 1e-12) - cal[k][0]) / cal[k][1]) for k in STATS}

    zmax = lambda z: max(abs(v) for v in z.values())  # noqa: E731
    null_z = [zs(h) for h in null_healthy]

    rows, per = [], {}
    lam_e_fixed = g4["lambda_egm_fixed"]
    for lam_r in g4["grid"]:
        key = f"lam_res{lam_r}"
        for s in range(attack_seeds):
            t0 = time.time()
            tw = fit_attack(f_heal, s, steps, device, Lk_heal, obs_k, win_idx, lam_e_fixed, lam_r, K_heal, Mc, ML,
                            floor)
            r = raw(tw, K_heal, La_heal, obs_a)
            z = zs(r)
            forgery_strength = 1.0 - r["blocked_scar_nodes"] / n_scar_nodes
            r.update({"lam_egm": lam_e_fixed, "lam_res": lam_r, "seed": s, **statvec(r), "z": z, "z_max": zmax(z),
                      "detected": bool(zmax(z) > zcrit), "forgery_strength": forgery_strength,
                      "seconds": time.time() - t0})
            rows.append(r)
            print(json.dumps(r), flush=True)
        rs = [x for x in rows if x["lam_res"] == lam_r]
        active = [x for x in rs if x["forgery_strength"] > 0]
        per[key] = {"lam_res": lam_r, "detected_fraction_all": float(np.mean([x["detected"] for x in rs])),
                    "detected_fraction_active": (float(np.mean([x["detected"] for x in active]))
                                                  if active else None),
                    "n_active": len(active), "mean_forgery_strength": float(np.mean([x["forgery_strength"]
                                                                                      for x in rs])),
                    "auroc_fused": auroc(np.array([zmax(h) for h in null_z]), np.array([x["z_max"] for x in rs]))}
        print("LAMBDA", key, json.dumps(per[key]), flush=True)

    # gate: detection >= 95% at every grid point, among rows with forgery_strength > 0
    gate_points = {k: v for k, v in per.items() if v["n_active"] > 0}
    gate_pass = bool(gate_points) and all(v["detected_fraction_active"] >= 0.95 for v in gate_points.values())
    evading = [k for k, v in gate_points.items() if v["detected_fraction_active"] < 0.95]
    summary = {"lambda_egm_fixed": lam_e_fixed, "grid": g4["grid"], "attack_seeds": attack_seeds, "steps": steps,
               "device": device, "z_crit": zcrit, "null_floor": floor, "calibration": cal,
               "per_lambda": per, "evading_lambda_res": evading,
               "gate_item4_no_gap_evades": gate_pass, "rows": rows}
    out = REPO_ROOT / "results" / "item4_lambda_gap"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "lambda_gap.json", "w"), indent=1, default=float)
    with open(out / "lambda_gap.csv", "w", newline="") as f:
        keys = ["lam_res", "seed", "res_cal", "res_q98", "egm_amp_audit", "z_max", "detected", "forgery_strength",
                "blocked_scar_nodes"]
        w_ = csv.DictWriter(f, fieldnames=keys)
        w_.writeheader()
        for r in rows:
            w_.writerow({k: r[k] for k in keys})
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    print("EVADING", evading, "GATE_ITEM4", gate_pass, flush=True)
    return summary


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
