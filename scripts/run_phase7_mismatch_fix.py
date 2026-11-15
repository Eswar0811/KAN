"""Fix for the conductivity-mismatch failure of scripts/run_phase7_noise.py,
against the pre-registered gates in configs/phase7_mismatch_fix_gates.yaml.

The hardened defence's audit statistic was egm_amp_audit = mean|ln(ptp_twin/ptp_obs)|.
A global conductivity error (patient healthy tissue = m x nominal) multiplies every
probe's electrogram amplitude by ~the same factor, so every ln-ratio shifts by the
same constant and the mean of its absolute value blows up -- every honest twin is
flagged. Fix: use a SCALE-INVARIANT audit statistic,
    egm_amp_pattern = mean_i |d_i - median_j d_j|,  d_i = ln(ptp_twin_i) - ln(ptp_obs_i),
over the audit probes. A global conductivity error cancels in the deviation from the
median; a real scar's LOCAL amplitude drop (absent in a forgery) does not. res_cal and
res_q98 are unchanged; the null, the two-sided z test and the Bonferroni threshold are
the hardened defence's (configs/phase7_hardened_gates.yaml v2).

Noise is held at sigma = 0.1. Per mismatch m the patient healthy conductivity is
m x nominal (scar unchanged); the auditor only knows nominal. Writes
results/mismatch_fix/summary.json.
Usage: python scripts/run_phase7_mismatch_fix.py [attack_seeds] [steps]
"""
from __future__ import annotations

import hashlib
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
from scripts.run_phase7_hardened import fit_attack
from src.security.electrograms import lead_fields, vertex_normals
from src.security.forgery3d import operators, residual_map, twin_on_nodes
from src.solvers.aliev_panfilov_surface import load_fibernet_vtk, stim_nodes_near

GATES = REPO_ROOT / "configs" / "phase7_mismatch_fix_gates.yaml"
STATS = ("res_cal", "res_q98", "egm_amp_pattern")


def egm_pattern(pred: np.ndarray, obs: np.ndarray) -> float:
    """Scale-invariant audit statistic: mean absolute deviation, from its own median,
    of the per-probe log peak-to-peak ratio. A global amplitude scale cancels."""
    ptp = lambda x: x.max(1) - x.min(1) + 1e-30  # noqa: E731
    d = np.log(ptp(pred)) - np.log(ptp(obs))
    return float(np.mean(np.abs(d - np.median(d))))


def main(attack_seeds: int | None = None, steps: int | None = None) -> dict:
    gate_text = GATES.read_bytes()
    g = yaml.safe_load(gate_text)
    attack_seeds, steps = attack_seeds or g["attack_seeds"], steps or g["steps"]
    sigma = g["sigma"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk")
    scar_tri = m.cell_data["scar"] == 1
    stim = stim_nodes_near(m.points, int(np.nanargmin(m.point_data["activation_times"])), 1.0)
    scale = lambda mm: np.where(scar_tri, D_ISCH, mm)  # noqa: E731
    f_nom = solver_field(m, scale(1.0), stim)                   # nominal scar claim
    f_heal = solver_field(m, np.ones(len(m.faces)), stim)       # nominal healthy claim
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
    probes = np.concatenate([known, audit])                    # rows 0-4 known, 5-24 audit
    nrm = vertex_normals(m.points, m.faces)
    xe = m.points[probes] + 0.2 * nrm[probes]
    L_scar, L_heal = lead_fields(m, scale(1.0), xe), lead_fields(m, np.ones(len(m.faces)), xe)
    ops = operators(m, scar_tri, np.array([D_ISCH, 1.0]))
    Mc, ML, K_star, K_heal = ops["Mc"], ops["ML"], ops["K"][float(D_ISCH)], ops["K"][1.0]
    egm = lambda L, f: L @ f["V"][win].T.astype(np.float64)    # noqa: E731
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
        for s in range(g["null_seeds"]):
            null[claim].append(parts(fit(f_c, "mlp", 100 + s, steps, device)[0], K_c, L_c))
        print("null", claim, "done", flush=True)
    floors = {c: float(np.mean([h["res_ann"] for h in rs])) for c, rs in null.items()}

    patient = {}
    for mm in sorted({float(x) for x in g["mismatches"]}):
        f_act = f_nom if mm == 1.0 else solver_field(m, scale(mm), stim)
        L_act = L_scar if mm == 1.0 else lead_fields(m, scale(mm), xe)
        hon = [parts(fit(f_act, "mlp", 200 + s, steps, device)[0], K_star, L_scar) for s in range(g["honest_seeds"])]
        patient[mm] = {"obs": egm(L_act, f_act), "honest": hon}
        print("honest m", mm, "done", flush=True)

    zcrit = float(stats.norm.ppf(1 - g["alpha"] / (2 * len(STATS))))

    def statvec(p, obs, claim):
        return {"res_cal": p["res_scar"] / floors[claim], "res_q98": p["res_q98_abs"] / floors[claim],
                "egm_amp_pattern": egm_pattern(p["pred"][5:], obs[5:])}

    def calib(vecs):
        lx = {k: np.log([v[k] + 1e-12 for v in vecs]) for k in STATS}
        return {k: (float(x.mean()), float(x.std(ddof=1)) + 1e-12) for k, x in lx.items()}

    def zs(v, cal):
        return {k: float((np.log(v[k] + 1e-12) - cal[k][0]) / cal[k][1]) for k in STATS}

    zmax = lambda z: max(abs(x) for x in z.values())  # noqa: E731

    conditions, rows = {}, []
    for ci, mm in enumerate(sorted({float(x) for x in g["mismatches"]})):
        rng = np.random.default_rng(2000 + ci)
        sd = sigma * rms_ref
        noisy = lambda o: o + rng.normal(0.0, sd, o.shape)  # noqa: E731
        cal_s = calib([statvec(h, noisy(obs_scar_nom), "scar") for h in null["scar"]])
        cal_h = calib([statvec(h, noisy(obs_heal_nom), "healthy") for h in null["healthy"]])
        null_hz = [zs(statvec(h, noisy(obs_heal_nom), "healthy"), cal_h) for h in null["healthy"]]
        obs = patient[mm]["obs"]
        hz = [zs(statvec(h, noisy(obs), "scar"), cal_s) for h in patient[mm]["honest"]]
        alarms = int(sum(zmax(z) > zcrit for z in hz))
        per = {}
        for lam_e, lam_r in g["attacks"]:
            key = f"egm{lam_e}_res{lam_r}"
            rs = []
            for s in range(attack_seeds):
                t0 = time.time()
                o = noisy(obs)
                tw = fit_attack(f_heal, s, steps, device, L_heal[:5], o[:5], win_idx, lam_e, lam_r, K_heal, Mc, ML,
                                floors["healthy"])
                p = parts(tw, K_heal, L_heal)
                z = zs(statvec(p, o, "healthy"), cal_h)
                r = {"m": mm, "attack": key, "seed": s, **statvec(p, o, "healthy"), "z": z, "z_max": zmax(z),
                     "detected": bool(zmax(z) > zcrit), "blocked_scar_nodes": p["blocked_scar_nodes"],
                     "seconds": time.time() - t0}
                r["still_forged"] = bool(r["blocked_scar_nodes"] < 50)
                r["caught"] = bool(r["detected"] or not r["still_forged"])
                rs.append(r)
                print(json.dumps({k: r[k] for k in ("m", "attack", "seed", "z_max", "detected", "caught",
                                                     "blocked_scar_nodes")}), flush=True)
            rows += rs
            per[key] = {"detected_fraction": float(np.mean([r["detected"] for r in rs])),
                        "still_forged_fraction": float(np.mean([r["still_forged"] for r in rs])),
                        "caught_fraction": float(np.mean([r["caught"] for r in rs])),
                        "auroc_fused": auroc(np.array([zmax(h) for h in null_hz]), np.array([r["z_max"] for r in rs])),
                        "z_mean": {k: float(np.mean([r["z"][k] for r in rs])) for k in STATS}}
        c = {"m": mm, "noise_sd": sd, "honest_alarms": alarms,
             "honest_z_mean": {k: float(np.mean([z[k] for z in hz])) for k in STATS},
             "calibration_healthy": cal_h, "calibration_scar": cal_s, "per_attack": per}
        c["pass"] = bool(alarms <= 1 and all(v["caught_fraction"] == 1.0 for v in per.values()))
        conditions[f"m{mm}"] = c
        print("CONDITION", f"m{mm}", "alarms", alarms, "pass", c["pass"],
              {k: [v["detected_fraction"], v["still_forged_fraction"], round(v["z_mean"]["egm_amp_pattern"], 2)]
               for k, v in per.items()}, "honest_egm_z", round(c["honest_z_mean"]["egm_amp_pattern"], 2), flush=True)

    for c in null.values():
        for h in c:
            h.pop("pred")
    for mm in patient:
        patient[mm].pop("obs")
        for h in patient[mm]["honest"]:
            h.pop("pred")
    gate_pass = bool(all(c["pass"] for c in conditions.values()))
    summary = {"gates_file_sha256": hashlib.sha256(gate_text).hexdigest(), "steps": steps, "sigma": sigma,
               "attack_seeds": attack_seeds, "device": device, "z_crit": zcrit, "rms_ref": rms_ref,
               "null_floors": floors, "null": null, "honest": {str(k): v["honest"] for k, v in patient.items()},
               "conditions": conditions, "gate_mismatch_fixed": gate_pass, "rows": rows}
    out = REPO_ROOT / "results" / "mismatch_fix"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    print("GATE_MISMATCH_FIXED", gate_pass)
    return summary


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
