"""Phase 7 follow-up: hardened defence against the adaptive adversary of
scripts/run_phase7_adaptive.py, with pre-registered gates in
configs/phase7_hardened_gates.yaml (its SHA-256 is recorded in the summary).

Why the Phase 7 defence lost (lam 0.3-1): its residual alarm was a fixed
"leak > 1" rule never calibrated on honest twins, the residual was a whole-scar
mean, and the electrogram check used the 5 probes the attacker trained on.
Hardened defence:
  - claim-conditional calibration: the auditor re-simulates the CLAIMED
    conductivity map, fits 10 reference twins to that field and scores them
    against that field's own electrograms; this is the null for any twin making
    the same claim (an auditor never has twins of the true, hidden state);
  - each statistic is log-transformed and z-scored against the null; alarm if
    any |z| > Phi^-1(1 - alpha/6) (two-sided, Bonferroni over 3 statistics);
  - res_cal:  mean in-scar residual under the claimed map / null floor;
  - res_q98:  98th-percentile residual over scar + annulus / null floor
    (electrogram matching under a healthy claim leaves local hot spots);
  - egm_amp_audit: amplitude score at 20 fresh audit probes in scar + annulus
    against the patient's observed electrograms.
False alarms: leave-one-out over 10 honest twins (true field, scar claim)
scored against the scar-claim null.
Revision: v1 calibrated on honest twins of the true field with one-sided
tests; abandoned after the first naive-attack rows (the forged residual sits
far BELOW that null, z ~ -75), see docs/HEART_PHASE7_HARDENED_DEFENCE_REPORT.md.
Stronger attacker: besides lam_egm * electrogram matching at the 5 known
probes, it can add lam_res * the mean squared Route A residual under its
claimed (healthy) map, differentiated through the twin (dV/dt by autograd).
A forged twin that ends with >= 50 blocked scar nodes has given up the forgery.
Writes results/hardened_defence/summary.json.
Usage: python scripts/run_phase7_hardened.py [attack_seeds] [steps]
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

from scripts.run_phase5_twins import D_ISCH, T_TWIN, fit
from scripts.run_phase6_forgery3d import solver_field
from scripts.run_phase7_adaptive import WINDOW, auroc
from src.models.twin3d import FieldTwin3D
from src.security.electrograms import lead_fields, probe_scores, vertex_normals
from src.security.forgery3d import operators, residual_map, twin_on_nodes
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams
from src.solvers.aliev_panfilov_surface import load_fibernet_vtk, stim_nodes_near

GATES = REPO_ROOT / "configs" / "phase7_hardened_gates.yaml"
STATS = ("res_cal", "res_q98", "egm_amp_audit")


def sparse_t(A, device):
    A = A.tocoo()
    return torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data.astype(np.float32), A.shape, device=device).coalesce()


def fit_attack(f, seed, steps, device, L, obs, win_idx, lam_e, lam_r, K, Mc, ML, floor):
    """run_phase7_adaptive.fit_adv plus lam_r * mean (r/ML)^2 / floor^2 under the claimed operator K."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    p = AlievPanfilovParams()
    P = torch.as_tensor(f["points"], device=device)
    tt = torch.as_tensor(f["t"], device=device)
    V = torch.as_tensor(f["V"], device=device)
    W = torch.as_tensor(f["W"], device=device)
    Lt = torch.as_tensor(L, dtype=torch.float32, device=device)
    Ot = torch.as_tensor(obs, dtype=torch.float32, device=device)
    wi = torch.as_tensor(win_idx, device=device)
    Kt, Mt = sparse_t(K, device), sparse_t(Mc, device)
    MLt = torch.as_tensor(ML, dtype=torch.float32, device=device)
    scale = Ot.pow(2).mean()
    nt, nn_ = V.shape
    twin = FieldTwin3D(f["points"].min(0), f["points"].max(0), max(T_TWIN, float(f["t"][-1])), "mlp").to(device)
    opt = torch.optim.Adam(twin.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(2500, steps * 5 // 12), gamma=0.3)
    for _ in range(steps):
        ti = torch.as_tensor(rng.integers(0, nt, 4096), device=device)
        pi = torch.as_tensor(rng.integers(0, nn_, 4096), device=device)
        q = P[pi]
        out = twin(q[:, 0:1], q[:, 1:2], q[:, 2:3], tt[ti].view(-1, 1))
        loss = ((out[:, 0] - V[ti, pi]) ** 2 + (out[:, 1] - W[ti, pi]) ** 2).mean()
        if lam_e > 0 or lam_r > 0:
            k = torch.as_tensor(rng.choice(len(win_idx), 4, replace=False), device=device)
            x = P.repeat(4, 1)
            tcol = tt[wi[k]].repeat_interleave(nn_).view(-1, 1).clone().requires_grad_(lam_r > 0)
            o = twin(x[:, 0:1], x[:, 1:2], x[:, 2:3], tcol)
            vv = o[:, 0].view(4, nn_)
            if lam_e > 0:
                loss = loss + lam_e * ((Lt @ vv.T - Ot[:, k]) ** 2).mean() / scale
            if lam_r > 0:
                dv = torch.autograd.grad(o[:, 0].sum(), tcol, create_graph=True)[0].view(4, nn_)
                ww = o[:, 1].view(4, nn_)
                fr = -p.k * vv * (vv - p.a) * (vv - 1.0) - vv * ww
                r = torch.sparse.mm(Mt, (dv - fr).T) + torch.sparse.mm(Kt, vv.T)
                loss = loss + lam_r * ((r / MLt[:, None]) ** 2).mean() / floor ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return twin


def main(attack_seeds: int | None = None, steps: int | None = None) -> dict:
    gate_text = GATES.read_bytes()
    g = yaml.safe_load(gate_text)
    attack_seeds, steps = attack_seeds or g["attack_seeds"], steps or g["steps"]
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
    known = np.random.default_rng(0).choice(scar_nodes, 10, replace=False)[:5]   # same 5 as run_phase7_adaptive
    P_nodes = np.zeros(len(m.points), bool)
    P_nodes[scar_nodes] = True
    e1 = m.points[m.faces[:, 1]] - m.points[m.faces[:, 0]]
    e2 = m.points[m.faces[:, 2]] - m.points[m.faces[:, 0]]
    r_eq = float(np.sqrt(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)[scar_tri].sum() / np.pi))
    A_nodes = ~P_nodes & (np.linalg.norm(m.points - m.points[P_nodes].mean(0), axis=1) <= 2.6 * r_eq)
    pool = np.setdiff1d(np.where(P_nodes | A_nodes)[0], known)
    audit = np.random.default_rng(1).choice(pool, g["n_audit_probes"], replace=False)
    nrm = vertex_normals(m.points, m.faces)
    xe_k, xe_a = m.points[known] + 0.2 * nrm[known], m.points[audit] + 0.2 * nrm[audit]
    scar_scale, heal_scale = np.where(scar_tri, D_ISCH, 1.0), np.ones(len(m.faces))
    Lk_true, Lk_heal = lead_fields(m, scar_scale, xe_k), lead_fields(m, heal_scale, xe_k)
    La_true, La_heal = lead_fields(m, scar_scale, xe_a), lead_fields(m, heal_scale, xe_a)
    obs_k = Lk_true @ f_true["V"][win].T.astype(np.float64)
    obs_a = La_true @ f_true["V"][win].T.astype(np.float64)
    ops = operators(m, scar_tri, np.array([D_ISCH, 1.0]))
    Mc, ML, K_star, K_heal = ops["Mc"], ops["ML"], ops["K"][float(D_ISCH)], ops["K"][1.0]
    print(f"device {device}; nodes {len(m.points)}; known {known.tolist()}; audit {len(audit)}; frames {win.sum()}",
          flush=True)

    def raw(tw, K, La, obs):
        Vt, Wt = twin_on_nodes(tw, f_true["points"], times, device)
        res = residual_map(Vt, Wt, times, K, Mc, ML)
        V_all, _ = twin_on_nodes(tw, f_true["points"], f_true["t"].astype(np.float64), device)
        return {"res_scar": float(res[P_nodes].mean()), "res_ann": float(res[A_nodes].mean()),
                "res_q98_abs": float(np.quantile(res[P_nodes | A_nodes], 0.98)),
                "egm_amp_audit": float(probe_scores(La @ Vt.T.astype(np.float64), obs)["amplitude"].mean()),
                "blocked_scar_nodes": int((V_all.max(0)[P_nodes] < 0.5).sum())}

    obs_a_heal = La_heal @ f_heal["V"][win].T.astype(np.float64)    # what the healthy claim predicts the probes see
    null = {"scar": [], "healthy": []}
    for claim, f_c, K_c, La_c, obs_c in (("scar", f_true, K_star, La_true, obs_a),
                                         ("healthy", f_heal, K_heal, La_heal, obs_a_heal)):
        for s in range(g["honest_seeds"]):
            tw, _ = fit(f_c, "mlp", 100 + s, steps, device)
            null[claim].append(raw(tw, K_c, La_c, obs_c))
            print("null", claim, s, json.dumps(null[claim][-1]), flush=True)
    floors = {c: float(np.mean([h["res_ann"] for h in rs])) for c, rs in null.items()}

    def statvec(r, claim):
        return {"res_cal": r["res_scar"] / floors[claim], "res_q98": r["res_q98_abs"] / floors[claim],
                "egm_amp_audit": r["egm_amp_audit"]}

    def calib(rows, claim):
        lx = {k: np.log([statvec(r, claim)[k] + 1e-12 for r in rows]) for k in STATS}
        return {k: (float(v.mean()), float(v.std(ddof=1)) + 1e-12) for k, v in lx.items()}

    zcrit = float(stats.norm.ppf(1 - g["alpha"] / (2 * len(STATS))))

    def zs(r, cal, claim):
        sv = statvec(r, claim)
        return {k: float((np.log(sv[k] + 1e-12) - cal[k][0]) / cal[k][1]) for k in STATS}

    def zmax(z):
        return max(abs(v) for v in z.values())

    honest = null["scar"]          # honest twins: true field, scar claim
    cal_s = calib(honest, "scar")
    loo_alarms = sum(zmax(zs(honest[i], calib(honest[:i] + honest[i + 1:], "scar"), "scar")) > zcrit
                     for i in range(len(honest)))
    cal = calib(null["healthy"], "healthy")
    floor = floors["healthy"]
    null_z = [zs(h, cal, "healthy") for h in null["healthy"]]

    rows, per = [], {}
    for lam_e, lam_r in g["attacks"]:
        key = f"egm{lam_e}_res{lam_r}"
        for s in range(attack_seeds):
            t0 = time.time()
            tw = fit_attack(f_heal, s, steps, device, Lk_heal, obs_k, win_idx, lam_e, lam_r, K_heal, Mc, ML, floor)
            r = raw(tw, K_heal, La_heal, obs_a)
            z = zs(r, cal, "healthy")
            r.update({"attack": key, "lam_egm": lam_e, "lam_res": lam_r, "seed": s, **statvec(r, "healthy"),
                      "z": z, "z_max": zmax(z), "detected": bool(zmax(z) > zcrit),
                      "egm_amp_known": float(probe_scores(Lk_heal @ twin_on_nodes(tw, f_true["points"], times, device)[0]
                                                          .T.astype(np.float64), obs_k)["amplitude"].mean()),
                      "seconds": time.time() - t0})
            r["still_forged"] = bool(r["blocked_scar_nodes"] < 50)
            r["caught"] = bool(r["detected"] or not r["still_forged"])
            rows.append(r)
            print(json.dumps(r), flush=True)
        rs = [x for x in rows if x["attack"] == key]
        per[key] = {"lam_egm": lam_e, "lam_res": lam_r,
                    "detected_fraction": float(np.mean([x["detected"] for x in rs])),
                    "still_forged_fraction": float(np.mean([x["still_forged"] for x in rs])),
                    "caught_fraction": float(np.mean([x["caught"] for x in rs])),
                    "auroc_abs_z": {k: auroc(np.abs([h[k] for h in null_z]), np.abs([x["z"][k] for x in rs]))
                                    for k in STATS},
                    "auroc_fused": auroc(np.array([zmax(h) for h in null_z]), np.array([x["z_max"] for x in rs])),
                    "mean": {k: float(np.mean([x[k] for x in rs])) for k in STATS + ("egm_amp_known",)}}
        print("ATTACK", key, json.dumps(per[key]), flush=True)

    gates = {"every_attack_caught": bool(all(v["caught_fraction"] == 1.0 for v in per.values())),
             "honest_loo_false_alarms_le_1": bool(loo_alarms <= 1)}
    summary = {"gates_file_sha256": hashlib.sha256(gate_text).hexdigest(), "steps": steps, "attack_seeds": attack_seeds,
               "device": device, "known_probes": known.tolist(), "audit_probes": audit.tolist(), "z_crit": zcrit,
               "null_floors": floors, "null": null, "calibration_healthy": cal, "calibration_scar": cal_s,
               "honest_loo_alarms": int(loo_alarms),
               "per_attack": per, "gates": gates, "gate_hardened_pass": bool(all(gates.values())), "rows": rows}
    out = REPO_ROOT / "results" / "hardened_defence"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    print("GATES", json.dumps(gates), "LOO_ALARMS", loo_alarms)
    print("GATE_HARDENED", summary["gate_hardened_pass"])
    return summary


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
