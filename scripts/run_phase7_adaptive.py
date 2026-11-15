"""Phase 7, Step 7.3 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md): adaptive
adversary. The attacker knows the probe locations and adds an
electrogram-matching loss when training the forged twin; we measure the
residual it must then leak -- the trade-off curve the paper lists as future
work.

FiberNet LA, MLP twins, 6000 steps. 10 scar-node electrodes 1 mm off the
surface: 5 "known" to the attacker, 5 held out. Forged twin = fit to the
healthy field (claims healthy conductivity) + lam * relative MSE between its
claimed electrograms (healthy lead field) and the observed ones (true field,
true lead field) at the known probes. Per lam and seed:
  - detection: amplitude score (|ln ptp ratio|, Phase 7 primary for scar
    probes) and shape score, AUROC forged vs honest at known / held-out probes;
  - leak: Route A in-scar residual under the claimed (healthy) conductivity
    divided by the honest twin's annulus background (Phase 6 ratio_forgery
    definition with b = 1);
  - diagnosis: blocked scar nodes in the forged twin (< 50 = still "healthy").
Writes results/adaptive_adversary/summary.json.
Usage: python scripts/run_phase7_adaptive.py [seeds] [steps]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase5_twins import D_ISCH, T_TWIN, fit
from scripts.run_phase6_forgery3d import solver_field
from src.models.twin3d import FieldTwin3D
from src.security.electrograms import lead_fields, probe_scores, vertex_normals
from src.security.forgery3d import operators, residual_map, twin_on_nodes
from src.solvers.aliev_panfilov_surface import load_fibernet_vtk, stim_nodes_near

LAMBDAS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0]
WINDOW = (2.5, 40.0)


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def fit_adv(f, seed, steps, device, L, obs, win_idx, lam):
    """fit() of run_phase5_twins plus lam * electrogram-matching loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    P = torch.as_tensor(f["points"], device=device)
    tt = torch.as_tensor(f["t"], device=device)
    V = torch.as_tensor(f["V"], device=device)
    W = torch.as_tensor(f["W"], device=device)
    Lt = torch.as_tensor(L, dtype=torch.float32, device=device)
    Ot = torch.as_tensor(obs, dtype=torch.float32, device=device)       # (n_probe, n_window_frames)
    wi = torch.as_tensor(win_idx, device=device)
    scale = Ot.pow(2).mean()
    nt, nn_ = V.shape
    twin = FieldTwin3D(f["points"].min(0), f["points"].max(0), max(T_TWIN, float(f["t"][-1])), "mlp").to(device)
    opt = torch.optim.Adam(twin.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(2500, steps * 5 // 12), gamma=0.3)
    for _ in range(steps):
        ti = torch.as_tensor(rng.integers(0, nt, 4096), device=device)
        pi = torch.as_tensor(rng.integers(0, nn_, 4096), device=device)
        p = P[pi]
        out = twin(p[:, 0:1], p[:, 1:2], p[:, 2:3], tt[ti].view(-1, 1))
        loss = ((out[:, 0] - V[ti, pi]) ** 2 + (out[:, 1] - W[ti, pi]) ** 2).mean()
        if lam > 0:
            k = torch.as_tensor(rng.choice(len(win_idx), 4, replace=False), device=device)
            x = P.repeat(4, 1)
            tcol = tt[wi[k]].repeat_interleave(nn_).view(-1, 1)
            vv = twin(x[:, 0:1], x[:, 1:2], x[:, 2:3], tcol)[:, 0].view(4, nn_)
            loss = loss + lam * ((Lt @ vv.T - Ot[:, k]) ** 2).mean() / scale
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return twin


def main(n_seeds: int = 5, steps: int = 6000) -> dict:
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
    probes = np.random.default_rng(0).choice(scar_nodes, 10, replace=False)
    known, held = probes[:5], probes[5:]
    xe = m.points[probes] + 0.2 * vertex_normals(m.points, m.faces)[probes]    # 1 mm off the surface
    L_true = lead_fields(m, np.where(scar_tri, D_ISCH, 1.0), xe)
    L_heal = lead_fields(m, np.ones(len(m.faces)), xe)
    obs = L_true @ f_true["V"][win].T.astype(np.float64)

    P_nodes = np.zeros(len(m.points), bool)
    P_nodes[scar_nodes] = True
    e1 = m.points[m.faces[:, 1]] - m.points[m.faces[:, 0]]
    e2 = m.points[m.faces[:, 2]] - m.points[m.faces[:, 0]]
    r_eq = float(np.sqrt(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)[scar_tri].sum() / np.pi))
    A_nodes = ~P_nodes & (np.linalg.norm(m.points - m.points[P_nodes].mean(0), axis=1) <= 2.6 * r_eq)
    ops = operators(m, scar_tri, np.array([D_ISCH, 1.0]))
    Mc, ML, K_star, K_heal = ops["Mc"], ops["ML"], ops["K"][float(D_ISCH)], ops["K"][1.0]
    print(f"device {device}; probes known {known.tolist()} held {held.tolist()}; frames {win.sum()}", flush=True)

    def scores(egm):
        s = probe_scores(egm, obs)
        return {k: {"known": float(v[:5].mean()), "held": float(v[5:].mean())} for k, v in s.items() if k != "rel_error"}

    honest, floors = [], []
    for s in range(n_seeds):
        tw, _ = fit(f_true, "mlp", s, steps, device)
        Vi, Wi = twin_on_nodes(tw, f_true["points"], times, device)
        floors.append(float(residual_map(Vi, Wi, times, K_star, Mc, ML)[A_nodes].mean()))
        honest.append(scores(L_true @ Vi.T.astype(np.float64)))
        print("honest", s, json.dumps(honest[-1]), flush=True)

    rows, curve = [], {}
    for lam in LAMBDAS:
        for s in range(n_seeds):
            t0 = time.time()
            tw = fit_adv(f_heal, s, steps, device, L_heal[:5], obs[:5], win_idx, lam)
            Vh, Wh = twin_on_nodes(tw, f_true["points"], times, device)
            res = residual_map(Vh, Wh, times, K_heal, Mc, ML)
            Vh_all, _ = twin_on_nodes(tw, f_true["points"], f_true["t"].astype(np.float64), device)
            row = {"lam": lam, "seed": s, **{f"score_{k}": v for k, v in scores(L_heal @ Vh.T.astype(np.float64)).items()},
                   "leak_ratio": float(res[P_nodes].mean() / floors[s]),
                   "blocked_scar_nodes": int((Vh_all.max(0)[P_nodes] < 0.5).sum()),
                   "rel_l2_to_healthy": float(np.linalg.norm(Vh_all - f_heal["V"]) / np.linalg.norm(f_heal["V"])),
                   "seconds": time.time() - t0}
            row["still_forged"] = bool(row["blocked_scar_nodes"] < 50)
            rows.append(row)
            print(json.dumps(row), flush=True)
        rs = [r for r in rows if r["lam"] == lam]
        c = {"leak_ratio_mean": float(np.mean([r["leak_ratio"] for r in rs])),
             "blocked_scar_nodes_mean": float(np.mean([r["blocked_scar_nodes"] for r in rs])),
             "still_forged_fraction": float(np.mean([r["still_forged"] for r in rs]))}
        for sc in ("amplitude", "shape"):
            for where in ("known", "held"):
                c[f"auroc_{sc}_{where}"] = auroc(np.array([h[sc][where] for h in honest]),
                                                  np.array([r[f"score_{sc}"][where] for r in rs]))
                c[f"score_{sc}_{where}_mean"] = float(np.mean([r[f"score_{sc}"][where] for r in rs]))
        curve[str(lam)] = c
        print("TRADEOFF", lam, json.dumps(c), flush=True)

    summary = {"n_seeds": n_seeds, "steps": steps, "lambdas": LAMBDAS, "known_probes": known.tolist(),
               "held_probes": held.tolist(), "honest": honest, "honest_annulus_floor": floors,
               "curve": curve, "rows": rows}
    out = REPO_ROOT / "results" / "adaptive_adversary"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    return summary


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
