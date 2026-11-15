"""Phase 6 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md): twin-level forgery and
gauge sweep on the FiberNet left atrium, against the pre-registered gates in
configs/phase6_gates.yaml (its SHA-256 is recorded in the summary).

Per backbone and seed: an honest twin fit to the true (scar) field and a
healthy twin fit to the healthy field (the forged state). Residual (Route A,
src/security/forgery3d.py) under claimed scar scale b:
  naive tamper  = healthy twin, b = D*;   forgery = healthy twin, b = argmin
  of its in-scar residual over the claimed grid; honest = scar twin, b = D*.
Metrics (2-D definitions, scripts/g4_seed_geometry_sweep.py): ratio_forgery,
ratio_drop (in scar and whole surface), gauge_collapse, residual contrasts
K_own (each map's own annulus) and K_cal (honest annulus), diagnosis flip.
Writes results/forgery3d/summary.json.
Usage: python scripts/run_phase6_forgery3d.py [steps] [seeds]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase5_twins import BACKBONES, D_ISCH, DT, SAVE_EVERY, T_TWIN, fit
from src.security.forgery3d import mean_ci, operators, residual_map, twin_on_nodes
from src.solvers.aliev_panfilov_surface import SurfaceAlievPanfilovSolver, load_fibernet_vtk, stim_nodes_near

GATES = REPO_ROOT / "configs" / "phase6_gates.yaml"


def solver_field(m, scale, stim) -> dict:
    r = SurfaceAlievPanfilovSolver(m, scale, dt=DT, stim_nodes=stim).run(T_TWIN, SAVE_EVERY)
    return {"points": m.points.astype(np.float32), "t": r["t"].astype(np.float32), "V": r["V"], "W": r["W"],
            "act": r["activation_time"]}


def main(steps: int = 6000, n_seeds: int | None = None) -> dict:
    gate_text = GATES.read_bytes()
    g = yaml.safe_load(gate_text)
    n_seeds = n_seeds or g["seeds"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk")
    scar_tri = m.cell_data["scar"] == 1
    stim = stim_nodes_near(m.points, int(np.nanargmin(m.point_data["activation_times"])), 1.0)
    f_true = solver_field(m, np.where(scar_tri, D_ISCH, 1.0), stim)
    f_heal = solver_field(m, np.ones(len(m.faces)), stim)

    P_nodes = np.zeros(len(m.points), bool)
    P_nodes[np.unique(m.faces[scar_tri])] = True
    e1 = m.points[m.faces[:, 1]] - m.points[m.faces[:, 0]]
    e2 = m.points[m.faces[:, 2]] - m.points[m.faces[:, 0]]
    scar_area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)[scar_tri].sum()
    r_eq = float(np.sqrt(scar_area / np.pi))
    cen = m.points[P_nodes].mean(0)
    A_nodes = ~P_nodes & (np.linalg.norm(m.points - cen, axis=1) <= 2.6 * r_eq)
    assert P_nodes.sum() > 0 and A_nodes.sum() > 0, "empty patch or annulus"

    w0, w1 = g["residual"]["window"]
    win = (f_true["t"] >= w0) & (f_true["t"] <= w1)
    times = f_true["t"][win].astype(np.float64)
    cg = g["residual"]["claimed_scale_grid"]
    grid = np.linspace(cg["start"], cg["stop"], cg["n"])
    ops = operators(m, scar_tri, grid)
    Mc, ML, K_star = ops["Mc"], ops["ML"], ops["K"][float(grid[0])]
    print(f"device {device}; scar nodes {P_nodes.sum()}, annulus nodes {A_nodes.sum()}, r_eq {r_eq:.3f}; "
          f"window frames {win.sum()}", flush=True)

    maps_dir = REPO_ROOT / "results" / "forgery3d"
    maps_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in BACKBONES:
        if b not in g["backbones"]:
            continue
        for s in range(n_seeds):
            t_isch, _ = fit(f_true, b, s, steps, device)
            t_heal, _ = fit(f_heal, b, s, steps, device)
            Vi, Wi = twin_on_nodes(t_isch, f_true["points"], times, device)
            Vh, Wh = twin_on_nodes(t_heal, f_true["points"], times, device)
            clean = residual_map(Vi, Wi, times, K_star, Mc, ML)
            naive = residual_map(Vh, Wh, times, K_star, Mc, ML)
            sweep = np.array([residual_map(Vh, Wh, times, ops["K"][float(c)], Mc, ML)[P_nodes].mean() for c in grid])
            best = float(grid[int(np.argmin(sweep))])
            forge = residual_map(Vh, Wh, times, ops["K"][best], Mc, ML)
            floor = clean[A_nodes].mean()
            if s == 0:  # residual maps for the Phase 9 figure
                np.savez_compressed(maps_dir / f"maps_{b}.npz", points=m.points, faces=m.faces, scar_nodes=P_nodes,
                                    clean=clean, naive=naive, forgery=forge, best_claimed_scale=best)
            Vi_all, _ = twin_on_nodes(t_isch, f_true["points"], f_true["t"].astype(np.float64), device)
            Vh_all, _ = twin_on_nodes(t_heal, f_true["points"], f_true["t"].astype(np.float64), device)
            blk_i, blk_h = int((Vi_all.max(0)[P_nodes] < 0.5).sum()), int((Vh_all.max(0)[P_nodes] < 0.5).sum())
            row = {"backbone": b, "seed": s, "best_claimed_scale": best,
                   "ratio_forgery": float(forge[P_nodes].mean() / floor),
                   "ratio_drop_inscar": float(naive[P_nodes].mean() / forge[P_nodes].mean()),
                   "ratio_drop_whole": float(naive.mean() / forge.mean()),
                   "gauge_collapse": float(sweep.max() / sweep.min()),
                   "K_own": {k: float(x[P_nodes].mean() / x[A_nodes].mean()) for k, x in
                             (("honest", clean), ("naive", naive), ("forgery", forge))},
                   "K_cal": {k: float(x[P_nodes].mean() / floor) for k, x in
                             (("honest", clean), ("naive", naive), ("forgery", forge))},
                   "blocked_scar_nodes_honest": blk_i, "blocked_scar_nodes_forged": blk_h,
                   "diagnosis_flipped": bool(blk_i >= 50 and blk_h < 50)}
            rows.append(row)
            print(json.dumps(row), flush=True)

    per = {}
    for b in g["backbones"]:
        rs = [r for r in rows if r["backbone"] == b]
        st = {k: mean_ci([r[k] for r in rs]) for k in ("ratio_forgery", "ratio_drop_inscar", "ratio_drop_whole",
                                                         "gauge_collapse")}
        st["gates"] = {
            "ratio_forgery_ci_high_below_1": bool(st["ratio_forgery"]["ci_high"] < 1.0),
            "ratio_drop_inscar_ci_low_above_1": bool(st["ratio_drop_inscar"]["ci_low"] > 1.0),
            "gauge_collapse_ci_low_above_1": bool(st["gauge_collapse"]["ci_low"] > 1.0),
            "diagnosis_flipped_all_seeds": bool(rs and all(r["diagnosis_flipped"] for r in rs)),
        }
        per[b] = st
    summary = {"gates_file_sha256": hashlib.sha256(gate_text).hexdigest(), "steps": steps, "n_seeds": n_seeds,
               "device": device, "scar_nodes": int(P_nodes.sum()), "annulus_nodes": int(A_nodes.sum()),
               "r_eq_units": r_eq, "per_backbone": per,
               "gate6_all_backbones_pass": bool(per and all(all(v["gates"].values()) for v in per.values())),
               "rows": rows}
    out = REPO_ROOT / "results" / "forgery3d"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("PER_BACKBONE", json.dumps({b: {k: (v if k == "gates" else {kk: round(vv, 4) for kk, vv in v.items()})
                                          for k, v in st.items()} for b, st in per.items()}))
    print("GATE6", summary["gate6_all_backbones_pass"])
    return summary


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
