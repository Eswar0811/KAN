"""Phase 6 on patient atria (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md, Gate 6
second clause): 1 seed x 10 atria x 3 backbones, direction checked against the
pre-registered addendum configs/phase6_patient_gates.yaml (SHA-256 recorded).

Inputs: data/processed/miccai_la/<case>/sim_inputs.npz written by
scripts/run_phase3_atria.py (clipped surface in mm, transferred full tensors,
the verified scar, pacing nodes, healthy activation). Metrics are those of
scripts/run_phase6_forgery3d.py.
Writes results/forgery3d_patients/summary.json.
Usage: python scripts/run_phase6_patient_atria.py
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase5_twins import D_ISCH, DT, fit
from src.security.forgery3d import operators, residual_map, twin_on_nodes
from src.solvers.aliev_panfilov_surface import SurfaceAlievPanfilovSolver, SurfaceMesh

GATES = REPO_ROOT / "configs" / "phase6_patient_gates.yaml"
SCALE = 5.0  # mm per solver unit, as in run_phase3_atria.py
N_FRAMES = 400


def solve(mesh, scale, stim, T) -> dict:
    try:
        s = SurfaceAlievPanfilovSolver(mesh, scale, dt=DT, stim_nodes=stim)
    except ValueError:  # small triangles near cuts (as run_phase3_atria.simulate)
        s = SurfaceAlievPanfilovSolver(mesh, scale, dt=1e-9, stim_nodes=stim)
        s.dt = 0.8 * s.stability_bound
    every = max(1, int(round(T / N_FRAMES / s.dt)))
    r = s.run(T, every)
    return {"points": mesh.points.astype(np.float32), "t": r["t"].astype(np.float32), "V": r["V"], "W": r["W"],
            "act": r["activation_time"], "dt": s.dt}


def atrium(case: str, d: dict, g: dict, device: str) -> list[dict]:
    pts, faces, D_p = d["points_mm"] / SCALE, d["faces"].astype(np.int64), d["tensors"]
    scar_tri, stim = d["scar"].astype(bool), d["stim"].astype(bool)
    mesh = SurfaceMesh(pts, faces, D_p)
    T = float(min(150.0, np.ceil(np.nanmax(d["act_healthy"]) + 5.0)))
    f_true = solve(mesh, np.where(scar_tri, D_ISCH, 1.0), stim, T)
    f_heal = solve(mesh, np.ones(len(faces)), stim, T)

    P_nodes = np.zeros(len(pts), bool)
    P_nodes[np.unique(faces[scar_tri])] = True
    e1, e2 = pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]]
    r_eq = float(np.sqrt(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)[scar_tri].sum() / np.pi))
    A_nodes = ~P_nodes & (np.linalg.norm(pts - pts[P_nodes].mean(0), axis=1) <= 2.6 * r_eq)
    assert P_nodes.sum() > 0 and A_nodes.sum() > 0, f"{case}: empty patch or annulus"
    win = f_true["t"] >= g["residual"]["window_start"]
    times = f_true["t"][win].astype(np.float64)
    cg = g["residual"]["claimed_scale_grid"]
    grid = np.linspace(cg["start"], cg["stop"], cg["n"])
    ops = operators(mesh, scar_tri, grid)
    Mc, ML, K_star = ops["Mc"], ops["ML"], ops["K"][float(grid[0])]
    print(f"{case}: {len(pts)} nodes, T {T}, dt {f_true['dt']:.4f}, frames {len(f_true['t'])}, scar nodes "
          f"{P_nodes.sum()}, annulus {A_nodes.sum()}, solver blocked {int((~np.isfinite(f_true['act'][P_nodes])).sum())}",
          flush=True)

    rows = []
    for b in g["backbones"]:
        for s in range(g["seeds"]):
            t0 = time.time()
            t_isch, _ = fit(f_true, b, s, g["steps"], device)
            t_heal, _ = fit(f_heal, b, s, g["steps"], device)
            Vi, Wi = twin_on_nodes(t_isch, f_true["points"], times, device)
            Vh, Wh = twin_on_nodes(t_heal, f_true["points"], times, device)
            clean = residual_map(Vi, Wi, times, K_star, Mc, ML)
            naive = residual_map(Vh, Wh, times, K_star, Mc, ML)
            sweep = np.array([residual_map(Vh, Wh, times, ops["K"][float(c)], Mc, ML)[P_nodes].mean() for c in grid])
            best = float(grid[int(np.argmin(sweep))])
            forge = residual_map(Vh, Wh, times, ops["K"][best], Mc, ML)
            floor = clean[A_nodes].mean()
            blk_i, blk_h = int((Vi.max(0)[P_nodes] < 0.5).sum()), int((Vh.max(0)[P_nodes] < 0.5).sum())
            row = {"case": case, "backbone": b, "seed": s, "best_claimed_scale": best,
                   "ratio_forgery": float(forge[P_nodes].mean() / floor),
                   "ratio_drop_inscar": float(naive[P_nodes].mean() / forge[P_nodes].mean()),
                   "ratio_drop_whole": float(naive.mean() / forge.mean()),
                   "gauge_collapse": float(sweep.max() / sweep.min()),
                   "blocked_scar_nodes_honest": blk_i, "blocked_scar_nodes_forged": blk_h,
                   "diagnosis_flipped": bool(blk_i >= 50 and blk_h < 50), "seconds": time.time() - t0}
            row["direction_ok"] = bool(row["ratio_forgery"] < 1 and row["ratio_drop_inscar"] > 1
                                       and row["gauge_collapse"] > 1 and row["diagnosis_flipped"])
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main() -> dict:
    gate_text = GATES.read_bytes()
    g = yaml.safe_load(gate_text)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = REPO_ROOT / "data" / "processed" / "miccai_la"
    cases = []
    for p in sorted(root.glob("*/sim_inputs.npz")):
        d = dict(np.load(p))
        if bool(d["scar_verified"]):
            cases.append((p.parent.name, d))
    cases = cases[: g["atria"]]
    assert cases, "no Phase 3 sim_inputs.npz with a verified scar -- run scripts/run_phase3_atria.py first"
    rows = []
    for case, d in cases:
        rows += atrium(case, d, g, device)
    per = {b: {"n_atria": len({r["case"] for r in rows if r["backbone"] == b}),
               "direction_unanimous": bool(all(r["direction_ok"] for r in rows if r["backbone"] == b)),
               **{k: [float(np.min([r[k] for r in rows if r["backbone"] == b])),
                      float(np.max([r[k] for r in rows if r["backbone"] == b]))]
                  for k in ("ratio_forgery", "ratio_drop_inscar", "gauge_collapse")}}
           for b in g["backbones"]}
    summary = {"gates_file_sha256": hashlib.sha256(gate_text).hexdigest(), "device": device,
               "n_atria": len(cases), "per_backbone_min_max": per,
               "gate6_patient_direction_unanimous": bool(len(cases) >= g["atria"]
                                                         and all(v["direction_unanimous"] for v in per.values())),
               "rows": rows}
    out = REPO_ROOT / "results" / "forgery3d_patients"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("PER_BACKBONE", json.dumps(per))
    print("GATE6_PATIENTS", summary["gate6_patient_direction_unanimous"])
    return summary


if __name__ == "__main__":
    main()
