"""Phase 4.1 conductivity-sweep and 4.2 ensemble baselines on the Phase 2 twins. Design: results/phase4/design.md."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.atrium_slow_twins import BACKBONES, D_ISCH, DT, SAVE_EVERY, T_TWIN, WINDOW, crossing_times  # noqa: E402
from src.models.twin3d import FieldTwin3D  # noqa: E402
from src.security.forgery3d import operators, residual_map, twin_on_nodes  # noqa: E402
from src.solvers.aliev_panfilov_surface import (  # noqa: E402
    SurfaceAlievPanfilovSolver, load_fibernet_vtk, stim_nodes_near)

device = "cuda" if torch.cuda.is_available() else "cpu"
ck_dir = Path("results/atrium_slow_twins")
m = load_fibernet_vtk("data/la_fibernet/LA_model.vtk")
tri = m.cell_data["scar"] == 1
stim = stim_nodes_near(m.points, int(np.nanargmin(m.point_data["activation_times"])), 1.0)
scar = np.zeros(len(m.points), bool)
scar[np.unique(m.faces[tri])] = True
e1, e2 = (m.points[m.faces[:, i]] - m.points[m.faces[:, 0]] for i in (1, 2))
r_eq = np.sqrt(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)[tri].sum() / np.pi)
annulus = ~scar & (np.linalg.norm(m.points - m.points[scar].mean(0), axis=1) <= 2.6 * r_eq)
heal = SurfaceAlievPanfilovSolver(m, np.ones(len(tri)), dt=DT, stim_nodes=stim).run(T_TWIN, SAVE_EVERY)
t = heal["t"].astype(np.float64)
total = float(np.nanmax(crossing_times(heal["V"], t)))
win = (t >= WINDOW[0]) & (t <= WINDOW[1])
grid = [float(D_ISCH), 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
ops = operators(m, tri, np.array(grid))
P = m.points.astype(np.float32)
print("healthy total", round(total, 2), "scar nodes", int(scar.sum()), "device", device, flush=True)
rows, groups = [], {}
for bb in BACKBONES:
    for b in [float(D_ISCH), 0.2, 0.4, 1.0]:
        acts = []
        for s in range(8):
            ck = ck_dir / f"{bb}_b{b:g}_s{s}_20000.pt"
            twin = FieldTwin3D(P.min(0), P.max(0), max(T_TWIN, float(t[-1])), bb).to(device)
            twin.load_state_dict(torch.load(ck, map_location=device))
            with torch.no_grad():
                V, W = twin_on_nodes(twin, P, t, device)
            acts.append(crossing_times(V, t)[scar])
            res = [residual_map(V[win], W[win], t[win], ops["K"][c], ops["Mc"], ops["ML"]) for c in grid]
            k = int(np.argmin([r[scar].mean() for r in res]))
            contrast = [float(r[scar].mean() / r[annulus].mean()) for r in res]
            rows.append({"backbone": bb, "b": b, "seed": s, "selected": grid[k], "contrast_selected": contrast[k],
                         "contrast_reported": contrast[grid.index(b)],
                         "inactive_scar": int(np.isnan(acts[-1]).sum())})
            print("TWIN", json.dumps(rows[-1]), flush=True)
        A = np.array(acts)
        on = np.isfinite(A)
        every = on.all(0)
        sd = A[:, every].std(0, ddof=1) / total * 100 if every.any() else np.array([np.nan])
        g = {"unanimous_fraction": float((every | ~on.any(0)).mean()), "nodes_active_in_all": int(every.sum()),
             "mean_active_nodes": float(on.sum(1).mean()), "median_sd_pct": float(np.median(sd)),
             "p90_sd_pct": float(np.percentile(sd, 90))}
        groups[f"{bb}|{b:g}"] = g
        print("ENSEMBLE", bb, f"{b:g}", json.dumps(g), flush=True)
out = Path("results/phase4_baselines")
out.mkdir(parents=True, exist_ok=True)
(out / "summary.json").write_text(json.dumps({"healthy_total": total, "rows": rows, "ensemble": groups}, indent=1))
for key in groups:
    bb, b = key.split("|")
    sel = [r for r in rows if r["backbone"] == bb and f"{r['b']:g}" == b]
    print("SWEEP", bb, b, "selected", [r["selected"] for r in sel], "contrast_at_selected",
          round(float(np.mean([r["contrast_selected"] for r in sel])), 3), "inactive",
          [r["inactive_scar"] for r in sel], flush=True)
print("PHASE4.1-4.2 DONE", len(rows))
