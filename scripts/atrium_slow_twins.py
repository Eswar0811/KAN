"""Neural twins for the slow-conduction family on the FiberNet left atrium.

For each network type and seed: one reference twin (true scar, 2.5e-4) and one
alternative twin per reported scar conductivity b. Alternatives are fitted to the
exact solver field for that b and report that same b.

Reported per alternative twin
  inactive_scar       scar nodes whose twin V never reaches 0.5
  K_own               scar / annulus residual under the conductivity it reports
  remote_rms_pct      activation-time difference from the true tissue, non-scar
                      nodes > 5 mm from the scar, % of healthy total activation
  amp, slope          lesion electrogram scores against the true tissue, median
                      over 60 probes 1 mm above interior scar nodes:
                      |ln peak-to-peak ratio| and ln steepest-downslope ratio
The same scores for the reference twin are the comparison level.

Finished fits are cached, so an interrupted run resumes with the same command.

Run:  python scripts/atrium_slow_twins.py [--b 0.2 0.4 1.0] [--seeds 8] [--steps 6000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase5_twins import BACKBONES, D_ISCH, DT, SAVE_EVERY, T_TWIN, fit  # noqa: E402
from src.models.twin3d import FieldTwin3D  # noqa: E402
from src.security.electrograms import lead_fields, vertex_normals  # noqa: E402
from src.security.forgery3d import mean_ci, operators, residual_map, twin_on_nodes  # noqa: E402
from src.solvers.aliev_panfilov_surface import (  # noqa: E402
    SurfaceAlievPanfilovSolver,
    load_fibernet_vtk,
    stim_nodes_near,
)

WINDOW = (2.5, 30.0)  # residual window of configs/phase6_gates.yaml
MM = 5.0  # mm per model unit
N_PROBES = 60


def crossing_times(V: np.ndarray, t: np.ndarray) -> np.ndarray:
    """First crossing of V = 0.5, linear between frames; nan = never."""
    up = V >= 0.5
    k = up.argmax(0)
    j = np.arange(V.shape[1])
    k0 = np.maximum(k - 1, 0)
    v0, v1 = V[k0, j], V[k, j]
    frac = np.where(k > 0, (0.5 - v0) / np.where(v1 == v0, 1.0, v1 - v0), 0.0)
    return np.where(up.any(0), t[k0] + frac * (t[k] - t[k0]), np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=float, nargs="+", default=[0.2, 0.4, 1.0])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/atrium_slow_twins")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    m = load_fibernet_vtk(REPO_ROOT / "data/la_fibernet/LA_model.vtk")  # reading B
    scar_tri = m.cell_data["scar"] == 1
    stim = stim_nodes_near(m.points, int(np.nanargmin(m.point_data["activation_times"])), 1.0)
    scar = np.zeros(len(m.points), bool)
    scar[np.unique(m.faces[scar_tri])] = True
    dist = cKDTree(m.points[scar]).query(m.points)[0] * MM
    remote = ~scar & (dist > 5.0)
    e1, e2 = (m.points[m.faces[:, i]] - m.points[m.faces[:, 0]] for i in (1, 2))
    r_eq = np.sqrt(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)[scar_tri].sum() / np.pi)
    annulus = ~scar & (np.linalg.norm(m.points - m.points[scar].mean(0), axis=1) <= 2.6 * r_eq)

    fields = {}
    for b in [D_ISCH, *a.b, *([] if 1.0 in a.b else [1.0])]:
        r = SurfaceAlievPanfilovSolver(m, np.where(scar_tri, b, 1.0), dt=DT, stim_nodes=stim).run(T_TWIN, SAVE_EVERY)
        fields[b] = {"points": m.points.astype(np.float32), "t": r["t"].astype(np.float32), "V": r["V"], "W": r["W"],
                     "act": r["activation_time"]}
    true = fields[D_ISCH]
    act_true = crossing_times(true["V"], true["t"])
    total = float(np.nanmax(crossing_times(fields[1.0]["V"], fields[1.0]["t"])))
    blocked = np.isnan(act_true)
    print(f"device {device}; inactive scar nodes {int((blocked & scar).sum())}; healthy total activation {total:.2f}",
          flush=True)

    interior = np.flatnonzero(blocked & scar)
    sites = interior[np.unique(np.linspace(0, len(interior) - 1, N_PROBES).astype(int))]
    probes = m.points[sites] + vertex_normals(m.points, m.faces)[sites] * (1.0 / MM)
    grid = np.array(sorted({D_ISCH, *a.b}))
    ops = operators(m, scar_tri, grid)
    leads = {b: lead_fields(m, np.where(scar_tri, b, 1.0), probes) for b in grid}
    egm_true = leads[D_ISCH] @ true["V"].T.astype(float)
    t = true["t"].astype(np.float64)
    win = (t >= WINDOW[0]) & (t <= WINDOW[1])

    def score(V: np.ndarray, W: np.ndarray, b: float) -> dict:
        res = residual_map(V[win], W[win], t[win], ops["K"][float(b)], ops["Mc"], ops["ML"])
        act = crossing_times(V, t)
        diff = (act - act_true)[remote] / total * 100
        egm = leads[b] @ V.T.astype(float)
        down = lambda x: -np.diff(x, axis=1).min(1) + 1e-30  # noqa: E731
        return {"inactive_scar": int((np.isnan(act) & scar).sum()),
                "inactive_elsewhere": int((np.isnan(act) & ~scar).sum()),
                "K_own": float(res[scar].mean() / res[annulus].mean()),
                "remote_rms_pct": float(np.sqrt(np.nanmean(diff**2))),
                "amp": float(np.median(np.abs(np.log(np.ptp(egm, 1) / np.ptp(egm_true, 1))))),
                "slope": float(np.median(np.log(down(egm) / down(egm_true))))}

    solver = {str(b): score(fields[b]["V"], fields[b]["W"], b) for b in grid}
    print("SOLVER", json.dumps(solver), flush=True)

    rows = []
    for bb in a.backbones:
        for s in range(a.seeds):
            for b in grid:
                ck = a.out / f"{bb}_b{b:g}_s{s}_{a.steps}.pt"
                f = fields[b]
                if ck.exists():
                    twin = FieldTwin3D(f["points"].min(0), f["points"].max(0), max(T_TWIN, float(f["t"][-1])), bb).to(device)
                    twin.load_state_dict(torch.load(ck, map_location=device))
                else:
                    twin, _ = fit(f, bb, s, a.steps, device)
                    torch.save(twin.state_dict(), ck)
                V, W = twin_on_nodes(twin, f["points"], t, device)
                row = {"backbone": bb, "seed": s, "b": float(b), "reference": bool(b == D_ISCH),
                       "rel_l2": float(np.linalg.norm(V - f["V"]) / np.linalg.norm(f["V"])), **score(V, W, b)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    keys = ("rel_l2", "inactive_scar", "K_own", "remote_rms_pct", "amp", "slope")
    summary = {bb: {f"{b:g}": {k: mean_ci([r[k] for r in rows if r["backbone"] == bb and r["b"] == b]) for k in keys}
                    for b in grid} for bb in a.backbones}
    flips = {bb: {f"{b:g}": sum(r["inactive_scar"] < 50 for r in rows if r["backbone"] == bb and r["b"] == b)
                  for b in a.b} for bb in a.backbones}
    (a.out / "summary.json").write_text(json.dumps(
        {"steps": a.steps, "seeds": a.seeds, "solver": solver, "twins": summary, "diagnosis_flipped": flips, "rows": rows},
        indent=1))
    print("FLIPPED", json.dumps(flips))


if __name__ == "__main__":
    main()
