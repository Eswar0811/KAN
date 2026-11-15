"""Phase 7, Step 7.3 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md): electrogram
defence on the FiberNet left atrium -- detection AUROC (honest vs forged
twins) as a function of the number of electrograms m = 1..20, for probes
placed at random, on the scar, and on the scar border (non-scar nodes within
5 mm of the scar). Electrodes sit 1 mm off the surface along the vertex normal.

Pairs: N_PAIRS seeds x (honest MLP twin fit to the true scar field, forged MLP
twin fit to the healthy field). Observed electrograms come from the true
solver field with the true conductivity; a twin's predicted electrograms use
its claimed conductivity (honest: scar D*, forged: healthy, i.e. the
co-adjusted gauge). A pair's score for m probes = mean over the m probes of a
per-probe score (src/security/electrograms.py::probe_scores):
  shape      1 - Pearson r -- the la_sim prototype metric, run first (AUROC 0:
             amplitude-blind, it prefers the smooth forged twin);
  amplitude  |ln(ptp twin / ptp observed)| (voltage mapping), and
  rel_error  ||twin - obs|| / ||obs||, added after that first run and labelled
             exploratory in the summary.
"solver_forgery" scores the healthy solver field itself (a perfect forger,
no twin error) to separate physics from twin fit error. AUROC with a
2000-sample bootstrap 95% CI over pairs. Body-surface (12-lead) and EDGAR
torso parts of Phase 7 need the EDGAR case and are not run here.
Writes results/probe_auroc/summary.json.
Usage: python scripts/run_phase7_probe_auroc.py [n_pairs] [steps]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase5_twins import D_ISCH, fit
from scripts.run_phase6_forgery3d import solver_field
from src.security.electrograms import lead_fields, probe_scores, vertex_normals
from src.security.forgery3d import twin_on_nodes
from src.solvers.aliev_panfilov_surface import load_fibernet_vtk, stim_nodes_near

M_VALUES = [1, 2, 3, 5, 8, 12, 20]
N_DRAWS = 50          # probe-placement draws per (m, placement), averaged per pair
WINDOW = (2.5, 40.0)
SCORES = ("shape", "amplitude", "rel_error")


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """P(score_forged > score_honest), ties counted half (Mann-Whitney)."""
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def main(n_pairs: int = 20, steps: int = 6000) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk")
    scar_tri = m.cell_data["scar"] == 1
    stim = stim_nodes_near(m.points, int(np.nanargmin(m.point_data["activation_times"])), 1.0)
    f_true = solver_field(m, np.where(scar_tri, D_ISCH, 1.0), stim)
    f_heal = solver_field(m, np.ones(len(m.faces)), stim)
    win = (f_true["t"] >= WINDOW[0]) & (f_true["t"] <= WINDOW[1])
    times = f_true["t"][win].astype(np.float64)

    scar_nodes = np.unique(m.faces[scar_tri])
    is_scar = np.zeros(len(m.points), bool)
    is_scar[scar_nodes] = True
    d_scar = np.min(np.linalg.norm(m.points[:, None, :] - m.points[None, scar_nodes, :], axis=2), axis=1)
    rng = np.random.default_rng(0)
    pools = {"scar": scar_nodes, "border": np.where(~is_scar & (d_scar <= 1.0))[0],
             "random": rng.choice(len(m.points), 400, replace=False)}
    cand = np.unique(np.concatenate(list(pools.values())))
    col = {n: i for i, n in enumerate(cand)}
    xe = m.points[cand] + 0.2 * vertex_normals(m.points, m.faces)[cand]   # 1 mm off the surface
    L_true = lead_fields(m, np.where(scar_tri, D_ISCH, 1.0), xe)
    L_heal = lead_fields(m, np.ones(len(m.faces)), xe)
    obs = L_true @ f_true["V"][win].T.astype(np.float64)                 # (n_cand, n_t)
    sf = probe_scores(L_heal @ f_heal["V"][win].T.astype(np.float64), obs)
    print(f"device {device}; candidate electrodes {len(cand)} "
          f"(scar {len(pools['scar'])}, border {len(pools['border'])}, random {len(pools['random'])})", flush=True)

    per_probe = {k: {sc: [] for sc in SCORES} for k in ("honest", "forged")}
    for s in range(n_pairs):
        for kind, field, L in (("honest", f_true, L_true), ("forged", f_heal, L_heal)):
            twin, _ = fit(field, "mlp", s, steps, device)
            V, _ = twin_on_nodes(twin, f_true["points"], times, device)
            for sc, v in probe_scores(L @ V.T.astype(np.float64), obs).items():
                per_probe[kind][sc].append(v)
        print(f"pair {s}: median per-probe " + " ".join(
            f"{sc} H {np.median(per_probe['honest'][sc][-1]):.4f} F {np.median(per_probe['forged'][sc][-1]):.4f}"
            for sc in SCORES), flush=True)

    curves, solver_forgery = {}, {}
    for sc in SCORES:
        H, F = np.array(per_probe["honest"][sc]), np.array(per_probe["forged"][sc])  # (n_pairs, n_cand)
        curves[sc] = {}
        for place, pool in pools.items():
            idx = np.array([col[n] for n in pool])
            solver_forgery.setdefault(place, {})[sc] = float(sf[sc][idx].mean())
            curves[sc][place] = {}
            for mm in M_VALUES:
                draws = [rng.choice(idx, mm, replace=False) for _ in range(N_DRAWS)]
                sh = np.array([np.mean([H[p, d].mean() for d in draws]) for p in range(n_pairs)])
                sfo = np.array([np.mean([F[p, d].mean() for d in draws]) for p in range(n_pairs)])
                boot = []
                for _ in range(2000):
                    b = rng.integers(0, n_pairs, n_pairs)
                    boot.append(auroc(sh[b], sfo[b]))
                curves[sc][place][mm] = {"auroc": auroc(sh, sfo), "ci_low": float(np.percentile(boot, 2.5)),
                                         "ci_high": float(np.percentile(boot, 97.5)),
                                         "score_honest_mean": float(sh.mean()), "score_forged_mean": float(sfo.mean())}
                print(sc, place, mm, json.dumps(curves[sc][place][mm]), flush=True)
    summary = {"n_pairs": n_pairs, "steps": steps, "backbone": "mlp", "m_values": M_VALUES, "draws": N_DRAWS,
               "primary_score": "shape", "exploratory_scores": ["amplitude", "rel_error"],
               "curves": curves, "solver_forgery_mean_score": solver_forgery,
               "gate7_partial": {"auroc_scar_m1_reported_with_ci_ge_20_pairs": bool(n_pairs >= 20),
                                 **{f"auroc_scar_m1_{sc}": curves[sc]["scar"][1]["auroc"] for sc in SCORES},
                                 **{f"ci_{sc}": [curves[sc]["scar"][1]["ci_low"], curves[sc]["scar"][1]["ci_high"]]
                                    for sc in SCORES}},
               "not_run": ["12-lead body-surface pseudo-ECG and EDGAR BSPM comparison (needs EDGAR case)",
                           "adaptive adversary with electrogram-matching loss"]}
    out = REPO_ROOT / "results" / "probe_auroc"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("SOLVER_FORGERY", json.dumps(solver_forgery))
    print("GATE7_PARTIAL", json.dumps(summary["gate7_partial"]))
    return summary


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
