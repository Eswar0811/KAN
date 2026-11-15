"""Phase 7, Steps 7.1-7.3 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md) on the
EDGAR case Charles_PSTOV-12-07-29: 3-D heart + torso, the case's own forward
matrix, its 22 catheter pacing sites and 120-lead body-surface recordings.

1. Geometry: the registered myocardium (350 nodes) and torso (352 nodes,
   `.channels` = the 120 electrode nodes), loaded with the repo's EDGAR
   loaders and kept in 3-D (no projection). The heart surface is refined by
   two midpoint subdivisions for the P1 surface solver (isotropic in-surface
   D); the original 350 nodes keep their indices, so the forward matrix
   applies to them directly.
2. Forward model: phi_B(t) = A phi_H(t), A = the case's forward matrix
   (120 x 350), phi_H = -V on the heart nodes (uniform double-layer
   approximation, scale-free under per-lead correlation).
3. Validation (Gate 7, first clause): pace at each CARTO site (nearest heart
   node; the distance is reported), simulate, project, and compare with every
   measured run of that site: per-lead Pearson r after a time map
   t_ms = s * t_model + shift (one global s fitted on all sites, shift
   searched per comparison). Reported: median per-lead r; and pacing-site
   identification over the 22 x 22 site-vs-simulation score matrix.
4. Body-surface defence (Step 7.3): a 15 mm geodesic scar disc on the LV,
   true field (scar D*) vs the forged claim (healthy), both paced from LV
   site 1, compared lead by lead on the torso (per-lead r and amplitude
   ratio) -- a perfect forger, i.e. the physics-level separation.
Writes results/edgar3d/summary.json.
Usage: python scripts/run_phase7_edgar.py <case_dir>
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ecgi_geometry import load_edgar_mat_geometry
from src.data.ecgi_preprocessing import load_edgar_time_series
from src.data.la_atlas import face_normals, geodesic_from
from src.solvers.aliev_panfilov_surface import SurfaceAlievPanfilovSolver, SurfaceMesh

SCALE = 5.0            # mm per solver unit (as for the atria)
T_MODEL, DT, SAVE = 150.0, 0.004, 50
FS = 2000.0            # Hz, EDGAR ReadMe
S_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]   # ms per model time unit
SHIFTS = np.arange(-60.0, 61.0, 2.0)                         # ms
D_ISCH, SCAR_MM = 2.5e-4, 15.0


def subdivide(points, faces):
    """Midpoint subdivision; original vertices keep indices 0..n-1."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    mid = len(points) + inv.reshape(3, -1).T            # (nf, 3): midpoints of edges 01, 12, 20
    P = np.vstack([points, points[uniq].mean(1)])
    a, b, c = faces.T
    m01, m12, m20 = mid.T
    F = np.vstack([np.c_[a, m01, m20], np.c_[m01, b, m12], np.c_[m20, m12, c], np.c_[m01, m12, m20]])
    return P, F


def forward_matrix(case: Path, n_e: int, n_h: int) -> np.ndarray:
    for p in case.rglob("*forward*.mat"):
        for k, v in sio.loadmat(p, squeeze_me=True).items():
            if isinstance(v, np.ndarray) and v.ndim == 2:
                if v.shape == (n_e, n_h):
                    return v.astype(np.float64)
                if v.shape == (n_h, n_e):
                    return v.T.astype(np.float64)
    raise FileNotFoundError("no forward matrix of shape (n_electrodes, n_heart_nodes)")


def pacing_sites(case: Path) -> dict:
    txt = next(case.rglob("*PacingSites*.txt")).read_text()
    out, side = {}, None
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("LV"):
            side = "LeftVentPace"
        elif s.startswith("RV"):
            side = "RightVentPace"
        elif side and re.match(r"^\d+\s", s):
            n, x, y, z = s.split()[:4]
            out[f"{side}{int(n):02d}"] = np.array([float(x), float(y), float(z)])
    return out


def simulate(mesh, scale, stim) -> tuple[np.ndarray, np.ndarray]:
    try:
        s = SurfaceAlievPanfilovSolver(mesh, scale, dt=DT, stim_nodes=stim)
    except ValueError:
        s = SurfaceAlievPanfilovSolver(mesh, scale, dt=1e-9, stim_nodes=stim)
        s.dt = 0.8 * s.stability_bound
    r = s.run(T_MODEL, max(1, int(round(SAVE * DT / s.dt))))
    return r["t"], r["V"]


def lead_r(meas: np.ndarray, t_sim: np.ndarray, bsp: np.ndarray, s: float) -> tuple[float, np.ndarray]:
    """Best (over SHIFTS) median per-lead Pearson r; meas (n_e, n_samp) at FS."""
    tm = np.arange(meas.shape[1]) / FS * 1000.0
    a = meas - meas.mean(1, keepdims=True)
    best = (-np.inf, None)
    for sh in SHIFTS:
        sim = np.array([np.interp(tm, s * t_sim + sh, row) for row in bsp])
        b = sim - sim.mean(1, keepdims=True)
        r = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-30)
        if np.median(r) > best[0]:
            best = (float(np.median(r)), r)
    return best


def main(case_dir: str) -> dict:
    case = Path(case_dir)
    heart = load_edgar_mat_geometry(next(case.rglob("*myocardium*.mat")))
    torso = load_edgar_mat_geometry(next(case.rglob("*torso*.mat")))
    n_h = len(heart.points)
    n_e = len(torso.channels) if torso.channels is not None else 120
    A = forward_matrix(case, n_e, n_h)
    P, F = subdivide(*subdivide(heart.points.astype(np.float64), heart.faces.astype(np.int64)))
    n = face_normals(P, F)
    mesh = SurfaceMesh(P / SCALE, F, np.eye(3)[None] - np.einsum("ti,tj->tij", n, n))
    edge = np.linalg.norm(heart.points[heart.faces[:, 0]] - heart.points[heart.faces[:, 1]], axis=1)
    print(f"heart {n_h} nodes (edge median {np.median(edge):.1f}), refined {len(P)} nodes / {len(F)} tris; "
          f"torso {len(torso.points)} nodes, {n_e} electrodes; A {A.shape}; extent {np.ptp(heart.points, 0)}", flush=True)

    sites = pacing_sites(case)
    runs = {}
    for d in sorted((case / "Interventions").iterdir()):
        key = d.name.replace("intervention", "")
        if key in sites:
            runs[key] = [load_edgar_time_series(p).channels_by_time().astype(np.float64)
                         for p in sorted(d.glob("*.mat"))]
    keys = [k for k in sites if k in runs]
    print(f"{len(keys)} pacing sites with recordings; runs per site {[len(runs[k]) for k in keys]}; "
          f"samples per run {runs[keys[0]][0].shape}", flush=True)

    sims, site_info = {}, {}
    for k in keys:
        t0 = time.time()
        node = int(np.linalg.norm(heart.points - sites[k], axis=1).argmin())
        stim = np.linalg.norm(P - P[node], axis=1) <= 5.0
        t, V = simulate(mesh, np.ones(len(F)), stim)
        sims[k] = (t, A @ (-V[:, :n_h]).T)
        site_info[k] = {"node": node, "distance_mm": float(np.linalg.norm(heart.points[node] - sites[k])),
                        "activated_fraction": float((V.max(0) >= 0.5).mean()), "seconds": time.time() - t0}
        print(k, site_info[k], flush=True)

    # one global time scale, fitted on the matched (diagonal) comparisons, first run of each site
    s_score = {s: float(np.mean([lead_r(runs[k][0], *sims[k], s)[0] for k in keys])) for s in S_GRID}
    s_best = max(s_score, key=s_score.get)
    per_lead, diag = [], {}
    C = np.zeros((len(keys), len(keys)))
    for i, ki in enumerate(keys):
        for j, kj in enumerate(keys):
            vals = [lead_r(m, *sims[kj], s_best) for m in (runs[ki] if i == j else runs[ki][:3])]
            C[i, j] = float(np.median([v[0] for v in vals]))
            if i == j:
                per_lead += [v[1] for v in vals]
                diag[ki] = C[i, i]
    per_lead = np.concatenate(per_lead)
    pick = C.argmax(1)
    loc_err = [float(np.linalg.norm(sites[keys[i]] - sites[keys[p]])) for i, p in enumerate(pick)]
    validation = {"time_scale_ms_per_unit": s_best, "time_scale_scores": s_score,
                  "median_per_lead_r": float(np.median(per_lead)),
                  "per_lead_r_quartiles": [float(np.percentile(per_lead, q)) for q in (25, 50, 75)],
                  "per_site_median_r": diag,
                  "site_identification_accuracy": float(np.mean(pick == np.arange(len(keys)))),
                  "chance_level": 1.0 / len(keys),
                  "localisation_error_mm_median": float(np.median(loc_err)),
                  "pacing_site_to_mesh_distance_mm_median": float(np.median([v["distance_mm"] for v in site_info.values()]))}
    print("VALIDATION", json.dumps({k: v for k, v in validation.items() if k != "per_site_median_r"}), flush=True)

    # body-surface defence: LV scar disc, true vs forged (healthy) from LV site 1
    k0 = keys[0]
    node0 = site_info[k0]["node"]
    g = geodesic_from(P, F, node0)
    far = int(np.argmin(np.abs(g - 40.0)))                     # scar centre ~40 mm from the pacing site
    gs = geodesic_from(P, F, far, limit=SCAR_MM + 5)
    scar = (gs[F] <= SCAR_MM).all(1)
    stim0 = np.linalg.norm(P - P[node0], axis=1) <= 5.0
    _, V_s = simulate(mesh, np.where(scar, D_ISCH, 1.0), stim0)
    B_true = A @ (-V_s[:, :n_h]).T
    B_forg = sims[k0][1]
    a = B_true - B_true.mean(1, keepdims=True)
    b = B_forg - B_forg.mean(1, keepdims=True)
    r = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-30)
    ptp = lambda x: x.max(1) - x.min(1) + 1e-30  # noqa: E731
    amp = np.abs(np.log(ptp(B_forg) / ptp(B_true)))
    blocked = int((V_s.max(0)[np.unique(F[scar])] < 0.5).sum())
    defence = {"scar_triangles": int(scar.sum()), "scar_nodes": int(len(np.unique(F[scar]))),
               "blocked_scar_nodes": blocked,
               "per_lead_r_true_vs_forged": {"median": float(np.median(r)), "min": float(r.min()),
                                             "frac_below_0p9": float((r < 0.9).mean()),
                                             "frac_below_0p99": float((r < 0.99).mean())},
               "per_lead_abs_log_amplitude_ratio": {"median": float(np.median(amp)), "max": float(amp.max())}}
    print("DEFENCE", json.dumps(defence), flush=True)

    summary = {"case": case.name, "heart_nodes": n_h, "refined_nodes": len(P), "n_electrodes": n_e,
               "forward_matrix_shape": list(A.shape), "sites": site_info, "validation": validation,
               "score_matrix": C.tolist(), "site_keys": keys, "body_surface_defence": defence,
               "gate7_edgar": {"median_per_lead_r_reported": True,
                               "median_per_lead_r": validation["median_per_lead_r"]},
               "assumptions": ["phi_H = -V on heart nodes (uniform double layer)",
                               "isotropic in-surface conduction on the closed myocardium surface (no fibres, no transmural path)",
                               "forward-matrix rows follow the recording channel order; columns follow heart mesh nodes",
                               "CARTO pacing coordinates taken in the registered mesh frame (distance to mesh reported)"]}
    out = REPO_ROOT / "results" / "edgar3d"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("GATE7_EDGAR", json.dumps(summary["gate7_edgar"]))
    return summary


if __name__ == "__main__":
    main(sys.argv[1])
