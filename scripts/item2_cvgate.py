"""Seven-item upgrade, Phase 1 / Item 2 (SEVEN_ITEMS_IMPLEMENTATION_GUIDE.md):
restate the CV-ratio gate against the FiberNet atlas's OWN in-surface
anisotropy, instead of the generic 1.7-2.3 band.

1. Per-triangle in-surface diffusion tensor (reading B / inverse_in_surface,
   the adopted reading): eigh gives ascending eigenvalues; the in-surface pair
   is the two largest (the smallest is ~0, the surface normal). rho_D =
   lambda_major/lambda_minor. Report median + IQR over non-scar triangles.
2. rho_cv_expected = sqrt(median rho_D) (monodomain planar-wavefront
   approximation, CV ~ sqrt(D)).
3. >=10 point stimuli, well separated (greedy farthest-point sampling),
   healthy+scar tissue as in Phase 6/7 (D_ISCH on scar triangles, 1.0
   elsewhere). Per site: activation_time -> cv_ratio() (reused from
   src/data/la_atlas.py, the same estimator as the original Phase-3 gate),
   excluding nodes within 3 mm of the stimulus, the scar, or the open
   boundary (PV/MV rim).
4. Compare each site's ratio to rho_cv_expected at +/-10/15/20% and to the
   original 1.7-2.3 band. Pre-registered revised gate: >=8/10 sites within
   +/-15% of rho_cv_expected. The original band is reported too, labelled
   "original criterion (mismatched to atlas)" -- never claimed as a pass.
Writes results/item2_cvgate/{anisotropy_stats.json,cv_gate_table.csv,summary.json}.
Usage: python scripts/item2_cvgate.py [n_sites]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.la_atlas import boundary_loops, cv_ratio
from src.solvers.aliev_panfilov_surface import SurfaceAlievPanfilovSolver, load_fibernet_vtk, stim_nodes_near

GATES = REPO_ROOT / "configs" / "seven_items_gates.yaml"
DT, T, D_ISCH, EXCLUDE_MM, SCALE_MM = 0.004, 150.0, 2.5e-4, 3.0, 5.0


def farthest_point_sites(points: np.ndarray, valid: np.ndarray, n: int, seed: int = 0) -> list[int]:
    idx = np.where(valid)[0]
    rng = np.random.default_rng(seed)
    first = int(idx[rng.integers(len(idx))])
    chosen = [first]
    d = np.linalg.norm(points[idx] - points[first], axis=1)
    for _ in range(n - 1):
        nxt = idx[int(np.argmax(d))]
        chosen.append(int(nxt))
        d = np.minimum(d, np.linalg.norm(points[idx] - points[nxt], axis=1))
    return chosen


def main(n_sites: int | None = None) -> dict:
    g = yaml.safe_load(GATES.read_bytes())["item2_cv_gate"]
    n_sites = n_sites or g["n_sites"]
    m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk")
    scar_tri = m.cell_data["scar"] == 1
    scale = np.where(scar_tri, D_ISCH, 1.0)

    # 1. atlas's own in-surface anisotropy (non-scar triangles only)
    w, v = np.linalg.eigh(m.tensors)              # ascending eigenvalues
    lam_minor, lam_major = w[:, 1], w[:, 2]
    fibres = v[:, :, 2]                            # principal in-surface eigenvector
    ok = (lam_minor > 1e-9) & ~scar_tri
    rho_tri = lam_major[ok] / lam_minor[ok]
    rho_D = float(np.median(rho_tri))
    q25, q75 = (float(x) for x in np.percentile(rho_tri, [25, 75]))
    rho_cv_expected = float(np.sqrt(rho_D))
    aniso = {"rho_D_median": rho_D, "rho_D_iqr": [q25, q75], "n_triangles": int(ok.sum()),
             "rho_cv_expected": rho_cv_expected}
    out = REPO_ROOT / "results" / "item2_cvgate"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(aniso, open(out / "anisotropy_stats.json", "w"), indent=1)
    print("ANISOTROPY", json.dumps(aniso), flush=True)

    # 2. open-boundary (PV/MV rim) nodes, excluded like the original gate
    boundary_nodes = np.zeros(len(m.points), bool)
    for loop in boundary_loops(m.faces):
        boundary_nodes[loop] = True
    scar_nodes = np.unique(m.faces[scar_tri])
    excl_r = EXCLUDE_MM / SCALE_MM

    def near(node_mask: np.ndarray) -> np.ndarray:
        if node_mask.sum() == 0:
            return np.zeros(len(m.points), bool)
        d = np.linalg.norm(m.points[:, None, :] - m.points[None, node_mask, :], axis=2).min(1)
        return d <= excl_r

    scar_excl = near(scar_nodes)
    boundary_excl = near(boundary_nodes)

    # 3. >=10 well-separated stimulus sites, away from scar + boundary
    interior = ~boundary_nodes & ~np.isin(np.arange(len(m.points)), scar_nodes)
    sites = farthest_point_sites(m.points, interior, n_sites)

    rows = []
    for i, node in enumerate(sites):
        stim = stim_nodes_near(m.points, node, 1.0)
        solver = SurfaceAlievPanfilovSolver(m, scale, dt=DT, stim_nodes=stim)
        act = solver.run(T, save_every=10 ** 9)["activation_time"]
        excl = stim | scar_excl | boundary_excl
        cv = cv_ratio(m, act, fibres, exclude_nodes=excl)
        ratio = cv.get("ratio")
        row = {"site": i, "node": node, **cv, "ratio": ratio,
               "in_original_band_1p7_2p3": bool(ratio is not None and 1.7 <= ratio <= 2.3),
               "within_10pct": bool(ratio is not None and abs(ratio / rho_cv_expected - 1) <= 0.10),
               "within_15pct": bool(ratio is not None and abs(ratio / rho_cv_expected - 1) <= 0.15),
               "within_20pct": bool(ratio is not None and abs(ratio / rho_cv_expected - 1) <= 0.20)}
        rows.append(row)
        print("SITE", json.dumps(row), flush=True)

    with open(out / "cv_gate_table.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w_.writeheader()
        w_.writerows(rows)

    n_valid = sum(r["ratio"] is not None for r in rows)
    counts = {tol: sum(r[f"within_{tol}pct"] for r in rows) for tol in (10, 15, 20)}
    n_original = sum(r["in_original_band_1p7_2p3"] for r in rows)
    summary = {"rho_D_median": rho_D, "rho_cv_expected": rho_cv_expected, "n_sites": n_sites,
               "n_valid_sites": n_valid, "within_tolerance_counts": counts,
               "original_band_1p7_2p3_count": n_original,
               "gate_revised_ge8_of_10_within_15pct": bool(counts[15] >= 8),
               "note": "original criterion (mismatched to atlas) reported for completeness, never claimed as a pass",
               "rows": rows}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("GATE_ITEM2", summary["gate_revised_ge8_of_10_within_15pct"], "counts", counts,
          "original_band", n_original, flush=True)
    return summary


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
