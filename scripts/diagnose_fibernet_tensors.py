"""Which reading of FiberNet's `diff_tensors` reproduces its own activation map?

A: diff_tensors / 25 (guide, Phase 1)        B: in-surface inverse of diff_tensors
C: f f^T + 0.25 (I - f f^T - n n^T) from the dataset `fibers` field
Each is simulated (healthy, earliest-activation pacing) and compared with
`activation_times`: Pearson r, RMS after a least-squares affine time map / std,
and the CV ratio measured against ONE fixed axis (A's principal axis), for
which the dataset map itself gives the reference value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.la_atlas import boundary_loops, cv_ratio, face_normals, tensors_from_fibres
from src.solvers.aliev_panfilov_surface import SurfaceAlievPanfilovSolver, load_fibernet_vtk, stim_nodes_near

# reading="guide" = raw diff_tensors / 25 (reading A). The loader's default is already reading B, so without this
# the script's "A" was really B and its "B" was B inverted a second time.
m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk", reading="guide")
n = face_normals(m.points, m.faces)
P = np.eye(3)[None] - np.einsum("ti,tj->tij", n, n)
DA = P @ m.tensors @ P
w, V = np.linalg.eigh(DA)                      # ascending: [~0 normal, lam2, lam1]
lam1, lam2 = w[:, 2], w[:, 1]
axis_A = V[:, :, 2]
# Inverse in-plane eigenvalues, one global factor (median of the inverse's
# largest in-plane eigenvalue -> 1), capped at 4 so near-zero entries (e.g.
# scar) do not become near-infinite conductivities.
g = np.minimum(np.median(lam2) / w[:, 1:], 4.0)
DB = np.einsum("tik,tk,tjk->tij", V[:, :, 1:], g, V[:, :, 1:])
raw = m.cell_data["fibers"].reshape(-1, 3)
raw = raw - (raw * n).sum(1, keepdims=True) * n
DC = tensors_from_fibres(m.points, m.faces, raw / np.linalg.norm(raw, axis=1, keepdims=True))

ref = m.point_data["activation_times"]
stim = stim_nodes_near(m.points, int(np.nanargmin(ref)), 1.0)
excl = stim.copy()
for lp in boundary_loops(m.faces):
    excl[lp] = True

out = {"eig_in_plane": {"lam1_p5_50_95": np.percentile(lam1, [5, 50, 95]).round(4).tolist(),
                        "lam2_p5_50_95": np.percentile(lam2, [5, 50, 95]).round(4).tolist(),
                        "ratio_lam1_lam2_p5_50_95": np.percentile(lam1 / lam2, [5, 50, 95]).round(3).tolist()},
       "dataset_map_cv_ratio_vs_axis_A": cv_ratio(m, ref, axis_A, excl)}
for name, D in (("A_diff_over_25", DA), ("B_inverse", DB), ("C_fibers_field", DC)):
    m.tensors = D
    s = SurfaceAlievPanfilovSolver(m, np.ones(len(m.faces)), dt=1e-9, stim_nodes=stim)
    s.dt = min(0.004, 0.8 * s.stability_bound)
    act = s.run(120, save_every=10 ** 9)["activation_time"]
    ok = np.isfinite(act) & np.isfinite(ref)
    a, b = np.polyfit(act[ok], ref[ok], 1)
    out[name] = {"dt": s.dt, "activated": float(ok.mean()), "pearson_r": float(np.corrcoef(act[ok], ref[ok])[0, 1]),
                 "nrmse_affine": float(np.sqrt(np.mean((a * act[ok] + b - ref[ok]) ** 2)) / ref[ok].std()),
                 "cv_ratio_vs_axis_A": cv_ratio(m, act, axis_A, excl)}
    print(name, json.dumps(out[name]), flush=True)
print(json.dumps({k: out[k] for k in ("eig_in_plane", "dataset_map_cv_ratio_vs_axis_A")}))
Path(REPO_ROOT / "results" / "la_surface").mkdir(parents=True, exist_ok=True)
json.dump(out, open(REPO_ROOT / "results" / "la_surface" / "fibernet_tensor_test.json", "w"), indent=1)
