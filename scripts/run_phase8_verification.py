"""Phase 8 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md): verification.

1. FEM cross-check, independent implementations of the P1 operators:
   (a) flat ischemic-patch grid (configs/ischemic_patch.yaml): scikit-fem P1
       stiffness/mass (P0 conductivity) vs src/solvers/aliev_panfilov_surface
       .assemble; matrix difference and activation from both operators with
       the same explicit stepper;
   (b) FiberNet atrium (curved, anisotropic): scikit-fem's MeshTri is planar,
       so the independent assembly here maps every triangle to its own 2-D
       frame and uses the 2x2 Jacobian (a different derivation from the 3-D
       tangent-gradient formula in assemble); same comparisons.
2. Mesh convergence: FiberNet remeshed (pyacvd) at 0.6 / 1.0 / 1.5 mm, tensors
   and scar transferred by nearest triangle; total activation time and the
   blocked set (count and area) against resolution, with the native mesh.
3. Provenance: every manifest stage's datasets/configs/outputs registered with
   src/utils/artifact_registry.py.
openCARP is not installed on Kaggle; the N-version check is not run.
Writes results/verification/summary.json.
Usage: python scripts/run_phase8_verification.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.la_atlas import transfer_cell_labels, transfer_tensors
from src.diagnostics.cardiac_metrics import activation_time_map
from src.generators.ischemic_patch import build_circular_patch_D, verify_conduction_block
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.solvers.aliev_panfilov_surface import (SurfaceAlievPanfilovSolver, SurfaceMesh, assemble, grid_surface,
                                                load_fibernet_vtk)
from src.solvers.mesh_utils import left_edge_stimulus_mask

D_ISCH, SCALE = 2.5e-4, 5.0


def rel_l2(a, b) -> tuple[float, int]:
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.linalg.norm(a[both] - b[both]) / np.linalg.norm(b[both])), int((np.isfinite(a) != np.isfinite(b)).sum())


def run_with(mesh, scale, K, ML, **kw) -> dict:
    """Same explicit stepper (SurfaceAlievPanfilovSolver.run) with an injected operator."""
    s = SurfaceAlievPanfilovSolver(mesh, scale, **kw)
    s.K, s.ML = K.tocsr(), ML
    return s


def skfem_operators(mesh: SurfaceMesh, d_tri: np.ndarray):
    from skfem import Basis, BilinearForm, ElementTriP0, ElementTriP1, MeshTri, asm
    from skfem.helpers import dot, grad

    m = MeshTri(mesh.points[:, :2].T.copy(), mesh.faces.T.copy())
    b = Basis(m, ElementTriP1())
    b0 = b.with_element(ElementTriP0())

    @BilinearForm
    def lap(u, v, w):
        return w.d * dot(grad(u), grad(v))

    @BilinearForm
    def mass(u, v, w):
        return u * v

    K = asm(lap, b, d=b0.interpolate(d_tri))
    M = asm(mass, b)
    return K, np.asarray(M.sum(1)).ravel()


def local_frame_operators(mesh: SurfaceMesh, scale: np.ndarray):
    P, F = mesh.points, mesh.faces
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    n = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(n, axis=1)
    u = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    w = np.cross(n / (2 * area[:, None]), u)
    E = np.stack([u, w], -1)                                   # (nt, 3, 2) orthonormal frame
    J = np.stack([np.einsum("ti,tij->tj", e1, E), np.einsum("ti,tij->tj", e2, E)], 1)  # rows = local edge vectors
    Jinv = np.linalg.inv(J)                                    # grad(l1,l2) in local coords = columns of J^-1
    G = np.concatenate([-Jinv.sum(2, keepdims=True), Jinv], 2).transpose(0, 2, 1)       # (nt, 3, 2)
    D2 = np.einsum("tia,tij,tjb->tab", E, mesh.tensors * scale[:, None, None], E)
    Kt = np.einsum("tia,tab,tjb->tij", G, D2, G) * area[:, None, None]
    I, Jc = np.repeat(F, 3, 1).ravel(), np.tile(F, (1, 3)).ravel()
    K = sp.csr_matrix((Kt.ravel(), (I, Jc)), shape=(len(P),) * 2)
    ML = np.bincount(F.ravel(), weights=np.repeat(area / 3.0, 3), minlength=len(P))
    return K, ML


def fem_crosscheck() -> dict:
    out = {}
    cfg = yaml.safe_load(open(REPO_ROOT / "configs" / "ischemic_patch.yaml"))
    nn, dx, dt, T = cfg["grid_size"], cfg["dx"], cfg["dt"], cfg["simulation_time"]
    d = cfg["diffusion"]
    params, stim = AlievPanfilovParams(**cfg["model_params"]), StimulusProtocol(**cfg["stimulus"])
    strip = left_edge_stimulus_mask(nn, nn, stim.width_frac).ravel()
    Dn = build_circular_patch_D(nn, dx, d["healthy_D"], d["ischemic_D"], d["patch_radius"], *d["patch_center"],
                                d["interface_width"]).ravel()
    mesh = grid_surface(nn, nn, dx)
    sc = Dn[mesh.faces].mean(1)
    K0, _, ML0 = assemble(mesh, sc)
    K1, ML1 = skfem_operators(mesh, sc * mesh.tensors[:, 0, 0])
    acts = []
    for K, ML in ((K0, ML0), (K1, ML1)):
        r = run_with(mesh, sc, K, ML, params=params, dt=dt, stim_nodes=strip).run(T, cfg["save_every"])
        acts.append(activation_time_map(r["V"].reshape(-1, nn, nn), r["t"], 0.5))
    e, mis = rel_l2(acts[1], acts[0])
    bv = cfg["block_verification"]
    cls = [verify_conduction_block(a, dx, *d["patch_center"], d["patch_radius"], bv["min_activated_fraction"],
                                   bv["beyond_activated_threshold"])["classification"] for a in acts]
    out["grid_skfem"] = {"K_rel_fro_diff": float(sp.linalg.norm(K1 - K0) / sp.linalg.norm(K0)),
                         "ML_max_rel_diff": float(np.abs(ML1 - ML0).max() / ML0.max()),
                         "activation_rel_l2": e, "activated_mismatch": mis, "class_repo": cls[0], "class_skfem": cls[1]}
    print("fem grid", out["grid_skfem"], flush=True)

    m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk")
    scar = m.cell_data["scar"] == 1
    from src.solvers.aliev_panfilov_surface import stim_nodes_near
    st = stim_nodes_near(m.points, int(np.nanargmin(m.point_data["activation_times"])), 1.0)
    res = {}
    for case, scl in (("healthy", np.ones(len(m.faces))), ("scar", np.where(scar, D_ISCH, 1.0))):
        K0, _, ML0 = assemble(m, scl)
        K1, ML1 = local_frame_operators(m, scl)
        a0 = run_with(m, scl, K0, ML0, dt=0.004, stim_nodes=st).run(120, 10 ** 9)["activation_time"]
        a1 = run_with(m, scl, K1, ML1, dt=0.004, stim_nodes=st).run(120, 10 ** 9)["activation_time"]
        e, mis = rel_l2(a1, a0)
        res[case] = {"K_rel_fro_diff": float(sp.linalg.norm(K1 - K0) / sp.linalg.norm(K0)),
                     "ML_max_rel_diff": float(np.abs(ML1 - ML0).max() / ML0.max()),
                     "activation_rel_l2": e, "activated_mismatch": mis,
                     "blocked_repo": int((~np.isfinite(a0)).sum()), "blocked_independent": int((~np.isfinite(a1)).sum())}
        print("fem fibernet", case, res[case], flush=True)
    out["fibernet_local_frame"] = res
    return out


def remesh(pts, faces, h):
    import pyacvd
    import pyvista as pv

    poly = pv.PolyData(pts, np.hstack([np.full((len(faces), 1), 3), faces]).ravel())
    area = float(poly.area)
    n_clusters = max(500, int(round(2.0 * area / (np.sqrt(3.0) * h ** 2))))
    # pyacvd cannot make more clusters than input points (first run: 0.6 and
    # 1.0 mm both returned the native 8843-node mesh), so subdivide first
    poly = poly.subdivide(2, subfilter="linear")
    assert poly.n_points > 4 * n_clusters, "too few input points for the requested resolution"
    clus = pyacvd.Clustering(poly)
    clus.cluster(n_clusters)
    out = clus.create_mesh().extract_surface(algorithm="dataset_surface").triangulate()
    return np.asarray(out.points, float), out.faces.reshape(-1, 4)[:, 1:].astype(np.int64)


def convergence() -> dict:
    atlas = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk", scale_mm_per_unit=1.0)
    A_pts, A_f = atlas.points, atlas.faces
    pace_pt = A_pts[int(np.nanargmin(atlas.point_data["activation_times"]))]
    rows = {}
    for label, h in (("native", None), ("0.6mm", 0.6), ("1.0mm", 1.0), ("1.5mm", 1.5)):
        t0 = time.time()
        if h is None:
            P, F, D, scar = A_pts, A_f, atlas.tensors, atlas.cell_data["scar"] == 1
        else:
            P, F = remesh(A_pts, A_f, h)
            D, _ = transfer_tensors(P, F, A_pts, A_f, atlas.tensors, np.eye(3))
            scar = transfer_cell_labels(P, F, A_pts, A_f, atlas.cell_data["scar"]) == 1
        mesh = SurfaceMesh(P / SCALE, F, D)
        stim = np.linalg.norm(P - P[np.linalg.norm(P - pace_pt, axis=1).argmin()], axis=1) <= 5.0
        e = np.linalg.norm(P[F[:, 1]] - P[F[:, 0]], axis=1)
        tri_area = 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
        r = {"n_nodes": len(P), "mean_edge_mm": float(e.mean()), "scar_area_mm2": float(tri_area[scar].sum())}
        for case, scl in (("healthy", np.ones(len(F))), ("scar", np.where(scar, D_ISCH, 1.0))):
            try:
                s = SurfaceAlievPanfilovSolver(mesh, scl, dt=0.004, stim_nodes=stim)
            except ValueError:
                s = SurfaceAlievPanfilovSolver(mesh, scl, dt=1e-9, stim_nodes=stim)
                s.dt = 0.8 * s.stability_bound
            a = s.run(120, 10 ** 9)["activation_time"]
            blk = ~np.isfinite(a)
            r[case] = {"dt": s.dt, "total_activation_time": float(np.nanmax(a)), "activated_fraction": float((~blk).mean()),
                       "blocked_nodes": int(blk.sum()), "blocked_area_mm2": float(tri_area[blk[F].all(1)].sum())}
        r["seconds"] = time.time() - t0
        rows[label] = r
        print("convergence", label, r, flush=True)
    t = [rows[k]["healthy"]["total_activation_time"] for k in ("0.6mm", "1.0mm", "1.5mm")]
    b = [rows[k]["scar"]["blocked_area_mm2"] for k in ("0.6mm", "1.0mm", "1.5mm")]
    rows["spread"] = {"total_activation_rel_range": float((max(t) - min(t)) / np.mean(t)),
                      "blocked_area_rel_range": float((max(b) - min(b)) / max(np.mean(b), 1e-12)),
                      "blocked_at_every_resolution": bool(all(rows[k]["scar"]["blocked_nodes"] > 0
                                                              for k in ("0.6mm", "1.0mm", "1.5mm")))}
    return rows


def provenance() -> dict:
    try:
        from src.utils.artifact_registry import register_manifest_artifacts

        recs = register_manifest_artifacts(yaml.safe_load(open(REPO_ROOT / "benchmark" / "manifest.yaml")))
        return {"registered": len(recs), "existing": int(sum(r.exists for r in recs))}
    except Exception as e:  # registry problems are reported, not fatal
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> dict:
    s = {"fem_crosscheck": fem_crosscheck(), "mesh_convergence": convergence(), "provenance": provenance(),
         "n_version_opencarp": "not run (openCARP not installed)"}
    g, f = s["fem_crosscheck"]["grid_skfem"], s["fem_crosscheck"]["fibernet_local_frame"]
    s["gate8"] = {
        "skfem_grid_operator_agrees_1e-10": bool(g["K_rel_fro_diff"] < 1e-10 and g["ML_max_rel_diff"] < 1e-10),
        "skfem_grid_activation_rel_l2_le_1pct_same_class": bool(g["activation_rel_l2"] <= 0.01 and g["class_repo"] == g["class_skfem"]),
        "fibernet_independent_operator_agrees_1e-10": bool(all(v["K_rel_fro_diff"] < 1e-10 for v in f.values())),
        "fibernet_blocked_sets_equal": bool(all(v["blocked_repo"] == v["blocked_independent"] for v in f.values())),
        "mesh_convergence_reported": True,
    }
    out = REPO_ROOT / "results" / "verification"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print("SPREAD", json.dumps(s["mesh_convergence"]["spread"]))
    print("PROVENANCE", json.dumps(s["provenance"]))
    print("GATE8", json.dumps(s["gate8"]))
    return s


if __name__ == "__main__":
    main()
