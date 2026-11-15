"""Phase 2 completion + Phase 3 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md).

For every Phase 2 surface (data/processed/miccai_la/<case>/surface.vtk):
repair holes in quality failures (pymeshfix), register the FiberNet atlas,
clip PV/MV orifices with boundary labels, place the Bachmann's-bundle pacing
site, transfer fibres + atlas scar -> surface_clipped.vtk. For the first
N_SIM retained atria: healthy run -> CV ratio along/across fibres; scar run
-> block verification (>= 50 non-activating scar nodes, else a geodesic disc
of 9 then 12 mm at the scar centre). Plus the FiberNet identity test.

Writes results/la_atria/summary.json.
Usage: python scripts/run_phase3_atria.py [n_sim]
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ecgi_geometry import triangle_areas, triangle_quality
from src.data.la_atlas import (boundary_loops, cv_ratio, geodesic_from, register_atlas, transfer_cell_labels,
                               transfer_tensors, trim_orifices)
from src.data.la_mesh_pipeline import edge_counts
from src.solvers.aliev_panfilov_surface import SurfaceAlievPanfilovSolver, SurfaceMesh, load_fibernet_vtk

SCALE, DT, T, D_ISCH, STIM_R = 5.0, 0.004, 150.0, 2.5e-4, 1.0  # units: mm/5; STIM_R = 5 mm
MIN_BLOCKED = 50
ATLAS = REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk"


def quality(pts, faces) -> dict:
    q = triangle_quality(pts, faces)
    nm, bd = edge_counts(faces)
    return {"quality_min": float(q.min()), "non_manifold_edges": nm, "boundary_edges": bd}


def simulate(pts, faces, tensors, scale, stim) -> np.ndarray:
    mesh = SurfaceMesh(pts / SCALE, faces, tensors)
    try:
        solver = SurfaceAlievPanfilovSolver(mesh, scale, dt=DT, stim_nodes=stim)
    except ValueError:  # small triangles near cuts: fall back to 0.8x this mesh's explicit bound
        solver = SurfaceAlievPanfilovSolver(mesh, scale, dt=1e-9, stim_nodes=stim)
        solver.dt = 0.8 * solver.stability_bound
        print(f"  dt reduced to {solver.dt:.5f} (bound {solver.stability_bound:.5f})", flush=True)
    return solver.run(T, save_every=10 ** 9)["activation_time"]


def main(n_sim: int = 10) -> dict:
    import meshio

    atlas = load_fibernet_vtk(ATLAS, scale_mm_per_unit=1.0, fibre_normalisation=25.0)
    A_pts, A_f = atlas.points, atlas.faces
    A_area = float(triangle_areas(A_pts, A_f).sum())
    a_loops = sorted(boundary_loops(A_f), key=len, reverse=True)

    # Atlas tensors use the adopted reading (load_fibernet_vtk default,
    # inverse_in_surface). Gate 3 identity test: transfer the atlas onto itself
    # (identity warp and map) and compare with the atlas tensors.
    D_id, _ = transfer_tensors(A_pts, A_f, A_pts, A_f, atlas.tensors, np.eye(3))
    identity_err = float(np.abs(D_id - atlas.tensors).max())
    print(f"atlas: {len(A_pts)} pts, {len(a_loops)} boundary loops, identity max|dD| = {identity_err:.2e}", flush=True)

    p2 = json.load(open(REPO_ROOT / "results" / "la_meshes" / "summary.json"))["per_case"]
    cases, sims, excluded = {}, {}, {}
    for case, st in p2.items():
        t0 = time.time()
        try:
            m = meshio.read(REPO_ROOT / "data" / "processed" / "miccai_la" / case / "surface.vtk")
            pts, faces = np.asarray(m.points, float), m.cells_dict["triangle"].astype(np.int64)
            rec = {"phase2_passed": bool(all(st["checks"].values()))}
            if not rec["phase2_passed"]:
                import pymeshfix

                mf = pymeshfix.MeshFix(pts, faces)
                mf.repair()
                pts = np.asarray(mf.points if hasattr(mf, "points") else mf.v, float)
                faces = np.asarray(mf.faces if hasattr(mf, "faces") else mf.f, np.int64)
                rec["repaired"] = quality(pts, faces)
                r = rec["repaired"]
                if not (r["quality_min"] > 0.3 and r["non_manifold_edges"] == 0 and r["boundary_edges"] == 0):
                    excluded[case] = {"reason": "failed quality after pymeshfix repair", **r}
                    print(f"{case}: excluded after repair {r}", flush=True)
                    continue
            area = float(triangle_areas(pts, faces).sum())
            reg = register_atlas(A_pts, A_area, pts, area)
            # Plane-cut radius retries: keep the first that yields exactly one
            # loop per atlas orifice, else the one with most distinct labels.
            best = None
            for rf in (1.5, 1.2, 1.8, 1.0, 2.2):
                t_ = trim_orifices(pts, faces, reg["warped"], A_f, radius_factor=rf)
                lab_ = sorted(l["label"] for l in t_["loops"])
                score = (lab_ == sorted(t_["atlas_loop_names"]), len(set(lab_)) - (len(lab_) - len(set(lab_))))
                if best is None or score > best[0]:
                    best = (score, t_, rf)
                if score[0]:
                    break
            _, tr, rf_used = best
            cp, cf = tr["points"], tr["faces"]
            D_p, fib = transfer_tensors(cp, cf, reg["warped"], A_f, atlas.tensors, reg["linear"])
            scar = transfer_cell_labels(cp, cf, reg["warped"], A_f, atlas.cell_data["scar"]).astype(np.int32)
            pace = int(np.linalg.norm(cp - reg["warped"][int(np.nanargmin(atlas.point_data["activation_times"]))],
                                      axis=1).argmin())
            labels = sorted(l["label"] for l in tr["loops"])
            rec.update(
                area_cm2=area / 100, registration={k: reg[k] for k in ("rigid_mean_mm", "deformable_mean_mm",
                                                                        "patient_to_atlas_mean_mm")},
                n_loops=len(tr["loops"]), loops=tr["loops"], n_removed_vertices=tr["n_removed_vertices"],
                clip_radius_factor=rf_used,
                loops_match_atlas=bool(labels == sorted(tr["atlas_loop_names"])),
                clipped_quality=quality(cp, cf), scar_triangles=int(scar.sum()), pacing_node=pace,
            )
            meshio.write(REPO_ROOT / "data" / "processed" / "miccai_la" / case / "surface_clipped.vtk",
                         meshio.Mesh(cp, [("triangle", cf)], point_data={"boundary_id": tr["boundary_id"]},
                                     cell_data={"fibers": [fib], "scar": [scar]}))

            if len(sims) < n_sim:
                stim = np.linalg.norm(cp - cp[pace], axis=1) <= STIM_R * SCALE
                act = simulate(cp, cf, D_p, np.ones(len(cf)), stim)
                mesh = SurfaceMesh(cp / SCALE, cf, np.zeros((len(cf), 3, 3)))
                cv = cv_ratio(mesh, act, fib, exclude_nodes=stim | (tr["boundary_id"] > 0))
                sim = {"activated_fraction": float(np.isfinite(act).mean()), "total_activation_time":
                       float(np.nanmax(act)), "cv": cv}
                scar_used, tries = scar.astype(bool), []
                for attempt in ("atlas_scar", "disc_9mm", "disc_12mm"):
                    if attempt != "atlas_scar":
                        c0 = int(np.linalg.norm(cp - (cp[cf[scar.astype(bool)]].mean((0, 1)) if scar.any()
                                                      else cp[pace]), axis=1).argmin())
                        g = geodesic_from(cp, cf, c0, limit=13.0)
                        scar_used = (g[cf] <= float(attempt[5:-2])).all(1)
                    if not scar_used.any():
                        tries.append({"scar": attempt, "triangles": 0})
                        continue
                    act_s = simulate(cp, cf, D_p, np.where(scar_used, D_ISCH, 1.0), stim)
                    snodes = np.unique(cf[scar_used])
                    blocked = int((~np.isfinite(act_s[snodes])).sum())
                    tries.append({"scar": attempt, "triangles": int(scar_used.sum()), "scar_nodes": int(len(snodes)),
                                  "blocked_in_scar": blocked, "blocked_total": int((~np.isfinite(act_s)).sum())})
                    if blocked >= MIN_BLOCKED:
                        break
                sim["scar_attempts"] = tries
                sim["scar_verified"] = bool(tries and tries[-1].get("blocked_in_scar", 0) >= MIN_BLOCKED)
                # Phase 6 patient-atria inputs: full tensors + the scar that was verified
                np.savez_compressed(REPO_ROOT / "data" / "processed" / "miccai_la" / case / "sim_inputs.npz",
                                    points_mm=cp, faces=cf, tensors=D_p, scar=scar_used, stim=stim, act_healthy=act,
                                    scar_verified=sim["scar_verified"])
                sims[case] = sim
                rec["sim"] = sim
            rec["runtime_s"] = time.time() - t0
            cases[case] = rec
            print(f"{case}: loops {labels} match={rec['loops_match_atlas']} reg {reg['deformable_mean_mm']:.2f} mm"
                  + (f" | CV ratio {rec['sim']['cv'].get('ratio', float('nan')):.2f}, act {rec['sim']['activated_fraction']:.3f},"
                     f" scar {rec['sim']['scar_attempts'][-1]}" if "sim" in rec else "")
                  + f" ({rec['runtime_s']:.0f}s)", flush=True)
        except Exception as e:
            excluded[case] = {"reason": f"{type(e).__name__}: {e}"}
            traceback.print_exc()

    ratios = [s["cv"]["ratio"] for s in sims.values() if "ratio" in s["cv"]]
    areas = [c["area_cm2"] for c in cases.values()]
    summary = {
        "atlas": {"n_points": len(A_pts), "n_boundary_loops": len(a_loops), "identity_max_abs_dD": identity_err,
                  "tensor_reading": "inverse_in_surface"},
        "n_retained": len(cases), "n_excluded": len(excluded), "excluded": excluded,
        "n_loops_match_atlas": int(sum(c["loops_match_atlas"] for c in cases.values())),
        "cv_ratios": ratios, "n_scar_verified": int(sum(s["scar_verified"] for s in sims.values())),
        "gate2": {"ge_20_retained": bool(len(cases) >= 20),
                  "median_area_60_to_150_cm2": bool(areas and 60 <= np.median(areas) <= 150),
                  "all_retained_clipped_loops_match_atlas": bool(cases and all(c["loops_match_atlas"] for c in cases.values()))},
        "gate3": {"identity_reproduces_tensors": bool(identity_err < 1e-5),
                  "cv_ratio_1p7_2p3_on_ge5_atria": bool(sum(1.7 <= r <= 2.3 for r in ratios) >= 5),
                  "all_simulated_scars_verified": bool(sims and all(s["scar_verified"] for s in sims.values()))},
        "cases": cases,
    }
    out = REPO_ROOT / "results" / "la_atria"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=1, default=float))
    return summary


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
