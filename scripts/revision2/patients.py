"""Build patient left atria from the 2018 Atrial Segmentation Challenge LGE images (UA-MT redistribution, research use, cite
Xiong et al. 2021): download, surface mesh, atlas registration, pulmonary-vein and mitral clipping, fibre tensors, pacing node.
No simulation here (that is fix 7b/7c). Mirrors scripts/run_phase2_la_meshes.py and scripts/run_phase3_atria.py, which it reuses."""
from rev.core import *
import traceback
from scripts.fetch_la2018 import main as fetch
from src.data.ecgi_geometry import triangle_areas
from src.data.la_atlas import boundary_loops, register_atlas, transfer_tensors, trim_orifices
from src.data.la_mesh_pipeline import clean_la_surface, load_la2018_h5, passes_quality
from src.solvers.aliev_panfilov_surface import load_fibernet_vtk

NWANT, NFETCH = (2 if QUICK else 10), (3 if QUICK else 14)
cases = fetch(NFETCH)
atlas = load_fibernet_vtk(REPO / "data/la_fibernet/LA_model.vtk", scale_mm_per_unit=1.0, fibre_normalisation=25.0)
A_pts, A_f = atlas.points, atlas.faces; A_area = float(triangle_areas(A_pts, A_f).sum())
pace_a = int(np.nanargmin(atlas.point_data["activation_times"]))
outdir = REPO / "data/processed/patients"; outdir.mkdir(parents=True, exist_ok=True)
done, log = [], []
for case in cases:
    if len(done) >= NWANT: break
    t0 = time.time()
    try:
        mesh, st = clean_la_surface(load_la2018_h5(REPO / "data/la2018" / case / "mri_norm2.h5"))
        chk = passes_quality(st)
        if not all(chk.values()): log.append(dict(case=case, skipped="mesh quality", checks=chk)); print(case, "skipped: mesh quality", chk, flush=True); continue
        pts, faces = mesh.points, mesh.faces; area = float(triangle_areas(pts, faces).sum())
        reg = register_atlas(A_pts, A_area, pts, area)
        best = None
        for rf in (1.5, 1.2, 1.8, 1.0, 2.2):
            t_ = trim_orifices(pts, faces, reg["warped"], A_f, radius_factor=rf)
            lab = sorted(l["label"] for l in t_["loops"])
            score = (lab == sorted(t_["atlas_loop_names"]), len(set(lab)) - (len(lab) - len(set(lab))))
            if best is None or score > best[0]: best = (score, t_, rf)
            if score[0]: break
        _, tr, rf = best; cp, cf = tr["points"], tr["faces"]
        D_p, _ = transfer_tensors(cp, cf, reg["warped"], A_f, atlas.tensors, reg["linear"])
        pace = int(np.linalg.norm(cp - reg["warped"][pace_a], axis=1).argmin())
        np.savez_compressed(outdir / f"{case}.npz", points_mm=cp, faces=cf, tensors=D_p, pace=pace, case=case)
        done.append(case); log.append(dict(case=case, nodes=len(cp), area_cm2=area / 100, loops_match=bool(best[0][0]), clip_radius_factor=rf,
                                           registration_mm=reg["deformable_mean_mm"], seconds=time.time() - t0))
        print("OK", js(log[-1]), flush=True)
    except Exception as e:
        log.append(dict(case=case, failed=f"{type(e).__name__}: {e}")); traceback.print_exc()
save("patients_build", dict(retained=done, log=log))
assert done, "no patient atrium could be built"
