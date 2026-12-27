"""Shared runner for fixes 7b and 7c. For each patient atrium and its LGE scar, simulate the blocked scar (truth), uniform
slow scars b = 0.05 ... 0.7 and healthy tissue (b = 1), and record, beyond 5 mm from the scar:
  remote_ms             RMS activation difference over nodes that both runs activate
  remote_region_missed  nodes the blocked run never activates but the twin does (a missing region on any map)
  remote_twin_missed    nodes the twin never activates but the blocked run does (should be ~0)
A run is valid only if healthy tissue activates every node (checked; the row is flagged otherwise)."""
from rev.lge import *

BS = [D_STAR] + FAM + [1.0]


def run(model, tag, refine, T, dt, scale_D, units_ms):
    sel = os.environ.get("REV_CASES")                                  # e.g. "0::2" to split the atria over two GPUs
    paths = patients()
    if sel: paths = paths[slice(*[int(x) if x else None for x in sel.split(":")])]
    names = [x for x in os.environ.get("REV_CASE_NAMES", "").split(",") if x]   # e.g. "1D7CUD,3DA0T2": only atria whose name starts so
    if names: paths = [p for p in paths if any(str(np.load(p)["case"]).startswith(x) for x in names)]
    rows = []
    for path in paths:
        case, pts, faces, D, stim = load_case(path)
        try:
            sc = scars(case, pts, faces)
        except AssertionError as e:
            rows.append(dict(case=case, error=str(e))); print(case, e, flush=True); continue
        for k, s in sc.items():
            tri = s["tri"]
            row = dict(case=case, k_sd=k, nodes=len(pts), refine=refine, **{q: s[q] for q in ("scar_share_of_wall", "largest_patch_mm2", "scar_area_mm2", "threshold", "align_median_voxels")})
            if tri.sum() < 10:
                row["note"] = "fewer than 10 scar triangles; not simulated"; rows.append(row); print(js(row), flush=True); continue
            p, f, d, t = pts, faces, D, tri
            for _ in range(refine): p, f, d, t = subdivide(p, f, d, t)      # old nodes keep their index
            st = stim if refine == 0 else cKDTree(pts[stim]).query(p)[0] <= 0.6
            o = Ops(p if model is CRN else p / SCALE, f, d * scale_D, [np.where(t, b, 1.0) for b in BS])
            A = simulate(o, model(), st, T, dt, log=f"{case[:8]} {tag} k={k} refine={refine}")["act"][: len(pts)] * units_ms
            sn = scar_nodes_of(faces, tri, len(pts)); far = far_mask(pts, sn); fin = np.isfinite(A)
            row.update(healthy_total_ms=float(A[fin[:, -1], -1].max()), healthy_all_active=bool(fin[:, -1].all()), healthy_inactive=int((~fin[:, -1]).sum()),
                       T_ms=T * units_ms, scar_nodes=int(sn.sum()), remote_nodes=int(far.sum()), blocked_nodes=int((~fin[sn, 0]).sum()),
                       remote_ms={}, remote_region_missed={}, remote_twin_missed={}, inactive_scar_nodes={})
            for j, b in enumerate(BS):
                both = far & fin[:, j] & fin[:, 0]
                row["remote_ms"][str(b)] = float(np.sqrt(np.mean((A[both, j] - A[both, 0]) ** 2))) if both.any() else None
                row["remote_region_missed"][str(b)] = int((far & ~fin[:, 0] & fin[:, j]).sum())
                row["remote_twin_missed"][str(b)] = int((far & fin[:, 0] & ~fin[:, j]).sum())
                row["inactive_scar_nodes"][str(b)] = int((~fin[sn, j]).sum())
            if not row["healthy_all_active"]: print(f"WARNING {case}: healthy run left {row['healthy_inactive']} nodes inactive; row is not valid", flush=True)
            rows.append(row); print(js(row), flush=True)
    return rows
