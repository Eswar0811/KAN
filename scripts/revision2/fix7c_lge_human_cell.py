"""Fix 7c. As fix 7b, but with the Courtemanche human atrial cell (ms, mm; fast-axis conductivity 0.2 mm2/ms, as in fix 5).
A scar b = 0.1 may not activate within 350 ms: such nodes are counted as inactive and the case is flagged."""
from rev.lge import *

BS = [D_STAR] + FAM + [1.0]
rows = []
for path in patients():
    case, pts, faces, D, stim = load_case(path)
    try:
        sc = scars(case, pts, faces)
    except AssertionError as e:
        rows.append(dict(case=case, error=str(e))); print(case, e, flush=True); continue
    for k, s in sc.items():
        tri = s["tri"]
        row = dict(case=case, k_sd=k, nodes=len(pts), **{q: s[q] for q in ("scar_share_of_wall", "largest_patch_mm2", "scar_area_mm2")})
        if tri.sum() < 10:
            row["note"] = "fewer than 10 scar triangles; not simulated"; rows.append(row); print(js(row), flush=True); continue
        sn = scar_nodes_of(faces, tri, len(pts)); far = far_mask(pts, sn)
        o = Ops(pts, faces, D * 0.2, [np.where(tri, b, 1.0) for b in BS])
        T = 150.0 if QUICK else 350.0
        A = simulate(o, CRN(), stim, T, 0.02, log=f"{case[:8]} CRN k={k}")["act"]
        row.update(healthy_total_ms=float(np.nanmax(np.where(np.isfinite(A[:, -1]), A[:, -1], np.nan))), scar_nodes=int(sn.sum()),
                   remote_nodes=int(far.sum()), blocked_nodes=int((~np.isfinite(A[sn, 0])).sum()), T_ms=T,
                   remote_ms={}, remote_one_sided={}, inactive_scar_nodes={})
        for j, b in enumerate(BS):
            both = far & np.isfinite(A[:, j]) & np.isfinite(A[:, 0])
            row["remote_ms"][str(b)] = float(np.sqrt(np.mean((A[both, j] - A[both, 0]) ** 2))) if both.any() else None
            row["remote_one_sided"][str(b)] = int((far & (np.isfinite(A[:, j]) != np.isfinite(A[:, 0]))).sum())
            row["inactive_scar_nodes"][str(b)] = int((~np.isfinite(A[sn, j])).sum())
        rows.append(row); print(js(row), flush=True)
save("fix7c_lge_human_cell", rows)
