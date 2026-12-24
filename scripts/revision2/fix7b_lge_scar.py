"""Fix 7b. Ten patient atria, each with its own LGE-derived scar (not one atlas scar transferred to all).
True: scar fully blocked. Alternatives: uniform slow scar b = 0.05 ... 0.7 and healthy (b = 1). Aliev-Panfilov as in the paper.
Remote = non-scar nodes at least 5 mm from the scar. Reported in ms with the model's 12.9 ms per time unit."""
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
        row = dict(case=case, k_sd=k, nodes=len(pts), **{q: s[q] for q in ("scar_share_of_wall", "largest_patch_mm2", "scar_area_mm2", "threshold", "align_median_voxels")})
        if tri.sum() < 10:
            row["note"] = "fewer than 10 scar triangles; not simulated"; rows.append(row); print(js(row), flush=True); continue
        sn = scar_nodes_of(faces, tri, len(pts)); far = far_mask(pts, sn)
        o = Ops(pts / SCALE, faces, D, [np.where(tri, b, 1.0) for b in BS])
        A = simulate(o, AP(), stim, 60.0, 0.004, log=f"{case[:8]} AP k={k}")["act"]
        tot = float(np.nanmax(np.where(np.isfinite(A[:, -1]), A[:, -1], np.nan)))
        row.update(healthy_total_ms=tot * MS, scar_nodes=int(sn.sum()), remote_nodes=int(far.sum()),
                   blocked_nodes=int((~np.isfinite(A[sn, 0])).sum()), remote_ms={}, remote_one_sided={}, inactive_scar_nodes={})
        for j, b in enumerate(BS):
            both = far & np.isfinite(A[:, j]) & np.isfinite(A[:, 0])
            row["remote_ms"][str(b)] = float(MS * np.sqrt(np.mean((A[both, j] - A[both, 0]) ** 2))) if both.any() else None
            row["remote_one_sided"][str(b)] = int((far & (np.isfinite(A[:, j]) != np.isfinite(A[:, 0]))).sum())
            row["inactive_scar_nodes"][str(b)] = int((~np.isfinite(A[sn, j])).sum())
        rows.append(row); print(js(row), flush=True)
save("fix7b_lge_scar", rows)
