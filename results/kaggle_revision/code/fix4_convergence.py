"""Fix 4. Is the 0.40 % remote difference a mesh or time-step artefact? Same anatomy and scar at 1.09, 0.54, 0.27 mm."""
from rev.core import *

P0, F0, D0, scar0, pace = load_la(); n0 = len(P0)
sn = scar_nodes_of(F0, scar0, n0); far = ~sn & (cKDTree(P0[sn]).query(P0)[0] >= 5)
bs = [D_STAR, .05, .1, .2, .4, .7, 1.0]
runs = [(0, .004), (0, .002), (1, .001)] + ([] if QUICK else [(2, .00025)])
rows, (P, F, D, scar), lev = [], (P0, F0, D0, scar0), 0
for sub, dt in runs:
    while lev < sub: P, F, D, scar = subdivide(P, F, D, scar); lev += 1
    ops = Ops(P / SCALE, F, D, [np.where(scar, b, 1.) for b in bs])
    r = simulate(ops, AP(), np.linalg.norm(P - pace, axis=1) <= 5, 40., dt, log=f"sub{sub}")
    A = r["act"]; tot = A[:, -1].max(); nr = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1) / 2
    dead = ~np.isfinite(A[:, 0])
    rows.append(dict(sub=sub, nodes=len(P), edge_mm=1.09 / 2 ** sub, dt=r["dt"], healthy_total=tot,
                     blocked_area_mm2=float((nr * dead[F].mean(1)).sum()), blocked_share_of_scar=float((nr * dead[F].mean(1)).sum() / nr[scar].sum()),
                     alternatives_all_conduct=bool(np.isfinite(A[:, 1:]).all()),
                     remote_pct={b: rms_pct(A[:n0, j], A[:n0, 0], far, tot) for j, b in enumerate(bs) if j}))
    print(js(rows[-1]), flush=True)
save("fix4_convergence", rows)
