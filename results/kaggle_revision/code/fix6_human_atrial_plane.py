"""Fix 6. Planar block with the Courtemanche human atrial cell, in mm and ms, with electrograms."""
from rev.core import *

L, R, D_ISO = 40.0, 12.8, 0.15                                    # mm, mm, mm2/ms (about 0.6 m/s)
bs = [D_STAR, .05, .1, .2, .4, .7, 1.0]; res = []
for dx in ([.5] if QUICK else [.4, .2]):
    g = int(round(L / dx)) + 1; m = grid_surface(g, g, dx); P, F = m.points, m.faces
    r = np.linalg.norm(P[:, :2] - L / 2, axis=1); rc = np.linalg.norm(P[F].mean(1)[:, :2] - L / 2, axis=1)
    ind = .5 * (1 - np.tanh((rc - R) / 1.2)); S = [D_ISO * (1 + (b - 1) * ind) for b in bs]
    ops = Ops(P, F, m.tensors, S); pr = np.array([[L / 2, L / 2, 1.], [L / 2 + 6, L / 2, 1.], [L / 2, L - 3, 1.]])
    T = 150. if QUICK else 300.; dt = .02
    s = simulate(ops, CRN(), P[:, 0] <= 2, T, dt, ops.lead(pr), 25, log=f"CRN dx={dx}")
    A, e = s["act"], s["egm"]; inside, far = r <= R, r >= R + 5; tot = A[:, -1].max()
    row = dict(dx=dx, healthy_total_ms=tot, inactive_in_patch={b: int((inside & ~np.isfinite(A[:, j])).sum()) for j, b in enumerate(bs)},
               patch_nodes=int(inside.sum()),
               remote_pct={b: rms_pct(A[:, j], A[:, 0], far, tot) for j, b in enumerate(bs) if j},
               remote_ms={b: rms_pct(A[:, j], A[:, 0], far, tot) * tot / 100 for j, b in enumerate(bs) if j},
               lesion_amp_ln={b: float(np.log(np.ptp(e[j, 0]) / np.ptp(e[0, 0]))) for j, b in enumerate(bs) if j},
               lesion_slope_ln={b: float(np.log(-np.diff(e[j, 0]).min() / -np.diff(e[0, 0]).min())) for j, b in enumerate(bs) if j})
    res.append(row); print(js(row, indent=1), flush=True)
    np.savez_compressed(OUT / f"fix6_dx{dx}.npz", act=A, egm=e, P=P, bs=bs)
save("fix6_human_atrial_plane", res)
