"""Fix 7a. Patchy fibrosis: a random share f of the scar is blocked, the rest is healthy, in clusters of about 3 mm.
Can a uniform slow scar still imitate it remotely?"""
from rev.core import *

P, F, D, scar, pace = load_la(); n0 = len(P); rng = np.random.default_rng(0)
for _ in range(0 if QUICK else 1): P, F, D, scar = subdivide(P, F, D, scar)
sn = scar_nodes_of(F, scar, len(P)); far = ~sn & (cKDTree(P[sn]).query(P)[0] >= 5); cen = P[F].mean(1); it = np.flatnonzero(scar)
fs, seeds = ((.5, .9), 1) if QUICK else ((.3, .5, .7, .9), 4); S, meta = [], []
W = np.exp(-((cen[it][:, None] - cen[it][None]) ** 2).sum(2) / (2 * 1.5 ** 2))
for f in fs:
    for sd in range(seeds):
        g = W @ rng.standard_normal(len(it)) / np.sqrt((W ** 2).sum(1)); s = np.ones(len(F)); s[it[g <= np.quantile(g, f)]] = D_STAR
        S.append(s); meta.append((f, sd))
bs = [.05, .1, .2, .3, .4, .55, .7, 1.0]; stim = np.linalg.norm(P - pace, axis=1) <= 5
N = vertex_normals(P / SCALE, F); c = np.flatnonzero(sn); pi = c[np.linspace(0, len(c) - 1, 10 if QUICK else 40).astype(int)]
pr = P[pi] / SCALE + .2 * N[pi]; dt = .004 if QUICK else .001; ev = int(round(.1 / dt))
def go(S, nm): o = Ops(P / SCALE, F, D, S); return simulate(o, AP(), stim, 30., dt, o.lead(pr), ev, log=nm)
t, a = go(S, "patchy truth"), go([np.where(scar, b, 1.) for b in bs], "uniform twins"); tot = a["act"][:, -1].max(); rows = []
for j, (f, sd) in enumerate(meta):
    rem = [rms_pct(a["act"][:, k], t["act"][:, j], far, tot) for k in range(len(bs))]; k = int(np.argmin(rem))
    amp = np.abs(np.log(np.ptp(a["egm"][k], 1) / np.ptp(t["egm"][j], 1)))
    rows.append(dict(blocked_fraction=f, seed=sd, inactive_scar_nodes_true=int((~np.isfinite(t["act"][sn, j])).sum()), scar_nodes=int(sn.sum()),
                     best_uniform_b=bs[k], smallest_remote_pct=rem[k], smallest_remote_ms=rem[k] * tot * MS / 100,
                     twin_inactive=int((~np.isfinite(a["act"][sn, k])).sum()), lesion_amp_abs_ln_median=float(np.median(amp))))
    print(js(rows[-1]), flush=True)
save("fix7_patchy_scar", rows)
