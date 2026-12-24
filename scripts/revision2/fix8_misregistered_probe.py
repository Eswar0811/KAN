"""Fix 8. A recording at the lesion tells block from slow conduction when it is placed exactly. What if the placement is off?

Truth: the blocked scar of the FiberNet atrium. Alternatives: uniform slow scars b = 0.05 ... 0.7 (Aliev-Panfilov, as in the paper).
Probes sit at m sites inside the scar. The recording is made at the claimed sites shifted by an unknown registration offset
(one shift for all probes, 0 to 10 mm along the surface). The analyst knows only that the offset is at most `offset_mm`, so a twin
is rejected only if its electrograms match the data at NO shift within that radius:
    T = min over allowed shifts c of  sum_k || y_k - twin_b(site_k + c) ||^2 / sigma_k^2
Noise is Gaussian, sigma = noise share x the peak-to-peak amplitude of the true electrogram at that site. The 5 % false-alarm
level is set from simulated data that the twin itself would produce at the claimed sites. Power is the worst case over the
twins and over the true offset direction (8 directions at the stated radius). Monte Carlo over the noise only."""
from rev.core import *

P, F, D, scar, pace = load_la(); n = len(P); sn = scar_nodes_of(F, scar, n)
stim = np.linalg.norm(P - pace, axis=1) <= 5
N = vertex_normals(P / SCALE, F)
FAM = [0.05, 0.1, 0.2, 0.4, 0.7]
RADII, NAZ, NSITE = [2, 5, 10], 8, (3 if QUICK else 10)
rng = np.random.default_rng(1)

# sites: farthest-point sample of the scar nodes; shifts: the site moved along the surface by r mm in 8 directions
sc = np.flatnonzero(sn); c0 = sc[np.argmin(np.linalg.norm(P[sc] - P[sc].mean(0), axis=1))]
sites = [c0]
for _ in range(NSITE - 1):
    d = np.min([np.linalg.norm(P[sc] - P[s], axis=1) for s in sites], axis=0); sites.append(sc[int(np.argmax(d))])
tree = cKDTree(P)
shifts = [(0, 0.0)] + [(r, th) for r in RADII for th in np.arange(NAZ) * 2 * np.pi / NAZ]     # shift 0 = claimed site
nodes = np.zeros((len(sites), len(shifts)), int)
for i, s in enumerate(sites):
    nrm = N[s] / np.linalg.norm(N[s]); e1 = np.cross(nrm, [0, 0, 1.]); e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-6 else np.cross(nrm, [1., 0, 0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(nrm, e1)
    for j, (r, th) in enumerate(shifts):
        nodes[i, j] = tree.query(P[s] + r * (np.cos(th) * e1 + np.sin(th) * e2))[1]
probe_nodes = nodes.ravel(); pr = P[probe_nodes] / SCALE + .2 * N[probe_nodes]
print(len(sites), "sites x", len(shifts), "shifts =", len(pr), "probes", flush=True)

dt = .004; ev = int(round(.1 / dt)); T = 30.
o = Ops(P / SCALE, F, D, [np.where(scar, b, 1.) for b in [D_STAR] + FAM])
r = simulate(o, AP(), stim, T, dt, o.lead(pr), ev, log="lesion probes")
E = r["egm"].reshape(len(FAM) + 1, len(sites), len(shifts), -1)[..., ::2]        # (map, site, shift, time)
np.savez_compressed(OUT / "fix8_egm.npz", egm=E, sites=sites, shifts=np.array(shifts), nodes=nodes, bs=FAM)
inactive = int((~np.isfinite(r["act"][sn, 0])).sum()); print("inactive scar nodes in the true run:", inactive, flush=True)
true, twin = E[0], E[1:]                                                          # twin: (b, site, shift, time)
amp = np.ptp(true[:, 0, :], axis=1)                                               # true p-p amplitude at each claimed site
NMC, ALPHA = (200 if QUICK else 1000), 0.05
rows = []
for nz in ([.05] if QUICK else [.05, .1, .2]):
    sig = nz * amp                                                                # (site,)
    for rho in [0] + RADII:
        allowed = [j for j, (rr, _) in enumerate(shifts) if rr <= rho]            # includes the claimed placement
        true_js = [0] if rho == 0 else [j for j, (rr, _) in enumerate(shifts) if rr == rho]
        for m in ([1, 3] if QUICK else [1, 3, 5, 10]):
            worst, worst_b = 1.0, None
            for ib, b in enumerate(FAM):
                pred = np.stack([(twin[ib, :m, j] / sig[:m, None]).ravel() for j in allowed])        # (shift, m*time)
                def tmin(mu):                                                     # mu: (m*time,) noiseless data
                    y = mu[None] + rng.standard_normal((NMC, mu.size))
                    t = (y ** 2).sum(1)[:, None] - 2 * y @ pred.T + (pred ** 2).sum(1)[None]
                    return t.min(1)
                crit = np.quantile(tmin((twin[ib, :m, 0] / sig[:m, None]).ravel()), 1 - ALPHA)
                pw = min(float((tmin((true[:m, j] / sig[:m, None]).ravel()) > crit).mean()) for j in true_js)
                if pw < worst: worst, worst_b = pw, b
            rows.append(dict(noise=nz, offset_mm=rho, probes=m, worst_power=worst, worst_b=worst_b, allowed_shifts=len(allowed)))
            print(js(rows[-1]), flush=True)
save("fix8_misregistered_probe", rows)
