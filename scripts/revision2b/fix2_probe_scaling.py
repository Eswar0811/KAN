"""Fix 2 (extended to 8,000 probes, so that the 5 mm case gets a number instead of 'not reached by 3,000'). How many remote activation-time probes does it take to reject a slow-conduction twin of a true block?

Truth: the blocked-scar run of the FiberNet atrium. Alternatives: uniform slow scars b = 0.05 ... 0.7 (all conduct).
Probes are random remote nodes (>= 5 mm from the scar). Timing error: independent Gaussian, SD in ms. Position error:
each probe is recorded up to a Gaussian displacement (SD per axis, mm), which adds |grad t|^2 * SD^2 to its timing variance.
Three tests, all at 5 % false alarms; power is the worst case over the family, averaged over random probe sets:
  omnibus  chi-square on the residual (data - twin), clock fixed       (what a residual-style check does)
  optimal  Neyman-Pearson test for the known alternative                (an upper bound on any test)
  shared   the same, with the clock offset and scale unknown (as in fix 5), projected out
Everything is exact (noncentral chi-square and normal tails); the only random part is the choice of probe sites.
The activation fields are read from the repository's saved atlas run (results/kaggle_rerun2/atrium_slow_conduction)."""
from rev.core import *
from scipy.stats import chi2, ncx2, norm

Z = np.load(os.environ.get("REV_FAMILY", "/kaggle/tmp/atrium_family.npz"))
P, remote, d_scar = Z["P"], Z["remote"].astype(bool), Z["d_scar"]
truth = Z["act_true"] * MS                                            # ms
FAM = [0.05, 0.1, 0.2, 0.4, 0.7]
twins = {b: Z[f"act_b{b}"] * MS for b in FAM}
rng = np.random.default_rng(0)

# local activation-time gradient magnitude of each twin (ms per mm), from the 10 nearest nodes
tree = cKDTree(P); _, nb = tree.query(P, 11); nb = nb[:, 1:]
dX = P[nb] - P[:, None]
G = np.einsum("nki,nkj->nij", dX, dX) + 1e-6 * np.eye(3)


def grad_mag(m):
    dm = m[nb] - m[:, None]
    g = np.linalg.solve(G, np.einsum("nki,nk->ni", dX, dm)[..., None])[..., 0]
    return np.linalg.norm(g, axis=1)


grad = {b: grad_mag(np.where(np.isfinite(m), m, np.nanmax(m))) for b, m in twins.items()}
ok = remote & np.isfinite(truth) & np.all([np.isfinite(m) for m in twins.values()], axis=0)
pools = {"remote (>= 5 mm)": ok, "remote near (5-15 mm)": ok & (d_scar < 15), "remote far (> 15 mm)": ok & (d_scar >= 15)}
MS_LIST = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000]   # up to a full high-density map; pools smaller than M stop earlier
TIMING, POSITION = ([2.2], [0, 2]) if QUICK else ([2.2, 4.4, 8.7], [0, 2, 5])
NDRAW = 20 if QUICK else 200; ALPHA = 0.05; zA = norm.ppf(1 - ALPHA)
rows = []
for pname, mask in pools.items():
    idx = np.flatnonzero(mask); print(pname, len(idx), "nodes", flush=True)
    for tsd in TIMING:
        for psd in POSITION:
            power = []
            for M in MS_LIST:
                if M > len(idx): break
                acc = np.zeros((len(FAM), 3))
                for _ in range(NDRAW):
                    s = rng.choice(idx, M, replace=False)
                    for ib, b in enumerate(FAM):
                        delta = truth[s] - twins[b][s]
                        var = tsd ** 2 + psd ** 2 * grad[b][s] ** 2
                        w = 1 / np.sqrt(var); dw = delta * w
                        lam = float((dw ** 2).sum())
                        p_omni = float(ncx2.sf(chi2.ppf(1 - ALPHA, M), M, lam))
                        p_opt = float(norm.sf(zA - np.sqrt(lam)))
                        Zw = np.c_[w, twins[b][s] * w]                   # clock offset and scale, weighted
                        r = dw - Zw @ np.linalg.lstsq(Zw, dw, rcond=None)[0]
                        p_sh = float(norm.sf(zA - np.sqrt(float((r ** 2).sum()))))
                        acc[ib] += (p_omni, p_opt, p_sh)
                worst = (acc / NDRAW).min(0)                              # worst case over the family
                power.append([M, *worst.tolist()])
            pw = np.array(power)
            first = lambda c: next((int(m) for m, v in zip(pw[:, 0], pw[:, c]) if v >= 0.95), None)
            rows.append(dict(pool=pname, timing_sd_ms=tsd, position_sd_mm=psd, m95_omnibus=first(1), m95_optimal=first(2),
                             m95_optimal_shared_error=first(3), power=power, pool_nodes=len(idx), family=FAM, draws=NDRAW))
            print(js({k: v for k, v in rows[-1].items() if k != "power"}), flush=True)
save("fix2_probe_scaling_8000", rows)
