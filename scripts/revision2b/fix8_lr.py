"""Fix 8, second test. Reads the electrograms that fix 8 saved (fix8_egm.npz) and applies a likelihood-ratio test between
'twin b' and 'block', both allowed any registration shift up to the stated offset:
    T = min_c ||y - twin_b(c)||^2 / sigma^2  -  min_c ||y - block(c)||^2 / sigma^2        (large T: reject the twin)
The 5 % critical value is the largest over the null shifts (claimed site and every shift at the offset), so the false-alarm rate
is at most 5 % wherever the probe really landed. Power is the worst case over b and over the true offset direction.
Sites are added in order of how well they separate block from slow conduction (most informative first), so adding a probe adds
information. No new simulation: the same electrograms as fix 8."""
from rev.core import *

Z = np.load(Path(os.environ.get("REV_FIX8_EGM", OUT / "fix8_egm.npz")))
E, shifts, FAM = Z["egm"], [tuple(s) for s in Z["shifts"]], [float(b) for b in Z["bs"]]
true, twin = E[0], E[1:]                                                         # (site, shift, time) and (b, site, shift, time)
amp = np.ptp(true[:, 0, :], axis=1); rng = np.random.default_rng(2); NMC = 300 if QUICK else 2000; rows = []
sep = np.array([[np.sum((true[i, 0] - twin[ib, i, 0]) ** 2) / amp[i] ** 2 for i in range(len(amp))] for ib in range(len(FAM))])
order = list(np.argsort(-sep.min(0)))                                            # most informative site (worst b) first
RADII = sorted({r for r, _ in shifts if r > 0})
for nz in ([.05] if QUICK else [.05, .1, .2]):
    sig = nz * amp
    for rho in [0] + RADII:
        allowed = [j for j, (r, _) in enumerate(shifts) if r <= rho]; at = [0] if rho == 0 else [j for j, (r, _) in enumerate(shifts) if r == rho]
        for m in (1, 3, 5, 10):
            s_ = order[:m]; worst, wb = 1.0, None
            B_ = np.stack([(true[s_, j] / sig[s_, None]).ravel() for j in allowed])
            for ib, b in enumerate(FAM):
                T_ = np.stack([(twin[ib, s_, j] / sig[s_, None]).ravel() for j in allowed])
                def stat(mu):
                    y = mu[None] + rng.standard_normal((NMC, mu.size)); yy = (y ** 2).sum(1)[:, None]
                    return (yy - 2 * y @ T_.T + (T_ ** 2).sum(1)[None]).min(1) - (yy - 2 * y @ B_.T + (B_ ** 2).sum(1)[None]).min(1)
                crit = max(np.quantile(stat((twin[ib, s_, j] / sig[s_, None]).ravel()), .95) for j in set(at) | {0})
                pw = min(float((stat((true[s_, j] / sig[s_, None]).ravel()) > crit).mean()) for j in at)
                if pw < worst: worst, wb = pw, b
            rows.append(dict(noise=nz, offset_mm=rho, probes=m, worst_power=worst, worst_b=wb, test="likelihood ratio", sites=[int(x) for x in s_]))
            print(js({k: v for k, v in rows[-1].items() if k != "sites"}), flush=True)
save("fix8_lr", rows)
