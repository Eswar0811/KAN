"""Fix 5. Break the inverse crime: data from a different cell model, a finer mesh, perturbed fibres and pacing;
inference with the paper's own coarse Aliev-Panfilov atrium. Exact grid posterior for scar conductivity b, with the
clock (offset and scale) unknown."""
from rev.core import *

SUB, D_FAST, T = (0 if QUICK else int(os.environ.get("REV_SUB", 2))), 0.2, float(os.environ.get("REV_T", 350))
P, F, D, scar, pace = load_la(); n0 = len(P); rng = np.random.default_rng(0)
sn = scar_nodes_of(F, scar, n0); far = ~sn & (cKDTree(P[sn]).query(P)[0] >= 5)

# --- the model used for inference (paper's solver), a grid in b
grid = np.r_[D_STAR, .001, .01, .03, .05, .07, .1, .14, .2, .28, .4, .55, .7, .85, 1.0]
M = simulate(Ops(P / SCALE, F, D, [np.where(scar, b, 1.) for b in grid]), AP(), np.linalg.norm(P - pace, axis=1) <= 5, 40., .004, log="model")["act"]
usable = far & np.isfinite(M).all(1)


def rotate_fibres(D, sd_deg):
    """Smooth random in-surface rotation of the conductivity tensor, standard deviation sd_deg."""
    x = rng.standard_normal(n0); E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    W = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n0, n0)); W = sp.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    for _ in range(100): x = W @ x
    th = np.deg2rad(sd_deg) * ((x - x.mean()) / x.std())[F].mean(1)
    nh = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); nh /= np.linalg.norm(nh, axis=1)[:, None]
    K = np.zeros((len(F), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -nh[:, 2], nh[:, 1], -nh[:, 0]; K -= K.transpose(0, 2, 1)
    Rm = np.eye(3) + np.sin(th)[:, None, None] * K + (1 - np.cos(th))[:, None, None] * K @ K
    return Rm @ D @ Rm.transpose(0, 2, 1)


true_b = [D_STAR, .2, .4, 1.0]
truths = {"same model (inverse crime)": MS * M[:, [int(np.argmin(abs(grid - b))) for b in true_b]]}
for name, sd, shift in [("human atrial cell, fine mesh", 0, 0), ("+ fibres 15 deg, pacing 3 mm", 15, 3)]:
    p, f, d, s = P, F, rotate_fibres(D, sd) if sd else D, scar
    for _ in range(SUB): p, f, d, s = subdivide(p, f, d, s)
    pc = P[np.argmin(abs(np.linalg.norm(P - pace, axis=1) - shift))] if shift else pace
    ops = Ops(p, f, d * D_FAST, [np.where(s, b, 1.) for b in true_b])
    truths[name] = simulate(ops, CRN(), np.linalg.norm(p - pc, axis=1) <= 5, T, .02, log=name)["act"][:n0]
np.savez_compressed(OUT / "fix5_truths.npz", M=M, grid=grid, **{f"t{i}": v for i, v in enumerate(truths.values())})


def posterior(y, X, sig):
    """Grid posterior of b; offset and time scale integrated out with flat priors, uniform prior in log b over the grid."""
    lp = []
    for j in range(X.shape[1]):
        Z = np.c_[np.ones(len(y)), X[:, j]]; c, *_ = np.linalg.lstsq(Z, y, rcond=None)
        lp.append(-((y - Z @ c) ** 2).sum() / (2 * sig ** 2) - .5 * np.linalg.slogdet(Z.T @ Z)[1])
    lp = np.array(lp); w = np.gradient(np.log(grid)); q = np.exp(lp - lp.max()) * w
    return q / q.sum()


rows = []
for name, Y in truths.items():
    ok = usable & np.isfinite(Y).all(1); idx = np.flatnonzero(ok); tot = np.nanmax(np.where(np.isfinite(Y[:, -1]), Y[:, -1], np.nan))
    sig_pct = rms_pct(Y[:, 2], Y[:, 0], ok, tot)
    print(f"\n{name}: healthy total {tot:.0f} ms; inactive scar nodes, blocked truth {int((~np.isfinite(Y[sn, 0])).sum())}, b=0.4 truth "
          f"{int((~np.isfinite(Y[sn, 2])).sum())}; block-vs-0.4 remote difference {sig_pct:.2f} % = {sig_pct * tot / 100:.2f} ms", flush=True)
    for j, b in enumerate(true_b):
        fit = []
        for k in range(len(grid)):
            Z = np.c_[np.ones(len(idx)), M[idx, k]]; c, *_ = np.linalg.lstsq(Z, Y[idx, j], rcond=None); fit.append(np.sqrt(np.mean((Y[idx, j] - Z @ c) ** 2)))
        k = int(np.argmin(fit)); disc = fit[k]
        row = dict(truth=name, true_b=b, best_b_all_nodes=grid[k], model_mismatch_rms_ms=disc, signal_block_vs_04_ms=sig_pct * tot / 100, probes={})
        for m in (15, 100, 300, 1000, 3000):
            for aware in (False, True):                          # aware: add the mismatch to the assumed error
                pc = []
                for _ in range(100):
                    s = rng.choice(idx, m, replace=False); y = Y[s, j] + 2.2 * rng.standard_normal(m)
                    q = posterior(y, M[s], np.hypot(2.2, disc) if aware else 2.2); pc.append(q[grid >= .05].sum())
                row["probes"][f"{m}{'_aware' if aware else ''}"] = dict(mean_prob_conducting=float(np.mean(pc)), wrong_and_confident=float(np.mean(np.array(pc) > .95) if b == D_STAR else np.mean(np.array(pc) < .05)))
        rows.append(row); print(js(row), flush=True)
save("fix5_independent_truth", rows)
