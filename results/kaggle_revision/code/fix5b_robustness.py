"""Fix 5b. Does the confident error of fix 5 survive (i) other random fibre fields and pacing sites and (ii) a twin with a more
flexible calibration? The twin may add K smooth correction fields (lowest Laplacian modes of the atrium) to its activation map."""
from scipy.sparse.linalg import eigsh
from rev.core import *

SUB, SEEDS, REP = (0, 2, 20) if QUICK else (int(os.environ.get("REV_SUB", 1)), 8, 100); SIG = 2.2; FIB = float(os.environ.get("REV_FIB_SD", 15))     # fibre error, degrees
P, F, D, scar, pace = load_la(); n0 = len(P); sn = scar_nodes_of(F, scar, n0); far = ~sn & (cKDTree(P[sn]).query(P)[0] >= 5)
grid = np.r_[D_STAR, .001, .01, .03, .05, .07, .1, .14, .2, .28, .4, .55, .7, .85, 1.0]
M = simulate(Ops(P / SCALE, F, D, [np.where(scar, b, 1.) for b in grid]), AP(), np.linalg.norm(P - pace, axis=1) <= 5, 40., .004, log="model")["act"]
K, _, ML = assemble(SurfaceMesh(P, F, D * 0 + np.eye(3)), np.ones(len(F)))
ev, Q = eigsh(K, k=41, M=sp.diags(ML), sigma=-1e-6); Q = Q[:, np.argsort(ev)][:, 1:]; Q /= Q.std(0)
E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); W = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n0, n0))
W = sp.diags(1 / np.asarray(W.sum(1)).ravel()) @ W; w = np.gradient(np.log(grid)); rows = []


def rotated(rng, sd):
    x = rng.standard_normal(n0)
    for _ in range(100): x = W @ x
    th = np.deg2rad(sd) * ((x - x.mean()) / x.std())[F].mean(1); nh = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); nh /= np.linalg.norm(nh, axis=1)[:, None]
    C = np.zeros((len(F), 3, 3)); C[:, 0, 1], C[:, 0, 2], C[:, 1, 2] = -nh[:, 2], nh[:, 1], -nh[:, 0]; C -= C.transpose(0, 2, 1)
    R = np.eye(3) + np.sin(th)[:, None, None] * C + (1 - np.cos(th))[:, None, None] * C @ C
    return R @ D @ R.transpose(0, 2, 1)


def fit(y, s, k, sig):
    """Posterior over b from log evidence; correction-field amplitudes have a N(0, 20 ms) prior, offset and scale are near-flat."""
    lp = []
    for j in range(len(grid)):
        Z = np.c_[np.ones(len(s)), M[s, j], Q[s, :k]]; pr = np.r_[1e-8, 1e-8, np.full(k, 1 / 20. ** 2)]
        A = Z.T @ Z / sig ** 2 + np.diag(pr); c = np.linalg.solve(A, Z.T @ y / sig ** 2)
        lp.append(-.5 * ((y @ y) / sig ** 2 - (Z.T @ y / sig ** 2) @ c) - .5 * np.linalg.slogdet(A)[1])
    q = np.exp(np.array(lp) - max(lp)) * w
    return (q / q.sum())[grid >= .05].sum()


for sd in range(SEEDS):
    rng = np.random.default_rng(1000 + sd); p, f, d, s = P, F, rotated(rng, FIB), scar
    for _ in range(SUB): p, f, d, s = subdivide(p, f, d, s)
    pc = P[rng.choice(np.flatnonzero((np.linalg.norm(P - pace, axis=1) > 2) & (np.linalg.norm(P - pace, axis=1) < 4)))]
    Y = simulate(Ops(p, f, d * .2, [np.where(s, b, 1.) for b in (D_STAR, .4)]), CRN(), np.linalg.norm(p - pc, axis=1) <= 5, 300., .02, log=f"seed {sd}")["act"][:n0]
    idx = np.flatnonzero(far & np.isfinite(M).all(1) & np.isfinite(Y).all(1))
    for k in (0, 10, 40):
        Zs = [np.c_[np.ones(len(idx)), M[idx, j], Q[idx, :k]] for j in range(len(grid))]; r = [Y[idx, 0] - Z @ np.linalg.lstsq(Z, Y[idx, 0], rcond=None)[0] for Z in Zs]
        mis = min(float(np.sqrt((x ** 2).mean())) for x in r)
        row = dict(seed=sd, correction_fields=k, mismatch_ms=mis, signal_ms=float(np.sqrt(np.mean((Y[idx, 1] - Y[idx, 0]) ** 2))), blocked=int((~np.isfinite(Y[sn, 0])).sum()))
        for m in (300, 1000, 3000):
            for aware in (False, True):
                pc_ = {0: [], 1: []}
                for _ in range(REP):
                    s_ = rng.choice(idx, m, replace=False); e = SIG * rng.standard_normal(m)
                    for t in (0, 1): pc_[t].append(fit(Y[s_, t] + e, s_, k, np.hypot(SIG, mis) if aware else SIG))
                tag = f"{m}{'_aware' if aware else ''}"
                row[f"block_called_conducting_{tag}"] = float(np.mean(np.array(pc_[0]) > .95)); row[f"block_found_{tag}"] = float(np.mean(np.array(pc_[0]) < .05))
                row[f"conducting_called_block_{tag}"] = float(np.mean(np.array(pc_[1]) < .05))
        rows.append(row); print(js(row), flush=True)
save("fix5b_robustness" + ("" if FIB == 15 else f"_sd{FIB:g}"), rows)
