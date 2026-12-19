"""Phase 4.3: ensemble Kalman (ES-MDA) calibration of one scar conductivity from remote activation times.

Design: results/phase4/design_43.md (fixed before the run). Two stages:
  --grid   simulate the left-atrial activation field on a grid of scar conductivities b (and on held-out b), CPU, parallel
  --enkf   emulate activation time by linear interpolation in log10 b, then run ES-MDA for every condition
Writes results/phase4_enkf/{grid_acts.npz, enkf.json, enkf.md}.

Usage:  LA_VTK=data/la_fibernet/LA_model.vtk python scripts/phase4_enkf.py --grid [--quick]
        python scripts/phase4_enkf.py --enkf [--quick]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

VTK = os.environ.get("LA_VTK", str(REPO_ROOT / "data/la_fibernet/LA_model.vtk"))
OUT = Path(os.environ.get("ENKF_OUT", REPO_ROOT / "results/phase4_enkf"))
SCALE, D_STAR, STIM_R, STIM_T = 5.0, 2.5e-4, 1.0, 2.0
DT, T_END = 0.004, 40.0
GRID_B = [2.5e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.55, 0.7, 0.85, 1.0]
HELD_OUT_B = [0.005, 0.025, 0.12, 0.25, 0.35, 0.6]
TRUTH_SLOW = [0.12, 0.25, 0.35]
NOISE = [0.01, 0.02, 0.04]
M_LIST = [15, 100, None]          # None = all remote nodes
PLACEMENTS = ["random", "near_scar"]
N_ENS, N_MDA, REPEATS = 1000, 8, 100
REPEATS_ALL = 20                  # conditions that use every remote node (8173 probes) are expensive
NEAR_MM = 15.0
_M = {}                           # model closure, shared with forked workers


def build_model():
    import meshio
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    from scipy.spatial import cKDTree
    from src.data.la_atlas import tensors_inverse_in_surface
    from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver

    params = AlievPanfilovParams()
    reaction = lambda V, W: AlievPanfilovSolver._reaction(SimpleNamespace(params=params), V, W)  # noqa: E731
    m = meshio.read(VTK)
    P_raw = m.points.astype(float)
    P = P_raw / SCALE
    F = m.cells_dict["triangle"].astype(np.int64)
    Dt = tensors_inverse_in_surface(P_raw, F, m.cell_data["diff_tensors"][0].astype(float))
    scar = m.cell_data["scar"][0].astype(bool)
    at_ref = m.point_data["activation_times"].astype(float)
    n, nt = len(P), len(F)
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    nrm = np.cross(e1, e2)
    area2 = np.linalg.norm(nrm, axis=1)
    area = 0.5 * area2
    nhat = nrm / area2[:, None]
    opp = [P[F[:, 2]] - P[F[:, 1]], P[F[:, 0]] - P[F[:, 2]], P[F[:, 1]] - P[F[:, 0]]]
    G = np.stack([np.cross(nhat, o) / area2[:, None] for o in opp], axis=1)
    I = np.repeat(F, 3, axis=1).ravel()
    J = np.tile(F, (1, 3)).ravel()

    def stiffness(s):
        Kt = np.einsum("tix,txy,tjy->tij", G, Dt * s[:, None, None], G) * area[:, None, None]
        return sp.csr_matrix((Kt.ravel(), (I, J)), shape=(n, n))

    Mt = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 12.0
    Mc = sp.csr_matrix(((area[:, None, None] * Mt).ravel(), (I, J)), shape=(n, n))
    ML = np.asarray(Mc.sum(axis=1)).ravel()
    K_heal = stiffness(np.ones(nt))
    lam = eigsh(sp.diags(1 / np.sqrt(ML)) @ K_heal @ sp.diags(1 / np.sqrt(ML)), k=1, which="LA", return_eigenvectors=False)[0]
    assert DT < 2.0 / lam, "unstable dt"
    pace = int(np.argmin(at_ref))
    stim_nodes = np.linalg.norm(P - P[pace], axis=1) <= STIM_R
    scar_nodes = np.zeros(n, bool)
    scar_nodes[np.unique(F[scar])] = True
    d_scar = cKDTree(P[scar_nodes]).query(P)[0]
    remote = (~scar_nodes) & (d_scar >= 5.0 / SCALE)
    _M.update(dict(n=n, scar=scar, scar_nodes=scar_nodes, remote=remote, d_scar_mm=d_scar * SCALE, stiffness=stiffness,
                   ML=ML, stim=stim_nodes, reaction=reaction, nt=nt, P=P * SCALE))


def simulate_b(b):
    """Activation time (units) of every node with scar conductivity b x healthy; inf = never within T_END."""
    K = _M["stiffness"](np.where(_M["scar"], b, 1.0))
    n, ML, stim, reaction = _M["n"], _M["ML"], _M["stim"], _M["reaction"]
    V = np.zeros(n); W = np.zeros(n)
    act = np.full(n, np.inf)
    t0 = time.time()
    for k in range(int(round(T_END / DT)) + 1):
        t = k * DT
        newly = (V >= 0.5) & ~np.isfinite(act)
        act[newly] = t
        dV, dW = reaction(V, W)
        Is = stim * 1.0 if t <= STIM_T else 0.0
        V = V + DT * (-(K @ V) / ML + dV + Is)
        W = W + DT * dW
    print(f"b={b:g}: {time.time() - t0:.0f}s, activated {np.isfinite(act).mean():.4f}", flush=True)
    return act


def stage_grid(quick: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    build_model()
    bs = sorted(set(([GRID_B[0], 0.2, 1.0, 0.4] + HELD_OUT_B[:1]) if quick else GRID_B + HELD_OUT_B))
    global T_END
    if quick:
        T_END = 15.0
    with mp.get_context("fork").Pool(min(4, len(bs))) as pool:
        acts = pool.map(simulate_b, bs)
    np.savez_compressed(OUT / ("grid_acts_quick.npz" if quick else "grid_acts.npz"), b=np.array(bs), acts=np.array(acts),
                        remote=_M["remote"], d_scar_mm=_M["d_scar_mm"], scar_nodes=_M["scar_nodes"], T_END=T_END,
                        grid_b=np.array(GRID_B), held_out_b=np.array(HELD_OUT_B))
    print("grid done", flush=True)


def es_mda(rng, h, y, sigma, lo, hi):
    """ES-MDA for one scalar theta. h(theta_array)->(M, N) predictions; y (M,); R = sigma^2 I; alpha = N_MDA each."""
    theta = rng.uniform(lo, hi, N_ENS)
    alpha = float(N_MDA)
    for _ in range(N_MDA):
        D = h(theta)                                              # (M, N)
        Ad = (D - D.mean(1, keepdims=True)) / np.sqrt(N_ENS - 1)  # (M, N)
        At = (theta - theta.mean()) / np.sqrt(N_ENS - 1)          # (N,)
        ypert = y[:, None] + np.sqrt(alpha) * sigma * rng.standard_normal(D.shape)
        innov = ypert - D                                          # (M, N)
        # (alpha R + Ad Ad^T)^-1 innov by Woodbury, R = sigma^2 I
        r = alpha * sigma ** 2
        S = np.eye(N_ENS) + (Ad.T @ Ad) / r
        X = innov / r - Ad @ np.linalg.solve(S, Ad.T @ innov) / r ** 2
        gain = At @ (Ad.T @ X)                                     # (N,)
        theta = np.clip(theta + gain, lo, hi)
    return theta


def stage_enkf(quick: bool) -> None:
    z = np.load(OUT / ("grid_acts_quick.npz" if quick else "grid_acts.npz"))
    b_all, acts, remote, d_mm = z["b"], z["acts"], z["remote"], z["d_scar_mm"]
    t_heal = float(np.max(acts[int(np.argmin(np.abs(b_all - 1.0)))][np.isfinite(acts[int(np.argmin(np.abs(b_all - 1.0)))])]))
    grid = np.array([b for b in z["grid_b"] if b in b_all]) if quick else z["grid_b"]
    ok = remote.copy()
    for a in acts:
        ok &= np.isfinite(a)
    idx_ok = np.where(ok)[0]
    lg = np.log10(grid)
    A_grid = np.stack([acts[int(np.argmin(np.abs(b_all - b)))][idx_ok] for b in grid])        # (G, nodes)
    lo, hi = np.log10(D_STAR), 0.0

    def emulate(sel):
        cols = np.searchsorted(idx_ok, sel)
        A_sel = A_grid[:, cols]                                   # (G, M)

        def h(theta):                                              # piecewise-linear in log10 b
            i = np.clip(np.searchsorted(lg, theta) - 1, 0, len(lg) - 2)
            w = ((theta - lg[i]) / (lg[i + 1] - lg[i]))[:, None]
            return (A_sel[i] * (1 - w) + A_sel[i + 1] * w).T       # (M, N)
        return h

    # emulator check on the held-out b
    chk = []
    held = [b for b in z["held_out_b"] if b in b_all]
    hall = emulate(idx_ok)
    for b in held:
        true = acts[int(np.argmin(np.abs(b_all - b)))][idx_ok]
        pred = hall(np.array([np.log10(b)]))[:, 0]
        chk.append({"b": float(b), "rms_pct_of_healthy_total": float(100 * np.sqrt(np.mean((pred - true) ** 2)) / t_heal)})
    print("EMULATOR", json.dumps(chk), flush=True)

    truths = {"block": acts[int(np.argmin(np.abs(b_all - D_STAR)))][idx_ok]}
    for b in TRUTH_SLOW:
        if b in b_all:
            truths[f"b={b:g}"] = acts[int(np.argmin(np.abs(b_all - b)))][idx_ok]
    truth_b = {"block": D_STAR, **{f"b={b:g}": b for b in TRUTH_SLOW}}
    near = d_mm[idx_ok] <= NEAR_MM
    rng = np.random.default_rng(0)
    reps = 8 if quick else REPEATS
    rows = []
    for tname, tfield in truths.items():
        for pl in PLACEMENTS:
            pool_idx = np.where(near if pl == "near_scar" else np.ones(len(idx_ok), bool))[0]
            for M in M_LIST:
                m = len(pool_idx) if M is None else min(M, len(pool_idx))
                for noise in NOISE:
                    sigma = noise * t_heal
                    th, lo_ci, hi_ci = [], [], []
                    nrep = min(reps, REPEATS_ALL) if M is None else reps
                    for _ in range(nrep):
                        sel = pool_idx if M is None else rng.choice(pool_idx, m, replace=False)
                        sel = np.sort(sel)
                        y = tfield[sel] + sigma * rng.standard_normal(len(sel))
                        ens = es_mda(rng, emulate(idx_ok[sel]), y, sigma, lo, hi)
                        th.append(ens.mean()); lo_ci.append(np.quantile(ens, 0.025)); hi_ci.append(np.quantile(ens, 0.975))
                    th, lo_ci, hi_ci = map(np.array, (th, lo_ci, hi_ci))
                    inc = lambda v: float(np.mean((lo_ci <= np.log10(v)) & (np.log10(v) <= hi_ci)))  # noqa: E731
                    rows.append({"truth": tname, "truth_b": truth_b[tname], "placement": pl, "probes": int(m),
                                 "noise_pct": 100 * noise, "noise_ms": 100 * noise * t_heal * 12.9 / 100,
                                 "posterior_mean_b_median": float(10 ** np.median(th)),
                                 "ci95_b_median": [float(10 ** np.median(lo_ci)), float(10 ** np.median(hi_ci))],
                                 "ci_width_log10_median": float(np.median(hi_ci - lo_ci)),
                                 "contains_truth": inc(truth_b[tname]), "contains_block": inc(D_STAR),
                                 "contains_b0.4": inc(0.4), "contains_healthy_b1": inc(1.0), "repeats": nrep})
                    print(json.dumps(rows[-1]), flush=True)
    res = {"design": "results/phase4/design_43.md", "method": "ES-MDA", "n_ensemble": N_ENS, "n_mda": N_MDA, "repeats": reps,
           "t_healthy_total": t_heal, "n_remote_nodes_used": int(len(idx_ok)), "grid_b": [float(x) for x in grid],
           "emulator_check": chk, "conditions": rows}
    (OUT / ("enkf_quick.json" if quick else "enkf.json")).write_text(json.dumps(res, indent=1))
    md = ["# Phase 4.3 ensemble Kalman baseline (ES-MDA)", "",
          f"Emulator RMS error on held-out b (% of healthy total): " + ", ".join(f"b={c['b']:g}: {c['rms_pct_of_healthy_total']:.3f}" for c in chk), "",
          "| truth | placement | probes | noise | median posterior mean b | median 95% interval b | contains truth | contains block | contains 0.4 | contains healthy |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['truth']} | {r['placement']} | {r['probes']} | {r['noise_pct']:g}% | {r['posterior_mean_b_median']:.3g} | "
                  f"{r['ci95_b_median'][0]:.3g} to {r['ci95_b_median'][1]:.3g} | {r['contains_truth']:.2f} | {r['contains_block']:.2f} | "
                  f"{r['contains_b0.4']:.2f} | {r['contains_healthy_b1']:.2f} |")
    (OUT / ("enkf_quick.md" if quick else "enkf.md")).write_text("\n".join(md) + "\n")
    print("enkf done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--enkf", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.grid:
        stage_grid(a.quick)
    if a.enkf:
        stage_enkf(a.quick)
