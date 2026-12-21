"""Phase 3 probe budget with a held-out test. Version 2. Design: results/phase3/design_v2.md."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import meshio
import numpy as np
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

REPO_ROOT = Path(os.environ.get("KAN_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(REPO_ROOT))

from src.data.la_atlas import tensors_inverse_in_surface  # noqa: E402
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver  # noqa: E402

VTK = os.environ.get("LA_VTK", str(REPO_ROOT / "data/la_fibernet/LA_model.vtk"))
OUT = REPO_ROOT / "results/probe_budget_heldout"
SCALE, D_STAR, STIM_R, STIM_T = 5.0, 2.5e-4, 1.0, 2.0
DT, SAVE, T_END, WIN = 0.004, 25, 120.0, (2.5, 30.0)
MS_PER_UNIT = 12.9
DESIGN, TEST = [0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.7], [0.04, 0.085, 0.125, 0.25, 0.35, 0.475, 0.625]
SIGMAS, POS_MM = [0.005, 0.01, 0.02, 0.04], [0.0, 2.0, 5.0]
EGM_SIGMAS = [0.05, 0.1, 0.2]
ALPHA, POWER, M_MAX, N_SIM, N_DRAW, N_JIT, N_POOL, SPACING = 0.05, 0.95, 300, 10000, 500, 400, 4000, 5.0
M_SHOW = [1, 2, 5, 10, 15, 20, 30, 50, 100, 200, 300]
params = AlievPanfilovParams()
reaction = lambda V, W: AlievPanfilovSolver._reaction(SimpleNamespace(params=params), V, W)  # noqa: E731


def first_m(power_by_m: np.ndarray) -> int | None:
    hit = np.flatnonzero(power_by_m >= POWER)
    return int(hit[0]) + 1 if len(hit) else None


def greedy(d2: np.ndarray, m_max: int, pos: np.ndarray | None = None, spacing: float = 0.0) -> np.ndarray:
    """d2[twin, site]; pick sites one at a time to maximise the smallest cumulative value over twins."""
    lam = np.zeros(d2.shape[0])
    free = np.ones(d2.shape[1], bool)
    chosen: list[int] = []
    tree = cKDTree(pos) if spacing > 0 else None
    for _ in range(min(m_max, d2.shape[1])):
        val = np.where(free, (lam[:, None] + d2).min(0), -np.inf)
        j = int(np.argmax(val))
        if not np.isfinite(val[j]):
            break
        chosen.append(j)
        lam += d2[:, j]
        free[j] = False
        if tree is not None:
            free[tree.query_ball_point(pos[j], spacing - 1e-9)] = False
    return np.array(chosen)


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    m = meshio.read(VTK)
    P_mm = m.points.astype(float)
    P = P_mm / SCALE
    F = m.cells_dict["triangle"].astype(np.int64)
    Dt = tensors_inverse_in_surface(P_mm, F, m.cell_data["diff_tensors"][0].astype(float))
    scar = m.cell_data["scar"][0].astype(bool)
    at_ref = m.point_data["activation_times"].astype(float)
    n, nt = len(P), len(F)
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    nrm = np.cross(e1, e2)
    area2 = np.linalg.norm(nrm, axis=1)
    area, nhat = 0.5 * area2, nrm / area2[:, None]
    opp = [P[F[:, 2]] - P[F[:, 1]], P[F[:, 0]] - P[F[:, 2]], P[F[:, 1]] - P[F[:, 0]]]
    G = np.stack([np.cross(nhat, o) / area2[:, None] for o in opp], axis=1)
    I, J = np.repeat(F, 3, axis=1).ravel(), np.tile(F, (1, 3)).ravel()
    Mt = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 12.0
    ML = np.asarray(sp.csr_matrix(((area[:, None, None] * Mt).ravel(), (I, J)), shape=(n, n)).sum(axis=1)).ravel()
    stim_nodes = np.linalg.norm(P - P[int(np.argmin(at_ref))], axis=1) <= STIM_R

    def simulate(s: np.ndarray, label: str):
        Kt = np.einsum("tix,txy,tjy->tij", G, Dt * s[:, None, None], G) * area[:, None, None]
        K = sp.csr_matrix((Kt.ravel(), (I, J)), shape=(n, n))
        V, W = np.zeros(n), np.zeros(n)
        frames, act = [], np.full(n, np.inf)
        for k in range(int(round(T_END / DT)) + 1):
            t = k * DT
            if k % SAVE == 0 and WIN[0] <= t <= WIN[1]:
                frames.append(V.copy())
            newly = (V >= 0.5) & ~np.isfinite(act)
            act[newly] = t
            dV, dW = reaction(V, W)
            Is = stim_nodes * 1.0 if t <= STIM_T else 0.0
            V = V + DT * (-(K @ V) / ML + dV + Is)
            W = W + DT * dW
        print(f"[{label}] activated {np.isfinite(act).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
        return act, np.array(frames)

    scar_nodes = np.zeros(n, bool)
    scar_nodes[np.unique(F[scar])] = True
    keys = ["true"] + sorted(DESIGN + TEST + [1.0])
    s_of = {k: np.where(scar, D_STAR if k == "true" else k, 1.0) for k in keys}
    act, V = {}, {}
    for k in keys:
        act[k], V[k] = simulate(s_of[k], str(k))
    T_h = float(np.max(act[1.0][np.isfinite(act[1.0])]))
    d_scar = cKDTree(P_mm[scar_nodes]).query(P_mm)[0]
    ok = ~scar_nodes
    for k in keys:
        ok &= np.isfinite(act[k])
    idx = np.flatnonzero(ok)
    pos, A = P_mm[idx], {k: act[k][idx] for k in keys}
    near = np.flatnonzero(d_scar[idx] <= 5.0)
    remote = d_scar[idx] >= 5.0
    check = {str(b): float(100 * np.sqrt(np.mean((A[b] - A["true"])[remote] ** 2)) / T_h) for b in (0.1, 0.4, 1.0)}
    print("healthy total", round(T_h, 3), "usable sites", len(idx), "near", len(near), "remote rms % check", check, flush=True)

    res = {"healthy_total": T_h, "sites": int(len(idx)), "sites_near_5mm": int(len(near)), "design": DESIGN,
           "test": TEST, "remote_rms_pct_check": check, "activation": [], "lesion": []}
    rng = np.random.default_rng(0)
    tree = cKDTree(pos)

    for p_mm in POS_MM:
        if p_mm == 0:
            jit = np.arange(len(idx))[:, None]
        else:
            jit = np.stack([tree.query(pos + rng.normal(0, p_mm, pos.shape))[1] for _ in range(N_JIT)], axis=1)
        E = {k: A[k][jit].mean(1) for k in keys}
        Var = {k: A[k][jit].var(1) for k in keys}
        for sig in SIGMAS:
            sd = sig * T_h
            w = {k: 1.0 / (sd ** 2 + Var[k]) for k in keys}

            def sample(src, sites):
                pick = rng.integers(0, jit.shape[1], size=(N_SIM, len(sites)))
                return A[src][jit[sites[None, :], pick]] + sd * rng.standard_normal((N_SIM, len(sites)))

            def stat(y, twin, sites):
                return np.cumsum((y - E[twin][sites]) ** 2 * w[twin][sites], axis=1)

            d2 = np.stack([(E["true"] - E[b]) ** 2 * w[b] for b in DESIGN])
            entry = {"pos_mm": p_mm, "sigma_frac": sig, "sigma_ms": sd * MS_PER_UNIT, "rules": {}}

            for rule, spacing in (("designed", 0.0), ("designed_spaced", SPACING), ("designed_near", 0.0)):
                sites = near[greedy(d2[:, near], M_MAX)] if rule == "designed_near" else greedy(d2, M_MAX, pos, spacing)
                M = len(sites)
                crit_naive = stats.chi2.ppf(1 - ALPHA, np.arange(1, M + 1))
                power = {}
                for b in DESIGN + TEST + [1.0]:
                    crit = np.quantile(stat(sample(b, sites), b, sites), 1 - ALPHA, axis=0)
                    power[b] = (stat(sample("true", sites), b, sites) > crit).mean(0)
                crit_t = np.quantile(stat(sample("true", sites), "true", sites), 1 - ALPHA, axis=0)
                fa_cal = (stat(sample("true", sites), "true", sites) > crit_t).mean(0)
                y = sample("true", sites)
                fa_naive = (np.cumsum((y - A["true"][sites]) ** 2 / sd ** 2, axis=1) > crit_naive).mean(0)
                worst_test = np.min([power[b] for b in TEST], axis=0)
                worst_design = np.min([power[b] for b in DESIGN], axis=0)
                m_test = first_m(worst_test)
                at = (m_test or M) - 1
                approx = np.min([stats.ncx2.sf(crit_naive, np.arange(1, M + 1), np.clip(np.cumsum(
                    (E["true"][sites] - E[b][sites]) ** 2 * w[b][sites]), 1e-12, 2000)) for b in TEST], axis=0)
                entry["rules"][rule] = {
                    "m_test": m_test, "m_design": first_m(worst_design), "m_test_formula": first_m(approx),
                    "worst_test_power_at_m": float(worst_test[at]), "false_alarm_at_m": float(fa_cal[at]),
                    "false_alarm_plain_chi2_at_m": float(fa_naive[at]),
                    "worst_test_power_at": {str(k): float(worst_test[k - 1]) for k in M_SHOW if k <= M},
                    "m_per_b": {str(b): first_m(power[b]) for b in DESIGN + TEST + [1.0]},
                    "share_within_5mm": float(np.mean(d_scar[idx][sites[: at + 1]] <= 5.0))}

            for rule, pool in (("random_near", near), ("random_any", np.arange(len(idx)))):
                M = min(M_MAX, len(pool))
                ms = np.arange(1, M + 1)
                crit = stats.chi2.ppf(1 - ALPHA, ms)
                perm = np.stack([rng.permutation(pool)[:M] for _ in range(N_DRAW)])
                lam = np.min([np.cumsum(((E["true"] - E[b]) ** 2 * w[b])[perm], axis=1) for b in TEST], axis=0)
                pw = stats.ncx2.sf(crit[None, :], ms[None, :], np.clip(lam, 1e-12, 2000))
                per_draw = np.where((pw >= POWER).any(1), (pw >= POWER).argmax(1) + 1, M_MAX + 1)
                q = np.percentile(per_draw, [10, 50, 90])
                entry["rules"][rule] = {
                    "m_test": first_m(np.median(pw, axis=0)),
                    "m_per_draw_p10_p50_p90": [None if v > M_MAX else int(round(v)) for v in q],
                    "worst_test_power_p10_p50_p90_at": {str(k): [float(x) for x in np.percentile(pw[:, k - 1], [10, 50, 90])]
                                                        for k in M_SHOW if k <= M}}
            res["activation"].append(entry)
            print("ACT", p_mm, sig, {r: v["m_test"] for r, v in entry["rules"].items()},
                  f"({time.time() - t0:.0f}s)", flush=True)

    # ---------- lesion probes ----------
    interior = np.flatnonzero(scar_nodes & ~np.isfinite(act["true"]))
    le = interior[np.unique(np.linspace(0, len(interior) - 1, 60).astype(int))]
    vn = np.zeros((n, 3))
    np.add.at(vn, F.ravel(), np.repeat(nrm, 3, axis=0))
    vn /= np.linalg.norm(vn, axis=1)[:, None]
    probes = P[le] + vn[le] * (1.0 / SCALE)
    cent = P[F].mean(1)
    egm = {}
    for k in keys:
        D = Dt * s_of[k][:, None, None]
        lead = np.zeros((len(probes), n))
        for i, xe in enumerate(probes):
            d = cent - xe
            gi = -d / (np.linalg.norm(d, axis=1) ** 3)[:, None]
            c = -area[:, None] * np.einsum("tx,txy,tiy->ti", gi, D, G)
            np.add.at(lead[i], F.ravel(), c.ravel())
        egm[k] = lead @ V[k].T
    ref_rms = float(np.median(np.sqrt(np.mean(egm["true"] ** 2, axis=1))))
    nP = len(probes)

    def pool_of(e, noise_sd):
        out = np.zeros((nP, N_POOL, 2))
        for i in range(nP):
            y = e[i][None, :] + noise_sd * rng.standard_normal((N_POOL, e.shape[1]))
            out[i, :, 0] = np.log(np.ptp(y, axis=1))
            out[i, :, 1] = np.log(np.max(-np.diff(y, axis=1), axis=1))
        return out

    for sig in EGM_SIGMAS:
        noise_sd = sig * ref_rms
        pools = {k: pool_of(egm[k], noise_sd) for k in keys}
        fresh_true = pool_of(egm["true"], noise_sd)
        mu = {k: pools[k].mean(1) for k in keys}
        sdv = {k: pools[k].std(1) for k in keys}
        for feat, cols in (("amplitude", [0]), ("downslope", [1]), ("both", [0, 1])):
            def term(pool, twin):
                z = (pool[:, :, cols] - mu[twin][:, None, cols]) / sdv[twin][:, None, cols]
                return (z ** 2).sum(2)

            d2 = np.stack([(((mu["true"] - mu[b]) / sdv[b])[:, cols] ** 2).sum(1) for b in DESIGN])
            order = greedy(d2, nP)

            def draws(q):
                pick = rng.integers(0, N_POOL, size=(N_SIM, nP))
                return np.cumsum(q[order[None, :], pick], axis=1)

            power = {}
            for b in DESIGN + TEST + [1.0]:
                crit = np.quantile(draws(term(pools[b], b)), 1 - ALPHA, axis=0)
                power[b] = (draws(term(pools["true"], b)) > crit).mean(0)
            crit_t = np.quantile(draws(term(pools["true"], "true")), 1 - ALPHA, axis=0)
            fa = (draws(term(fresh_true, "true")) > crit_t).mean(0)
            worst = np.min([power[b] for b in TEST], axis=0)
            m_test = first_m(worst)
            at = (m_test or nP) - 1
            res["lesion"].append({
                "sigma": sig, "features": feat, "m_test": m_test,
                "m_design": first_m(np.min([power[b] for b in DESIGN], axis=0)),
                "worst_test_power_at_m": float(worst[at]), "false_alarm_at_m": float(fa[at]),
                "m_per_b": {str(b): first_m(power[b]) for b in DESIGN + TEST + [1.0]}})
            print("EGM", sig, feat, "m_test", m_test, f"({time.time() - t0:.0f}s)", flush=True)

    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    show = lambda v, top=M_MAX: f">{top}" if v is None else str(v)  # noqa: E731
    md = ["# Phase 3: probe budget with a held-out test", "",
          f"Probes needed for 95% power (worst held-out alternative) at 5% false alarm. Healthy total {T_h:.2f}.", "",
          "| position error | timing error (ms) | designed | power / false alarm / plain chi2 false alarm | design set "
          "| designed, 5 mm apart | random near (p10-p90) | random anywhere (p10-p90) | power at 15 designed |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for e in res["activation"]:
        r = e["rules"]
        d, s = r["designed"], r["designed_spaced"]
        rand = lambda x: (f"{show(x['m_test'])} ({show(x['m_per_draw_p10_p50_p90'][0])}-"  # noqa: E731
                          f"{show(x['m_per_draw_p10_p50_p90'][2])})")
        md.append(f"| {e['pos_mm']:.0f} mm | {100 * e['sigma_frac']:g}% ({e['sigma_ms']:.1f}) | {show(d['m_test'])} | "
                  f"{d['worst_test_power_at_m']:.3f} / {d['false_alarm_at_m']:.3f} / {d['false_alarm_plain_chi2_at_m']:.3f} | "
                  f"{show(d['m_design'])} | {show(s['m_test'])} | {rand(r['random_near'])} | {rand(r['random_any'])} | "
                  f"{d['worst_test_power_at'].get('15', float('nan')):.3f} |")
    md += ["", "## Lesion (electrogram) probes, 60 available", "",
           "| noise | features | probes (held-out) | design set | power | false alarm |", "| --- | --- | --- | --- | --- | --- |"]
    for e in res["lesion"]:
        md.append(f"| {e['sigma']} | {e['features']} | {show(e['m_test'], 60)} | {show(e['m_design'], 60)} | "
                  f"{e['worst_test_power_at_m']:.3f} | {e['false_alarm_at_m']:.3f} |")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("PHASE3 DONE", f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
