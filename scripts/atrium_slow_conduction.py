"""Family of alternative twins on the FiberNet left atrium (manuscript Section 2.6 / 3.4, idea 1).

The true scar carries D* = 2.5e-4 x the healthy tensor (conduction block). An alternative twin
reports the scar at b x healthy, b = 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, with a matching state
(the exact solution of the monodomain model under that conductivity), so every row conducts
through all scar nodes and flips the diagnosis. Conductivity tensor = reading B
(src.data.la_atlas.tensors_inverse_in_surface, ratio capped at 4).

Per b it records
  * inactive scar nodes (true D*: block; alternatives: should be 0),
  * K_own: residual contrast (scar / annulus) of the state under its own conductivity, with the
    independent-discretisation residual (consistent mass, central time difference),
  * remote activation-time difference vs the true activation map: RMS over non-scar nodes at least
    5 mm from the scar, as a percentage of the HEALTHY total activation time (the b = 1.0 field, 16.86;
    the older percentage of the scarred total is kept as *_of_true_total),
  * lesion electrogram at a scar probe: peak-to-peak amplitude ratio and the steepest-downslope
    ratio against the true-scar electrogram, plus an amplitude score |ln ratio| (0 = perfect).
Everything is solver output, no neural twins (neural twins at b = 0.2 and 0.4 are a separate step).

It also saves the activation-time arrays (atrium_family.npz) for scripts/probe_budget.py.

Usage (about 10-20 min on CPU):
    LA_VTK=data/la_fibernet/LA_model.vtk python scripts/atrium_slow_conduction.py
    python scripts/atrium_slow_conduction.py --quick      # coarse smoke test, T = 30
Writes results/atrium_slow_conduction/{summary.json, atrium_family.npz}
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import meshio
import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.la_atlas import tensors_inverse_in_surface  # noqa: E402
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver  # noqa: E402

VTK = os.environ.get("LA_VTK", str(REPO_ROOT / "data/la_fibernet/LA_model.vtk"))
OUT = Path(os.environ.get("LA_SLOW_OUT", REPO_ROOT / "results/atrium_slow_conduction"))
SCALE = 5.0                                  # mm per length unit
D_STAR = 2.5e-4
BS = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
STIM_R, STIM_T = 1.0, 2.0
params = AlievPanfilovParams()
reaction = lambda V, W: AlievPanfilovSolver._reaction(SimpleNamespace(params=params), V, W)  # noqa: E731


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    DT, SAVE = 0.004, 25
    T_END = 30.0 if args.quick else 120.0
    bs = [0.2, 1.0] if args.quick else BS
    OUT.mkdir(parents=True, exist_ok=True)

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
    from scipy.sparse.linalg import eigsh
    K_heal = stiffness(np.ones(nt))
    lam = eigsh(sp.diags(1 / np.sqrt(ML)) @ K_heal @ sp.diags(1 / np.sqrt(ML)), k=1, which="LA", return_eigenvectors=False)[0]
    assert DT < 2.0 / lam, "unstable dt"

    pace = int(np.argmin(at_ref))
    stim_nodes = np.linalg.norm(P - P[pace], axis=1) <= STIM_R

    def simulate(s, label):
        K = stiffness(s)
        V = np.zeros(n); W = np.zeros(n)
        fV, fW, ts = [], [], []
        act = np.full(n, np.inf)
        steps = int(round(T_END / DT)); t0 = time.time()
        for k in range(steps + 1):
            t = k * DT
            if k % SAVE == 0:
                fV.append(V.copy()); fW.append(W.copy()); ts.append(t)
            newly = (V >= 0.5) & ~np.isfinite(act)
            act[newly] = t
            dV, dW = reaction(V, W)
            Is = stim_nodes * 1.0 if t <= STIM_T else 0.0
            V = V + DT * (-(K @ V) / ML + dV + Is)
            W = W + DT * dW
        print(f"[{label}] {steps} steps in {time.time() - t0:.0f}s, activated {np.isfinite(act).mean():.4f}", flush=True)
        return K, np.array(fV), np.array(fW), np.array(ts), act

    s_true = np.where(scar, D_STAR, 1.0)
    K_t, V_t, W_t, ts, act_t = simulate(s_true, "true scar")
    scar_nodes = np.zeros(n, bool); scar_nodes[np.unique(F[scar])] = True
    healthy_nodes = np.zeros(n, bool); healthy_nodes[np.unique(F[~scar])] = True
    t_full = float(np.nanmax(np.where(np.isfinite(act_t), act_t, np.nan)))

    cP = P[scar_nodes].mean(0)
    Req = np.sqrt(area[scar].sum() / np.pi)
    ring = (~scar_nodes) & (np.linalg.norm(P - cP, axis=1) <= 1.6 * Req + Req)
    # nodes at least 5 mm (1 length unit) from any scar node
    from scipy.spatial import cKDTree
    d_scar = cKDTree(P[scar_nodes]).query(P)[0]
    remote = (~scar_nodes) & (d_scar >= 5.0 / SCALE)

    def residual(Vf, Wf, K, win):
        i0, i1 = [int(np.searchsorted(ts, w)) for w in win]
        dtf = ts[1] - ts[0]; R2 = np.zeros(n); cnt = 0
        for j in range(max(i0, 1), min(i1, len(ts) - 1)):
            dVdt = (Vf[j + 1] - Vf[j - 1]) / (2 * dtf); dWdt = (Wf[j + 1] - Wf[j - 1]) / (2 * dtf)
            rV_r, rW_r = reaction(Vf[j], Wf[j])
            Is = stim_nodes * 1.0 if ts[j] <= STIM_T else 0.0
            rV = (Mc @ (dVdt - rV_r - Is) + K @ Vf[j]) / ML
            R2 += rV ** 2 + (dWdt - rW_r) ** 2; cnt += 1
        return R2 / cnt

    # electrogram at a scar probe, 1 mm off the surface
    cent = P[F].mean(1)
    vnorm = np.zeros((n, 3)); np.add.at(vnorm, F.ravel(), np.repeat(nrm, 3, axis=0))
    vnorm /= np.linalg.norm(vnorm, axis=1)[:, None]
    k_sc = int(np.argmin(np.where(scar_nodes, np.linalg.norm(P - cent[scar].mean(0), axis=1), np.inf)))
    xe = P[k_sc] + 0.2 * vnorm[k_sc]
    d = cent - xe
    gradinv = -d / (np.linalg.norm(d, axis=1) ** 3)[:, None]

    def egm(Vf, s):
        out = []
        for V in Vf:
            gV = np.einsum("tix,ti->tx", G, V[F])
            Jt = np.einsum("txy,ty->tx", Dt * s[:, None, None], gV)
            out.append(-np.sum(area * np.einsum("tx,tx->t", Jt, gradinv)))
        return np.array(out)

    t_scar_arr_ref = None
    egm_t = egm(V_t, s_true)
    ptp_t = float(np.ptp(egm_t)); down_t = float(-np.min(np.gradient(egm_t, ts)))

    rows, acts = [], {}
    # window: from first arrival at the scar border (healthy alternative) to full activation, as in la_sim.py
    t_scar_arr = None
    for b in bs:
        s_b = np.where(scar, b, 1.0)
        K_b, V_b, W_b, _, act_b = simulate(s_b, f"b={b}")
        acts[b] = act_b
        if t_scar_arr is None:
            t_scar_arr = float(np.nanmin(np.where(scar_nodes, act_b, np.nan)))
        win = (max(STIM_T + 1.0, t_scar_arr - 2.0), t_full + 2.0)
        r = residual(V_b, W_b, K_b, win)
        both = remote & np.isfinite(act_b) & np.isfinite(act_t)
        dat = act_b[both] - act_t[both]
        eg = egm(V_b, s_b)
        ptp_b, down_b = float(np.ptp(eg)), float(-np.min(np.gradient(eg, ts)))
        rows.append({
            "b": b, "inactive_scar_nodes": int((~np.isfinite(act_b) & scar_nodes).sum()),
            "K_own": float(r[scar_nodes].mean() / r[ring].mean()),
            "_rms": float(np.sqrt(np.mean(dat ** 2))), "_mabs": float(np.mean(np.abs(dat))), "n_remote": int(both.sum()),
            "egm_ptp_ratio_vs_true": ptp_b / ptp_t, "egm_amplitude_score_abs_ln": float(abs(np.log(ptp_b / ptp_t))),
            "egm_downslope_ratio_vs_true": down_b / down_t, "egm_downslope_score_abs_ln": float(abs(np.log(down_b / down_t))),
        })
        print(rows[-1], flush=True)

    # remote differences as a percentage of the healthy total activation time (agreed definition), and of the
    # scarred total (older definition, kept for comparison)
    t_heal = float(np.nanmax(acts[1.0])) if 1.0 in acts else float("nan")
    for r in rows:
        rms, mabs = r.pop("_rms"), r.pop("_mabs")
        r["remote_AT_rms_pct_of_healthy_total"] = 100 * rms / t_heal
        r["remote_AT_mean_abs_pct_of_healthy_total"] = 100 * mabs / t_heal
        r["remote_AT_rms_pct_of_true_total"] = 100 * rms / t_full
        r["remote_AT_mean_abs_pct_of_true_total"] = 100 * mabs / t_full

    # true-scar reference row
    win0 = (max(STIM_T + 1.0, (t_scar_arr or 0) - 2.0), t_full + 2.0)
    r0 = residual(V_t, W_t, K_t, win0)
    summary = {"T": T_END, "t_full_true": t_full, "t_full_healthy": t_heal, "tensor": "reading B (inverse in-surface, ratio capped at 4)",
               "true_scar": {"inactive_scar_nodes": int((~np.isfinite(act_t) & scar_nodes).sum()),
                             "K_own": float(r0[scar_nodes].mean() / r0[ring].mean()),
                             "egm_ptp": ptp_t, "egm_downslope": down_t},
               "family": rows, "n_nodes": n, "n_scar_nodes": int(scar_nodes.sum()), "n_remote_nodes": int(remote.sum()),
               "remote_definition": "non-scar nodes >= 5 mm from any scar node, divided by the healthy total activation time",
               "note": "Electrogram scores use |ln(ratio)| and are noise-free; the guide's amplitude score is defined differently."}
    suffix = "_quick" if args.quick else ""
    (OUT / f"summary{suffix}.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(OUT / f"atrium_family{suffix}.npz", P=P * SCALE, scar_nodes=scar_nodes, remote=remote, ring=ring,
                        d_scar=d_scar * SCALE, act_true=act_t, t_full=t_full, t_healthy=t_heal, bs=np.array(bs),
                        **{f"act_b{b}": a for b, a in acts.items()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
