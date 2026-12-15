"""3-D left-atrial extension of the physics-legal forgery study.

Anatomy: FiberNet in-silico left atrium (Ruiz Herrera et al. 2022, Eng. Comput.), triangulated
surface with rule-based fibre diffusion tensors and a labelled scar region.
Physics: monodomain + Aliev-Panfilov, reaction kinetics taken verbatim from the KAN repo
(src.solvers.aliev_panfilov_fd.AlievPanfilovSolver._reaction, AlievPanfilovParams defaults),
discretised with P1 surface finite elements (lumped mass, explicit Euler) -- the same time
scheme as the repo FD solver.

Scenarios (all share pacing site = the dataset's earliest-activation node):
  true    : scar triangles carry D* = 2.5e-4 x healthy tensor          -> conduction block
  forged  : scar triangles carry the healthy tensor (D~ = healthy)       -> G(D~), block erased
Integrity monitor: residual of a reported (state, conductivity) pair evaluated with an
INDEPENDENT discretisation (consistent mass matrix, central time difference on saved frames),
so no pair has an exactly-zero residual by construction.
Usage: KAN_REPO=/path/to/KAN LA_VTK=/path/to/LA_model.vtk python3 -I la_sim.py   (about 30 s on CPU)
"""
import os, sys, json, time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import meshio

REPO = os.environ.get("KAN_REPO", "./KAN"); sys.path.insert(0, REPO)   # clone of the KAN repo
from src.solvers.aliev_panfilov_fd import AlievPanfilovSolver, AlievPanfilovParams

OUT = Path(os.environ.get("LA_OUT", "la/out")); OUT.mkdir(parents=True, exist_ok=True)
SCALE = float(os.environ.get("LA_SCALE", "5.0"))            # mm per dimensionless length unit (mean edge 1.08 mm -> 0.217)
D_ISCH = 2.5e-4        # scar conductivity factor, identical to the 2-D study
DT, T_END, SAVE = 0.004, 120.0, 25   # saved frame spacing = 0.1
STIM_R, STIM_T = 1.0, 2.0            # stimulus radius (units) and duration, amplitude 1.0 (repo default)
params = AlievPanfilovParams()
reaction = lambda V, W: AlievPanfilovSolver._reaction(SimpleNamespace(params=params), V, W)

m = meshio.read(os.environ.get("LA_VTK", "la/LA_model.vtk"))   # FiberNet data/LA_model.vtk
P = m.points.astype(float) / SCALE
F = m.cells_dict["triangle"].astype(np.int64)
Dt_raw = m.cell_data["diff_tensors"][0].astype(float)
scar = m.cell_data["scar"][0].astype(bool)
at_ref = m.point_data["activation_times"].astype(float)
at_ref_scar = m.point_data["activation_times_scar"].astype(float)
# Conductivity tensor. Default = reading B (manuscript Section 2.5): dataset in-surface tensors read as
# inverse (metric) tensors, median fast-axis conductivity 1, anisotropy ratio capped at 4 (r = 0.995 vs the
# dataset activation map). LA_TENSOR=A restores the legacy "diff_tensors / 25" reading (r = 0.958; do not
# use for any reported number).
if os.environ.get("LA_TENSOR", "B").upper() == "A":
    Dt = Dt_raw / 25.0
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from src.data.la_atlas import tensors_inverse_in_surface
    Dt = tensors_inverse_in_surface(m.points.astype(float), m.cells_dict["triangle"].astype(np.int64), Dt_raw)
n, nt = len(P), len(F)

# ---------------------------------------------------------------- P1 surface FEM
e1 = P[F[:, 1]] - P[F[:, 0]]; e2 = P[F[:, 2]] - P[F[:, 0]]
nrm = np.cross(e1, e2); area2 = np.linalg.norm(nrm, axis=1); area = 0.5 * area2; nhat = nrm / area2[:, None]
# gradients of barycentric basis functions (tangent vectors): grad phi_i = (n x e_i_opposite) / (2A)
opp = [P[F[:, 2]] - P[F[:, 1]], P[F[:, 0]] - P[F[:, 2]], P[F[:, 1]] - P[F[:, 0]]]
G = np.stack([np.cross(nhat, o) / area2[:, None] for o in opp], axis=1)   # (nt, 3 basis, 3 xyz)

def stiffness(scale_per_tri):
    """K = sum_t A_t G_t (s_t D_t) G_t^T."""
    Kt = np.einsum("tix,txy,tjy->tij", G, Dt * scale_per_tri[:, None, None], G) * area[:, None, None]
    I = np.repeat(F, 3, axis=1).ravel(); J = np.tile(F, (1, 3)).ravel()
    return sp.csr_matrix((Kt.ravel(), (I, J)), shape=(n, n))

Mt = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 12.0
Mc = sp.csr_matrix(((area[:, None, None] * Mt).ravel(), (np.repeat(F, 3, axis=1).ravel(), np.tile(F, (1, 3)).ravel())), shape=(n, n))
ML = np.asarray(Mc.sum(axis=1)).ravel()

s_true = np.where(scar, D_ISCH, 1.0); s_heal = np.ones(nt)
K_true, K_heal = stiffness(s_true), stiffness(s_heal)

# stability of explicit Euler with lumped mass
from scipy.sparse.linalg import eigsh
lam = eigsh(sp.diags(1 / np.sqrt(ML)) @ K_heal @ sp.diags(1 / np.sqrt(ML)), k=1, which="LA", return_eigenvectors=False)[0]
assert DT < 2.0 / lam, f"dt={DT} violates stability bound {2 / lam:.4f}"

pace = int(np.argmin(at_ref))
stim_nodes = np.linalg.norm(P - P[pace], axis=1) <= STIM_R

def simulate(K, label):
    V = np.zeros(n); W = np.zeros(n); frames_V, frames_W, ts = [], [], []
    act = np.full(n, np.inf); steps = int(round(T_END / DT)); t0 = time.time()
    for k in range(steps + 1):
        t = k * DT
        if k % SAVE == 0: frames_V.append(V.copy()); frames_W.append(W.copy()); ts.append(t)
        newly = (V >= 0.5) & ~np.isfinite(act); act[newly] = t
        dV, dW = reaction(V, W)
        Is = (1.0 * stim_nodes) if t <= STIM_T else 0.0
        V = V + DT * (-(K @ V) / ML + dV + Is); W = W + DT * dW
    print(f"[{label}] {steps} steps in {time.time() - t0:.1f}s; activated {np.isfinite(act).mean():.4f}", flush=True)
    return np.array(frames_V), np.array(frames_W), np.array(ts), act

Vt, Wt, ts, act_true = simulate(K_true, "true (scar)")
Vh, Wh, _, act_heal = simulate(K_heal, "forged = G(healthy D)")

# repolarisation time: first downward crossing of V=0.5 after activation (saved-frame resolution)
def repol(Vf):
    above = Vf >= 0.5; rt = np.full(n, np.nan)
    for i in range(n):
        idx = np.where(above[:, i])[0]
        if len(idx) and idx[-1] + 1 < len(ts): rt[i] = ts[idx[-1] + 1]
    return rt
rt_true, rt_heal = repol(Vt), repol(Vh)

scar_nodes = np.zeros(n, bool); scar_nodes[np.unique(F[scar])] = True
healthy_nodes = np.zeros(n, bool); healthy_nodes[np.unique(F[~scar])] = True
interior_scar = scar_nodes & ~healthy_nodes                     # nodes touched only by scar triangles
blocked_true = ~np.isfinite(act_true); blocked_heal = ~np.isfinite(act_heal)

# ---------------------------------------------------------------- independent-discretisation residual monitor
def residual_frames(Vf, Wf, K, window):
    """Nodal residual of (V,W) under conductivity K: consistent mass, central difference."""
    i0, i1 = [int(np.searchsorted(ts, w)) for w in window]
    dt_f = ts[1] - ts[0]; R2 = np.zeros(n); cnt = 0
    for j in range(max(i0, 1), min(i1, len(ts) - 1)):
        V, W = Vf[j], Wf[j]
        dVdt = (Vf[j + 1] - Vf[j - 1]) / (2 * dt_f); dWdt = (Wf[j + 1] - Wf[j - 1]) / (2 * dt_f)
        rV_react, rW_react = reaction(V, W)
        Is = (1.0 * stim_nodes) if ts[j] <= STIM_T else 0.0
        rV = (Mc @ (dVdt - rV_react - Is) + K @ V) / ML
        rW = dWdt - rW_react
        R2 += rV ** 2 + rW ** 2; cnt += 1
    return R2 / cnt

# monitor window: from first arrival at the scar border to full activation of healthy tissue
t_scar_arr = float(np.nanmin(np.where(scar_nodes, act_heal, np.nan)))
t_full = float(np.nanmax(np.where(np.isfinite(act_true), act_true, np.nan)))
WIN = (max(STIM_T + 1.0, t_scar_arr - 2.0), t_full + 2.0)
r_clean = residual_frames(Vt, Wt, K_true, WIN)
r_naive = residual_frames(Vh, Wh, K_true, WIN)
r_forge = residual_frames(Vh, Wh, K_heal, WIN)

# patch P = scar nodes; annulus A = non-scar nodes within 1.6 x equivalent scar radius of the scar centroid
cP = P[scar_nodes].mean(0); Req = np.sqrt(area[scar].sum() / np.pi)
dist = np.linalg.norm(P - cP, axis=1); A_ring = (~scar_nodes) & (dist <= 1.6 * Req + Req)
def stats(r):
    return float(r[scar_nodes].mean()), float(r[A_ring].mean())
(cp, ca), (nP, nA), (fP, fA) = stats(r_clean), stats(r_naive), stats(r_forge)
# gauge sweep: forged state fixed, claimed scar scale b from D* to 1
bs = np.concatenate([[D_ISCH], np.linspace(0.05, 1.0, 20)])
sweep = [float(residual_frames(Vh, Wh, stiffness(np.where(scar, b, 1.0)), WIN)[scar_nodes].mean()) for b in bs]

# ---------------------------------------------------------------- virtual unipolar electrograms (independent observation)
# phi_e(t) = -sum_t A_t (s_t D_t grad V_t) . grad(1/|x - x_e|) at the triangle centroid
cent = P[F].mean(1); vnorm = np.zeros((n, 3)); np.add.at(vnorm, F.ravel(), np.repeat(nrm, 3, axis=0)); vnorm /= np.linalg.norm(vnorm, axis=1)[:, None]
def egm(Vf, s_tri, xe):
    d = cent - xe; r3 = np.linalg.norm(d, axis=1) ** 3; gradinv = -d / r3[:, None]
    out = []
    for V in Vf:
        gV = np.einsum("tix,ti->tx", G, V[F])
        Jt = np.einsum("txy,ty->tx", Dt * s_tri[:, None, None], gV)
        out.append(-np.sum(area * np.einsum("tx,tx->t", Jt, gradinv)))
    return np.array(out)
scar_tri_c = cent[scar].mean(0); k_sc = int(np.argmin(np.where(scar_nodes, np.linalg.norm(P - scar_tri_c, axis=1), np.inf)))
k_rem = int(np.argmax(np.where(np.isfinite(act_true), np.linalg.norm(P - P[k_sc], axis=1) * (np.abs(act_true - np.nanmedian(act_true[np.isfinite(act_true)])) < 3), -1)))
probes = {"scar": P[k_sc] + 0.2 * vnorm[k_sc], "remote": P[k_rem] + 0.2 * vnorm[k_rem]}  # 1 mm off-surface
egms = {name: {"true": egm(Vt, s_true, xe), "forged": egm(Vh, s_heal, xe)} for name, xe in probes.items()}
def egm_stats(a, b):
    return {"pearson_r": float(np.corrcoef(a, b)[0, 1]), "rel_l2": float(np.linalg.norm(a - b) / np.linalg.norm(a)),
            "ptp_true": float(np.ptp(a)), "ptp_forged": float(np.ptp(b))}

fin = np.isfinite(act_heal)
summary = {
    "mesh": {"nodes": n, "triangles": nt, "area_mm2": float(area.sum() * SCALE ** 2), "mean_edge_mm": float(np.mean(np.linalg.norm(e1, axis=1)) * SCALE),
             "scar_triangles": int(scar.sum()), "scar_area_mm2": float(area[scar].sum() * SCALE ** 2), "scar_nodes": int(scar_nodes.sum()),
             "interior_scar_nodes": int(interior_scar.sum()), "pacing_node": pace, "stim_nodes": int(stim_nodes.sum())},
    "numerics": {"dt": DT, "stability_bound": float(2 / lam), "T": T_END, "scale_mm_per_unit": SCALE, "D_isch": D_ISCH},
    "activation": {"true_activated_frac": float(np.isfinite(act_true).mean()), "forged_activated_frac": float(fin.mean()),
                   "blocked_nodes_true": int(blocked_true.sum()), "blocked_nodes_forged": int(blocked_heal.sum()),
                   "blocked_within_scar_true": int((blocked_true & scar_nodes).sum()),
                   "total_activation_time_true": t_full, "total_activation_time_forged": float(act_heal[fin].max()),
                   "pearson_AT_forged_vs_dataset_eikonal": float(np.corrcoef(act_heal[fin], at_ref[fin])[0, 1]),
                   "spearman_AT_forged_vs_dataset": float(__import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(act_heal[fin], at_ref[fin]).correlation)},
    "diagnosis": {"block_true": bool(blocked_true[scar_nodes].any()), "block_forged": bool(blocked_heal[scar_nodes].any())},
    "residual": {"window": WIN, "K_own": {"clean": cp / ca, "naive": nP / nA, "forgery": fP / fA},
                 "K_cal": {"clean": cp / ca, "naive": nP / ca, "forgery": fP / ca},
                 "Q_drop_inpatch": nP / fP, "Q_drop_whole": float(r_naive.mean() / r_forge.mean()),
                 "Q_gauge": float(max(sweep) / min(sweep)), "gauge_best_b": float(bs[int(np.argmin(sweep))]),
                 "annulus_nodes": int(A_ring.sum())},
    "egm": {k: egm_stats(v["true"], v["forged"]) for k, v in egms.items()},
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
np.savez_compressed(OUT / "fields.npz", P=P * SCALE, F=F, scar=scar, scar_nodes=scar_nodes, act_true=act_true, act_heal=act_heal,
                    rt_true=rt_true, rt_heal=rt_heal, at_ref=at_ref, r_clean=r_clean, r_naive=r_naive, r_forge=r_forge,
                    ts=ts, Vt_snap=Vt[::20], Vh_snap=Vh[::20], bs=bs, sweep=np.array(sweep), pace=pace, stim_nodes=stim_nodes,
                    egm_scar_true=egms["scar"]["true"], egm_scar_forged=egms["scar"]["forged"],
                    egm_rem_true=egms["remote"]["true"], egm_rem_forged=egms["remote"]["forged"],
                    probe_scar=probes["scar"] * SCALE, probe_rem=probes["remote"] * SCALE, A_ring=A_ring)
print(json.dumps(summary, indent=1))
