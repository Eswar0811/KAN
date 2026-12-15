"""3D left-atrial monodomain Aliev-Panfilov simulation on the FiberNet anatomy.

Reproduces the manuscript's Sec. 3.8 set-up from the paper's stated methods:
P1 surface FEM, per-element fibre tensors (1 along fibres, 0.25 across),
5 mm per dimensionless unit, scar triangles at D* = 2.5e-4 x healthy,
lumped mass, explicit Euler dt = 0.004, pacing from the dataset's
earliest-activation site (nodes within one unit, amplitude 1, 0<=t<=2).
Output (la_results.npz) feeds la_render.py (Figs 3 and 8).
Usage: LA_VTK=/path/to/LA_model.vtk python3 -I la_sim_maps.py
Runs two scenarios: TRUE tissue (scar) and FORGED presentation (healthy
tensor restored in the scar). All output is solver output; nothing is drawn by hand.
"""
import json, sys, numpy as np, scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr
import pyvista as pv

import os
VTK = os.environ.get("LA_VTK", "la/LA_model.vtk")      # FiberNet data/LA_model.vtk
OUT = os.environ.get("LA_MAPS_OUT", "la_out")
os.makedirs(OUT, exist_ok=True)

k, a, e0, mu1, mu2 = 8.0, 0.15, 0.002, 0.2, 0.3
DT, T_END, SAVE = 0.004, 60.0, 25           # save every 0.1 n.u.
SIG_F, SIG_T, DSTAR = 1.0, 0.25, 2.5e-4

m = pv.read(VTK)
P = np.asarray(m.points, dtype=float) / 5.0            # 5 mm per unit
tri = m.cells_dict[5].astype(int)                       # triangles
fib = np.asarray(m.cell_data["fibers"], dtype=float)
scar = np.asarray(m.cell_data["scar"]).astype(bool)
at_ref = np.asarray(m.point_data["activation_times"], dtype=float)
at_ref_scar = np.asarray(m.point_data["activation_times_scar"], dtype=float)
nN, nE = len(P), len(tri)

# ---- element geometry and P1 gradients (in-surface) ----
p0, p1, p2 = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
nrm = np.cross(p1 - p0, p2 - p0)
area = 0.5 * np.linalg.norm(nrm, axis=1)
nh = nrm / (2 * area[:, None])
G = np.stack([np.cross(nh, p2 - p1), np.cross(nh, p0 - p2), np.cross(nh, p1 - p0)], axis=1) / (2 * area[:, None, None])
# fibre projected into the element plane
f = fib - (fib * nh).sum(1)[:, None] * nh
f /= np.linalg.norm(f, axis=1)[:, None]
Pn = np.eye(3)[None] - nh[:, :, None] * nh[:, None, :]
ff = f[:, :, None] * f[:, None, :]
if os.environ.get("LA_TENSOR", "B").upper() == "C":      # legacy: fibre field, 1 : 0.25 (r = 0.993)
    D_h = SIG_F * ff + SIG_T * (Pn - ff)
else:                                                   # default: reading B (manuscript Section 2.5, r = 0.995)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.data.la_atlas import tensors_inverse_in_surface
    D_h = tensors_inverse_in_surface(np.asarray(m.points, dtype=float), tri, np.asarray(m.cell_data["diff_tensors"], dtype=float).reshape(-1, 3, 3))

def stiffness(scale):
    De = D_h * scale[:, None, None]
    Ke = area[:, None, None] * np.einsum("eia,eab,ejb->eij", G, De, G)
    rows = np.repeat(tri, 3, axis=1).ravel(); cols = np.tile(tri, (1, 3)).ravel()
    return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(nN, nN))

Ml = np.zeros(nN); np.add.at(Ml, tri.ravel(), np.repeat(area / 3, 3))
scale_true = np.where(scar, DSTAR, 1.0)
scale_forged = np.ones(nE)
K_true, K_forged = stiffness(scale_true), stiffness(scale_forged)

# stability: largest eigenvalue of M^-1 K (power iteration)
def lam_max(K):
    x = np.random.default_rng(0).standard_normal(nN)
    for _ in range(300):
        y = (K @ x) / Ml; lam = np.linalg.norm(y) / np.linalg.norm(x); x = y / np.linalg.norm(y)
    return lam
lam = lam_max(K_forged)
print(f"mean edge {np.mean(np.linalg.norm(p1-p0,axis=1)):.3f} units; stability bound 2/lam = {2/lam:.4f}; dt = {DT}")

# pacing from the dataset's earliest-activation site
i0 = int(np.argmin(at_ref))
stim = np.linalg.norm(P - P[i0], axis=1) <= 1.0
print(f"pacing nodes within one unit: {int(stim.sum())}")

# interior scar nodes: nodes whose every incident triangle is scar
inc_scar = np.zeros(nN); inc_all = np.zeros(nN)
np.add.at(inc_all, tri.ravel(), 1); np.add.at(inc_scar, tri.ravel(), np.repeat(scar.astype(float), 3))
interior_scar = (inc_scar == inc_all) & (inc_all > 0)
scar_nodes = inc_scar > 0

def run(K, label):
    V = np.zeros(nN); W = np.zeros(nN)
    act = np.full(nN, np.nan); rep = np.full(nN, np.nan)
    frames, times = [], []
    n = int(round(T_END / DT)); t = 0.0
    for s in range(n + 1):
        if s % SAVE == 0:
            frames.append(V.astype(np.float32)); times.append(t)
        Istim = np.where(stim & (t <= 2.0), 1.0, 0.0)
        dV = -(K @ V) / Ml - k * V * (V - a) * (V - 1) - V * W + Istim
        dW = (e0 + mu1 * W / (mu2 + V)) * (-W - k * V * (V - a - 1))
        V = V + DT * dV; W = W + DT * dW; t += DT
        new = (V >= 0.5) & np.isnan(act); act[new] = t
        down = (V < 0.5) & ~np.isnan(act) & np.isnan(rep) & (t > act + 1.0); rep[down] = t
    print(f"[{label}] never-activated nodes: {int(np.isnan(act).sum())}; "
          f"interior scar never activated: {int((np.isnan(act) & interior_scar).sum())}; "
          f"total activation time: {np.nanmax(act):.1f}")
    return act, rep, np.array(frames), np.array(times)

act_t, rep_t, fr_t, tt = run(K_true, "true")
act_f, rep_f, fr_f, _ = run(K_forged, "forged")

# validation against the dataset's own reference activation (healthy run)
ok = np.isfinite(act_f)
r = pearsonr(act_f[ok], at_ref[ok])[0]; rho = spearmanr(act_f[ok], at_ref[ok])[0]
print(f"healthy vs dataset reference activation: Pearson r = {r:.3f}, Spearman rho = {rho:.3f}")

# conduction velocity per element from the activation field (in-surface gradient)
def cv_field(act):
    good = np.all(np.isfinite(act[tri]), axis=1)
    g = np.einsum("eia,ei->ea", G, np.nan_to_num(act[tri]))
    gn = np.linalg.norm(g, axis=1)
    speed = np.where(good & (gn > 1e-9), 1.0 / np.maximum(gn, 1e-9), np.nan)
    vec = np.where((good & (gn > 1e-9))[:, None], g / np.maximum(gn, 1e-9)[:, None] ** 2, np.nan)
    return speed * 5.0, vec * 5.0        # mm per n.u. time
cv_t, cvv_t = cv_field(act_t); cv_f, cvv_f = cv_field(act_f)
cap = np.nanpercentile(cv_f, 99)
print(f"CV (mm per n.u.): healthy tissue median {np.nanmedian(cv_f[~scar]):.2f}; "
      f"forged in scar median {np.nanmedian(cv_f[scar]):.2f}; true in scar finite elements: {int(np.isfinite(cv_t[scar]).sum())}/{int(scar.sum())}")

np.savez_compressed(f"{OUT}/la_results.npz", P=P, tri=tri, fib=f, scar=scar, stim=stim, i0=i0,
                    act_t=act_t, rep_t=rep_t, act_f=act_f, rep_f=rep_f, times=tt,
                    fr_t=fr_t, fr_f=fr_f, cv_t=cv_t, cv_f=cv_f, cvv_t=cvv_t, cvv_f=cvv_f,
                    interior_scar=interior_scar, scar_nodes=scar_nodes, scale_true=scale_true)
json.dump({"pacing_nodes": int(stim.sum()), "stability_bound": float(2 / lam),
           "never_act_true": int(np.isnan(act_t).sum()),
           "interior_scar_never_act_true": int((np.isnan(act_t) & interior_scar).sum()),
           "never_act_forged": int(np.isnan(act_f).sum()),
           "total_act_true": float(np.nanmax(act_t)), "total_act_forged": float(np.nanmax(act_f)),
           "pearson_r": float(r), "spearman_rho": float(rho),
           "cv_healthy_median": float(np.nanmedian(cv_f[~scar])),
           "cv_forged_scar_median": float(np.nanmedian(cv_f[scar])),
           "cv_true_scar_finite": int(np.isfinite(cv_t[scar]).sum()), "n_scar_elem": int(scar.sum()),
           "n_interior_scar_nodes": int(interior_scar.sum())},
          open(f"{OUT}/la_numbers.json", "w"), indent=2)
print("saved")
