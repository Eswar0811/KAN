"""Generate real heart-simulation figures from the KAN repo's own solver.
No fabricated data: every array comes from AlievPanfilovSolver.run().
Paper settings: 128x128, dx=0.15, dt=0.002, T=15, D*=2.5e-4, circular tanh patch.
"""
import os, sys, numpy as np
sys.path.insert(0, os.environ.get("KAN_REPO", "./KAN"))   # clone of the KAN repo
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from src.solvers.aliev_panfilov_fd import (
    AlievPanfilovSolver, SolverConfig, AlievPanfilovParams, StimulusProtocol)
from src.solvers.mesh_utils import divergence_diffusion_no_flux

OUT = os.environ.get("FIG_OUT", "figures"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 8, "font.family": "serif",
                     "mathtext.fontset": "dejavuserif", "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

# ---- geometry / params (paper) ----
N, DX, DT, T = 128, 0.15, 0.002, 15.0
L = N * DX
Dh, Di = 1.0, 2.5e-4
R = 0.32 * L
cx = cy = L / 2.0
x = np.arange(N) * DX
X, Y = np.meshgrid(x, x)
dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
# smooth circular tanh interface (width 0.6), healthy=1 outside, ischemic inside
Dfield = Di + (Dh - Di) * 0.5 * (1.0 + np.tanh((dist - R) / 0.6))
patch_mask = dist <= R                      # in-patch region for residual metric
params = AlievPanfilovParams()              # k=8,a=.15,eps0=.002,mu1=.2,mu2=.3
stim = StimulusProtocol(amplitude=1.0, width_frac=0.05, t_on=0.0, t_off=2.0)
cfg = SolverConfig(nx=N, ny=N, dx=DX, dt=DT, D_healthy=Dh, t_total=T,
                   save_every=25, seed=0)

def solve(Dfld):
    s = AlievPanfilovSolver(cfg, params=params, stimulus=stim, D_field_override=Dfld)
    return s.run()

print("solving true (ischemic, block) ...")
true = solve(Dfield)
print("solving forged presentation (healthy, no patch) ...")
forged = solve(np.full((N, N), Dh))
tt = true["t"]
print(f"  frames={len(tt)}  t in [{tt[0]:.1f},{tt[-1]:.1f}]  V range true=[{true['V'].min():.2f},{true['V'].max():.2f}]")

def nearest(tv):   # frame index nearest time tv
    return int(np.argmin(np.abs(tt - tv)))

# =====================================================================
# FIGURE H1 : true vs forged propagation sequence (the forgery, visually)
# =====================================================================
times = [4.0, 7.0, 10.0, 13.0]
fig, axes = plt.subplots(2, len(times), figsize=(7.0, 3.5))
theta = np.linspace(0, 2 * np.pi, 200)
for row, (data, lab) in enumerate([(true, "true tissue"), (forged, "forged twin")]):
    for col, tv in enumerate(times):
        ax = axes[row, col]
        k = nearest(tv)
        im = ax.imshow(data["V"][k], origin="lower", extent=[0, L, 0, L],
                       cmap="magma", vmin=0, vmax=1.0, interpolation="bilinear")
        ax.plot(cx + R * np.cos(theta), cy + R * np.sin(theta), color="white",
                lw=0.8, ls="--")
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(f"$t={tv:.0f}$", fontsize=8)
        if col == 0:
            ax.set_ylabel(lab, fontsize=8)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.012)
cb.set_label("transmembrane potential $V$ (n.u.)", fontsize=7)
cb.ax.tick_params(labelsize=6)
fig.savefig(f"{OUT}/figN1_propagation.pdf", dpi=600)
plt.close(fig); print("wrote figN1_propagation.pdf")

# =====================================================================
# FIGURE H2 : activation-time maps, true (block greyed) vs forged
# =====================================================================
def activation_map(V):
    nt, ny, nx = V.shape
    amap = np.full((ny, nx), np.nan)
    for k in range(nt):
        newly = (V[k] >= 0.5) & np.isnan(amap)
        amap[newly] = tt[k]
    return amap
a_true = activation_map(true["V"]); a_forged = activation_map(forged["V"])
blocked = np.isnan(a_true)                      # cells that never activated
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), width_ratios=[1, 1, 0.9])
vmax = np.nanmax([np.nanmax(a_true), np.nanmax(a_forged)])
for ax, amap, title in [(axes[0], a_true, "True tissue: conduction block"),
                        (axes[1], a_forged, "Forged twin: block erased")]:
    disp = np.ma.masked_invalid(amap)
    cmap = plt.cm.viridis.copy(); cmap.set_bad("0.75")
    im = ax.imshow(disp, origin="lower", extent=[0, L, 0, L], cmap=cmap,
                   vmin=0, vmax=vmax, interpolation="nearest")
    ax.plot(cx + R * np.cos(theta), cy + R * np.sin(theta), color="white", lw=0.9, ls="--")
    ax.set_title(title, fontsize=7.5); ax.set_xticks([]); ax.set_yticks([])
cb = fig.colorbar(im, ax=axes[:2], fraction=0.025, pad=0.01)
cb.set_label("activation time (n.u.)", fontsize=7); cb.ax.tick_params(labelsize=6)
# third panel: the blocked set
ax = axes[2]
ax.imshow(blocked, origin="lower", extent=[0, L, 0, L], cmap="Greys", vmin=0, vmax=1.4)
ax.plot(cx + R * np.cos(theta), cy + R * np.sin(theta), color=ORANGE, lw=1.0, ls="--")
ax.set_title("Blocked set $\\mathcal{B}$ (never activates)", fontsize=7.5)
ax.set_xticks([]); ax.set_yticks([])
fig.savefig(f"{OUT}/figN2_activation.pdf", dpi=600)
plt.close(fig); print(f"wrote figN2_activation.pdf  (blocked cells={int(blocked.sum())})")

# =====================================================================
# FIGURE H3 (Fig 11) : residual gauge landscape of the forged field
#   For the fixed forged (healthy) presentation, sweep the CLAIMED patch
#   conductivity D and compute the mean in-patch monodomain residual.
#   Minimum = gauge-optimal D-tilde = where the residual blind spot sits.
# =====================================================================
Vf, Wf = forged["V"], forged["W"]
# time window t in [4,11], frames present
win = [k for k in range(len(tt)) if 4.0 <= tt[k] <= 11.0]
def reaction_V(V, W):
    p = params
    return -p.k * V * (V - p.a) * (V - 1.0) - V * W
# dV/dt via central differences on saved frames
def residual_inpatch(Dclaim):
    res = []
    for k in win:
        if k == 0 or k == len(tt) - 1:
            continue
        dVdt = (forged["V"][k + 1] - forged["V"][k - 1]) / (tt[k + 1] - tt[k - 1])
        # homogeneous claimed conductivity Dclaim inside patch, healthy outside
        Dmap = np.where(patch_mask, Dclaim, Dh)
        Rv = dVdt - divergence_diffusion_no_flux(Vf[k], Dmap, DX, DX) - reaction_V(Vf[k], Wf[k])   # I_stim=0 in [4,11]
        res.append(np.abs(Rv[patch_mask]).mean())
    return float(np.mean(res))

Dsweep = np.concatenate([[Di], np.logspace(np.log10(Di), np.log10(Dh), 40)])
Dsweep = np.unique(np.clip(Dsweep, Di, Dh))
rvals = np.array([residual_inpatch(D) for D in Dsweep])
r_naive = residual_inpatch(Di)          # claimed = true ischemic D (naive tamper)
kmin = int(np.argmin(rvals)); D_opt = Dsweep[kmin]
collapse = r_naive / rvals[kmin]
norm = rvals / r_naive
fig, ax = plt.subplots(figsize=(4.4, 3.2))
ax.plot(Dsweep, norm, "-", color=GREEN, lw=1.8, zorder=3)
ax.scatter([Di], [1.0], color=ORANGE, s=42, zorder=5,
           label=f"naive tamper ($D=D^\\star$)")
ax.scatter([D_opt], [norm[kmin]], color=BLUE, s=42, zorder=5,
           label=f"gauge optimum $\\tilde D={D_opt:.2f}$")
ax.axhline(norm[kmin], color=BLUE, lw=0.6, ls=":")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("claimed patch conductivity $D$ (log)")
ax.set_ylabel("in-patch residual / value at $D^\\star$")
ax.set_title("In-patch residual of the forged field vs claimed conductivity",
             fontsize=7.5)
ax.legend(fontsize=6.5, frameon=False, loc="lower left")
ax.grid(True, which="both", lw=0.3, alpha=0.4)
fig.savefig(f"{OUT}/fig11_attractor.pdf", dpi=600)
plt.close(fig)
print(f"wrote fig11_attractor.pdf  D_opt={D_opt:.3f}  collapse={collapse:.1f}x  "
      f"r_naive={r_naive:.3e}  r_min={rvals[kmin]:.3e}")
# dump the numbers so captions use REAL values
import json
json.dump({"D_opt": float(D_opt), "collapse": float(collapse),
           "r_naive": float(r_naive), "r_min": float(rvals[kmin]),
           "blocked_cells": int(blocked.sum())},
          open(f"{OUT}/_newfig_numbers.json", "w"), indent=2)
print("DONE")
