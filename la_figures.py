"""3-D left-atrium figures (pyvista off-screen surfaces composited into matplotlib panels).
All data from {LA_OUT}/fields.npz and summary.json, written by la_sim.py.
Usage: LA_OUT=la/out LA_VTK=la/LA_model.vtk FIG_OUT=figures python3 -I la_figures.py"""
import json, os
from pathlib import Path
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm
from matplotlib.cm import ScalarMappable
import matplotlib.ticker

pv.OFF_SCREEN = True
LAO = os.environ.get("LA_OUT", "la/out")
D = np.load(f"{LAO}/fields.npz"); S = json.load(open(f"{LAO}/summary.json"))
OUT = Path(os.environ.get("FIG_OUT", "figures")); OUT.mkdir(parents=True, exist_ok=True)
C_CLEAN, C_NAIVE, C_FORGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 8,
    "axes.titlesize": 8.2, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 600, "pdf.fonttype": 42, "lines.linewidth": 1.3})

P, F = D["P"], D["F"]; n = len(P)
mesh = pv.PolyData(P, np.hstack([np.full((len(F), 1), 3), F]).ravel())
c = P.mean(0)
VIEWS = {"scar": np.array([0.0, 1.0, 0.0]), "septal": np.array([-1.0, 0.0, 0.0])}
scar_nodes = D["scar_nodes"].astype(bool); pace = int(D["pace"])

def render(scalars, cmap, clim, view="scar", log=False, nan_grey=True, extra=None, size=(1400, 1150), dist=118):
    p = pv.Plotter(off_screen=True, window_size=size); p.set_background("white")
    m = mesh.copy(); m.point_data["s"] = scalars
    p.add_mesh(m, scalars="s", cmap=cmap, clim=clim, log_scale=log, nan_color="#c9c8c4", show_scalar_bar=False,
               smooth_shading=True, specular=0.25, specular_power=20, ambient=0.18, diffuse=0.85)
    if extra: extra(p)
    p.camera_position = [tuple(c + VIEWS[view] * dist), tuple(c), (0, 0, 1)]
    p.enable_anti_aliasing("ssaa")
    img = p.screenshot(return_img=True, transparent_background=True); p.close()
    a = img[..., 3] > 0; ys, xs = np.where(a)
    return img[max(ys.min() - 8, 0):ys.max() + 8, max(xs.min() - 8, 0):xs.max() + 8]

def show(ax, img, title=None, tag=None):
    ax.imshow(img); ax.set_axis_off()
    if title: ax.set_title(title, pad=2)
    if tag: ax.text(-0.04, 1.13, tag, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

def cbar(fig, rect, cmap, norm, label, ticks=None):
    cax = fig.add_axes(rect); cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label(label, labelpad=1); cb.outline.set_linewidth(0.4); cax.tick_params(labelsize=6.5)
    if ticks is not None: cb.set_ticks(ticks)
    return cb

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig); print("wrote", name)

act_t = np.where(np.isfinite(D["act_true"]), D["act_true"], np.nan); act_h = D["act_heal"]
rt_t = D["rt_true"]; tmax = float(np.nanmax(act_h))

def anatomy_extra(p):
    # fibre directions: short line glyphs at a subsample of triangle centroids
    import meshio
    m = meshio.read(os.environ.get("LA_VTK", "la/LA_model.vtk")); fib = m.cell_data["fibers"][0].astype(float)
    cent = P[F].mean(1); rng = np.random.default_rng(0); idx = rng.choice(len(F), 1100, replace=False)
    pts = cent[idx]; dirs = fib[idx] / np.linalg.norm(fib[idx], axis=1)[:, None]
    nrm = np.cross(P[F[idx, 1]] - P[F[idx, 0]], P[F[idx, 2]] - P[F[idx, 0]]); nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    pts = pts + 0.35 * nrm
    lines = pv.PolyData(); segs = np.vstack([pts - 1.6 * dirs, pts + 1.6 * dirs])
    cells = np.hstack([np.full((len(pts), 1), 2), np.arange(len(pts))[:, None], np.arange(len(pts))[:, None] + len(pts)]).ravel()
    lines = pv.PolyData(segs, lines=cells); p.add_mesh(lines, color="#3d3c39", line_width=2.4)
    sc = mesh.extract_cells(np.where(D["scar"])[0]); p.add_mesh(sc, color=C_NAIVE, opacity=1.0, smooth_shading=True)
    p.add_mesh(pv.Sphere(radius=2.6, center=P[pace]), color=C_CLEAN)

# ======================================================================= Fig 9: anatomy + EP maps
def fig_la_ep():
    fig = plt.figure(figsize=(7.0, 6.15))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.08, 0.8, 0.8], hspace=0.28, wspace=0.04)
    anat = render(np.full(n, 0.5), "Greys", (0, 1), "septal", extra=anatomy_extra)
    show(fig.add_subplot(gs[0, 0]), anat, "Anatomy, fibres, scar", "A")
    norm_a = Normalize(0, tmax)
    show(fig.add_subplot(gs[0, 1]), render(act_t, "viridis", (0, tmax), "scar"), "Activation: true", "B")
    show(fig.add_subplot(gs[0, 2]), render(act_h, "viridis", (0, tmax), "scar"), "Activation: forged", "C")
    rlo, rhi = np.nanpercentile(rt_t, 1), np.nanpercentile(rt_t, 99)
    show(fig.add_subplot(gs[0, 3]), render(rt_t, "magma", (rlo, rhi), "scar"), "Repolarisation: true", "D")
    cbar(fig, [0.30, 0.655, 0.36, 0.010], "viridis", norm_a, "activation time (n.u.); grey = never activates")
    cbar(fig, [0.765, 0.655, 0.17, 0.010], "magma", Normalize(rlo, rhi), "repolarisation time (n.u.)")
    snaps_t = D["ts"][::20]; sel = [int(np.argmin(np.abs(snaps_t - t))) for t in (4, 8, 12, 16)]
    for r, (key, lab) in enumerate([("Vt_snap", "true"), ("Vh_snap", "forged")]):
        for j, k in enumerate(sel):
            ax = fig.add_subplot(gs[1 + r, j]); show(ax, render(D[key][k], "magma", (0, 1.0), "scar", size=(1000, 820)))
            if r == 0: ax.set_title(f"$t={snaps_t[k]:.0f}$", pad=1)
            if j == 0:
                ax.text(-0.04, 0.5, lab, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=8)
                if r == 0: ax.text(-0.02, 1.08, "E", transform=ax.transAxes, fontsize=10, fontweight="bold")
    cbar(fig, [0.30, 0.055, 0.40, 0.010], "magma", Normalize(0, 1.0), "transmembrane potential $V$ (n.u.)")
    # legend for panel A
    fig.text(0.07, 0.618, "● pacing site", color=C_CLEAN, fontsize=6.6); fig.text(0.07, 0.600, "■ scar", color=C_NAIVE, fontsize=6.6)
    fig.text(0.07, 0.582, "— fibre direction", color="#3d3c39", fontsize=6.6)
    save(fig, "Fig9_LA_electrophysiology")

# ======================================================================= Fig 10: residual + defence
def fig_la_residual():
    rs = {k: D[k] for k in ("r_clean", "r_naive", "r_forge")}
    allv = np.concatenate(list(rs.values())); lo, hi = np.percentile(allv, 2), np.percentile(allv, 99.8)
    fig = plt.figure(figsize=(7.0, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], hspace=0.45, wspace=0.5)
    K = S["residual"]["K_own"]
    for j, (k, t, col, kk) in enumerate([("r_clean", "Honest twin, true $D^\\star$", C_CLEAN, "clean"),
                                         ("r_naive", "Naive tamper, true $D^\\star$", C_NAIVE, "naive"),
                                         ("r_forge", "Null-space forgery, $\\tilde D$", C_FORGE, "forgery")]):
        ax = fig.add_subplot(gs[0, j]); show(ax, render(np.clip(rs[k], lo, hi), "magma", (lo, hi), "scar", log=True), t, "ABC"[j])
        ax.text(0.02, 0.02, f"$K_{{\\rm own}}={K[kk]:.2f}$" if K[kk] < 10 else f"$K_{{\\rm own}}={K[kk]:.0f}$", transform=ax.transAxes,
                fontsize=7, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=0.9))
    cbar(fig, [0.30, 0.535, 0.40, 0.012], "magma", LogNorm(lo, hi), "time-averaged nodal residual $\\|\\mathcal{R}\\|^2$ (log)")
    ax = fig.add_subplot(gs[1, 0]); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    bs, sw = D["bs"], D["sweep"]; ax.plot(bs, sw / sw[0], color=C_FORGE, lw=1.6, marker="o", ms=2.5)
    ax.plot([bs[0]], [1], "s", color=C_NAIVE, ms=5); ax.set_yscale("log")
    ax.set_xlabel("claimed scar conductivity factor $b$"); ax.set_ylabel("scar residual / value at $D^\\star$")
    ax.text(0.97, 0.93, f"$Q_{{\\rm gauge}}={S['residual']['Q_gauge']:.0f}\\times$", transform=ax.transAxes, ha="right", fontsize=7)
    ax.text(-0.36, 1.06, "D", transform=ax.transAxes, fontsize=10, fontweight="bold")
    ts = D["ts"]
    for j, (pre, title, key, tg) in enumerate([("egm_scar", "EGM 1 mm above scar", "scar", "E"),
                                               ("egm_rem", "EGM at remote site", "remote", "F")]):
        ax = fig.add_subplot(gs[1, 1 + j]); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.plot(ts, D[f"{pre}_true"], color=C_CLEAN, lw=1.3, label="true tissue")
        ax.plot(ts, D[f"{pre}_forged"], color=C_FORGE, lw=1.1, ls=(0, (4, 1.5)), label="forged twin")
        e = S["egm"][key]; ax.set_xlim(0, 35); ax.set_xlabel("time (n.u.)"); ax.set_ylabel("$\\phi_e$ (a.u.)")
        ax.set_title(title, pad=2); ax.text(0.97, 0.06, f"$r={e['pearson_r']:.2f}$", transform=ax.transAxes, ha="right", fontsize=7.2)
        ax.text(-0.36, 1.06, tg, transform=ax.transAxes, fontsize=10, fontweight="bold")
        if j == 0: ax.legend(frameon=False, loc="upper right", fontsize=6.5)
    save(fig, "Fig10_LA_residual_defence")

if __name__ == "__main__":
    fig_la_ep(); fig_la_residual()
