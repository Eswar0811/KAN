"""High-resolution renders of the FiberNet left atrium from la_sim_maps.py output.
Usage: LA_MAPS_OUT=la_out FIG_OUT=figures python3 -I la_render.py (after la_sim_maps.py).
Raw 3D panels via PyVista (offscreen, SSAA), composed with vector labels in matplotlib."""
import os, numpy as np, pyvista as pv, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.gridspec import GridSpec
plt.rcParams.update({"font.family":"serif","font.serif":["Nimbus Roman","Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix"})

pv.OFF_SCREEN = True
MAPS = os.environ.get("LA_MAPS_OUT", "la_out")
R = np.load(f"{MAPS}/la_results.npz")
P, tri, fib, scar = R["P"], R["tri"], R["fib"], R["scar"]
stim, i0 = R["stim"], int(R["i0"])
act_t, act_f, cv_t, cv_f = R["act_t"], R["act_f"], R["cv_t"], R["cv_f"]
cvv_t, cvv_f = R["cvv_t"], R["cvv_f"]
OUT = os.environ.get("FIG_OUT", "figures"); os.makedirs(OUT, exist_ok=True)
WIN = (2000, 1700)
GREY, ORANGE, BLUE = "#d9d9d9", "#eb6834", "#2a78d6"

faces = np.hstack([np.full((len(tri), 1), 3), tri]).ravel()
surf = pv.PolyData(P, faces).compute_normals(cell_normals=True, point_normals=True,
                                             auto_orient_normals=True, consistent_normals=True)
cn = np.asarray(surf.cell_data["Normals"])
cent = P[tri].mean(1)
cs = cent[scar].mean(0); cm_ = P.mean(0)
d = cn[scar].mean(0); d /= np.linalg.norm(d)
if np.dot(d, cs - cm_) < 0: d = -d
up0 = np.array([0, 0, 1.0]); up = up0 - np.dot(up0, d) * d; up /= np.linalg.norm(up)
span = np.linalg.norm(P.max(0) - P.min(0))

def camera(p, side=1.0, focal=None, dist=1.25, zoom=1.0):
    f = cm_ if focal is None else focal
    p.camera_position = [tuple(f + side * d * span * dist), tuple(f), tuple(up)]
    p.camera.zoom(zoom)

def plotter():
    p = pv.Plotter(off_screen=True, window_size=WIN)
    p.set_background("white"); p.enable_anti_aliasing("ssaa")
    p.enable_lightkit()
    return p

def fibre_glyphs(stride, length, mask=None, offset=0.03):
    idx = np.arange(len(tri))
    if mask is not None: idx = idx[mask[idx]]
    idx = idx[::stride]
    a = cent[idx] + offset * cn[idx]
    pts = np.vstack([a - 0.5 * length * fib[idx], a + 0.5 * length * fib[idx]])
    n = len(idx); lines = np.hstack([np.full((n, 1), 2), np.arange(n)[:, None], np.arange(n, 2 * n)[:, None]]).ravel()
    return pv.PolyData(pts, lines=lines)

def shot(p, name):
    img = p.screenshot(return_img=True); p.close()
    m = np.any(img < 250, axis=2); ys, xs = np.where(m)
    pad = 20
    return img[max(ys.min()-pad, 0):ys.max()+pad, max(xs.min()-pad, 0):xs.max()+pad]

scar_mesh = surf.extract_cells(np.where(scar)[0]).extract_surface()
stim_pts = pv.PolyData(P[stim] + 0.03 * np.asarray(surf.point_data["Normals"])[stim])

# ---------------- FIGURE: atrial structure ----------------
def anatomy_view(side, zoom, stride, length, closeup=False):
    p = plotter()
    p.add_mesh(surf, color=GREY, smooth_shading=True, specular=0.25, specular_power=20,
               show_edges=closeup, edge_color="#8c8c8c", line_width=0.6)
    p.add_mesh(scar_mesh, color=ORANGE, smooth_shading=True, specular=0.2,
               show_edges=closeup, edge_color="#a8441f", line_width=0.6)
    p.add_mesh(fibre_glyphs(stride, length), color="#202020", line_width=2.2 if not closeup else 3.0)
    p.add_mesh(stim_pts, color=BLUE, point_size=26 if not closeup else 34, render_points_as_spheres=True)
    camera(p, side=side, focal=cs if closeup else None, dist=0.55 if closeup else 1.25, zoom=zoom)
    return shot(p, "")

imgA = anatomy_view(+1, 0.88, 5, 0.55)
imgB = anatomy_view(-1, 0.88, 5, 0.55)
imgC = anatomy_view(+1, 1.0, 1, 0.42, closeup=True)

def scalar_view(field, cmap, clim, log=False, cells=True, nan_grey=True, side=+1):
    p = plotter(); s = surf.copy()
    vals = np.log10(field) if log else field
    if cells: s.cell_data["v"] = vals
    else: s.point_data["v"] = vals
    p.add_mesh(s, scalars="v", cmap=cmap, clim=clim, smooth_shading=True, specular=0.2,
               nan_color="#bdbdbd", show_scalar_bar=False, interpolate_before_map=True)
    camera(p, side=side, zoom=0.9)
    return shot(p, "")

sig_true = np.where(scar, 2.5e-4, 1.0); sig_forged = np.ones(len(tri))
imgD = scalar_view(sig_true, "cividis", (np.log10(2.5e-4), 0), log=True)
imgE = scalar_view(sig_forged, "cividis", (np.log10(2.5e-4), 0), log=True)

def fig_structure():
    fig = plt.figure(figsize=(7.1, 5.0))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.15, 1.0], hspace=0.02, wspace=0.04, top=0.97, bottom=0.11)
    axes = [fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6]),
            fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])]
    titles = ["Scar-facing view", "Opposite view", "Scar close-up: mesh and fibres",
              r"True conductivity $\sigma_f$", r"Reported (forged) $\tilde\sigma_f$"]
    for ax, img, t, L in zip(axes, [imgA, imgB, imgC, imgD, imgE], titles, "ABCDE"):
        ax.imshow(img, interpolation="none"); ax.set_axis_off()
        ax.set_title(t, fontsize=7.5, pad=2)
        ax.text(-0.02, 1.0, L, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="right")
    cax = fig.add_axes([0.66, 0.075, 0.26, 0.016])
    cb = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(np.log10(2.5e-4), 0), cmap="cividis"),
                      cax=cax, orientation="horizontal")
    cb.set_ticks([np.log10(2.5e-4), -2, -1, 0]); cb.set_ticklabels([r"$2.5\!\times\!10^{-4}$", r"$10^{-2}$", r"$10^{-1}$", "1"])
    cb.ax.tick_params(labelsize=6); cb.set_label("fibre conductivity (log scale)", fontsize=6.5)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(color=ORANGE, label="labelled scar (558 triangles)"),
         Line2D([], [], color="#202020", lw=1.2, label="fibre direction"),
         Line2D([], [], marker="o", ls="", color=BLUE, ms=4, label="pacing site (80 nodes)")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.04, 0.045), ncol=3, frameon=False, prop={"family":"serif","size":6.5})
    fig.savefig(f"{OUT}/figH1_atrial_structure.pdf", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
fig_structure(); print("wrote figH1_atrial_structure.pdf")

# ---------------- FIGURE: electroanatomical maps ----------------
Tn = np.nanmax(act_f)
lat_t, lat_f = act_t / Tn, act_f / Tn
cv_ref = np.nanmedian(cv_f[~scar])
rcv_t, rcv_f = cv_t / cv_ref, cv_f / cv_ref

def scar_outline():
    e = scar_mesh.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                        manifold_edges=False, non_manifold_edges=False)
    pn = np.asarray(surf.point_data["Normals"])
    # lift the outline slightly off the surface so it is never hidden
    from scipy.spatial import cKDTree
    _, ii = cKDTree(P).query(np.asarray(e.points)); e.points = np.asarray(e.points) + 0.04 * pn[ii]
    return e

def lifted(sfield_name, vals):
    s = surf.copy(); s.point_data[sfield_name] = vals
    s.points = np.asarray(s.points) + 0.03 * np.asarray(surf.point_data["Normals"])
    return s

def lat_view(lat):
    p = plotter(); s = surf.copy(); s.point_data["lat"] = lat
    p.add_mesh(s, scalars="lat", cmap="viridis", clim=(0, 1), smooth_shading=True, specular=0.15,
               nan_color="#bdbdbd", show_scalar_bar=False, interpolate_before_map=True)
    iso = lifted("lat", np.nan_to_num(lat, nan=-1.0)).contour(isosurfaces=np.arange(0.05, 1.0, 0.05), scalars="lat")
    if iso.n_points:
        p.add_mesh(iso, color="#111111", line_width=2.6)
    p.add_mesh(scar_outline(), color=ORANGE, line_width=6)
    camera(p, side=+1, zoom=0.9)
    return shot(p, "")

def nodal(cellvals):
    acc = np.zeros(len(P)); cnt = np.zeros(len(P)); ok = np.isfinite(cellvals)
    np.add.at(acc, tri[ok].ravel(), np.repeat(cellvals[ok], 3)); np.add.at(cnt, tri[ok].ravel(), 1)
    out = np.full(len(P), np.nan); out[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0]
    return out

def cv_view(rcv, cvv):
    p = plotter(); s = surf.copy(); s.point_data["cv"] = np.clip(nodal(np.clip(rcv, 0, 2.0)), 0, 1.5)
    p.add_mesh(s, scalars="cv", cmap="magma", clim=(0, 1.5), smooth_shading=True, specular=0.15,
               nan_color="#bdbdbd", show_scalar_bar=False, interpolate_before_map=True)
    ok = np.isfinite(rcv)
    rng = np.random.default_rng(1); idx = np.where(ok)[0]; idx = idx[rng.choice(len(idx), size=min(650, len(idx)), replace=False)]
    v = cvv[idx] / np.linalg.norm(cvv[idx], axis=1)[:, None]
    pc = pv.PolyData(cent[idx] + 0.06 * cn[idx]); pc["v"] = v
    arrows = pc.glyph(orient="v", scale=False, factor=0.55, geom=pv.Arrow(tip_length=0.35, tip_radius=0.14, shaft_radius=0.045))
    p.add_mesh(arrows, color="#f2f7ff", smooth_shading=True)
    p.add_mesh(scar_outline(), color="#4fc3ff", line_width=6)
    camera(p, side=+1, zoom=0.9)
    return shot(p, "")

L1, L2 = lat_view(lat_t), lat_view(lat_f)
C1, C2 = cv_view(rcv_t, cvv_t), cv_view(rcv_f, cvv_f)

def fig_eam():
    fig = plt.figure(figsize=(7.1, 5.3))
    gs = GridSpec(2, 2, figure=fig, hspace=0.06, wspace=0.03, top=0.97, bottom=0.045)
    panels = [(L1, "True tissue: activation map"), (L2, "Forged twin: activation map"),
              (C1, "True tissue: conduction velocity"), (C2, "Forged twin: conduction velocity")]
    axs = []
    for k, (img, t) in enumerate(panels):
        ax = fig.add_subplot(gs[k // 2, k % 2]); ax.imshow(img, interpolation="none"); ax.set_axis_off()
        ax.set_title(t, fontsize=7.8, pad=2)
        ax.text(-0.01, 1.0, "ABCD"[k], transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="right")
        axs.append(ax)
    c1 = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap="viridis"), ax=axs[:2],
                      fraction=0.025, pad=0.01)
    c1.set_label("normalised activation time (isochrones every 0.05)", fontsize=6.5); c1.ax.tick_params(labelsize=6)
    c2 = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0, 1.5), cmap="magma"), ax=axs[2:],
                      fraction=0.025, pad=0.01)
    c2.set_label("local CV / healthy median CV", fontsize=6.5); c2.ax.tick_params(labelsize=6)
    fig.text(0.45, 0.012, "grey: never activates (246 interior scar nodes, true tissue only); outline: labelled scar; arrows: local propagation direction",
             ha="center", fontsize=6.3)
    fig.savefig(f"{OUT}/figH2_electroanatomic_maps.pdf", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
fig_eam(); print("wrote figH2_electroanatomic_maps.pdf")

json.dump({"rcv_forged_scar_median": float(np.nanmedian(rcv_f[scar])),
           "true_scar_conducting_elems": int(np.isfinite(rcv_t[scar]).sum()),
           "n_scar_elems": int(scar.sum())}, open(f"{MAPS}/render_numbers.json", "w"), indent=2)
print(open(f"{MAPS}/render_numbers.json").read())
