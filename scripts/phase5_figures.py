"""Phase 5, step 2: every figure and table, drawn only from the saved files in results/phase5/inputs/.

Writes results/phase5/figures/*.pdf (600 dpi for rasterised parts) with PNG previews, and results/phase5/tables/*.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
IN, FIG, TAB = (ROOT / "results/phase5" / d for d in ("inputs", "figures", "tables"))
BLUE, ORANGE, AQUA, INK, INK2, GRID, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e3df", "#c9c8c4"
MS_PER_UNIT = 12.9
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600, "pdf.fonttype": 42,
    "lines.linewidth": 1.3})


def load(name):
    return json.loads((IN / name).read_text())


def tag(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def grid(ax):
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=170)
    plt.close(fig)
    print("WROTE", name, flush=True)


# ------------------------------------------------------------------ Fig. 1
def fig1():
    nodes = load("atrium.json")["mesh"]["nodes"]
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, title, body, edge=INK2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1", fc="white", ec=edge, lw=1))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.4, fontweight="bold")
        ax.text(x + w / 2, y + h - (7.2 if "\n" in title else 4.8), body, ha="center", va="top", fontsize=6.4,
                color=INK2, linespacing=1.5)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=INK2, lw=0.8))

    box(0.5, 13, 18, 22, "Simulated tissue\nwith a scar",
        f"Aliev–Panfilov\nplanar 128×128 grid\nleft atrium,\n{nodes:,} nodes\nwavefront blocked")
    box(25, 32, 24, 12, "Reference twin", "true field,\ntrue conductivity")
    box(25, 17, 24, 12, "Alternative twin,\nfixed conductivity", "healthy field, true D*", ORANGE)
    box(25, 1, 24, 13, "Alternative twin,\nadjusted conductivity", "healthy field with a\nmatching conductivity", AQUA)
    box(56, 10, 19, 29, "Checks", "physics residual\n\nconductivity sweep\n\nremote recordings\n\nprobes at the scar")
    box(81, 10, 18, 29, "What is found", "fixed: flagged\nby the residual\n\nadjusted: passes\nthe residual\n\n"
        "lesion electrogram\nat the scar can\ntell it apart")
    for y in (38, 23, 7.5):
        arrow((19.3, 24), (24.3, y))
        arrow((49.8, y), (55.3, 24.5))
    arrow((75.8, 24.5), (80.3, 24.5))
    save(fig, "Fig1_study_overview")


# ------------------------------------------------------------------ Fig. 2
def fig2():
    z = np.load(IN / "planar_T60.npz")
    act, D, patch, dx = z["act"], z["D"], z["patch"], float(z["dx"])
    if np.nanmean(act[0]) < np.nanmean(act[:, 0]):  # put the stimulated edge on the left
        act, D, patch = act.T, D.T, patch.T
    g = len(act)
    L = (g - 1) * dx
    ext = (0, L, 0, L)
    R = float(z["radius_frac"]) * L
    core = np.isnan(act)
    x = np.arange(g) * dx
    fig = plt.figure(figsize=(7.0, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.9)
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(D, origin="lower", extent=ext, cmap="Blues_r", norm=LogNorm(D.min(), D.max()))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="D (normalised units)")
    ax.set_title("Conductivity")
    ax.set_xlabel("x (normalised units)")
    ax.set_ylabel("y (normalised units)")
    tag(ax, "A", -0.3)
    ax = fig.add_subplot(gs[1])
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(GREY)
    im = ax.imshow(act, origin="lower", extent=ext, cmap=cmap)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="time (normalised units)")
    ax.contourf(x, x, core.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    ax.add_patch(Circle((L / 2, L / 2), R, fill=False, ec="white", ls="--", lw=0.8))
    ax.text(L / 2, L / 2, f"never activates\n{int(core.sum()):,} cells", ha="center", va="center", fontsize=6.3,
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_title("Activation to T = 60")
    ax.set_xlabel("x (normalised units)")
    tag(ax, "B", -0.26)
    ax = fig.add_subplot(gs[2])
    rows = load("boundary.json")["inactive_vs_T"]
    k = np.arange(len(rows))
    grid(ax)
    ax.plot(k, [r["inactive"] for r in rows], "o-", color=INK, ms=4)
    for i, r in enumerate(rows):
        ax.text(i + 0.08, r["inactive"] + (90 if i < len(rows) - 1 else -330), f"{r['inactive']:,}", fontsize=6.3)
    ax.set_xticks(k, [f"{r['T']:.0f}" for r in rows])
    ax.set_xlim(-0.3, len(rows) - 0.4)
    ax.set_ylim(0, 4600)
    ax.set_xlabel("run length T\n(normalised units)")
    ax.set_ylabel("inactive cells")
    ax.set_title("Core is stable from T = 60")
    tag(ax, "C", -0.3)
    save(fig, "Fig2_planar_activation")


# ------------------------------------------------------------------ Fig. 3
def fig3():
    z = np.load(IN / "planar_residuals.npz")
    x, y = z["x"], z["y"]
    ux, uy = np.unique(x), np.unique(y)
    keys = ("reference", "fixed", "adjusted")
    titles = ("Reference twin,\ntrue D*", "Alternative twin,\nfixed conductivity (D*)",
              f"Alternative twin,\nadjusted conductivity ({float(z['best_D']):.3g})")
    allv = np.concatenate([z[k] for k in keys])
    norm = LogNorm(np.percentile(allv, 1), np.percentile(allv, 99.8))
    cx, cy, R = float(z["cx"]), float(z["cy"]), float(z["R"])
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), sharey=True)
    for ax, k, t, letter in zip(axes, keys, titles, "ABC"):
        img = np.full((len(uy), len(ux)), np.nan)
        img[np.searchsorted(uy, y), np.searchsorted(ux, x)] = z[k]
        ax.pcolormesh(ux, uy, img, norm=norm, cmap="magma", shading="nearest", rasterized=True)
        ax.add_patch(Circle((cx, cy), R, fill=False, ec="white", lw=0.9))
        ax.add_patch(Circle((cx, cy), 1.6 * R, fill=False, ec="white", lw=0.7, ls="--"))
        ax.set_xlim(ux[0], ux[-1])
        ax.set_ylim(uy[0], uy[-1])
        ax.set_aspect("equal")
        ax.set_title(t)
        ax.set_xlabel("x (normalised units)")
        ax.text(0.04, 0.05, f"$K_{{own}}$ = {float(z['K_' + k]):.2f}", transform=ax.transAxes, fontsize=7,
                bbox=dict(fc="white", ec=INK2, pad=2))
        tag(ax, letter, -0.05 if letter != "A" else -0.22, 1.1)
    axes[0].set_ylabel("y (normalised units)")
    fig.colorbar(ScalarMappable(norm=norm, cmap="magma"), ax=axes, fraction=0.02, pad=0.02,
                 label="squared residual, time average\n(normalised units)")
    save(fig, "Fig3_planar_residuals")


# ------------------------------------------------------------------ Fig. 4
VIEW_DIR = np.array([0.0, 1.0, 0.0])


def surface(ax, P, F, val, norm=None, cmap="viridis", face_rgb=None):
    """Orthographic painter's-algorithm view from +y (x to the left, z up)."""
    u, v, depth = -P[:, 0], P[:, 2], P[:, 1]
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    if face_rgb is None:
        fv = val[F].mean(1)
        bad = ~np.isfinite(fv)
        col = plt.get_cmap(cmap)(norm(np.clip(np.where(bad, norm.vmin, fv), norm.vmin, norm.vmax)))
        col[bad] = to_rgba(GREY)
    else:
        col = face_rgb.copy()
    col[:, :3] *= (0.6 + 0.4 * np.abs(n @ VIEW_DIR))[:, None]
    order = np.argsort(depth[F].mean(1))
    ax.add_collection(PolyCollection(np.stack([u[F], v[F]], -1)[order], facecolors=col[order], edgecolors=col[order],
                                     linewidths=0.15, rasterized=True))
    ax.set_xlim(u.min() - 2, u.max() + 2)
    ax.set_ylim(v.min() - 2, v.max() + 2)
    ax.set_aspect("equal")
    ax.axis("off")


def fig4():
    z = np.load(IN / "atrium_fields.npz")
    marks = []

    def tag(ax, letter, *_):
        marks.append((ax, letter))

    S = load("atrium.json")
    P, F, scar = z["P"], z["F"], z["scar"].astype(bool)
    act_t = np.where(np.isfinite(z["act_true"]), z["act_true"], np.nan)
    act_h = np.where(np.isfinite(z["act_heal"]), z["act_heal"], np.nan)
    fig = plt.figure(figsize=(7.0, 6.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.82], hspace=0.62, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    rgb = np.tile(to_rgba("#b9b8b3"), (len(F), 1))
    rgb[scar] = to_rgba(ORANGE)
    surface(ax, P, F, None, face_rgb=rgb)
    pace = int(z["pace"])
    for pt_, mk, col, lab in ((P[pace], "o", BLUE, "pacing site"), (z["probe_scar"], "*", INK, "electrode at scar"),
                              (z["probe_rem"], "D", "white", "remote electrode")):
        ax.plot(-pt_[0], pt_[2], mk, ms=7 if mk == "*" else 4.5, mfc=col, mec=INK, mew=0.6, ls="", label=lab)
    u0, v0 = (-P[:, 0]).min(), P[:, 2].min()
    ax.plot([u0, u0 + 10], [v0, v0], color=INK, lw=1.5)
    ax.text(u0 + 5, v0 + 2, "10 mm", ha="center", fontsize=6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=6, ncol=2, handletextpad=0.2,
              columnspacing=0.6)
    ax.set_title("Left atrium; scar in orange")
    tag(ax, "A", -0.06)
    norm = Normalize(0, float(np.nanmax(act_h)))
    for j, (a, t, letter) in enumerate(((act_t, "Simulated activation map,\nreference (scar)", "B"),
                                        (act_h, "Simulated activation map,\nalternative (healthy D)", "C"))):
        ax = fig.add_subplot(gs[0, 1 + j])
        surface(ax, P, F, a, norm, "viridis")
        ax.set_title(t)
        tag(ax, letter, -0.06)
        if j == 0:
            first = ax
        else:
            fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=[first, ax], orientation="horizontal",
                         fraction=0.055, pad=0.03, label="activation time (normalised units); grey = never activates")
    res = [z[k] for k in ("r_clean", "r_naive", "r_forge")]
    allv = np.concatenate(res)
    rn = LogNorm(np.percentile(allv, 2), np.percentile(allv, 99.8))
    K, axes = S["residual"]["K_own"], []
    for j, (t, kk, letter) in enumerate((("Reference field,\ntrue D", "clean", "D"),
                                         ("Alternative field,\nfixed conductivity", "naive", "E"),
                                         ("Alternative field,\nadjusted conductivity", "forgery", "F"))):
        ax = fig.add_subplot(gs[1, j])
        surface(ax, P, F, res[j], rn, "magma")
        ax.set_title(t)
        ax.text(0.0, -0.02, f"$K_{{own}}$ = {K[kk]:.3g}", transform=ax.transAxes, fontsize=7,
                bbox=dict(fc="white", ec=INK2, pad=2))
        tag(ax, letter, -0.06)
        axes.append(ax)
    fig.colorbar(ScalarMappable(norm=rn, cmap="magma"), ax=axes, orientation="horizontal", fraction=0.055, pad=0.09,
                 label="solver-level squared residual (normalised units, log scale)")
    ts = z["ts"]
    for j, (pre, key, t, letter) in enumerate((("egm_scar", "scar", "Simulated electrogram,\n1 mm above scar", "G"),
                                               ("egm_rem", "remote", "Simulated electrogram,\nremote site", "H"))):
        ax = fig.add_subplot(gs[2, j])
        grid(ax)
        ax.plot(ts, z[pre + "_true"], color=INK, label="reference")
        ax.plot(ts, z[pre + "_forged"], color=BLUE, ls=(0, (4, 1.5)), label="alternative")
        ax.set_xlim(0, 35)
        ax.set_xlabel("time (normalised units)")
        ax.set_ylabel(r"$\phi_e$ (normalised units)")
        ax.set_title(t)
        ax.text(0.97, 0.05, f"r = {S['egm'][key]['pearson_r']:.2f}", transform=ax.transAxes, ha="right", fontsize=7)
        if j == 0:
            ax.set_ylim(top=1.45)
            ax.legend(frameon=False, loc="upper right", fontsize=6.3)
        tag(ax, letter, -0.3)
    ax = fig.add_subplot(gs[2, 2])
    grid(ax)
    bs, sw = z["bs"], z["sweep"]
    ax.plot(bs, sw / sw[0], "o-", color=INK, ms=2.5)
    ax.set_yscale("log")
    ax.set_xlabel("reported scar b")
    ax.set_ylabel("scar residual / value at D*")
    ax.set_title("Conductivity sweep,\nalternative field")
    tag(ax, "I", -0.3)
    for ax_, letter_ in marks:
        p = ax_.get_position(original=True)
        fig.text(p.x0 - 0.035, p.y1 + 0.028, letter_, fontsize=10, fontweight="bold")
    save(fig, "Fig4_atrium")


# ------------------------------------------------------------------ Fig. 5 (main)
NETS = (("mlp", "MLP", BLUE, "o"), ("chebykan", "ChebyKAN", ORANGE, "s"), ("bspline_kan", "B-spline KAN", AQUA, "^"))


def fig5():
    solver, twins = load("slow_solver_all_b.json"), load("slow_twins.json")["twins"]
    skey = {float(k): k for k in solver}
    bs = sorted(b for b in skey if b >= 0.01)
    b_true = min(skey)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    fig.subplots_adjust(wspace=0.42, bottom=0.25)
    X0 = -0.16
    for ax, key, title, ylab, letter in zip(
            axes, ("K_own", "remote_rms_pct", "amp"),
            ("Physics residual", "Remote recordings", "Lesion electrogram"),
            (r"$K_{own}$ (scar / surrounding residual)", "remote activation difference\n(% of healthy total time)",
             r"amplitude score $|\ln$ ratio$|$"), "ABC"):
        grid(ax)
        ax.plot(bs, [solver[skey[b]][key] for b in bs], "-", color=INK, marker="_", ms=6, label="solver")
        ax.plot([X0], [solver[skey[b_true]][key]], marker="*", color=INK, ms=8, ls="")
        for i, (net, lab, col, mk) in enumerate(NETS):
            tw = {float(k): v[key] for k, v in twins[net].items()}
            for b, s in tw.items():
                x = (X0 if b < 0.01 else b) + (i - 1) * 0.028
                m = s["mean"]
                ax.errorbar(x, m, yerr=[[m - s["ci_low"]], [s["ci_high"] - m]], fmt=mk, ms=3.6, color=col,
                            mec=INK, mew=0.35, elinewidth=0.8, capsize=0,
                            label=f"{lab} twins" if b == 1.0 else None)
        ax.axvline(-0.08, color=INK2, lw=0.6, ls=":")
        ax.set_xticks([X0, 0.2, 0.4, 0.6, 0.8, 1.0], ["true\nscar", "0.2", "0.4", "0.6", "0.8", "1.0"])
        ax.set_xlim(-0.24, 1.06)
        ax.set_xlabel("conductivity in the scar, b")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        tag(ax, letter, -0.24)
    axes[0].set_yscale("log")
    axes[0].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[0].minorticks_off()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False)
    save(fig, "Fig5_main_residual_remote_lesion")


# ------------------------------------------------------------------ Fig. 6
RULES = (("designed", "designed sites", BLUE, "o", "-"), ("designed_near", "designed, within 5 mm", ORANGE, "s", "-"),
         ("random_near", "random, within 5 mm (median)", AQUA, "^", "-"),
         ("random_any", "random, anywhere (median)", INK2, "D", "--"))


def fig6(ver="v1", name="Fig6_probe_budget", title=None):
    # Fix 1: Version 1 (primary) is the main figure; Version 2 (exploratory) goes to the supplement with its label.
    d = load(f"probe_{ver}.json")
    act = [e for e in d["activation"] if float(e["pos_mm"]) == 0]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True, sharey=True)
    for ax, e, letter in zip(axes.ravel(), act, "ABCD"):
        grid(ax)
        for key, lab, col, mk, ls in RULES:
            if key not in e["rules"]:
                continue
            r = e["rules"][key]
            if "worst_test_power_at" in r:
                pts = sorted((int(k), v) for k, v in r["worst_test_power_at"].items())
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ms=3, ls=ls, label=lab)
            else:
                pts = sorted((int(k), v) for k, v in r["worst_test_power_p10_p50_p90_at"].items())
                m = [p[0] for p in pts]
                ax.plot(m, [p[1][1] for p in pts], color=col, marker=mk, ms=3, ls=ls, label=lab)
                ax.fill_between(m, [p[1][0] for p in pts], [p[1][2] for p in pts], color=col, alpha=0.13, lw=0)
        ax.axhline(0.95, color=INK, lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
        ax.set_ylim(0, 1.03)
        ax.set_title(f"timing error {100 * e['sigma_frac']:g}% of total time ({e['sigma_ms']:.1f} ms)")
        tag(ax, letter, -0.12, 1.02)
    for ax in axes[1]:
        ax.set_xlabel("number of probes")
    for ax in axes[:, 0]:
        ax.set_ylabel("worst-case detection power")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    if title:
        fig.suptitle(title, y=1.02, fontsize=8)
    save(fig, name)


# ------------------------------------------------------------------ Fig. 7
def fig7():
    rows = sorted(load("atria10.json"), key=lambda r: r["remote_rms_ms_b04"])
    fam = load("slow_family.json")
    la_ms = [r for r in fam["family"] if r["b"] == 0.4][0]["remote_AT_rms_pct_of_healthy_total"] / 100 \
        * fam["t_full_healthy"] * MS_PER_UNIT
    y = np.arange(len(rows))
    labels = [f"P{i + 1:02d}" + ("" if load("atria_loader.json")["cases"][r["case"]]["loops_match_atlas"] else " †") for i, r in enumerate(rows)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    grid(a)
    grid(b)
    for i, r in enumerate(rows):
        a.plot([r["inactive_scar_b04"], r["inactive_scar_true"]], [i, i], color=GRID, lw=2, zorder=1)
    a.plot([r["inactive_scar_true"] for r in rows], y, "o", color=INK, ms=5, label="reference (scar)")
    a.plot([r["inactive_scar_b04"] for r in rows], y, "o", mfc="white", mec=BLUE, ms=5, mew=1.3,
           label="alternative, b = 0.4")
    a.set_xlabel("inactive scar nodes (simulated)")
    a.set_yticks(y, labels)
    a.set_ylabel("atrium (\u2020 not all five openings cut)")
    fig.suptitle("Ten patient anatomies, simulated, with a transferred (not patient-specific) scar", fontsize=8, y=1.0)
    a.set_title("Block is removed in all ten")
    a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.33), ncol=1)
    tag(a, "A", -0.14)
    b.plot([r["remote_rms_ms_b04"] for r in rows], y, "o", color=BLUE, ms=5, label="alternative, b = 0.4")
    b.plot([r["remote_rms_ms_b1"] for r in rows], y, "s", color=ORANGE, ms=4.5, label="alternative, b = 1.0")
    b.axvline(la_ms, color=INK, lw=0.8, ls=":", label=f"FiberNet atrium, b = 0.4 ({la_ms:.2f} ms)")
    b.set_xlim(left=0)
    b.set_xlabel("remote activation difference (ms, RMS)")
    b.set_title("Change seen away from the scar")
    b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.4), ncol=1)
    tag(b, "B", -0.04)
    save(fig, "Fig7_ten_atria")


# ------------------------------------------------------------------ tables
def write_table(name, caption, head, rows):
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%")  # noqa: E731
    md = [f"**{caption}**", "", "| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n")
    tex = ["% " + caption, r"\begin{tabular}{l" + "r" * (len(head) - 1) + "}", r"\hline",
           " & ".join(map(esc, head)) + r" \\", r"\hline"]
    tex += [" & ".join(map(esc, r)) + r" \\" for r in rows] + [r"\hline", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(tex) + "\n")
    print("TABLE", name)
    print("\n".join(md), flush=True)


def ci(s, d=2):
    return f"{s['mean']:.{d}f} [{s['lo']:.{d}f}, {s['hi']:.{d}f}]"


def table1():
    t, bd, inv, A = load("table1.json"), load("boundary.json"), load("inverse.json"), load("atrium.json")
    kinds = ("reference", "fixed", "adjusted")
    rows = [[lab] + [ci(t[f"{k}_{s}"]) for s in kinds]
            for lab, k in (("K_own", "K_own"), ("K_cal", "K_cal"), ("Scan score", "scan_score"))]
    write_table("Table1a_planar", f"Planar tissue, {t['n_seeds']} seeds, mean [95% interval]",
                ["Quantity", "Reference", "Alternative, fixed", "Alternative, adjusted"], rows)
    bnd, s35, fk = bd["boundary"], load("section35.json"), load("fk.json")
    fam = {str(r["b"]): r for r in fk["family"]}
    other = [["Reference twin, V: MAE; RMSE; R\u00b2 (V / W)",
              f"{t['reference_MAE_V']['mean']:.4f}; {t['reference_RMSE_V']['mean']:.4f}; {t['reference_R2_V']['mean']:.4f} / {t['reference_R2_W']['mean']:.3f}"],
             ["Presented field shows no block", t["presented_field_shows_no_block"]],
             ["Q_drop, whole domain", ci(t["Q_drop_whole"])], ["Q_drop, patch", ci(t["Q_drop_patch"])],
             ["Q_gauge", ci(t["Q_gauge"])], ["Adjusted conductivity", f"{t['best_claimed_D']['mean']:.3f}"],
             ["Inactive cells at T = 60 (share of the patch)", f"{[r['inactive'] for r in bd['inactive_vs_T'] if r['T'] == 60][0]:,} "
              f"({100 * [r['inactive_share_of_patch'] for r in bd['inactive_vs_T'] if r['T'] == 60][0]:.0f}%)"],
             ["95% of the block remains up to (conductivity in the patch)", f"{bnd['D_c_q0.95']:.2e}"],
             ["Every cell activates from", f"{bnd['D_all_activate']:.2e}"],
             ["Section 3.5 residual reduction", f"{s35['collapse']:.0f}-fold, at conductivity {s35['D_opt']:g}"],
             ["Fenton\u2013Karma blocked cells", f"{fk['true']['inactive_patch_cells']:,}"],
             ["Fenton\u2013Karma remote difference, b = 0.2 / healthy (b = 1.0)",
              f"{fam['0.2']['remote_AT_rms_pct_of_total']:.3f}% / {fam['1.0']['remote_AT_rms_pct_of_total']:.2f}%"]]
    for k, lab in (("n_seeds", "seeds"), ("true_iou_mean", "scar overlap (IoU), true field"),
                   ("alternative_iou_mean", "scar overlap (IoU), alternative field"),
                   ("true_d_relative_error_mean", "relative L2 error of conductivity map (d_relative_error), true field"),
                   ("alternative_d_relative_error_mean", "relative L2 error of conductivity map (d_relative_error), alternative field")):
        other.append([f"Inverse solver: {lab}", str(inv[k]) if k == "n_seeds" else f"{inv[k]:.3f}"])
    write_table("Table1b_planar", "Planar tissue, other values", ["Quantity", "Value"], other)
    write_table("S0_inverse_other_metric", "Inverse solver, supplementary error metric (mean |D_pred - D_true| / healthy D; not the main metric)",
                ["Quantity", "Value"], [["true field", f"{inv['true_D_rel_err_mean']:.3f}"], ["alternative field", f"{inv['alternative_D_rel_err_mean']:.3f}"]])
    R, AC, E = A["residual"], A["activation"], A["egm"]["scar"]
    write_table("Table1c_atrium", "Left atrium, tensor B, solver level", ["Quantity", "Value"], [
        ["Pearson r of activation time with the dataset", f"{AC['pearson_AT_forged_vs_dataset_eikonal']:.3f}"],
        ["Total activation, scar / healthy", f"{AC['total_activation_time_true']:.2f} / {AC['total_activation_time_forged']:.2f}"],
        ["Inactive scar nodes, scar / healthy", f"{AC['blocked_nodes_true']} / {AC['blocked_nodes_forged']}"],
        ["K_own, reference / fixed / adjusted", " / ".join(f"{R['K_own'][k]:.3g}" for k in ("clean", "naive", "forgery"))],
        ["K_cal, fixed / adjusted", f"{R['K_cal']['naive']:.3g} / {R['K_cal']['forgery']:.3g}"],
        ["Q_drop (scar) / Q_gauge", f"{R['Q_drop_inpatch']:.0f} / {R['Q_gauge']:.0f}"],
        ["Scar electrogram: r", f"{E['pearson_r']:.2f}"],
        ["Scar electrogram: peak-to-peak, alternative / reference", f"{E['ptp_forged'] / E['ptp_true']:.2f}"]])


def table2():
    for ver, status in (("v1", "primary"), ("v2", "exploratory")):
        d = load(f"probe_{ver}.json")
        m = lambda r: ">300" if r.get("m_test") is None else str(r["m_test"])  # noqa: E731
        rows = [[f"{100 * e['sigma_frac']:g}% ({e['sigma_ms']:.1f} ms)", f"{e['pos_mm']:g}"] +
                [m(e["rules"][k]) if k in e["rules"] else "-" for k, *_ in RULES] for e in d["activation"]]
        write_table(f"Table2_probe_budget_{ver}",
                    f"Activation-time probes for 95% worst-case power at 5% false alarm (version {ver[1]}, {status})",
                    ["Timing error", "Position error (mm)"] + [r[1] for r in RULES], rows)
        write_table(f"Table2_lesion_probes_{ver}", f"Lesion electrogram probes (version {ver[1]}, {status})",
                    ["Noise", "Features", "Probes"],
                    [[e["sigma"], e["features"], ">60" if e.get("m_test") is None else str(e["m_test"])] for e in d["lesion"]])  # 60 lesion sites exist


def fig6_exploratory():
    fig6("v2", "FigS_probe_budget_exploratory",
         "Exploratory placement, designed after Version 1's result was known (all held-out b inside the design range)")


def supplement():
    g = load("geometries.json")
    mi = lambda r, k, d=2: "-" if k not in r.get("metrics", {}) else (  # noqa: E731
        f"{r['metrics'][k]['mean']:.{d}f}" + (f" [{r['metrics'][k]['lo']:.{d}f}, {r['metrics'][k]['hi']:.{d}f}]" if "lo" in r["metrics"][k] else ""))
    write_table("S1_geometries", "Patch geometries (corrected equation). Block = cells inside the patch inactive at T = 60; the old T = 15 label is shown "
                "as its own column. Four paper geometries: 8 twin seeds, mean [95% interval]; other candidates: seed 0 only, no interval.",
                ["Geometry", "radius", "centre x", "block at T = 60", "old T = 15 label", "inactive in patch, T = 60", "seeds",
                 "K_own reference", "K_own fixed", "K_own adjusted", "Q_drop (whole)", "Q_gauge", "diagnosis flipped"],
                [[r["tag"], r["radius"], r["centre_x"], r["status"], r["t15_label"], r["inactive_in_patch_T60"], r.get("n_seeds", "-"),
                  mi(r, "K_own_reference"), mi(r, "K_own_fixed"), mi(r, "K_own_adjusted"), mi(r, "Q_drop_whole", 1), mi(r, "Q_gauge", 1),
                  (f"{r['diagnosis_flipped_n']} of {r['n_seeds']}" if r.get("n_seeds") else "-")] for r in g])
    write_table("S1b_geometries_Kcal", "K_cal for the four paper geometries (8 seeds)",
                ["Geometry", "K_cal fixed", "K_cal adjusted"],
                [[r["tag"], mi(r, "K_cal_fixed"), mi(r, "K_cal_adjusted")] for r in g if r.get("n_seeds") == 8])
    fk = load("fk.json")
    write_table("S2_fenton_karma", f"{fk['model']}: reference inactive patch cells {fk['true']['inactive_patch_cells']}",
                ["b", "inactive patch cells", "remote difference (% of true total)"],
                [[r["b"], r["inactive_patch_cells"], f"{r['remote_AT_rms_pct_of_total']:.3f}"] for r in fk["family"]])
    for name, fn, cap in (("S3_noise", "noise.json", "Electrogram noise and model mismatch (atrium, 2026-11-04); egm, res = training weight on electrograms, physics residual"),
                          ("S4_mismatch", "mismatch.json", "Conductivity mismatch with the scale-free statistic; egm, res = training weight on electrograms, physics residual")):
        d = load(fn)
        rows = []
        for c in d["conditions"].values():
            rows.append([c.get("sigma", d.get("sigma")), c["m"], f"{c['honest_alarms']}/10",
                         "; ".join(f"{k}: {v['detected_fraction']:.2f}/{v['still_forged_fraction']:.2f}"
                                   for k, v in c["per_attack"].items()), "yes" if c["pass"] else "no"])
        write_table(name, cap, ["electrogram noise", "patient / nominal conductivity", "false alarms, honest twins",
                                "detected / block removed, per attack", "pass"], rows)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    failed = []
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6, fig6_exploratory, fig7, table1, table2, supplement):
        try:
            fn()
        except Exception as e:  # report every problem in one run
            import traceback
            traceback.print_exc()
            failed.append(fn.__name__)
    print("FIGURES DONE; failed:", failed)
