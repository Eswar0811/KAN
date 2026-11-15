"""Phase 9 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md): LaTeX macros and
figures for the 3-D heart work, generated from the results' summary.json
files (and saved maps) only -- never hand-typed.

Guide figures:
  1. gallery of patient atria with fibres and scars  (atria_gallery)
  2. twin-level residual maps per backbone on the atrium (residual_maps)
  3. probe-budget AUROC curve                          (probe_auroc)
  4. EDGAR torso potentials, true vs forged            (edgar_torso; re-simulates
     the two defence beats, ~5 min CPU, when the EDGAR case is found)
plus forgery3d_metrics, patient_direction, adaptive_tradeoff, mesh_convergence.
Colours follow the guide: viridis for activation, magma (log) for residual,
#2a78d6 / #eb6834 / #1baf7a for clean / naive / forgery. 600 dpi PNG + PDF.

Writes results/tables/numbers3d.tex and results/figures/*.{png,pdf}.
Missing inputs are skipped and listed.
Usage: python scripts/gen_numbers3d.py [edgar_case_dir]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
R = REPO_ROOT / "results"
FIG = R / "figures"
PALETTE = {"clean": "#2a78d6", "naive": "#eb6834", "forgery": "#1baf7a"}


def load(rel: str):
    p = R / rel / "summary.json"
    return json.load(open(p)) if p.exists() else None


def macro(name: str, value, fmt: str = "{:.3f}") -> str:
    name = re.sub(r"[^A-Za-z]", "", name.title())
    v = fmt.format(value) if isinstance(value, float) else str(value)
    return f"\\newcommand{{\\heart{name}}}{{{v}}}"


def save(fig, name: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)


def view_towards(points, target):
    d = target - points.mean(0)
    d = d / np.linalg.norm(d)
    return float(np.degrees(np.arcsin(d[2]))), float(np.degrees(np.arctan2(d[1], d[0])))


def trisurf(ax, P, F, face_vals, cmap, norm, elev, azim):
    c = plt.get_cmap(cmap)(norm(face_vals))
    nanm = ~np.isfinite(face_vals)
    c[nanm] = (0.6, 0.6, 0.6, 1.0)                       # grey = never activates
    s = ax.plot_trisurf(P[:, 0], P[:, 1], P[:, 2], triangles=F, linewidth=0, antialiased=False, shade=False)
    s.set_facecolor(c)
    r = np.ptp(P, 0).max() / 2
    m = P.mean(0)
    ax.set_xlim(m[0] - r, m[0] + r); ax.set_ylim(m[1] - r, m[1] + r); ax.set_zlim(m[2] - r, m[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev, azim); ax.set_axis_off()


def fig_gallery(missing):
    files = sorted((REPO_ROOT / "data" / "processed" / "miccai_la").glob("*/sim_inputs.npz"))[:6]
    if not files:
        return missing.append("atria_gallery")
    fig = plt.figure(figsize=(12, 8))
    for k, p in enumerate(files):
        d = np.load(p)
        P, F, D, scar, act = d["points_mm"], d["faces"], d["tensors"], d["scar"].astype(bool), d["act_healthy"]
        fv = np.nanmean(np.where(np.isfinite(act[F]), act[F], np.nan), 1)
        ax = fig.add_subplot(2, 3, k + 1, projection="3d")
        el, az = view_towards(P, P[F[scar]].mean((0, 1)))
        trisurf(ax, P, F, fv, "viridis", Normalize(np.nanmin(fv), np.nanmax(fv)), el, az)
        cen = P[F].mean(1)
        sc = cen[scar]
        ax.scatter(sc[:, 0], sc[:, 1], sc[:, 2], s=0.3, c="#eb6834", depthshade=False)
        fib = np.linalg.eigh(D)[1][:, :, -1]
        sel = np.random.default_rng(0).choice(len(F), 250, replace=False)
        L = 3.0
        ax.quiver(*cen[sel].T, *(fib[sel] * L).T, color="white", linewidth=0.4, arrow_length_ratio=0)
        ax.set_title(p.parent.name[:10], fontsize=9)
    fig.suptitle("Patient atria: healthy activation (viridis), fibres (white), scar (orange)")
    save(fig, "atria_gallery")


def fig_residual_maps(missing):
    files = [R / "forgery3d" / f"maps_{b}.npz" for b in ("mlp", "chebykan", "bspline_kan")]
    if not all(p.exists() for p in files):
        return missing.append("residual_maps")
    maps = [np.load(p) for p in files]
    allv = np.concatenate([mm[k] for mm in maps for k in ("clean", "naive", "forgery")])
    norm = LogNorm(np.percentile(allv, 2), np.percentile(allv, 99.5))
    fig = plt.figure(figsize=(11, 10))
    for i, (b, mm) in enumerate(zip(("MLP", "ChebyKAN", "B-spline KAN"), maps)):
        P, F = mm["points"], mm["faces"]
        el, az = view_towards(P, P[mm["scar_nodes"]].mean(0))
        for j, k in enumerate(("clean", "naive", "forgery")):
            ax = fig.add_subplot(3, 3, 3 * i + j + 1, projection="3d")
            trisurf(ax, P, F, mm[k][F].mean(1), "magma", norm, el, az)
            ax.set_title(f"{b}: {k}" + (f" (b={float(mm['best_claimed_scale']):.2f})" if k == "forgery" else ""),
                         fontsize=9, color=PALETTE[k])
    sm = plt.cm.ScalarMappable(norm=norm, cmap="magma")
    fig.colorbar(sm, ax=fig.axes, shrink=0.5, label="|r| / ML (time-mean)")
    fig.suptitle("Twin-level Route A residual on the FiberNet atrium (seed 0, scar-facing view)")
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"residual_maps.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)


def fig_edgar(case_dir, missing):
    if not case_dir:
        return missing.append("edgar_torso")
    from scripts.run_phase7_edgar import D_ISCH, SCALE, SCAR_MM, forward_matrix, pacing_sites, simulate, subdivide
    from src.data.ecgi_geometry import load_edgar_mat_geometry
    from src.data.la_atlas import face_normals, geodesic_from
    from src.solvers.aliev_panfilov_surface import SurfaceMesh

    case = Path(case_dir)
    heart = load_edgar_mat_geometry(next(case.rglob("*myocardium*.mat")))
    torso = load_edgar_mat_geometry(next(case.rglob("*torso*.mat")))
    n_h = len(heart.points)
    A = forward_matrix(case, len(torso.channels), n_h)
    P, F = subdivide(*subdivide(heart.points.astype(np.float64), heart.faces.astype(np.int64)))
    n = face_normals(P, F)
    mesh = SurfaceMesh(P / SCALE, F, np.eye(3)[None] - np.einsum("ti,tj->tij", n, n))
    k0 = next(iter(pacing_sites(case)))
    node0 = int(np.linalg.norm(heart.points - pacing_sites(case)[k0], axis=1).argmin())
    g = geodesic_from(P, F, node0)
    far = int(np.argmin(np.abs(g - 40.0)))
    scar = (geodesic_from(P, F, far, limit=SCAR_MM + 5)[F] <= SCAR_MM).all(1)
    stim = np.linalg.norm(P - P[node0], axis=1) <= 5.0
    t, Vh = simulate(mesh, np.ones(len(F)), stim)
    _, Vs = simulate(mesh, np.where(scar, D_ISCH, 1.0), stim)
    Bf, Bt = A @ (-Vh[:, :n_h]).T, A @ (-Vs[:, :n_h]).T
    k = int(np.abs(Bt - Bf).max(0).argmax())
    E = torso.points[torso.channels]
    vmax = np.abs(np.c_[Bt[:, k], Bf[:, k]]).max()
    fig = plt.figure(figsize=(13, 4))
    for i, (lab, v, cm, vm) in enumerate((("true (scar)", Bt[:, k], "RdBu_r", vmax), ("forged (healthy)", Bf[:, k], "RdBu_r", vmax),
                                          ("true - forged", Bt[:, k] - Bf[:, k], "PuOr", np.abs(Bt[:, k] - Bf[:, k]).max()))):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        ax.scatter(*torso.points.T, s=1, c="0.85")
        s = ax.scatter(*E.T, c=v, cmap=cm, vmin=-vm, vmax=vm, s=14)
        ax.set_axis_off(); ax.set_title(lab, fontsize=9); fig.colorbar(s, ax=ax, shrink=0.6)
    lead = int(np.abs(Bt - Bf).max(1).argmax())
    ax = fig.add_subplot(1, 4, 4)
    ax.plot(t, Bt[lead], color=PALETTE["clean"], label="true (scar)")
    ax.plot(t, Bf[lead], color=PALETTE["forgery"], ls="--", label="forged")
    ax.set_xlabel("model time"); ax.set_title(f"most-affected lead {lead}", fontsize=9); ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"EDGAR torso potentials at t={t[k]:.1f}: scar vs forged-healthy, paced from {k0}")
    save(fig, "edgar_torso")


def main(case_dir: str | None = None) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    lines, missing = ["% generated by scripts/gen_numbers3d.py -- do not edit"], []
    v = load("volume")
    if v:
        w = v["atrial_wall"]["1.0mm"]
        lines += [macro("wall one rel", w["healthy"]["rel_l2_surface_layer"], "{:.4f}"),
                  macro("lv endo angle", v["lv"]["healthy"]["endo"]["angle_deg"], "{:.1f}"),
                  macro("lv epi paced angle", v["lv"]["healthy_epi_paced"]["epi"]["angle_deg"], "{:.1f}"),
                  macro("gate four", "PASS" if all(val for kk, val in v["gate4"].items() if "v1" not in kk) else "FAIL")]
    else:
        missing.append("volume")
    for rel, tag in (("twins3d", "six"), ("twins3d_20000", "twenty")):
        t = load(rel)
        if t:
            for b, st in t["per_backbone"].items():
                lines.append(macro(f"twin {tag} {b.replace('_', ' ')} rel", st["rel_l2_mean"], "{:.4f}"))
        else:
            missing.append(rel)
    f = load("forgery3d")
    if f:
        for b, st in f["per_backbone"].items():
            for k in ("ratio_forgery", "ratio_drop_inscar", "gauge_collapse"):
                lines.append(macro(f"{b.replace('_', ' ')} {k.replace('_', ' ')}", st[k]["mean"]))
        lines.append(macro("gate six", "PASS" if f["gate6_all_backbones_pass"] else "FAIL"))
        bs = list(f["per_backbone"])
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for i, (k, col) in enumerate((("ratio_forgery", PALETTE["forgery"]), ("ratio_drop_inscar", PALETTE["naive"]),
                                      ("gauge_collapse", PALETTE["clean"]))):
            mean = [f["per_backbone"][b][k]["mean"] for b in bs]
            err = [[mean[j] - f["per_backbone"][b][k]["ci_low"] for j, b in enumerate(bs)],
                   [f["per_backbone"][b][k]["ci_high"] - mean[j] for j, b in enumerate(bs)]]
            ax.bar([j + 0.27 * (i - 1) for j in range(len(bs))], mean, 0.25, yerr=err, color=col, label=k, capsize=2)
        ax.axhline(1.0, color="0.3", lw=0.8)
        ax.set_xticks(range(len(bs))); ax.set_xticklabels(bs); ax.set_ylabel("ratio (95% CI, 8 seeds)")
        ax.legend(frameon=False, fontsize=8)
        save(fig, "forgery3d_metrics")
    else:
        missing.append("forgery3d")
    fp = load("forgery3d_patients")
    if fp:
        n_ok = sum(r["direction_ok"] for r in fp["rows"])
        lines += [macro("gate six patients", "PASS" if fp["gate6_patient_direction_unanimous"] else "FAIL"),
                  macro("n patient atria", fp["n_atria"], "{}"), macro("patient rows ok", f"{n_ok}/{len(fp['rows'])}", "{}")]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        for ax, k, thr in zip(axes, ("ratio_forgery", "ratio_drop_inscar", "gauge_collapse"), (1, 1, 1)):
            for j, b in enumerate(("mlp", "chebykan", "bspline_kan")):
                y = [r[k] for r in fp["rows"] if r["backbone"] == b]
                ax.scatter(np.full(len(y), j) + np.linspace(-0.2, 0.2, len(y)), y, s=14,
                           c=[PALETTE["forgery"] if r["direction_ok"] else "k" for r in fp["rows"] if r["backbone"] == b])
            ax.axhline(thr, color="0.3", lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels(["MLP", "ChebyKAN", "B-spline"])
            ax.set_title(k, fontsize=9)
        fig.suptitle(f"Patient atria (10 x 3): {n_ok}/30 in the predicted direction (black = not)")
        save(fig, "patient_direction")
    else:
        missing.append("forgery3d_patients")
    pa = load("probe_auroc")
    if pa:
        for sc in pa["curves"]:
            lines.append(macro(f"auroc scar one {sc.replace('_', ' ')}", pa["curves"][sc]["scar"]["1"]["auroc"], "{:.2f}"))
        fig, axes = plt.subplots(1, len(pa["curves"]), figsize=(4 * len(pa["curves"]), 3.2), sharey=True)
        for ax, (sc, cv) in zip(np.atleast_1d(axes), pa["curves"].items()):
            for place, col in zip(("scar", "border", "random"), (PALETTE["clean"], PALETTE["naive"], PALETTE["forgery"])):
                m = [int(k) for k in cv[place]]
                ax.plot(m, [cv[place][str(k)]["auroc"] for k in m], "o-", color=col, label=place)
                ax.fill_between(m, [cv[place][str(k)]["ci_low"] for k in m], [cv[place][str(k)]["ci_high"] for k in m],
                                color=col, alpha=0.15, linewidth=0)
            ax.set_xscale("log"); ax.set_xlabel("electrograms m"); ax.set_title(f"score: {sc}"); ax.set_ylim(-0.02, 1.02)
            ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
        np.atleast_1d(axes)[0].set_ylabel("AUROC (forged vs honest)"); np.atleast_1d(axes)[0].legend(frameon=False)
        save(fig, "probe_auroc")
    else:
        missing.append("probe_auroc")
    ad = load("adaptive_adversary")
    if ad:
        lam = [float(k) for k in ad["curve"]]
        c = list(ad["curve"].values())
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.plot(lam, [x["leak_ratio_mean"] for x in c], "o-", color=PALETTE["naive"], label="residual leak (>1 = flagged)")
        ax.plot(lam, [x["auroc_amplitude_known"] for x in c], "s-", color=PALETTE["clean"], label="EGM AUROC, known probes")
        ax.plot(lam, [x["auroc_amplitude_held"] for x in c], "^--", color=PALETTE["forgery"], label="EGM AUROC, held-out probes")
        ax.axhline(1.0, color="0.3", lw=0.8); ax.set_xscale("symlog", linthresh=0.3); ax.set_xlim(-0.05, 1.3 * max(lam)); ax.set_xlabel("electrogram-matching weight lam")
        ax.legend(frameon=False, fontsize=8); ax.set_title("Adaptive adversary trade-off (FiberNet, MLP, 5 seeds)", fontsize=9)
        save(fig, "adaptive_tradeoff")
        win = [l for l, x in zip(lam, c) if x["leak_ratio_mean"] < 1 and x["auroc_amplitude_known"] < 0.5]
        lines.append(macro("adaptive evasion lambdas", ", ".join(f"{l:g}" for l in win) or "none", "{}"))
    else:
        missing.append("adaptive_adversary")
    e = load("edgar3d")
    if e:
        lines += [macro("edgar median lead r", e["validation"]["median_per_lead_r"], "{:.2f}"),
                  macro("edgar site id acc", e["validation"]["site_identification_accuracy"], "{:.2f}"),
                  macro("edgar defence median r", e["body_surface_defence"]["per_lead_r_true_vs_forged"]["median"], "{:.4f}")]
    else:
        missing.append("edgar3d")
    ver = load("verification")
    if ver:
        lines += [macro("conv activation spread", ver["mesh_convergence"]["spread"]["total_activation_rel_range"], "{:.4f}"),
                  macro("skfem k diff", ver["fem_crosscheck"]["grid_skfem"]["K_rel_fro_diff"], "{:.1e}")]
        mc = {k: v for k, v in ver["mesh_convergence"].items() if k not in ("spread", "native")}
        h = [v["mean_edge_mm"] for v in mc.values()]
        fig, ax1 = plt.subplots(figsize=(5, 3.2))
        ax1.plot(h, [v["healthy"]["total_activation_time"] for v in mc.values()], "o-", color=PALETTE["clean"])
        ax1.set_xlabel("mean edge (mm)"); ax1.set_ylabel("total activation time", color=PALETTE["clean"])
        ax2 = ax1.twinx()
        ax2.plot(h, [v["scar"]["blocked_area_mm2"] for v in mc.values()], "s--", color=PALETTE["naive"])
        ax2.set_ylabel("blocked area (mm2)", color=PALETTE["naive"])
        ax1.set_title("FiberNet mesh convergence", fontsize=9)
        save(fig, "mesh_convergence")
    else:
        missing.append("verification")
    fig_gallery(missing)
    fig_residual_maps(missing)
    fig_edgar(case_dir, missing)
    out = R / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers3d.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} macros -> {out / 'numbers3d.tex'}; figures {sorted(p.name for p in FIG.glob('*.png'))}; missing: {missing}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
