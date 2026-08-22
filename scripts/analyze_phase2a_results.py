"""Phase 2A, Tasks 3+5+9: comprehensive statistical analysis across all
pilot experiments (AP sweep, FK sweep, E3 intrinsic decomposition).

Task 3: per-basis alpha, bootstrap 95% CI, R^2, sample count, finite-ell_c
count -- for every experiment that has completed (skips incomplete ones,
loudly, rather than analyzing partial data as if it were final).

Task 5: local-vs-global negative control. The point-estimate comparison
(is alpha_local > alpha_global?) is necessary but not sufficient --
this also checks whether the *bootstrap distributions* are actually
separable (e.g. do all local-basis CIs sit strictly above all global-basis
CIs, or is there overlap that would make "locality controls the exponent"
statistically indistinguishable from noise at this sample size?).

Task 9: five publication figures (PDF + PNG):
  Figure 1: scaling curves (ell_c vs G, both PDEs)
  Figure 2: bootstrap CI forest plot
  Figure 3: local vs global comparison (the headline)
  Figure 4: finite-ell_c success rate by basis x G
  Figure 5: residual (R^2) vs fitted exponent

Usage:
    python scripts/analyze_phase2a_results.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.generic_kan_layer import BASIS_REGISTRY

BASES = ["bspline", "gaussian_bump", "chebyshev", "poly"]
G_VALUES = [3, 5, 8, 12, 20, 32]

EXPERIMENTS = {
    "AP": REPO_ROOT / "results" / "basis_family_sweep",
    "FK": REPO_ROOT / "results" / "basis_family_sweep_fk",
    "E3_intrinsic": REPO_ROOT / "results" / "intrinsic_scaling",
}

OUT_DIR = REPO_ROOT / "results" / "phase2a_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_experiment(name: str, root: Path) -> dict | None:
    raw_path = root / "all_runs_raw.json"
    fits_path = root / "fits.json"
    if not raw_path.exists() or not fits_path.exists():
        print(f"[{name}] NOT COMPLETE -- {raw_path.name} or {fits_path.name} missing. Skipping.")
        return None
    rows = json.loads(raw_path.read_text())
    fits = json.loads(fits_path.read_text())
    if len(rows) != len(BASES) * len(G_VALUES) * 3:
        print(f"[{name}] WARNING: {len(rows)} rows, expected {len(BASES) * len(G_VALUES) * 3} -- "
              f"analyzing anyway but flag this in the report.")
    return {"rows": rows, "fits": fits}


def negative_control_analysis(fits: dict) -> dict:
    """Task 5: is the local-vs-global distinction actually distinguishable,
    not just different point estimates?"""
    local_bases = [b for b in BASES if BASIS_REGISTRY[b]["is_local"]]
    global_bases = [b for b in BASES if not BASIS_REGISTRY[b]["is_local"]]

    local_cis = [(fits[b]["ci_low"], fits[b]["ci_high"]) for b in local_bases if b in fits and np.isfinite(fits[b].get("ci_low", np.nan))]
    global_cis = [(fits[b]["ci_low"], fits[b]["ci_high"]) for b in global_bases if b in fits and np.isfinite(fits[b].get("ci_low", np.nan))]

    if not local_cis or not global_cis:
        return {"distinguishable": None, "reason": "insufficient finite CIs on one or both sides to compare"}

    # "Separable" here means: every local CI's lower bound sits above every
    # global CI's upper bound (or vice versa) -- a strict, conservative bar.
    # Overlap in either direction means the mechanism is NOT cleanly
    # distinguishable at this sample size, and that must be stated plainly,
    # not glossed over.
    local_min_low = min(lo for lo, hi in local_cis)
    local_max_high = max(hi for lo, hi in local_cis)
    global_min_low = min(lo for lo, hi in global_cis)
    global_max_high = max(hi for lo, hi in global_cis)

    any_overlap = not (local_min_low > global_max_high or global_min_low > local_max_high)
    return {
        "distinguishable": not any_overlap,
        "local_ci_range": [local_min_low, local_max_high],
        "global_ci_range": [global_min_low, global_max_high],
        "reason": ("local and global CI ranges do not overlap" if not any_overlap
                   else "local and global CI ranges overlap -- NOT cleanly separable at this sample size"),
    }


def write_statistics_table(experiments: dict) -> str:
    lines = ["## Task 3: per-basis statistics\n", "| experiment | basis | locality | alpha | 95% CI | R^2 | n_points | n_finite_ell_c |", "|---|---|---|---|---|---|---|---|"]
    for name, data in experiments.items():
        if data is None:
            lines.append(f"| {name} | -- | -- | -- | -- | -- | -- | INCOMPLETE, not analyzed |")
            continue
        for basis in BASES:
            f = data["fits"].get(basis, {})
            n_finite = sum(1 for r in data["rows"] if r["basis"] == basis and r.get("ell_c") is not None
                           and not (isinstance(r["ell_c"], float) and np.isnan(r["ell_c"])))
            locality = "local" if BASIS_REGISTRY[basis]["is_local"] else "global"
            lines.append(f"| {name} | {basis} | {locality} | {f.get('alpha', float('nan')):.3f} | "
                          f"[{f.get('ci_low', float('nan')):.3f}, {f.get('ci_high', float('nan')):.3f}] | "
                          f"{f.get('r_squared', float('nan')):.3f} | {f.get('n_points', 0)} | {n_finite}/18 |")
    return "\n".join(lines) + "\n"


def write_negative_control_section(experiments: dict) -> str:
    lines = ["\n## Task 5: local vs. global negative control\n"]
    for name, data in experiments.items():
        if data is None:
            lines.append(f"**{name}:** incomplete, not analyzed.\n")
            continue
        nc = negative_control_analysis(data["fits"])
        lines.append(f"**{name}:** {nc['reason']}")
        if nc.get("local_ci_range"):
            lines.append(f"  - local CI range (min lo, max hi across local bases): {nc['local_ci_range']}")
            lines.append(f"  - global CI range (min lo, max hi across global bases): {nc['global_ci_range']}")
        lines.append(f"  - **Distinguishable mechanism:** {nc['distinguishable']}\n")
    return "\n".join(lines)


def make_figures(experiments: dict) -> None:
    figs_dir = OUT_DIR / "figures"
    figs_dir.mkdir(exist_ok=True)

    # Figure 1: scaling curves
    fig, axes = plt.subplots(1, len([e for e in experiments if experiments[e]]), figsize=(6 * max(1, len(experiments)), 5), squeeze=False)
    axes = axes[0]
    style = {"bspline": ("tab:blue", "o", "-"), "gaussian_bump": ("tab:cyan", "o", "-"),
             "chebyshev": ("tab:red", "s", "--"), "poly": ("tab:orange", "s", "--")}
    i = 0
    for name, data in experiments.items():
        if data is None:
            continue
        ax = axes[i]
        i += 1
        for basis in BASES:
            rows = [r for r in data["rows"] if r["basis"] == basis]
            by_G = defaultdict(list)
            for r in rows:
                if r.get("ell_c") is not None and not (isinstance(r["ell_c"], float) and np.isnan(r["ell_c"])):
                    by_G[r["G"]].append(r["ell_c"])
            Gs = sorted(by_G)
            if not Gs:
                continue
            means = [np.mean(by_G[g]) for g in Gs]
            stds = [np.std(by_G[g]) for g in Gs]
            color, marker, ls = style[basis]
            ax.errorbar(Gs, means, yerr=stds, color=color, marker=marker, linestyle=ls, label=basis, capsize=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("G")
        ax.set_ylabel("ell_c")
        ax.set_title(f"Figure 1: {name}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs_dir / "figure1_scaling_curves.png", dpi=150)
    fig.savefig(figs_dir / "figure1_scaling_curves.pdf")
    plt.close(fig)

    # Figure 2: bootstrap CI forest plot
    fig, ax = plt.subplots(figsize=(8, 1.2 * sum(1 for d in experiments.values() if d) * len(BASES) + 1))
    y = 0
    yticks, yticklabels = [], []
    for name, data in experiments.items():
        if data is None:
            continue
        for basis in BASES:
            f = data["fits"].get(basis, {})
            alpha, lo, hi = f.get("alpha", np.nan), f.get("ci_low", np.nan), f.get("ci_high", np.nan)
            color = "tab:blue" if BASIS_REGISTRY[basis]["is_local"] else "tab:red"
            if np.isfinite(alpha):
                ax.plot([lo, hi], [y, y], color=color, linewidth=2)
                ax.plot([alpha], [y], "o", color=color)
            yticks.append(y)
            yticklabels.append(f"{name}: {basis}")
            y += 1
    ax.axvline(0, color="gray", linestyle=":", label="alpha=0")
    ax.axvline(1, color="black", linestyle=":", label="alpha=1 (Theorem 1 baseline)")
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=7)
    ax.set_xlabel("alpha (95% bootstrap CI)")
    ax.set_title("Figure 2: Bootstrap confidence intervals (blue=local, red=global)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs_dir / "figure2_bootstrap_ci_forest.png", dpi=150)
    fig.savefig(figs_dir / "figure2_bootstrap_ci_forest.pdf")
    plt.close(fig)

    # Figure 3: local vs global comparison (headline)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, data in experiments.items():
        if data is None:
            continue
        for basis in BASES:
            f = data["fits"].get(basis, {})
            alpha = f.get("alpha", np.nan)
            if not np.isfinite(alpha):
                continue
            is_local = BASIS_REGISTRY[basis]["is_local"]
            x = 0 if is_local else 1
            ax.scatter(x + np.random.uniform(-0.1, 0.1), alpha, s=80,
                       color="tab:blue" if is_local else "tab:red",
                       label=f"{name}:{basis}" if False else None)
            ax.annotate(f"{name[:2]}:{basis[:4]}", (x, alpha), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["local bases", "global bases"])
    ax.axhline(0, color="gray", linestyle=":")
    ax.axhline(1, color="black", linestyle=":")
    ax.set_ylabel("fitted alpha")
    ax.set_title("Figure 3 (headline): local vs. global basis clustering")
    fig.tight_layout()
    fig.savefig(figs_dir / "figure3_local_vs_global.png", dpi=150)
    fig.savefig(figs_dir / "figure3_local_vs_global.pdf")
    plt.close(fig)

    # Figure 4: finite ell_c success rate by basis x G
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.8 / max(1, sum(1 for d in experiments.values() if d))
    x_base = np.arange(len(BASES))
    offset = 0
    for name, data in experiments.items():
        if data is None:
            continue
        rates = []
        for basis in BASES:
            rows = [r for r in data["rows"] if r["basis"] == basis]
            n_finite = sum(1 for r in rows if r.get("ell_c") is not None and not (isinstance(r["ell_c"], float) and np.isnan(r["ell_c"])))
            rates.append(n_finite / len(rows) if rows else 0.0)
        ax.bar(x_base + offset, rates, width=width, label=name)
        offset += width
    ax.set_xticks(x_base + width)
    ax.set_xticklabels(BASES)
    ax.set_ylabel("fraction of runs with finite ell_c")
    ax.set_title("Figure 4: finite-ell_c success rate by basis")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs_dir / "figure4_success_rate.png", dpi=150)
    fig.savefig(figs_dir / "figure4_success_rate.pdf")
    plt.close(fig)

    # Figure 5: R^2 vs fitted exponent
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, data in experiments.items():
        if data is None:
            continue
        for basis in BASES:
            f = data["fits"].get(basis, {})
            alpha, r2 = f.get("alpha", np.nan), f.get("r_squared", np.nan)
            if not (np.isfinite(alpha) and np.isfinite(r2)):
                continue
            is_local = BASIS_REGISTRY[basis]["is_local"]
            ax.scatter(alpha, r2, s=80, color="tab:blue" if is_local else "tab:red")
            ax.annotate(f"{name[:2]}:{basis[:4]}", (alpha, r2), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("fitted alpha")
    ax.set_ylabel("R^2")
    ax.set_title("Figure 5: fit quality (R^2) vs. fitted exponent")
    fig.tight_layout()
    fig.savefig(figs_dir / "figure5_r2_vs_alpha.png", dpi=150)
    fig.savefig(figs_dir / "figure5_r2_vs_alpha.pdf")
    plt.close(fig)

    print(f"Figures written to {figs_dir}")


def main() -> None:
    experiments = {name: load_experiment(name, root) for name, root in EXPERIMENTS.items()}

    report = ["# Phase 2A statistical analysis (Tasks 3, 5, 9)\n"]
    report.append(write_statistics_table(experiments))
    report.append(write_negative_control_section(experiments))
    (OUT_DIR / "statistics_report.md").write_text("\n".join(report))
    print(f"Wrote {OUT_DIR / 'statistics_report.md'}")

    make_figures(experiments)


if __name__ == "__main__":
    main()
