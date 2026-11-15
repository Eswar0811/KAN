"""Phase 2 (E1 + E2 pilot): basis-family scaling-law sweep.

Trains, at each (basis, G, seed), one of four KAN basis families --
**local**: B-spline (`bspline`), Gaussian-bump (`gaussian_bump`); **global**:
Chebyshev (`chebyshev`), plain polynomial (`poly`) -- reusing the exact
reference configuration `configs/reference/chebykan_reference.yaml` (same
hidden_dims, init scheme, output bound, grad clip, Adam-only training
budget, reference instance) so the four families are compared under
identical conditions; only the basis and its resolution parameter `G`
change.

Pilot scope (explicit user decision, not the full journal-strength E1/E2
spec in `docs/PHASE1_COMPLETION_REPORT.md`'s "Ready for Phase 2" list):
`G in [3, 5, 8, 12, 20, 32]` (6 values, not the full paper's `>=6` with a
wider top end), 3 seeds (not `>=5`), one PDE (Aliev-Panfilov; Fenton-Karma
is E2.4, not run here). This is enough to test the qualitative Theorem
1/Theorem 2 predictions (local bases show a positive, CI-excluding-zero
exponent; global bases show an exponent consistent with zero) without the
multi-day compute the full spec would need.

For each completed (non-diverged) run: `ell_c` (Stage 4, unmodified),
`rel_l2_V`. Aggregates per (basis, G), fits `log(ell_c) ~ log(G)` per
basis over every individual (G, seed) point (not just the means), reports
`R^2`, and bootstraps a CI on the fitted exponent by resampling seeds with
replacement. Writes `results/basis_family_sweep/report.md` and Figure 3
(`ell_c` vs `G`, log-log, local vs. global basis clustering).

Usage:
    python scripts/run_basis_family_sweep.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.basis_probe import BasisProbeConfig, run_instrumented_training
from src.diagnostics.cardiac_metrics import activation_time_map, block_region_mask, conduction_velocity
from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.models.generic_kan_layer import BASIS_REGISTRY
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain

OUT_ROOT = REPO_ROOT / "results" / "basis_family_sweep"
DIRS = {name: OUT_ROOT / name for name in ["figures", "tables", "logs"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

BASES = ["bspline", "gaussian_bump", "chebyshev", "poly"]  # 2 local, 2 global (BASIS_REGISTRY["is_local"])
G_VALUES = [3, 5, 8, 12, 20, 32]  # pilot scope -- see module docstring
SEEDS = [0, 1, 2]  # pilot scope (spec asks >=5; reduced for this session's compute budget)


def load_reference_config() -> dict:
    with open(REPO_ROOT / "configs" / "reference" / "chebykan_reference.yaml") as f:
        return yaml.safe_load(f)


def predict_full_field(model: torch.nn.Module, ref: dict, device: str, frame_stride: int = 10) -> tuple[np.ndarray, np.ndarray]:
    t_ref, dx = ref["t"], ref["dx"]
    n_frames, ny, nx = ref["V"].shape
    frame_idx = np.arange(0, n_frames, frame_stride)
    t_used = t_ref[frame_idx]

    xs = (np.arange(nx) * dx).astype(np.float32)
    ys = (np.arange(ny) * dx).astype(np.float32)
    X, Y = np.meshgrid(xs, ys)
    x_flat = torch.as_tensor(X.reshape(-1, 1), device=device, dtype=torch.float32)
    y_flat = torch.as_tensor(Y.reshape(-1, 1), device=device, dtype=torch.float32)

    V_pred = np.empty((len(frame_idx), ny, nx), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i, fi in enumerate(frame_idx):
            t_flat = torch.full_like(x_flat, float(t_ref[fi]))
            out = model(x_flat, y_flat, t_flat)
            V_pred[i] = out[:, 0].cpu().numpy().reshape(ny, nx)
    model.train()
    return V_pred, t_used


def relative_l2(V_pred: np.ndarray, V_true: np.ndarray) -> float:
    return float(np.linalg.norm(V_pred - V_true) / (np.linalg.norm(V_true) + 1e-8))


def evaluate_model(model: torch.nn.Module, ref: dict, domain: Domain, params: AlievPanfilovParams, stim: StimulusProtocol, seed: int) -> dict:
    device = "cpu"
    n_params = sum(p.numel() for p in model.parameters())

    V_pred, t_used = predict_full_field(model, ref, device, frame_stride=10)
    frame_idx = np.arange(0, ref["V"].shape[0], 10)
    rel_l2_V = relative_l2(V_pred, ref["V"][frame_idx])

    points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=100, t_fixed=0.5 * domain.T, seed=seed)
    corr_result = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device=device)
    cert = certificate(corr_result["ell_c"], ref["D"], params.k)

    return {
        "n_parameters": n_params,
        "rel_l2_V": rel_l2_V,
        "ell_c": corr_result["ell_c"],
        "ell_c_method": corr_result["method_used"],
        "front_width": cert["front_width"],
        "certificate_ratio": cert["ratio"],
        "certificate_pass": cert["pass"],
    }


def run_one_point(basis: str, G: int, seed: int, ref_cfg: dict, ref: dict, domain: Domain, params: AlievPanfilovParams, stim: StimulusProtocol) -> dict:
    name = f"{basis}_G{G}_seed{seed}"
    cfg = BasisProbeConfig(
        name=name, basis=basis, hidden_dims=tuple(ref_cfg["model"]["hidden_dims"]), degree=G,
        init_scheme=ref_cfg["model"]["init_scheme"], output_bound=tuple(ref_cfg["model"]["output_bound"]),
        lr=ref_cfg["optimizer"]["lr"], grad_clip=ref_cfg["optimizer"]["grad_clip"],
        n_adam_steps=ref_cfg["training_schedule"]["n_adam_steps"],
        n_interior=ref_cfg["training_schedule"]["n_interior"], n_ic=ref_cfg["training_schedule"]["n_ic"],
        n_bc=ref_cfg["training_schedule"]["n_bc"], n_data=ref_cfg["training_schedule"]["n_data"], seed=seed,
    )

    t0 = time.time()
    train_result = run_instrumented_training(cfg, ref, domain, params, stim, device="cpu")
    runtime_s = time.time() - t0
    diverged = train_result["divergence_step"] is not None
    print(f"  [{name}] training: {'DIVERGED' if diverged else 'stable'}, "
          f"final_loss={train_result['final_loss']:.4e}, {runtime_s:.1f}s", flush=True)

    row = {"basis": basis, "is_local": BASIS_REGISTRY[basis]["is_local"], "G": G, "seed": seed,
           "diverged": diverged, "final_train_loss": train_result["final_loss"], "runtime_s": runtime_s,
           "eval_failed_reason": None}

    if diverged:
        row.update({"n_parameters": float("nan"), "rel_l2_V": float("nan"), "ell_c": float("nan"),
                    "front_width": float("nan"), "certificate_ratio": float("nan"), "certificate_pass": False})
    else:
        # A model can pass the training-loss divergence check (monitored only
        # on in-distribution collocation points) yet still blow up somewhere
        # else the correlation-length sampler or full-field evaluation probes
        # -- observed concretely with the poly (monomial) basis, a basis
        # family with well-known conditioning problems relative to Chebyshev.
        # This must not crash an unattended multi-hour sweep: record it as a
        # failed (not diverged) point and move on, same as `diverged` rows.
        try:
            row.update(evaluate_model(train_result["model"], ref, domain, params, stim, seed))
        except (FloatingPointError, RuntimeError, ValueError) as e:
            print(f"  [{name}] EVAL FAILED (not a training divergence): {e}", flush=True)
            row.update({"n_parameters": float("nan"), "rel_l2_V": float("nan"), "ell_c": float("nan"),
                        "front_width": float("nan"), "certificate_ratio": float("nan"), "certificate_pass": False})
            row["eval_failed_reason"] = str(e)

    with open(DIRS["logs"] / f"{name}.json", "w") as f:
        json.dump({k: v for k, v in row.items() if k != "ell_c_method"}, f, indent=2, default=str)

    del train_result
    gc.collect()
    return row


# ---------------------------------------------------------------------------
# Statistics: log-log fit, bootstrap CI, R^2
# ---------------------------------------------------------------------------


def fit_alpha(G_arr: np.ndarray, ell_c_arr: np.ndarray) -> dict:
    """Fits log(ell_c) = -alpha*log(G) + log(c) via ordinary least squares on
    every individual finite (G, ell_c) point (not per-basis means), so
    within-G seed variance is honestly reflected in the residuals R^2 uses.
    Returns NaN/None fields if fewer than 3 finite points are available.
    """
    valid = np.isfinite(ell_c_arr) & (ell_c_arr > 0)
    if valid.sum() < 3:
        return {"alpha": float("nan"), "log_c": float("nan"), "r_squared": float("nan"), "n_points": int(valid.sum())}
    x, y = np.log(G_arr[valid]), np.log(ell_c_arr[valid])
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"alpha": float(-slope), "log_c": float(intercept), "r_squared": float(r_squared), "n_points": int(valid.sum())}


def bootstrap_alpha_ci(rows: list[dict], seeds: list[int], n_boot: int = 2000, seed_for_boot: int = 0, ci: float = 0.95) -> dict:
    """Bootstraps a CI on alpha by resampling SEEDS with replacement (not
    individual points), so the CI reflects run-to-run (seed) variability --
    the actual source of noise this sweep controls -- rather than treating
    each (G, seed) point as an independent draw.
    """
    rng = np.random.default_rng(seed_for_boot)
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)

    point_fit = fit_alpha(np.array([r["G"] for r in rows]), np.array([r["ell_c"] for r in rows]))
    if not np.isfinite(point_fit["alpha"]):
        return {**point_fit, "ci_low": float("nan"), "ci_high": float("nan"), "n_boot_valid": 0}

    boot_alphas = []
    for _ in range(n_boot):
        resampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        boot_rows = [r for s in resampled_seeds for r in by_seed[s]]
        fit = fit_alpha(np.array([r["G"] for r in boot_rows]), np.array([r["ell_c"] for r in boot_rows]))
        if np.isfinite(fit["alpha"]):
            boot_alphas.append(fit["alpha"])

    if len(boot_alphas) < 10:
        return {**point_fit, "ci_low": float("nan"), "ci_high": float("nan"), "n_boot_valid": len(boot_alphas)}

    lo_pct, hi_pct = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    ci_low, ci_high = np.percentile(boot_alphas, [lo_pct, hi_pct])
    return {**point_fit, "ci_low": float(ci_low), "ci_high": float(ci_high), "n_boot_valid": len(boot_alphas)}


# ---------------------------------------------------------------------------
# Aggregation, figures, report
# ---------------------------------------------------------------------------


def aggregate(rows: list[dict]) -> dict:
    by_basis_G = defaultdict(list)
    for r in rows:
        by_basis_G[(r["basis"], r["G"])].append(r)
    summary = {}
    for (basis, G), group in by_basis_G.items():
        ell_c_vals = np.array([g["ell_c"] for g in group])
        summary[(basis, G)] = {
            "n_seeds": len(group), "n_diverged": sum(g["diverged"] for g in group),
            "ell_c_mean": float(np.nanmean(ell_c_vals)), "ell_c_std": float(np.nanstd(ell_c_vals)),
        }
    return summary


def make_figure3(rows: list[dict], fits: dict, out_path: Path) -> None:
    """Figure 3 (the headline, per 2.2's accept criterion): ell_c vs G,
    log-log, clustered by locality -- solid/circle for local bases,
    dashed/square for global bases."""
    fig, ax = plt.subplots(figsize=(7, 6))
    style_by_basis = {
        "bspline": dict(color="tab:blue", marker="o", linestyle="-"),
        "gaussian_bump": dict(color="tab:cyan", marker="o", linestyle="-"),
        "chebyshev": dict(color="tab:red", marker="s", linestyle="--"),
        "poly": dict(color="tab:orange", marker="s", linestyle="--"),
    }
    for basis in BASES:
        basis_rows = [r for r in rows if r["basis"] == basis and np.isfinite(r["ell_c"])]
        if not basis_rows:
            continue
        by_G = defaultdict(list)
        for r in basis_rows:
            by_G[r["G"]].append(r["ell_c"])
        Gs = sorted(by_G)
        means = [np.mean(by_G[g]) for g in Gs]
        stds = [np.std(by_G[g]) for g in Gs]
        alpha = fits.get(basis, {}).get("alpha", float("nan"))
        label = f"{basis} (local, alpha={alpha:.2f})" if BASIS_REGISTRY[basis]["is_local"] else f"{basis} (global, alpha={alpha:.2f})"
        ax.errorbar(Gs, means, yerr=stds, label=label, capsize=3, **style_by_basis[basis])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("G (resolution parameter)")
    ax.set_ylabel("ell_c (gradient-correlation length)")
    ax.set_title("Figure 3: ell_c vs G, clustered by basis locality\n(pilot scope: 6 G values, 3 seeds, 1 PDE -- see report.md)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_report(rows: list[dict], summary: dict, fits: dict) -> None:
    eval_failures = defaultdict(int)
    for r in rows:
        if r.get("eval_failed_reason"):
            eval_failures[r["basis"]] += 1

    lines = [
        "# Phase 2 (E1+E2 pilot): basis-family scaling-law sweep\n",
        f"Pilot scope: G in {G_VALUES}, seeds {SEEDS}, bases {BASES}, Aliev-Panfilov only. "
        "Not the full journal-strength spec (>=6 G over a decade, >=5 seeds, second PDE) -- "
        "see `docs/PHASE1_COMPLETION_REPORT.md` for the full requirement list.\n",
    ]
    if eval_failures:
        lines.append("**Note:** some runs produced non-finite gradients during evaluation "
                      "(distinct from a training-loss divergence -- see `eval_failed_reason` in "
                      "the raw data) and were recorded as failed rather than crashing the sweep: "
                      + ", ".join(f"{b}: {n}" for b, n in sorted(eval_failures.items())) + ".\n")
    lines += [
        "## Fitted exponents (Theorem 1/2 test)\n",
        "| basis | locality | alpha | 95% CI | R^2 | n_points | n_boot_valid |",
        "|---|---|---|---|---|---|---|",
    ]
    for basis in BASES:
        f = fits.get(basis, {})
        locality = "local" if BASIS_REGISTRY[basis]["is_local"] else "global"
        lines.append(
            f"| {basis} | {locality} | {f.get('alpha', float('nan')):.3f} | "
            f"[{f.get('ci_low', float('nan')):.3f}, {f.get('ci_high', float('nan')):.3f}] | "
            f"{f.get('r_squared', float('nan')):.3f} | {f.get('n_points', 0)} | {f.get('n_boot_valid', 0)} |"
        )
    lines.append("")
    lines.append("## Accept-criteria check (2.1/2.2, pilot scale)\n")
    for basis in BASES:
        f = fits.get(basis, {})
        ci_low, ci_high = f.get("ci_low", float("nan")), f.get("ci_high", float("nan"))
        is_local = BASIS_REGISTRY[basis]["is_local"]
        if not np.isfinite(ci_low):
            verdict = "INCONCLUSIVE (too few non-diverged/finite runs for a bootstrap CI)"
        elif is_local:
            verdict = "CI excludes 0 (consistent with Theorem 1)" if ci_low > 0 else "CI includes 0 (NOT consistent with Theorem 1 at pilot scale)"
        else:
            verdict = "CI consistent with 0 (consistent with Theorem 2)" if ci_low <= 0 <= ci_high else "CI excludes 0 (NOT consistent with Theorem 2 at pilot scale)"
        lines.append(f"- **{basis}** ({'local' if is_local else 'global'}): {verdict}")
    lines.append("")
    lines.append("## Per-(basis, G) summary\n")
    lines.append("| basis | G | n_seeds | n_diverged | ell_c mean +/- std |")
    lines.append("|---|---|---|---|---|")
    for (basis, G), s in sorted(summary.items()):
        lines.append(f"| {basis} | {G} | {s['n_seeds']} | {s['n_diverged']} | {s['ell_c_mean']:.3f} +/- {s['ell_c_std']:.3f} |")
    lines.append("")
    lines.append("## Figures\n- Figure 3: `results/basis_family_sweep/figures/fig3_ell_c_vs_G_by_locality.png`\n")
    lines.append(
        "## Caveats\n"
        "- This is a **pilot**: 3 seeds (not >=5), 6 G values up to 32 (not a wider decade), "
        "one PDE (Aliev-Panfilov; Fenton-Karma is a separate, un-run item), and the same "
        "500-Adam-step short training budget `results/grid_sweep/report.md` already flags as "
        "directional, not paper-final.\n"
        "- Bootstrap CI resamples seeds (3 available), not points -- with only 3 seeds this CI "
        "is itself wide/approximate; do not read it as a paper-strength interval.\n"
        "- No claim here supersedes `docs/SCALING_LAW_THEORY.md`'s Theorem 1/2 (still Proven/"
        "Derived, independent of this data); this sweep only tests the falsifiable predictions "
        "against a first, reduced-scale sample.\n"
    )
    (OUT_ROOT / "report.md").write_text("\n".join(lines) + "\n")

    with open(DIRS["tables"] / "all_runs.csv", "w", newline="") as f:
        fieldnames = ["basis", "is_local", "G", "seed", "diverged", "final_train_loss", "runtime_s",
                      "n_parameters", "rel_l2_V", "ell_c", "front_width", "certificate_ratio", "certificate_pass",
                      "eval_failed_reason"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})
    with open(OUT_ROOT / "fits.json", "w") as f:
        json.dump(fits, f, indent=2)


def main() -> None:
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})

    print(f"Reference instance: {data_dir}, domain Lx={domain.Lx:.2f} Ly={domain.Ly:.2f} T={domain.T:.2f}", flush=True)
    print(f"Sweeping bases={BASES} x G={G_VALUES} x seeds={SEEDS} ({len(BASES) * len(G_VALUES) * len(SEEDS)} runs total)", flush=True)

    rows = []
    t_start = time.time()
    for basis in BASES:
        for G in G_VALUES:
            for seed in SEEDS:
                row = run_one_point(basis, G, seed, ref_cfg, ref, domain, params, stim)
                rows.append(row)
        elapsed = time.time() - t_start
        print(f"=== basis {basis!r} complete, elapsed {elapsed / 60:.1f} min total ===", flush=True)

    with open(OUT_ROOT / "all_runs_raw.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)

    summary = aggregate(rows)
    fits = {}
    for basis in BASES:
        basis_rows = [r for r in rows if r["basis"] == basis]
        fits[basis] = bootstrap_alpha_ci(basis_rows, SEEDS)

    make_figure3(rows, fits, DIRS["figures"] / "fig3_ell_c_vs_G_by_locality.png")
    write_report(rows, summary, fits)
    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. See results/basis_family_sweep/report.md", flush=True)


if __name__ == "__main__":
    main()
