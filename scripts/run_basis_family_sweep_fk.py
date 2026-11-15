"""Phase 2 (E2.4): Fenton-Karma repeat of the basis-family scaling-law sweep.

Fenton-Karma counterpart of `scripts/run_basis_family_sweep.py`, exactly as
`stability_probe_fk.py`/`run_grid_sweep_fk.py` are the FK counterparts of
their Aliev-Panfilov originals: same basis families, same G/seed grid, same
statistics (log-log fit, seed-bootstrap CI, R^2), same Figure-3-style plot
-- only the reaction kinetics (`FentonKarmaParams`), loss module
(`fk_losses` via `src/diagnostics/basis_probe_fk.py`), sampler
(`CollocationSamplerFK`), 3-output state (u, v, w not V, W), and reference
config (`configs/reference/fk_reference.yaml`) differ. 2.4's accept
criterion only requires `alpha > 0` for local bases on FK too -- CI overlap
with the Aliev-Panfilov exponent is explicitly a bonus, not required.

This script is NOT auto-launched (unlike the AP sweep and the E3 intrinsic-
scaling experiment, both already running/completed by the time this file
was written) -- see the module-level NOTE below for why.

Usage:
    python scripts/run_basis_family_sweep_fk.py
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

from scripts.run_basis_family_sweep import BASES, G_VALUES, SEEDS, bootstrap_alpha_ci
from src.diagnostics.basis_probe_fk import BasisProbeConfigFK, run_instrumented_training
from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length_fk import compute_correlation_length, sample_spatial_points
from src.models.generic_kan_layer import BASIS_REGISTRY
from src.solvers.fenton_karma_fd import FentonKarmaParams
from src.solvers.aliev_panfilov_fd import StimulusProtocol
from src.utils.dataset_fk import select_run
from src.utils.sampler_fk import Domain

OUT_ROOT = REPO_ROOT / "results" / "basis_family_sweep_fk"
DIRS = {name: OUT_ROOT / name for name in ["figures", "tables", "logs"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)


def load_reference_config() -> dict:
    with open(REPO_ROOT / "configs" / "reference" / "fk_reference.yaml") as f:
        return yaml.safe_load(f)


def predict_full_field(model: torch.nn.Module, ref: dict, device: str, frame_stride: int = 10) -> tuple[np.ndarray, np.ndarray]:
    t_ref, dx = ref["t"], ref["dx"]
    n_frames, ny, nx = ref["u"].shape
    frame_idx = np.arange(0, n_frames, frame_stride)
    t_used = t_ref[frame_idx]

    xs = (np.arange(nx) * dx).astype(np.float32)
    ys = (np.arange(ny) * dx).astype(np.float32)
    X, Y = np.meshgrid(xs, ys)
    x_flat = torch.as_tensor(X.reshape(-1, 1), device=device, dtype=torch.float32)
    y_flat = torch.as_tensor(Y.reshape(-1, 1), device=device, dtype=torch.float32)

    u_pred = np.empty((len(frame_idx), ny, nx), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i, fi in enumerate(frame_idx):
            t_flat = torch.full_like(x_flat, float(t_ref[fi]))
            out = model(x_flat, y_flat, t_flat)
            u_pred[i] = out[:, 0].cpu().numpy().reshape(ny, nx)
    model.train()
    return u_pred, t_used


def relative_l2(u_pred: np.ndarray, u_true: np.ndarray) -> float:
    return float(np.linalg.norm(u_pred - u_true) / (np.linalg.norm(u_true) + 1e-8))


def evaluate_model(model: torch.nn.Module, ref: dict, domain: Domain, params: FentonKarmaParams, stim: StimulusProtocol, seed: int, cert_k: float) -> dict:
    device = "cpu"
    n_params = sum(p.numel() for p in model.parameters())

    u_pred, t_used = predict_full_field(model, ref, device, frame_stride=10)
    frame_idx = np.arange(0, ref["u"].shape[0], 10)
    rel_l2_u = relative_l2(u_pred, ref["u"][frame_idx])

    points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=100, t_fixed=0.5 * domain.T, seed=seed)
    corr_result = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device=device)
    cert = certificate(corr_result["ell_c"], ref["D"], cert_k)

    return {
        "n_parameters": n_params, "rel_l2_u": rel_l2_u, "ell_c": corr_result["ell_c"],
        "ell_c_method": corr_result["method_used"], "front_width": cert["front_width"],
        "certificate_ratio": cert["ratio"], "certificate_pass": cert["pass"],
    }


def run_one_point(basis: str, G: int, seed: int, ref_cfg: dict, ref: dict, domain: Domain, params: FentonKarmaParams, stim: StimulusProtocol, cert_k: float) -> dict:
    name = f"{basis}_G{G}_seed{seed}"
    cfg = BasisProbeConfigFK(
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
        row.update({"n_parameters": float("nan"), "rel_l2_u": float("nan"), "ell_c": float("nan"),
                    "front_width": float("nan"), "certificate_ratio": float("nan"), "certificate_pass": False})
    else:
        try:
            row.update(evaluate_model(train_result["model"], ref, domain, params, stim, seed, cert_k))
        except (FloatingPointError, RuntimeError, ValueError) as e:
            print(f"  [{name}] EVAL FAILED (not a training divergence): {e}", flush=True)
            row.update({"n_parameters": float("nan"), "rel_l2_u": float("nan"), "ell_c": float("nan"),
                        "front_width": float("nan"), "certificate_ratio": float("nan"), "certificate_pass": False})
            row["eval_failed_reason"] = str(e)

    with open(DIRS["logs"] / f"{name}.json", "w") as f:
        json.dump({k: v for k, v in row.items() if k != "ell_c_method"}, f, indent=2, default=str)

    del train_result
    gc.collect()
    return row


def write_report(rows: list[dict], fits: dict) -> None:
    eval_failures = defaultdict(int)
    for r in rows:
        if r.get("eval_failed_reason"):
            eval_failures[r["basis"]] += 1

    lines = [
        "# Phase 2 (E2.4): Fenton-Karma basis-family scaling-law sweep\n",
        f"Same pilot scope as the Aliev-Panfilov sweep: G in {G_VALUES}, seeds {SEEDS}, bases {BASES}. "
        "Accept criterion (2.4): alpha > 0 for local bases on FK too -- CI overlap with the AP "
        "exponent is a bonus, not required.\n",
    ]
    if eval_failures:
        lines.append("**Note:** eval failures: " + ", ".join(f"{b}: {n}" for b, n in sorted(eval_failures.items())) + ".\n")
    lines += [
        "## Fitted exponents\n",
        "| basis | locality | alpha | 95% CI | R^2 | n_points |",
        "|---|---|---|---|---|---|",
    ]
    for basis in BASES:
        f = fits.get(basis, {})
        locality = "local" if BASIS_REGISTRY[basis]["is_local"] else "global"
        lines.append(f"| {basis} | {locality} | {f.get('alpha', float('nan')):.3f} | "
                      f"[{f.get('ci_low', float('nan')):.3f}, {f.get('ci_high', float('nan')):.3f}] | "
                      f"{f.get('r_squared', float('nan')):.3f} | {f.get('n_points', 0)} |")
    lines.append("")

    ap_fits_path = REPO_ROOT / "results" / "basis_family_sweep" / "fits.json"
    if ap_fits_path.exists():
        ap_fits = json.loads(ap_fits_path.read_text())
        lines.append("## Cross-PDE comparison (alpha_FK vs alpha_AP)\n")
        lines.append("| basis | alpha_FK | alpha_AP | CI overlap? |")
        lines.append("|---|---|---|---|")
        for basis in BASES:
            f_fk, f_ap = fits.get(basis, {}), ap_fits.get(basis, {})
            overlap = "n/a"
            if all(np.isfinite(f_fk.get(k, float("nan"))) for k in ("ci_low", "ci_high")) and \
               all(np.isfinite(f_ap.get(k, float("nan"))) for k in ("ci_low", "ci_high")):
                overlap = "yes" if f_fk["ci_low"] <= f_ap["ci_high"] and f_ap["ci_low"] <= f_fk["ci_high"] else "no"
            lines.append(f"| {basis} | {f_fk.get('alpha', float('nan')):.3f} | {f_ap.get('alpha', float('nan')):.3f} | {overlap} |")
        lines.append("")
    else:
        lines.append("**Note:** `results/basis_family_sweep/fits.json` (Aliev-Panfilov) not found -- "
                      "run that sweep first for the cross-PDE comparison table.\n")

    (OUT_ROOT / "report.md").write_text("\n".join(lines) + "\n")
    with open(OUT_ROOT / "fits.json", "w") as f:
        json.dump(fits, f, indent=2)
    with open(DIRS["tables"] / "all_runs.csv", "w", newline="") as f:
        fieldnames = ["basis", "is_local", "G", "seed", "diverged", "final_train_loss", "runtime_s",
                      "n_parameters", "rel_l2_u", "ell_c", "front_width", "certificate_ratio",
                      "certificate_pass", "eval_failed_reason"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})


def make_figure(rows: list[dict], fits: dict, out_path: Path) -> None:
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
        label = f"{basis} ({'local' if BASIS_REGISTRY[basis]['is_local'] else 'global'}, alpha={alpha:.2f})"
        ax.errorbar(Gs, means, yerr=stds, label=label, capsize=3, **style_by_basis[basis])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("G")
    ax.set_ylabel("ell_c")
    ax.set_title("Fenton-Karma: ell_c vs G by basis locality (pilot scope)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["u"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = FentonKarmaParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})
    cert_k = ref_cfg["certificate"]["k"]

    print(f"FK reference instance: {data_dir}, domain Lx={domain.Lx:.2f} Ly={domain.Ly:.2f} T={domain.T:.2f}", flush=True)
    print(f"Sweeping bases={BASES} x G={G_VALUES} x seeds={SEEDS} ({len(BASES) * len(G_VALUES) * len(SEEDS)} runs total)", flush=True)

    rows = []
    t_start = time.time()
    for basis in BASES:
        for G in G_VALUES:
            for seed in SEEDS:
                rows.append(run_one_point(basis, G, seed, ref_cfg, ref, domain, params, stim, cert_k))
        print(f"=== basis {basis!r} complete, elapsed {(time.time() - t_start) / 60:.1f} min ===", flush=True)

    with open(OUT_ROOT / "all_runs_raw.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)

    fits = {basis: bootstrap_alpha_ci([r for r in rows if r["basis"] == basis], SEEDS) for basis in BASES}
    make_figure(rows, fits, DIRS["figures"] / "fig_ell_c_vs_G_fk.png")
    write_report(rows, fits)
    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. See results/basis_family_sweep_fk/report.md", flush=True)


if __name__ == "__main__":
    main()
