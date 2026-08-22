"""Phase 2 (E3): exponent decomposition -- intrinsic (basis+estimator) vs.
trained-model scaling.

`scripts/run_basis_family_sweep.py` (E1/E2) measures `alpha_trained`: the
exponent of a model that was fit via full PINN training (physics residual +
IC/BC/data losses). This script measures `alpha_intrinsic`: the exponent of
a model fit via **pure supervised regression against the same reference FD
field** -- no physics residual anywhere in the training loop (not merely
zero-weighted: `total_loss` still *computes* `physics_residual` even at
weight 0, and `0 * NaN = NaN`, so a zero-weighted term isn't a real
ablation -- this script never calls `physics_residual` during training at
all).

The `ell_c` **estimator itself is unchanged** between the two experiments
(`compute_correlation_length`, which does use `physics_residual` internally
-- that is how this codebase defines the diagnostic, Section 3 of
`docs/SCALING_LAW_THEORY.md`). Only the *training procedure* differs. The
gap `alpha_trained - alpha_intrinsic`, per basis, is the training
contribution 2.3 asks for -- attributable to Mechanism A
(`docs/SCALING_LAW_THEORY.md` Section 6.1), since a pure data-regression fit
has no PDE-residual-driven pressure to sharpen `p_eff(G)`.

Usage:
    python scripts/run_intrinsic_scaling_experiment.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_basis_family_sweep import BASES, G_VALUES, SEEDS, bootstrap_alpha_ci, load_reference_config
from src.diagnostics.basis_probe import build_generic_kan
from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.models.generic_kan_layer import BASIS_REGISTRY
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import CollocationSampler, Domain

OUT_ROOT = REPO_ROOT / "results" / "intrinsic_scaling"
(OUT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
(OUT_ROOT / "figures").mkdir(parents=True, exist_ok=True)


def train_data_only(basis: str, G: int, seed: int, ref_cfg: dict, ref: dict, domain: Domain, sampler: CollocationSampler) -> dict:
    """Pure supervised regression against `ref`'s (x, y, t) -> (V, W) field.
    No physics residual, no IC/BC losses -- deliberately, per this module's
    docstring."""
    torch.manual_seed(seed)
    model = build_generic_kan(
        basis, tuple(ref_cfg["model"]["hidden_dims"]), G, domain,
        ref_cfg["model"]["init_scheme"], tuple(ref_cfg["model"]["output_bound"]), seed,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=ref_cfg["optimizer"]["lr"])
    n_steps = ref_cfg["training_schedule"]["n_adam_steps"]
    n_data = ref_cfg["training_schedule"]["n_data"] * 4  # richer data batch since this is the *only* signal

    final_loss = float("nan")
    diverged_step = None
    running_min = float("inf")
    for step in range(n_steps):
        batch = sampler.sample_data(n_data, ref)
        optimizer.zero_grad()
        pred = model(batch["data_x"], batch["data_y"], batch["data_t"])
        loss = ((pred[:, 0:1] - batch["data_V"]) ** 2 + (pred[:, 1:2] - batch["data_W"]) ** 2).mean()
        loss.backward()
        if ref_cfg["optimizer"]["grad_clip"] is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), ref_cfg["optimizer"]["grad_clip"])
        optimizer.step()
        final_loss = float(loss.detach())
        if np.isfinite(final_loss):
            running_min = min(running_min, final_loss)
        elif diverged_step is None:
            diverged_step = step
            break

    return {"model": model, "final_loss": final_loss, "diverged_step": diverged_step}


def run_one_point(basis: str, G: int, seed: int, ref_cfg: dict, ref: dict, domain: Domain, params: AlievPanfilovParams, stim: StimulusProtocol, sampler: CollocationSampler) -> dict:
    name = f"{basis}_G{G}_seed{seed}"
    t0 = time.time()
    train_result = train_data_only(basis, G, seed, ref_cfg, ref, domain, sampler)
    runtime_s = time.time() - t0
    diverged = train_result["diverged_step"] is not None

    row = {"basis": basis, "is_local": BASIS_REGISTRY[basis]["is_local"], "G": G, "seed": seed,
           "diverged": diverged, "final_train_loss": train_result["final_loss"], "runtime_s": runtime_s,
           "eval_failed_reason": None}
    print(f"  [{name}] data-only fit: {'DIVERGED' if diverged else 'stable'}, "
          f"final_loss={train_result['final_loss']:.4e}, {runtime_s:.2f}s", flush=True)

    if diverged:
        row.update({"ell_c": float("nan")})
    else:
        try:
            points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=100, t_fixed=0.5 * domain.T, seed=seed)
            corr = compute_correlation_length(train_result["model"], points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device="cpu")
            row["ell_c"] = corr["ell_c"]
        except (RuntimeError, ValueError, FloatingPointError) as e:
            print(f"  [{name}] EVAL FAILED: {e}", flush=True)
            row["ell_c"] = float("nan")
            row["eval_failed_reason"] = str(e)

    with open(OUT_ROOT / "logs" / f"{name}.json", "w") as f:
        json.dump(row, f, indent=2, default=str)
    return row


def make_comparison_figure(intrinsic_fits: dict, trained_fits: dict, out_path: Path) -> None:
    bases_with_both = [b for b in BASES if b in intrinsic_fits and b in trained_fits]
    if not bases_with_both:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(bases_with_both))
    width = 0.35
    intrinsic_vals = [intrinsic_fits[b]["alpha"] for b in bases_with_both]
    trained_vals = [trained_fits[b]["alpha"] for b in bases_with_both]
    ax.bar(x - width / 2, intrinsic_vals, width, label="alpha_intrinsic (data-only fit)")
    ax.bar(x + width / 2, trained_vals, width, label="alpha_trained (full PINN, E1/E2)")
    ax.axhline(1.0, color="gray", linestyle=":", label="Theorem 1 baseline (alpha=1)")
    ax.set_xticks(x)
    ax.set_xticklabels(bases_with_both)
    ax.set_ylabel("fitted alpha")
    ax.set_title("E3: exponent decomposition -- intrinsic vs. trained")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})

    print(f"E3 intrinsic-scaling experiment: bases={BASES} x G={G_VALUES} x seeds={SEEDS} "
          f"({len(BASES) * len(G_VALUES) * len(SEEDS)} data-only fits, no physics residual in training)", flush=True)

    rows = []
    t_start = time.time()
    for basis in BASES:
        for G in G_VALUES:
            for seed in SEEDS:
                sampler = CollocationSampler(domain, ref["D"], ref["dx"], device="cpu", seed=seed)
                rows.append(run_one_point(basis, G, seed, ref_cfg, ref, domain, params, stim, sampler))
        print(f"=== basis {basis!r} complete, elapsed {(time.time() - t_start) / 60:.1f} min ===", flush=True)

    with open(OUT_ROOT / "all_runs_raw.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)

    intrinsic_fits = {basis: bootstrap_alpha_ci([r for r in rows if r["basis"] == basis], SEEDS) for basis in BASES}
    with open(OUT_ROOT / "fits.json", "w") as f:
        json.dump(intrinsic_fits, f, indent=2)

    trained_fits_path = REPO_ROOT / "results" / "basis_family_sweep" / "fits.json"
    trained_fits = json.loads(trained_fits_path.read_text()) if trained_fits_path.exists() else {}

    lines = [
        "# Phase 2 (E3): exponent decomposition -- intrinsic vs. trained\n",
        "`alpha_intrinsic`: fitted on models trained via pure supervised regression against the "
        "reference FD field (no physics residual in training -- see module docstring). "
        "`alpha_trained`: from `results/basis_family_sweep/fits.json` (E1/E2, full PINN training), "
        "if that sweep has completed by the time this report was written.\n",
        "| basis | locality | alpha_intrinsic | 95% CI (intrinsic) | R^2 (intrinsic) | alpha_trained | gap (trained - intrinsic) |",
        "|---|---|---|---|---|---|---|",
    ]
    for basis in BASES:
        fi = intrinsic_fits.get(basis, {})
        ft = trained_fits.get(basis, {})
        locality = "local" if BASIS_REGISTRY[basis]["is_local"] else "global"
        alpha_i = fi.get("alpha", float("nan"))
        alpha_t = ft.get("alpha", float("nan"))
        gap = alpha_t - alpha_i if np.isfinite(alpha_t) and np.isfinite(alpha_i) else float("nan")
        lines.append(
            f"| {basis} | {locality} | {alpha_i:.3f} | [{fi.get('ci_low', float('nan')):.3f}, "
            f"{fi.get('ci_high', float('nan')):.3f}] | {fi.get('r_squared', float('nan')):.3f} | "
            f"{alpha_t:.3f} | {gap:.3f} |"
        )
    lines.append("")
    if not trained_fits_path.exists():
        lines.append("**Note:** `results/basis_family_sweep/fits.json` did not exist yet when this "
                      "report was written (E1/E2 sweep still running) -- `alpha_trained` and the gap "
                      "column are placeholders (`nan`). Re-run this script's report-writing step, or "
                      "manually cross-reference the two `fits.json` files, once E1/E2 completes.\n")
    lines.append(
        "## Caveats\n"
        "- Pilot scope, same reductions as E1/E2: 6 G values, 3 seeds, one PDE.\n"
        "- The `ell_c` *estimator* is identical between this experiment and E1/E2 (both call "
        "`compute_correlation_length`, which uses `physics_residual` internally regardless of how "
        "the model was trained) -- only the *training procedure* differs, which is what makes the "
        "gap interpretable as a training contribution rather than an estimator artifact.\n"
        "- A data-only fit converging to a low regression loss does not guarantee it explores the "
        "same function class a physics-informed fit would explore off the sampled data points; "
        "this is a real limitation of calling `alpha_intrinsic` a clean baseline, not just a caveat.\n"
    )
    (OUT_ROOT / "report.md").write_text("\n".join(lines) + "\n")

    make_comparison_figure(intrinsic_fits, trained_fits, OUT_ROOT / "figures" / "e3_intrinsic_vs_trained.png")
    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. See results/intrinsic_scaling/report.md", flush=True)


if __name__ == "__main__":
    main()
