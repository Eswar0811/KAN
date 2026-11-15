"""Phase 2A, Task 6: systematic B-spline diagnostic (diagnose only -- no
hyperparameter changes).

Trains bspline and chebyshev (as a working-baseline comparison) at matched
(G, seed) points with full per-step instrumentation, to discriminate
between five candidate causes named in the Phase 2A prompt:

  1. implementation:        already checked in Phase 2 (partition-of-unity,
                             support width validated numerically -- see
                             scripts/kan_basis_functions.py's docstring
                             tests, not re-run here).
  2. optimization:          does the loss trajectory actually descend, or
                             plateau/oscillate?
  3. insufficient training: is the loss still decreasing at step 500, i.e.
                             would more steps plausibly help?
  4. numerical instability: are gradient norms exploding/erratic?
  5. correlation estimator: does the correlation decay curve fail to reach
                             the 1/e threshold within the sampled distance
                             range (an estimator-range issue), or does it
                             cross but noisily (an estimation-noise issue)?

This does NOT touch the running pilot sweeps (results/basis_family_sweep*,
separate process/output paths) and does NOT change any hyperparameter --
it only adds instrumentation around the *same* config.

Usage:
    python scripts/diagnose_bspline.py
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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.basis_probe import BasisProbeConfig, build_generic_kan
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.models.generic_kan_layer import GenericKANLayer
from src.models.losses import LossWeights, total_loss
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import CollocationSampler, Domain

OUT_DIR = REPO_ROOT / "results" / "bspline_diagnostic"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def instrumented_train(basis: str, G: int, seed: int, ref_cfg: dict, ref: dict, domain: Domain,
                        params: AlievPanfilovParams, stim: StimulusProtocol) -> dict:
    model = build_generic_kan(
        basis, tuple(ref_cfg["model"]["hidden_dims"]), G, domain,
        ref_cfg["model"]["init_scheme"], tuple(ref_cfg["model"]["output_bound"]), seed,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=ref_cfg["optimizer"]["lr"])
    sampler = CollocationSampler(domain, ref["D"], ref["dx"], device="cpu", seed=seed)
    weights = LossWeights()

    n_steps = ref_cfg["training_schedule"]["n_adam_steps"]
    trace = {"step": [], "loss_total": [], "grad_norm": []}
    layers = [m for m in model.modules() if isinstance(m, GenericKANLayer)]
    n_basis_per_layer = [l.coeffs.shape[-1] for l in layers]
    active_frac_trace = []  # fraction of each layer's coefficients with a nonzero gradient this step

    for step in range(n_steps):
        batch = sampler.sample_batch(
            ref_cfg["training_schedule"]["n_interior"], ref_cfg["training_schedule"]["n_ic"],
            ref_cfg["training_schedule"]["n_bc"], ref_cfg["training_schedule"]["n_data"], data_ref=ref,
        )
        optimizer.zero_grad()
        losses = total_loss(model, batch, params, stim, domain.Lx, weights)
        losses["total"].backward()
        if ref_cfg["optimizer"]["grad_clip"] is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), ref_cfg["optimizer"]["grad_clip"])

        if step % 25 == 0:
            active_fracs = []
            for layer in layers:
                if layer.coeffs.grad is not None:
                    nonzero = (layer.coeffs.grad.abs() > 1e-12).float().mean().item()
                    active_fracs.append(nonzero)
            active_frac_trace.append({"step": step, "active_frac_per_layer": active_fracs})

        grad_norm = sum(float(p.grad.detach().pow(2).sum()) for p in model.parameters() if p.grad is not None) ** 0.5
        optimizer.step()

        trace["step"].append(step)
        trace["loss_total"].append(float(losses["total"].detach()))
        trace["grad_norm"].append(grad_norm)

    points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=100, t_fixed=0.5 * domain.T, seed=seed)
    corr = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device="cpu")

    lookback = min(50, len(trace["loss_total"]) - 1)
    return {
        "basis": basis, "G": G, "seed": seed, "n_basis_per_layer": n_basis_per_layer,
        "loss_trajectory": trace["loss_total"], "grad_norm_trajectory": trace["grad_norm"],
        "active_frac_trace": active_frac_trace,
        "final_loss": trace["loss_total"][-1],
        "loss_decreasing_at_end": trace["loss_total"][-1] < trace["loss_total"][-lookback - 1] if lookback > 0 else None,
        "ell_c": corr["ell_c"], "ell_c_method": corr["method_used"],
        "bin_centers": corr["bin_centers"].tolist(), "mean_correlation": corr["mean_correlation"].tolist(),
        "max_grad_norm": max(trace["grad_norm"]), "grad_norm_final": trace["grad_norm"][-1],
    }


def main() -> None:
    with open(REPO_ROOT / "configs" / "reference" / "chebykan_reference.yaml") as f:
        ref_cfg = yaml.safe_load(f)
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})

    results = {}
    for basis in ["bspline", "chebyshev"]:
        for G, seed in [(8, 0), (8, 1), (20, 0)]:
            key = f"{basis}_G{G}_seed{seed}"
            print(f"Running {key} ...", flush=True)
            results[key] = instrumented_train(basis, G, seed, ref_cfg, ref, domain, params, stim)
            print(f"  final_loss={results[key]['final_loss']:.4e}, ell_c={results[key]['ell_c']}, "
                  f"max_grad_norm={results[key]['max_grad_norm']:.3e}", flush=True)

    with open(OUT_DIR / "diagnostic_runs.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Figure: loss trajectories
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for key, r in results.items():
        style = "-" if "bspline" in key else "--"
        axes[0].plot(r["loss_trajectory"], style, label=key, alpha=0.8)
        axes[1].plot(r["grad_norm_trajectory"], style, label=key, alpha=0.8)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Adam step")
    axes[0].set_ylabel("total loss")
    axes[0].set_title("Loss trajectory: bspline (solid) vs chebyshev (dashed)")
    axes[0].legend(fontsize=6)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Adam step")
    axes[1].set_ylabel("global grad norm (pre-clip)")
    axes[1].set_title("Gradient norm trajectory")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "loss_and_grad_trajectories.png", dpi=150)
    plt.close(fig)

    # Figure: correlation decay curves
    fig, ax = plt.subplots(figsize=(7, 5))
    for key, r in results.items():
        style = "-o" if "bspline" in key else "--s"
        bc, mc = np.array(r["bin_centers"]), np.array(r["mean_correlation"])
        valid = np.isfinite(mc)
        ax.plot(bc[valid], mc[valid], style, label=f"{key} (ell_c={r['ell_c']})", alpha=0.8, markersize=3)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_xlabel("distance")
    ax.set_ylabel("mean cosine correlation")
    ax.set_title("Correlation decay curves: bspline vs chebyshev")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "correlation_decay_curves.png", dpi=150)
    plt.close(fig)

    print(f"\nDone. See {OUT_DIR}/diagnostic_runs.json and figures.")


if __name__ == "__main__":
    main()
