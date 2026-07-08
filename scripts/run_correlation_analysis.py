"""Stage 4 entry point: load a trained PINN checkpoint and generate the full
gradient correlation analysis (correlation matrix, distance matrix, decay
curve, ell_c estimate, gradient-norm histogram) automatically.

Reuses train_pinn.py's build_model()/select_run() rather than reimplementing
checkpoint loading -- a checkpoint only stores the state_dict, so this script
needs the same training config that produced it to know the architecture
(model.type, hidden_dims, degree) and which dataset instance to probe.

Usage:
    python scripts/run_correlation_analysis.py \\
        --config configs/train_mlp_pinn.yaml \\
        --checkpoint results/checkpoints/mlp_pinn_ap_homogeneous_final.pt

    python scripts/run_correlation_analysis.py \\
        --config configs/train_chebykan_pinn.yaml \\
        --checkpoint results/checkpoints/chebykan_pinn_ap_homogeneous_g8_latest.pt \\
        --n-points 200 --n-bins 20 --method threshold
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.diagnostics.visualize_correlation import generate_all_plots
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.train_pinn import build_model
from src.utils.dataset import select_run
from src.utils.sampler import Domain


def load_trained_model(config_path: Path, checkpoint_path: Path, device: str) -> tuple[torch.nn.Module, dict, dict]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ds_cfg = cfg["dataset"]
    data_dir = REPO_ROOT / ds_cfg["data_dir"]
    train_run = select_run(data_dir, **ds_cfg["train"])
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}

    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))

    model = build_model(cfg["model"], domain)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state"]

    n_nan = sum(torch.isnan(v).sum().item() for v in state_dict.values() if torch.is_floating_point(v))
    if n_nan > 0:
        raise ValueError(
            f"{checkpoint_path} has {n_nan} NaN weight values (a corrupted/diverged checkpoint) "
            "-- pick a different checkpoint (e.g. the '_latest' one from before divergence)."
        )

    model.load_state_dict(state_dict)
    model.to(device)

    return model, cfg, ref, domain


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="training config that produced the checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n-points", type=int, default=150)
    parser.add_argument("--n-bins", type=int, default=20)
    parser.add_argument("--method", type=str, default="threshold", choices=["threshold", "exponential", "spline"])
    parser.add_argument("--t-fraction", type=float, default=0.5, help="probe time as a fraction of the run's total duration")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="results/correlation")
    parser.add_argument("--prefix", type=str, default=None, help="output filename prefix; defaults to the checkpoint's run_name")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = cfg["trainer"]["device"]

    model, cfg, ref, domain = load_trained_model(Path(args.config), Path(args.checkpoint), device)
    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])

    t_fixed = args.t_fraction * domain.T
    points = sample_spatial_points(domain, ref["D"], ref["dx"], args.n_points, t_fixed, seed=args.seed)

    print(f"Model: {cfg['model']['type']}, checkpoint: {args.checkpoint}")
    print(f"Probing {args.n_points} points at t={t_fixed:.2f} (domain: Lx={domain.Lx:.2f}, Ly={domain.Ly:.2f}, T={domain.T:.2f})")

    result = compute_correlation_length(
        model,
        points,
        params,
        stim,
        domain.Lx,
        n_bins=args.n_bins,
        method=args.method,
        batch_size=args.batch_size,
        device=device,
    )

    print(f"n_parameters: {result['n_parameters']}")
    print(f"gradient_norms: mean={result['gradient_norms'].mean():.4e}, std={result['gradient_norms'].std():.4e}")
    print(f"ell_c = {result['ell_c']:.4f} (method: {result['method_used']})")
    print("NOTE: this is the gradient correlation length only -- Stage 5 compares it against the physical front width.")

    prefix = args.prefix or cfg["trainer"]["run_name"]
    paths = generate_all_plots(result, out_dir=args.out_dir, prefix=prefix)
    for name, path in paths.items():
        print(f"Saved {name} -> {path}")

    np.savez_compressed(
        Path(args.out_dir) / f"{prefix}_correlation_result.npz",
        correlation_matrix=result["correlation_matrix"],
        distance_matrix=result["distance_matrix"],
        bin_centers=result["bin_centers"],
        mean_correlation=result["mean_correlation"],
        std_correlation=result["std_correlation"],
        counts=result["counts"],
        gradient_norms=result["gradient_norms"],
        ell_c=result["ell_c"],
        n_points=result["n_points"],
        n_parameters=result["n_parameters"],
    )
    print(f"Saved raw result arrays -> {Path(args.out_dir) / f'{prefix}_correlation_result.npz'}")


if __name__ == "__main__":
    main()
