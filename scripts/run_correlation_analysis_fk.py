"""Stage 9, Part 5: Fenton-Karma correlation analysis -- generates the same
four-panel gradient-correlation figure set (correlation matrix, distance
matrix, decay curve, gradient-norm histogram) as
scripts/run_correlation_analysis.py, for the degree=12 and degree=48
checkpoints already trained by run_grid_sweep_fk.py.

Global ell_c and the local (per-patch) ell_c/certificate map are already
computed by run_grid_sweep_fk.py (evaluate_model) and
run_flagship_experiments_fk.py (Experiment C) respectively -- this script's
own job is purely the visual/diagnostic decay-curve analysis, reusing
src/diagnostics/visualize_correlation.py's plotting functions completely
unmodified (they only consume compute_correlation_length()'s output dict,
with no PDE-specific content at all).

Usage:
    python scripts/run_correlation_analysis_fk.py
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

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_grid_sweep_fk import load_reference_config
from src.diagnostics.correlation_length_fk import compute_correlation_length, sample_spatial_points
from src.diagnostics.visualize_correlation import generate_all_plots
from src.diagnostics.stability_probe_fk import build_chebykan
from src.solvers.aliev_panfilov_fd import StimulusProtocol
from src.solvers.fenton_karma_fd import FentonKarmaParams
from src.utils.dataset_fk import select_run
from src.utils.sampler import Domain

OUT_DIR = REPO_ROOT / "results" / "fenton_karma" / "correlation"
REF_CFG = load_reference_config()


def run_for_degree(degree: int, ref: dict, domain: Domain, params: FentonKarmaParams, stim: StimulusProtocol) -> dict:
    ckpt_path = REPO_ROOT / "results" / "fenton_karma" / "grid_sweep" / "models" / f"degree{degree}_seed0.pt"
    model = build_chebykan(
        tuple(REF_CFG["model"]["hidden_dims"]), degree, domain, REF_CFG["model"]["init_scheme"], tuple(REF_CFG["model"]["output_bound"]), seed=0
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    t_fixed = 0.5 * domain.T
    points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=150, t_fixed=t_fixed, seed=0)

    print(f"[degree={degree}] probing {len(points['x'])} points at t={t_fixed:.2f} (Lx={domain.Lx:.2f}, Ly={domain.Ly:.2f}, T={domain.T:.2f})")
    result = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=20, method="threshold", batch_size=32, device="cpu")

    print(f"[degree={degree}] n_parameters={result['n_parameters']}, ell_c={result['ell_c']:.4f} (method={result['method_used']})")

    prefix = f"fk_chebykan_degree{degree}"
    paths = generate_all_plots(result, out_dir=OUT_DIR, prefix=prefix)
    for name, path in paths.items():
        print(f"  saved {name} -> {path}")

    np.savez_compressed(
        OUT_DIR / f"{prefix}_correlation_result.npz",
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

    return {"degree": degree, "ell_c": float(result["ell_c"]), "method_used": result["method_used"], "n_parameters": int(result["n_parameters"])}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds_cfg = REF_CFG["dataset"]
    train_run = select_run(REPO_ROOT / ds_cfg["data_dir"], ds_cfg["split"], **ds_cfg["select"])
    ref = {"u": train_run["u"], "v": train_run["v"], "w": train_run["w"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    n_frames, ny, nx = ref["u"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = FentonKarmaParams(**REF_CFG["model_params"])
    stim = StimulusProtocol(**REF_CFG["stimulus"])

    summary = [run_for_degree(d, ref, domain, params, stim) for d in [12, 48]]
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote summary -> {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
