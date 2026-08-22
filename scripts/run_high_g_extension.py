"""Phase 2B, Task 2 follow-up: high-G extension test.

`docs/THEOREM_ASSUMPTION_AUDIT.md` found that restricting the AP/FK/E3
pilot sweeps to the asymptotic-regime G values (G>=12, where support width
< 33% of the domain) collapses or reverses B-spline's apparent positive
scaling. This script directly tests whether the geometric law (Theorem 1)
emerges once genuinely deep in the asymptotic regime, by adding G=48 and
G=64 (support/domain ratios 8.3% and 6.25% for B-spline; 2.1% and 1.6% for
Gaussian-bump -- both meaningfully smaller than G=32's already-small
ratios) for the two local bases, on Aliev-Panfilov only (per the scoped
Phase 2B decision -- FK/Chebyshev/poly are not re-run here).

Writes results/basis_family_sweep/high_g_extension_raw.json, kept
SEPARATE from the original all_runs_raw.json (the finalized Phase 2A
pilot artifact is not touched or mutated).

Usage:
    python scripts/run_high_g_extension.py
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_basis_family_sweep import load_reference_config, run_one_point
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain

BASES = ["bspline", "gaussian_bump"]
G_VALUES = [48, 64]
SEEDS = [0, 1, 2]

OUT_PATH = REPO_ROOT / "results" / "basis_family_sweep" / "high_g_extension_raw.json"


def main() -> None:
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})

    print(f"High-G extension: bases={BASES} x G={G_VALUES} x seeds={SEEDS} "
          f"({len(BASES) * len(G_VALUES) * len(SEEDS)} runs), AP only", flush=True)

    rows = []
    t_start = time.time()
    for basis in BASES:
        for G in G_VALUES:
            for seed in SEEDS:
                rows.append(run_one_point(basis, G, seed, ref_cfg, ref, domain, params, stim))
        print(f"=== basis {basis!r} complete, elapsed {(time.time() - t_start) / 60:.1f} min ===", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump(rows, f, indent=2, default=str)
    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. Wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
