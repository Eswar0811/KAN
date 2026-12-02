"""Unit tests for src/security/forgery.py -- the null-space (physics-legal)
forgery constructor.

The load-bearing claim these tests protect is the gauge mechanism: for a
faked (healthy-looking) state, the governing-equation residual is large under
the WRONG (true ischemic) diffusivity but collapses under the co-adjusted
(healthy) diffusivity -- i.e. the forgery can be hidden by co-adjusting the
unobserved D, which is exactly what makes it invisible to the residual
detector (see docs/NULLSPACE_THEORY.md).

To stay fast and self-contained the tests fit a small FieldTwin to the
on-disk healthy reference for a few hundred steps (the field IS a monodomain
solution, so even a light data-only fit inherits a low residual under its own
D). If the healthy counterpart isn't present, the fit-dependent test skips
with a clear message rather than failing.

Run with `pytest tests/test_forgery.py` or `python tests/test_forgery.py`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.security.forgery import (
    claimed_D_cfg,
    fit_field_twin,
    gauge_residual_sweep,
    load_reference,
    residual_at_points,
    true_D_cfg,
)

ISCHEMIC_DIR = REPO_ROOT / "data/ischemic_reference/sample_001"
HEALTHY_DIR = REPO_ROOT / "data/ischemic_reference/healthy_counterpart"
FRONT_WINDOW = (4.0, 11.0)


def test_claimed_D_cfg_gauge_endpoints():
    """The gauge parameter interpolates the claimed patch conductivity: at the
    true ischemic value it reproduces the true D geometry; at healthy_D it
    makes the field homogeneous (attacker claims 'no low-D patch here')."""
    ref = load_reference(ISCHEMIC_DIR)
    d = ref.diffusion
    true_cfg = true_D_cfg(ref)
    claimed_isch = claimed_D_cfg(ref, d["ischemic_D"])
    claimed_heal = claimed_D_cfg(ref, d["healthy_D"])

    assert claimed_isch.ischemic_D == true_cfg.ischemic_D
    assert claimed_isch.patch_radius == true_cfg.patch_radius
    # homogeneous claim: patch conductivity equals far-field conductivity
    assert claimed_heal.ischemic_D == claimed_heal.healthy_D == d["healthy_D"]


def test_gauge_mechanism_hides_the_forgery():
    """Core null-space claim: a faked healthy state has a LARGE residual under
    the true (low) D and a SMALL residual under a co-adjusted (healthy) D, and
    the gauge sweep finds a minimum well below the naive (true-D) endpoint."""
    if not HEALTHY_DIR.exists():
        print("SKIP: healthy counterpart reference not present "
              "(generate it once; see scripts/phaseA_nullspace_synthetic.py).")
        return

    ref_isch = load_reference(ISCHEMIC_DIR)
    ref_heal = load_reference(HEALTHY_DIR, metadata_source=ISCHEMIC_DIR / "metadata.json")

    twin_heal, rep = fit_field_twin(ref_heal, pacing_value=1.0, steps=1500, seed=0)
    assert rep.final_data_loss < 5e-3, f"healthy twin did not fit (data_loss={rep.final_data_loss})"

    rng = np.random.default_rng(0)
    n = 3000
    x = rng.uniform(0, ref_isch.L, n).astype(np.float32)
    y = rng.uniform(0, ref_isch.L, n).astype(np.float32)
    t = rng.uniform(*FRONT_WINDOW, n).astype(np.float32)

    r_naive = residual_at_points(twin_heal, true_D_cfg(ref_isch), ref_isch, x, y, t)          # faked V, TRUE low D
    r_forge = residual_at_points(twin_heal, claimed_D_cfg(ref_isch, ref_isch.diffusion["healthy_D"]),
                                 ref_isch, x, y, t)                                            # faked V, co-adjusted D

    mean_naive, mean_forge = float(r_naive.mean()), float(r_forge.mean())
    print(f"mean residual: naive(true D)={mean_naive:.5f}  forgery(co-adjusted D)={mean_forge:.5f}  "
          f"ratio={mean_naive / max(mean_forge, 1e-12):.1f}x")
    assert np.all(np.isfinite(r_naive)) and np.all(np.isfinite(r_forge))
    # co-adjusting the gauge must remove a clear majority of the residual
    assert mean_forge < 0.5 * mean_naive, "co-adjusted D did not reduce the residual (gauge mechanism failed)"

    # the gauge sweep's minimum sits well below its naive endpoint
    claimed = np.linspace(ref_isch.diffusion["ischemic_D"], ref_isch.diffusion["healthy_D"], 15)
    sweep = gauge_residual_sweep(twin_heal, ref_isch, claimed, FRONT_WINDOW, seed=0)
    naive_end = float(sweep["mean_in_patch_residual"][0])
    print(f"gauge sweep: naive end={naive_end:.5f} -> min={sweep['min_in_patch_residual']:.5f} "
          f"at claimed_D={sweep['best_claimed_D']:.3f}")
    assert sweep["min_in_patch_residual"] < 0.5 * naive_end, "gauge sweep found no invisibility minimum"
    assert sweep["best_claimed_D"] > ref_isch.diffusion["ischemic_D"], "best gauge should move D away from true ischemic"


if __name__ == "__main__":
    from tests._runner import run_module_tests

    run_module_tests(sys.modules[__name__])
