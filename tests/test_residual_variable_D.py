"""Unit test for src/twin/residual.py's `monodomain_residual` against the
Phase 0 ischemic-reference dataset (data/ischemic_reference/sample_001/).

This is a correctness check of the residual FORMULA, not of a trained
PINN: it fits a small `ConditionalEPPINN` directly to sampled
(x, y, t) -> (V, W) points from the FD reference via pure data MSE (a
"tiny interpolation model", per the spec) -- no physics loss is used to fit
it. Since the FD reference itself satisfies the governing PDE (up to
discretization + the conservative-vs-non-conservative form mismatch
documented in src/twin/residual.py's module docstring), an interpolant
that fits the data well should show a small physics residual everywhere,
including inside the ischemic patch -- if `monodomain_residual` had a sign
error, a missing term, or an unintended dependence, this would blow up in a
way plain data-fit error would not.

Run with `pytest tests/test_residual_variable_D.py` or
`python tests/test_residual_variable_D.py`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.generators.ischemic_patch import circular_patch_mask
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.twin.ep_pinn import ConditionalEPPINN, make_pacing_tensor
from src.twin.residual import CircularPatchD, monodomain_residual

DATA_DIR = REPO_ROOT / "data" / "ischemic_reference" / "sample_001"

# Tolerances picked from this test's own measured output (see the module
# docstring of src/twin/residual.py for why the patch residual is expected
# to be systematically larger than the healthy-region residual, not zero):
# an interpolant fit with only a few hundred Adam steps on a few thousand
# points won't match FD-solver precision, so these are generous by design
# -- this test is a formula-correctness smoke test, not a convergence
# benchmark for a production twin (that's Phase 1's job, with its own
# `ratio < 3` gate in scripts/phase1_clean_twin.py).
MAX_HEALTHY_RESIDUAL = 2.0
MAX_PATCH_RESIDUAL = 8.0
MAX_PATCH_TO_HEALTHY_RATIO = 15.0


def _load_reference() -> dict:
    with open(DATA_DIR / "metadata.json") as f:
        meta = json.load(f)
    V = np.load(DATA_DIR / "voltage.npy")
    W = np.load(DATA_DIR / "recovery.npy")
    D = np.load(DATA_DIR / "diffusion.npy")
    n_frames = V.shape[0]
    dt, save_every = meta["dt"], meta["save_every"]
    t = np.arange(n_frames) * dt * save_every
    return {"V": V, "W": W, "D": D, "t": t, "meta": meta}


def _sample_points(ref: dict, n: int, seed: int = 0) -> dict:
    """Uniformly sample n (x, y, t, V, W) tuples, mirroring
    src.utils.sampler.CollocationSampler.sample_data's index->coordinate
    convention (x = j*dx, y = i*dx)."""
    rng = np.random.default_rng(seed)
    V, W, t_arr = ref["V"], ref["W"], ref["t"]
    n_frames, ny, nx = V.shape
    dx = ref["meta"]["dx"]

    frame_idx = rng.integers(0, n_frames, size=n)
    i_idx = rng.integers(0, ny, size=n)
    j_idx = rng.integers(0, nx, size=n)

    return {
        "x": (j_idx * dx).astype(np.float32),
        "y": (i_idx * dx).astype(np.float32),
        "t": t_arr[frame_idx].astype(np.float32),
        "V": V[frame_idx, i_idx, j_idx].astype(np.float32),
        "W": W[frame_idx, i_idx, j_idx].astype(np.float32),
        "i_idx": i_idx,
        "j_idx": j_idx,
    }


def _fit_tiny_interpolation_model(ref: dict, pacing_value: float, n_points: int = 3000, n_steps: int = 400) -> torch.nn.Module:
    torch.manual_seed(0)
    pts = _sample_points(ref, n_points, seed=0)
    x = torch.as_tensor(pts["x"]).unsqueeze(-1)
    y = torch.as_tensor(pts["y"]).unsqueeze(-1)
    t = torch.as_tensor(pts["t"]).unsqueeze(-1)
    V = torch.as_tensor(pts["V"]).unsqueeze(-1)
    W = torch.as_tensor(pts["W"]).unsqueeze(-1)
    pacing = make_pacing_tensor(pacing_value, n_points)

    model = ConditionalEPPINN(hidden_dims=(64, 64))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(n_steps):
        optimizer.zero_grad()
        out = model(x, y, t, pacing)
        loss = ((out[:, 0:1] - V) ** 2 + (out[:, 1:2] - W) ** 2).mean()
        loss.backward()
        optimizer.step()
    return model


def test_monodomain_residual_small_everywhere_including_patch():
    ref = _load_reference()
    meta = ref["meta"]
    pacing_value = meta["stimulus"]["amplitude"]

    model = _fit_tiny_interpolation_model(ref, pacing_value)

    # Held-out evaluation points, different seed from the training sample.
    eval_pts = _sample_points(ref, n=800, seed=1)
    grid_size = meta["grid_size"]
    dx = meta["dx"]
    diff_cfg = meta["diffusion"]

    inside_patch = circular_patch_mask(
        grid_size, dx, diff_cfg["patch_radius"], diff_cfg["patch_center"][0], diff_cfg["patch_center"][1]
    )
    is_patch = inside_patch[eval_pts["i_idx"], eval_pts["j_idx"]]

    x = torch.as_tensor(eval_pts["x"]).unsqueeze(-1)
    y = torch.as_tensor(eval_pts["y"]).unsqueeze(-1)
    t = torch.as_tensor(eval_pts["t"]).unsqueeze(-1)
    pacing = make_pacing_tensor(pacing_value, len(eval_pts["x"]))

    params = AlievPanfilovParams(**meta["model_params"])
    stim = StimulusProtocol(**meta["stimulus"])
    D_cfg = CircularPatchD(
        healthy_D=diff_cfg["healthy_D"],
        ischemic_D=diff_cfg["ischemic_D"],
        patch_radius=diff_cfg["patch_radius"],
        patch_center_x=diff_cfg["patch_center"][0],
        patch_center_y=diff_cfg["patch_center"][1],
        interface_width=diff_cfg["interface_width"],
    )
    Lx = (grid_size - 1) * dx

    r_V, r_W = monodomain_residual(model, x, y, t, pacing, params, stim, Lx, D_cfg)
    sq_residual = (r_V**2 + r_W**2).detach().numpy().ravel()

    assert np.all(np.isfinite(sq_residual)), "residual contains non-finite values"

    healthy_residual = sq_residual[~is_patch]
    patch_residual = sq_residual[is_patch]
    assert len(healthy_residual) > 0 and len(patch_residual) > 0, "eval sample must cover both regions"

    mean_healthy = float(healthy_residual.mean())
    mean_patch = float(patch_residual.mean())
    ratio = mean_patch / max(mean_healthy, 1e-12)

    print(f"mean_healthy={mean_healthy:.4f} mean_patch={mean_patch:.4f} ratio={ratio:.2f}")

    assert mean_healthy < MAX_HEALTHY_RESIDUAL, f"healthy-region residual too large: {mean_healthy}"
    assert mean_patch < MAX_PATCH_RESIDUAL, f"patch residual too large: {mean_patch}"
    assert ratio < MAX_PATCH_TO_HEALTHY_RATIO, f"patch/healthy residual ratio too large: {ratio}"


if __name__ == "__main__":
    from tests._runner import run_module_tests

    run_module_tests(sys.modules[__name__])
