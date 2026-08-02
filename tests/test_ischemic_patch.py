"""Unit tests for src/generators/ischemic_patch.py and
scripts/generate_ischemic_dataset.py (Phase 0: ischemic-patch reference
generator). Run with `pytest tests/test_ischemic_patch.py` or
`python tests/test_ischemic_patch.py`.

Deviates from this repo's other tests/test_*.py files in one way: it inserts
the repo root onto sys.path explicitly, rather than relying on the invoking
shell's cwd/PYTHONPATH -- added defensively since this file also needs to
import scripts/generate_ischemic_dataset.py (a script, not a src/ package),
and no conftest.py/pytest.ini in this repo declares a fixed import root.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.diagnostics.cardiac_metrics import activation_time_map
from src.generators.ischemic_patch import build_circular_patch_D, circular_patch_mask, verify_conduction_block
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol


# ---------------------------------------------------------------------------
# Part 1: variable diffusion support (already present in AlievPanfilovSolver
# via D_field_override -- these tests confirm that existing behavior, not new
# code, since Part 1 of the spec required no solver changes).
# ---------------------------------------------------------------------------

def test_solver_accepts_scalar_diffusion_unchanged():
    # tissue_type="homogeneous" (no D_field_override) must still work exactly
    # as before -- backward compatibility check.
    cfg = SolverConfig(nx=16, ny=16, dx=0.5, dt=0.01, D_healthy=1.0, tissue_type="homogeneous", t_total=0.05, save_every=1)
    solver = AlievPanfilovSolver(cfg)
    assert solver.D.shape == (16, 16)
    assert np.allclose(solver.D, 1.0)


def test_solver_accepts_2d_diffusion_map():
    D_field = np.linspace(0.1, 1.0, 16 * 16).reshape(16, 16)
    cfg = SolverConfig(nx=16, ny=16, dx=0.5, dt=0.01, D_healthy=1.0, tissue_type="homogeneous", t_total=0.05, save_every=1)
    solver = AlievPanfilovSolver(cfg, D_field_override=D_field)
    assert np.allclose(solver.D, D_field)
    result = solver.run()
    assert result["V"].shape[1:] == (16, 16)
    assert np.isfinite(result["V"]).all()


# ---------------------------------------------------------------------------
# Part 2: circular ischemic patch generator
# ---------------------------------------------------------------------------

def test_circular_patch_D_far_field_is_healthy():
    D = build_circular_patch_D(grid_size=64, dx=0.1, healthy_D=1.0, ischemic_D=0.01, patch_radius=0.1,
                                patch_center_x=0.5, patch_center_y=0.5, interface_width=0.3)
    # Corners are far from a small centered patch -> should sit at healthy_D.
    assert np.isclose(D[0, 0], 1.0, atol=1e-6)
    assert np.isclose(D[-1, -1], 1.0, atol=1e-6)


def test_circular_patch_D_center_is_ischemic():
    D = build_circular_patch_D(grid_size=64, dx=0.1, healthy_D=1.0, ischemic_D=0.01, patch_radius=0.2,
                                patch_center_x=0.5, patch_center_y=0.5, interface_width=0.3)
    cx = cy = 31  # near-center pixel for a 64-point grid
    assert np.isclose(D[cy, cx], 0.01, atol=1e-3)


def test_circular_patch_is_radially_symmetric():
    D = build_circular_patch_D(grid_size=65, dx=0.1, healthy_D=1.0, ischemic_D=0.05, patch_radius=0.2,
                                patch_center_x=0.5, patch_center_y=0.5, interface_width=0.3)
    # 65 points -> center pixel exactly at index 32; check reflection symmetry.
    assert np.allclose(D, D[::-1, :])  # symmetric about horizontal mid-line
    assert np.allclose(D, D[:, ::-1])  # symmetric about vertical mid-line


def test_circular_patch_center_is_configurable():
    D = build_circular_patch_D(grid_size=64, dx=0.1, healthy_D=1.0, ischemic_D=0.01, patch_radius=0.1,
                                patch_center_x=0.2, patch_center_y=0.8, interface_width=0.2)
    # Ischemic conductivity should appear near the configured off-center
    # location, not at the domain center.
    ix, iy = int(0.2 * 63), int(0.8 * 63)
    assert D[iy, ix] < 0.5
    assert D[31, 31] > 0.9  # domain center should be (near) healthy, since the patch moved away from it


def test_circular_patch_mask_matches_radius():
    grid_size, dx, radius = 101, 0.1, 0.2
    mask = circular_patch_mask(grid_size, dx, radius, patch_center_x=0.5, patch_center_y=0.5)
    L = (grid_size - 1) * dx
    R_px = radius * L / dx
    # center pixel must be inside; a far corner must be outside.
    assert mask[50, 50]
    assert not mask[0, 0]
    # mask area should roughly match pi*R^2 (in pixels), loose tolerance for discretization.
    expected_area = np.pi * R_px**2
    assert abs(mask.sum() - expected_area) / expected_area < 0.15


# ---------------------------------------------------------------------------
# Part 5 (reused, not reimplemented): activation-time integration with the
# new patch geometry.
# ---------------------------------------------------------------------------

def test_activation_time_map_reused_with_patch_geometry():
    # Synthetic V: a wave that activates left-to-right, later times further right.
    ny = nx = 32
    n_frames = 10
    V = np.zeros((n_frames, ny, nx))
    for frame in range(n_frames):
        V[frame, :, : frame * 3] = 1.0  # activation front moves right over time
    t = np.arange(n_frames, dtype=float)
    act_map = activation_time_map(V, t, threshold=0.5)
    assert act_map.shape == (ny, nx)
    assert np.isnan(act_map[:, -1]).all()  # far right column never reached 0.5 in this synthetic example
    assert act_map[0, 0] == 1.0  # leftmost column first activates at frame 1 (frame*3=3 columns set); frame 0 sets none


# ---------------------------------------------------------------------------
# Part 6: automatic block verification -- the four classification branches.
# ---------------------------------------------------------------------------

def _synthetic_activation_map(ny_nx: int, activated_x_fraction: float) -> np.ndarray:
    """Activation map where columns [0, activated_x_fraction*ny_nx) are
    activated (finite) and the rest are NaN (never activated) -- a simple
    stand-in for 'the wave got this far and no further'."""
    act = np.full((ny_nx, ny_nx), np.nan)
    cutoff = int(activated_x_fraction * ny_nx)
    act[:, :cutoff] = np.linspace(0, 1, cutoff)[None, :]
    return act


def test_block_verification_stimulus_failed():
    # Wave dies almost immediately -- doesn't even reach the "before-patch" region.
    act = _synthetic_activation_map(64, activated_x_fraction=0.05)
    result = verify_conduction_block(act, dx=0.1, patch_center_x=0.5, patch_center_y=0.5, patch_radius=0.15)
    assert result["classification"] == "stimulus_failed_to_propagate"
    assert result["block_verified"] is False


def test_block_verification_conduction_block_before_patch():
    # Wave reaches partway but stalls before even reaching the patch interior.
    act = _synthetic_activation_map(64, activated_x_fraction=0.30)
    result = verify_conduction_block(act, dx=0.1, patch_center_x=0.6, patch_center_y=0.5, patch_radius=0.1)
    assert result["classification"] == "conduction_block_before_patch"
    assert result["block_verified"] is False


def test_block_verification_true_conduction_block():
    # Wave reaches the patch interior but not beyond it -> a genuine block.
    act = _synthetic_activation_map(64, activated_x_fraction=0.55)
    result = verify_conduction_block(act, dx=0.1, patch_center_x=0.5, patch_center_y=0.5, patch_radius=0.1)
    assert result["patch_reached"] is True
    assert result["beyond_patch_activated"] is False
    assert result["classification"] == "conduction_block"
    assert result["block_verified"] is True


def test_block_verification_slowed_conduction():
    # Wave reaches all the way past the patch -> slowed, not blocked.
    act = _synthetic_activation_map(64, activated_x_fraction=0.95)
    result = verify_conduction_block(act, dx=0.1, patch_center_x=0.5, patch_center_y=0.5, patch_radius=0.1)
    assert result["beyond_patch_activated"] is True
    assert result["classification"] == "slowed_conduction"
    assert result["block_verified"] is False


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

def test_config_loading():
    from scripts.generate_ischemic_dataset import load_config
    cfg = load_config(REPO_ROOT / "configs" / "ischemic_patch.yaml")
    assert cfg["grid_size"] > 0
    assert cfg["tissue_type"] in ("ischemic", "homogeneous")
    assert 0.0 < cfg["diffusion"]["patch_radius"] <= 0.5
    assert len(cfg["diffusion"]["patch_center"]) == 2


# ---------------------------------------------------------------------------
# Dataset generation (fast end-to-end smoke test -- tiny grid/time, NOT the
# production scale, and cleans up its own output directory afterward so it
# doesn't pollute data/ischemic_reference/).
# ---------------------------------------------------------------------------

def test_dataset_generation_end_to_end_smoke():
    from scripts.generate_ischemic_dataset import save_sample

    tiny_cfg = dict(
        seed=0, grid_size=24, dx=0.3, dt=0.01, simulation_time=0.5, save_every=5,
        model_params=dict(k=8.0, a=0.15, eps0=0.002, mu1=0.2, mu2=0.3),
        stimulus_location="left_edge",
        stimulus=dict(amplitude=1.0, width_frac=0.1, t_on=0.0, t_off=2.0, repeat_every=None),
        diffusion=dict(healthy_D=1.0, ischemic_D=0.01, patch_radius=0.25, patch_center=[0.5, 0.5], interface_width=0.3),
        activation_threshold=0.5,
        block_verification=dict(min_activated_fraction=0.5, require_verified_block=False),
        tissue_type="ischemic",
        output=dict(root_dir="data/ischemic_reference/_test_tmp", n_samples=1),
    )
    out_dir = REPO_ROOT / "data" / "ischemic_reference" / "_test_tmp"
    if out_dir.exists():
        shutil.rmtree(out_dir)  # clean any stale state from a prior failed run -- ONLY the
        # _test_tmp subdirectory, never its parent (data/ischemic_reference/ holds real
        # reference samples from scripts/generate_ischemic_dataset.py -- removing the parent
        # here previously wiped those out; see the Phase 0 deliverables report for the incident).
    try:
        result = save_sample(tiny_cfg, sample_idx=1, seed=0)
        sample_dir = Path(result["out_dir"])
        assert (sample_dir / "voltage.npy").exists()
        assert (sample_dir / "recovery.npy").exists()
        assert (sample_dir / "diffusion.npy").exists()
        assert (sample_dir / "activation_time.npy").exists()
        assert (sample_dir / "metadata.json").exists()
        assert (sample_dir / "figures" / "diffusion_map.png").exists()
        assert (sample_dir / "figures" / "voltage_frames.gif").exists()
        V = np.load(sample_dir / "voltage.npy")
        assert np.isfinite(V).all()
        assert "block_verification" in result["metadata"]
    finally:
        if out_dir.exists():
            shutil.rmtree(out_dir)


if __name__ == "__main__":
    from tests._runner import run_module_tests

    run_module_tests(sys.modules[__name__])
