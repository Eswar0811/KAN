"""Phase 0: ischemic-patch reference-dataset generator.

Generates the ground-truth conduction-block dataset that future
backdoor-security experiments will use as their reference. Pipeline:

    1. load configs/ischemic_patch.yaml (or a path passed as argv[1])
    2. build a circular ischemic-patch diffusion map (src.generators.ischemic_patch)
    3. run the existing, UNMODIFIED AlievPanfilovSolver via its existing
       D_field_override parameter (no solver changes were needed -- see
       src/generators/ischemic_patch.py's module docstring)
    4. compute activation time (src.diagnostics.cardiac_metrics, reused as-is)
    5. run automatic conduction-block verification (Part 6) and reject
       (abort, do not save) a failed sample if the config requires a
       verified block
    6. save voltage.npy / recovery.npy / diffusion.npy / activation_time.npy /
       metadata.json + figures/ under data/ischemic_reference/sample_%03d/

Supports batch generation via output.n_samples in the config (each sample's
seed is config seed + sample index, so the batch is itself reproducible from
one config).

Usage:
    python scripts/generate_ischemic_dataset.py                       # uses configs/ischemic_patch.yaml
    python scripts/generate_ischemic_dataset.py configs/my_variant.yaml
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.cardiac_metrics import activation_time_map, conduction_velocity
from src.generators.ischemic_patch import build_circular_patch_D, build_healthy_D, verify_conduction_block
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol
from src.solvers.version import FD_SOLVER_VERSION
from src.utils.seed import set_seed

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "ischemic_patch.yaml"


def load_config(path: Path) -> dict:
    """Plain YAML load -- this config is standalone (no defaults: merge),
    see configs/ischemic_patch.yaml's header comment for why."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    required_top = ["seed", "grid_size", "dx", "dt", "simulation_time", "model_params",
                     "stimulus_location", "stimulus", "diffusion", "activation_threshold",
                     "block_verification", "tissue_type", "output"]
    missing = [k for k in required_top if k not in cfg]
    assert not missing, f"config {path} missing required keys: {missing}"
    assert cfg["stimulus_location"] == "left_edge", (
        f"only stimulus_location='left_edge' is implemented, got {cfg['stimulus_location']!r}")
    return cfg


def build_diffusion_map(cfg: dict) -> np.ndarray:
    """Part 1+2: variable-diffusion support (already present in
    AlievPanfilovSolver via D_field_override -- no solver change needed) +
    the new circular ischemic-patch generator."""
    d = cfg["diffusion"]
    if cfg["tissue_type"] == "homogeneous":
        return build_healthy_D(cfg["grid_size"], d["healthy_D"])
    if cfg["tissue_type"] == "ischemic":
        cx, cy = d["patch_center"]
        return build_circular_patch_D(
            grid_size=cfg["grid_size"], dx=cfg["dx"], healthy_D=d["healthy_D"], ischemic_D=d["ischemic_D"],
            patch_radius=d["patch_radius"], patch_center_x=cx, patch_center_y=cy,
            interface_width=d["interface_width"],
        )
    raise ValueError(f"Unknown tissue_type: {cfg['tissue_type']!r}")


def run_simulation(cfg: dict, seed: int) -> dict:
    """Part 4 step 3: run the solver. Reuses AlievPanfilovSolver/SolverConfig/
    StimulusProtocol/AlievPanfilovParams unmodified."""
    set_seed(seed)
    D_field = build_diffusion_map(cfg)
    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])
    # tissue_type="homogeneous" here is deliberate, not a mistake: the solver's
    # OWN binary tissue_type/patch_bounds path is bypassed entirely via
    # D_field_override (see aliev_panfilov_fd.py's docstring at that
    # constructor argument), so our smooth circular map is what actually
    # drives diffusion, not the solver's separate sharp/binary rectangle.
    solver_cfg = SolverConfig(
        nx=cfg["grid_size"], ny=cfg["grid_size"], dx=cfg["dx"], dt=cfg["dt"],
        D_healthy=cfg["diffusion"]["healthy_D"], tissue_type="homogeneous",
        t_total=cfg["simulation_time"], save_every=cfg["save_every"], seed=seed,
    )
    solver = AlievPanfilovSolver(solver_cfg, params, stim, D_field_override=D_field)
    t0 = time.time()
    result = solver.run()
    runtime_s = time.time() - t0
    return dict(result=result, solver=solver, D_field=D_field, runtime_s=runtime_s)


def make_figures(V: np.ndarray, D: np.ndarray, act_map: np.ndarray, t: np.ndarray, out_dir: Path) -> list[str]:
    """Part 7: visualization. Follows this repo's established plotting style
    (src/evaluation/optical_report.py: matplotlib Agg, imshow+colorbar+save,
    dpi=120-150, masked_invalid for NaN fields) rather than importing that
    module's underscore-prefixed (module-private) helper directly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def _imshow_save(data, title, cbar_label, cmap, fname, vmin=None, vmax=None):
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
        fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        fig.tight_layout()
        path = out_dir / fname
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(str(path))

    _imshow_save(D, "diffusion map D(x,y)", "D", "viridis", "diffusion_map.png")
    _imshow_save(act_map, "activation time", "time", "plasma", "activation_time.png")

    # conduction_paths.png: activation-time contours over the diffusion map,
    # so the wavefront's path relative to the patch is visible in one figure.
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(D, cmap="gray", origin="lower", alpha=0.6)
    finite = np.isfinite(act_map)
    if finite.any():
        levels = np.linspace(np.nanmin(act_map), np.nanmax(act_map), 12)
        cs = ax.contour(np.where(finite, act_map, np.nan), levels=levels, cmap="plasma", origin="lower")
        fig.colorbar(cs, ax=ax, label="activation time", fraction=0.046, pad=0.04)
    ax.set_title("conduction paths (activation isochrones over D)", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    path = out_dir / "conduction_paths.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))

    # voltage_frames.gif: subsampled, contrast-stretched V(t) animation.
    # Frame-stacking approach follows src/diagnostics/inspect_tiff.py's
    # save_movie_preview_gif (subsample + normalize + PIL save_all), adapted
    # from TIFF-file input to this in-memory (n_frames,ny,nx) array.
    max_frames = 60
    idx = np.linspace(0, V.shape[0] - 1, min(max_frames, V.shape[0])).astype(int)
    vmin, vmax = float(V.min()), float(V.max())
    scale = 255.0 / (vmax - vmin) if vmax > vmin else 1.0
    frames = [Image.fromarray(np.clip((V[i] - vmin) * scale, 0, 255).astype(np.uint8), mode="L") for i in idx]
    gif_path = out_dir / "voltage_frames.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=1000 // 20, loop=0)
    written.append(str(gif_path))

    return written


def save_sample(cfg: dict, sample_idx: int, seed: int) -> dict:
    """Part 4 pipeline + Part 6 verification + Part 10 assertions + Part 8/9
    output layout and logging for one sample."""
    print(f"=== sample {sample_idx:03d}: simulation start (seed={seed}, tissue_type={cfg['tissue_type']}) ===")
    sim = run_simulation(cfg, seed)
    result, solver, D_field, runtime_s = sim["result"], sim["solver"], sim["D_field"], sim["runtime_s"]
    V, W, t = result["V"], result["W"], result["t"]

    act_map = activation_time_map(V, t, threshold=cfg["activation_threshold"])
    cv = conduction_velocity(act_map, cfg["dx"], cfg["dx"])

    if cfg["tissue_type"] == "ischemic":
        cx, cy = cfg["diffusion"]["patch_center"]
        bv_cfg = cfg["block_verification"]
        verification = verify_conduction_block(
            act_map, cfg["dx"], patch_center_x=cx, patch_center_y=cy,
            patch_radius=cfg["diffusion"]["patch_radius"],
            min_activated_fraction=bv_cfg["min_activated_fraction"],
            beyond_activated_threshold=bv_cfg.get("beyond_activated_threshold"),
        )
    else:
        verification = dict(
            before_activated_fraction=None, inside_activated_fraction=None, after_activated_fraction=None,
            patch_reached=None, beyond_patch_activated=None,
            classification="homogeneous_no_patch", block_verified=False,
        )

    print(f"    max V={V.max():.4f}  min V={V.min():.4f}  wave speed (median CV)={cv:.4f}")
    print(f"    block verification: classification={verification['classification']!r} "
          f"block_verified={verification['block_verified']}")
    print(f"=== sample {sample_idx:03d}: simulation finish (runtime={runtime_s:.1f}s) ===")

    # Part 10: assertions -- abort (do not save) rather than write a silently
    # bad sample.
    assert np.isfinite(V).all(), f"sample {sample_idx}: V contains NaN/inf"
    assert np.isfinite(W).all(), f"sample {sample_idx}: W contains NaN/inf"
    assert np.isfinite(D_field).all(), f"sample {sample_idx}: diffusion map contains NaN/inf"
    assert (D_field > 0).all(), f"sample {sample_idx}: diffusion map has non-positive values"
    assert verification["classification"] is not None, f"sample {sample_idx}: block verification did not run"
    if cfg["tissue_type"] == "ischemic" and cfg["block_verification"]["require_verified_block"]:
        assert verification["block_verified"], (
            f"sample {sample_idx}: REJECTED -- required a verified conduction block but got "
            f"classification={verification['classification']!r}. Adjust diffusion.ischemic_D / "
            f"patch_radius in the config, or set block_verification.require_verified_block: false "
            f"to also allow non-blocked outcomes.")

    out_dir = REPO_ROOT / cfg["output"]["root_dir"] / f"sample_{sample_idx:03d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "voltage.npy", V.astype(np.float32))
    np.save(out_dir / "recovery.npy", W.astype(np.float32))
    np.save(out_dir / "diffusion.npy", D_field.astype(np.float32))
    np.save(out_dir / "activation_time.npy", act_map.astype(np.float32))

    metadata = dict(
        seed=seed, tissue_type=cfg["tissue_type"], grid_size=cfg["grid_size"], dx=cfg["dx"], dt=cfg["dt"],
        simulation_time=cfg["simulation_time"], save_every=cfg["save_every"],
        model_params=dataclasses.asdict(AlievPanfilovParams(**cfg["model_params"])),
        stimulus=dataclasses.asdict(StimulusProtocol(**cfg["stimulus"])),
        diffusion=cfg["diffusion"], activation_threshold=cfg["activation_threshold"],
        max_voltage=float(V.max()), min_voltage=float(V.min()), wave_speed_median_cv=float(cv),
        block_verification=verification, fd_solver_version=FD_SOLVER_VERSION, runtime_s=runtime_s,
    )
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    figures_dir = out_dir / "figures"
    figure_paths = make_figures(V, D_field, act_map, t, figures_dir)

    print(f"    saved -> {out_dir} ({len(figure_paths)} figures)")
    return dict(out_dir=str(out_dir), metadata=metadata, figures=figure_paths)


def main(config_path: Optional[Path] = None) -> list[dict]:
    cfg = load_config(config_path or DEFAULT_CONFIG_PATH)
    n_samples = cfg["output"]["n_samples"]
    results = []
    for i in range(1, n_samples + 1):
        results.append(save_sample(cfg, sample_idx=i, seed=cfg["seed"] + i - 1))
    return results


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg_path)
