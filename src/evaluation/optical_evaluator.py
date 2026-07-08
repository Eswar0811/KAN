"""Stage 10B: forward-evaluate the trained MLP-PINN / ChebyKAN checkpoints
against the processed real optical-mapping recordings from Stage 10A.

Both trained networks are coordinate models, `(x, y, t) -> (V, W)`, fit to
one specific synthetic Aliev-Panfilov instance (see
src/training/train_pinn.py) -- they know nothing about pixels, frames, or
seconds. Evaluating them on a recording means reconstructing the exact
training domain (`Lx, Ly, T`, via the same `select_run` call `train_pinn.py`
used) and mapping the recording's pixel grid / frame axis into that
normalized domain, rather than feeding raw pixel/frame indices straight in
(the latter would be wildly out of the coordinate range either network was
ever trained on).

This module only *loads and queries* the existing checkpoints -- it never
trains, and never touches src/models/mlp_pinn.py, src/models/chebykan.py,
src/diagnostics/gradient_engine.py, src/diagnostics/correlation_length.py, or
src/diagnostics/certificate.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from src.diagnostics.cardiac_metrics import activation_time_map, conduction_velocity_map
from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length import compute_correlation_length
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.train_pinn import build_model
from src.utils.dataset import select_run
from src.utils.sampler import Domain

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Processed recording loading
# ---------------------------------------------------------------------------

REQUIRED_FILES = ("movie.npy", "activation_map.npy", "mask.npy", "cv_map.npy", "metadata.json")


@dataclass
class ProcessedRecording:
    recording_id: str
    source_dir: Path
    movie: np.ndarray  # (T, H, W) float32, preprocessed/normalized (Stage 10A)
    activation_map: np.ndarray  # (H, W) float32, NaN outside ROI / never-activated
    mask: np.ndarray  # (H, W) bool, ROI (tissue) mask
    cv_map: np.ndarray  # (H, W) float32, NaN where invalid
    metadata: dict


def discover_processed_recordings(root: Path) -> list[Path]:
    """Every immediate subdirectory of `root` that has all five Stage 10A
    export files -- sorted for a deterministic evaluation order.
    """
    root = Path(root)
    if not root.exists():
        return []
    return sorted(
        d for d in root.iterdir()
        if d.is_dir() and all((d / f).exists() for f in REQUIRED_FILES)
    )


def load_processed_recording(directory: Path) -> ProcessedRecording:
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    return ProcessedRecording(
        recording_id=metadata.get("recording_id", directory.name),
        source_dir=directory,
        movie=np.load(directory / "movie.npy").astype(np.float32),
        activation_map=np.load(directory / "activation_map.npy").astype(np.float32),
        mask=np.load(directory / "mask.npy").astype(bool),
        cv_map=np.load(directory / "cv_map.npy").astype(np.float32),
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Trained model loading
# ---------------------------------------------------------------------------

@dataclass
class LoadedModel:
    name: str
    model: torch.nn.Module
    domain: Domain
    train_dx: float
    params: AlievPanfilovParams
    stim: StimulusProtocol
    D_value: float  # homogeneous diffusion coefficient the model was trained under
    checkpoint_path: Path
    checkpoint_note: str


def _state_dict_is_finite(state_dict: dict) -> bool:
    return all(torch.isfinite(v).all().item() for v in state_dict.values() if torch.is_tensor(v) and torch.is_floating_point(v))


def load_trained_model(name: str, config_path: Path, checkpoint_dir: Path, device: str = "cpu") -> LoadedModel:
    """Reconstructs the exact training domain (via the same instance
    `select_run` picked at training time) and loads the checkpoint.

    Falls back from the `_final` checkpoint to `_latest` if `_final` has
    non-finite parameters -- see this stage's report for why: the persisted
    ChebyKAN `_final` checkpoint diverged to NaN during its L-BFGS phase (a
    known instability documented in results/stability_report.md), and "do not
    retrain" means the last valid snapshot is the only usable one.
    """
    cfg = yaml.safe_load(Path(config_path).read_text())
    ds_cfg = cfg["dataset"]
    ref = select_run(REPO_ROOT / ds_cfg["data_dir"], **ds_cfg["train"])
    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))

    model = build_model(cfg["model"], domain)
    run_name = cfg["trainer"]["run_name"]
    checkpoint_dir = Path(checkpoint_dir)

    final_path = checkpoint_dir / f"{run_name}_final.pt"
    latest_path = checkpoint_dir / f"{run_name}_latest.pt"

    checkpoint_path, checkpoint_note = final_path, "final"
    ckpt = torch.load(final_path, map_location=device)
    if not _state_dict_is_finite(ckpt["model_state"]):
        print(
            f"WARNING: {final_path.name} contains NaN/Inf parameters (checkpoint diverged during "
            f"training) -- falling back to {latest_path.name} since retraining is out of scope for this stage."
        )
        ckpt = torch.load(latest_path, map_location=device)
        if not _state_dict_is_finite(ckpt["model_state"]):
            raise RuntimeError(f"Both {final_path.name} and {latest_path.name} contain non-finite parameters.")
        checkpoint_path, checkpoint_note = latest_path, f"latest (fallback: {final_path.name} had NaN/Inf parameters)"

    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])
    D_value = float(np.median(ref["D"]))

    return LoadedModel(
        name=name, model=model, domain=domain, train_dx=float(ref["dx"]), params=params, stim=stim,
        D_value=D_value, checkpoint_path=checkpoint_path, checkpoint_note=checkpoint_note,
    )


# ---------------------------------------------------------------------------
# Coordinate mapping: real pixel/frame grid -> the model's trained domain
# ---------------------------------------------------------------------------

def map_grid_to_domain(ny: int, nx: int, domain: Domain) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) pixel grid -> (X, Y) physical coordinates spanning the full
    trained domain [0, Lx] x [0, Ly], independently per axis.

    The real recording's aspect ratio (150x300, 1:2) differs from the square
    synthetic training grid -- this stretches each axis to fill the model's
    known domain rather than assuming a shared physical pixel size (there
    isn't one; see Stage 10A's inspection notes on missing spatial
    calibration), so it distorts true spatial relationships and is a
    documented limitation, not a physical measurement.
    """
    xs = np.linspace(0.0, domain.Lx, nx, dtype=np.float32)
    ys = np.linspace(0.0, domain.Ly, ny, dtype=np.float32)
    return np.meshgrid(xs, ys)  # X, Y each (ny, nx)


def select_eval_frames(n_frames: int, n_eval_frames: int) -> np.ndarray:
    return np.unique(np.linspace(0, n_frames - 1, min(n_eval_frames, n_frames), dtype=int))


def predict_voltage_sequence(
    loaded: LoadedModel, ny: int, nx: int, eval_frame_idx: np.ndarray, n_frames_total: int,
    dt_seconds: float, device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted V at every (mapped) pixel for each of `eval_frame_idx`'s real
    frame indices.

    Frame indices are mapped proportionally into the model's [0, T] time
    domain (`model_t = frame/(n_frames_total-1) * T`) -- the model's
    dimensionless simulation clock has no established correspondence to real
    seconds, so this is a domain-normalized alignment (start-to-end of the
    recording maps to start-to-end of the training simulation), not a
    physical time match. Returns (V_pred (n_eval, ny, nx), t_seconds (n_eval,)
    in the *recording's* real seconds, for downstream activation/CV
    extraction against the ground truth's time axis).
    """
    X, Y = map_grid_to_domain(ny, nx, loaded.domain)
    x_flat = torch.as_tensor(X.reshape(-1, 1), device=device, dtype=torch.float32)
    y_flat = torch.as_tensor(Y.reshape(-1, 1), device=device, dtype=torch.float32)

    denom = max(n_frames_total - 1, 1)
    model_t = (eval_frame_idx.astype(np.float64) / denom) * loaded.domain.T
    t_seconds = eval_frame_idx.astype(np.float64) * dt_seconds

    V_pred = np.empty((len(eval_frame_idx), ny, nx), dtype=np.float32)
    loaded.model.eval()
    with torch.no_grad():
        for i, tv in enumerate(model_t):
            t_flat = torch.full_like(x_flat, float(tv))
            out = loaded.model(x_flat, y_flat, t_flat)
            V_pred[i] = out[:, 0].cpu().numpy().reshape(ny, nx)
    return V_pred, t_seconds


def predicted_activation_and_cv(
    V_pred: np.ndarray, t_seconds: np.ndarray, mask: np.ndarray, threshold_frac: float = 0.5, dx: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Reuses cardiac_metrics.activation_time_map / conduction_velocity_map
    unmodified against the model's predicted voltage sequence.

    The threshold is a fraction of the *predicted* sequence's own dynamic
    range (min + threshold_frac * (max - min)), not an absolute value: an
    under-trained checkpoint (see load_trained_model's NaN-fallback note) can
    output V well outside the canonical ~[0, 1] Aliev-Panfilov range, so a
    fixed absolute threshold (appropriate for the already-normalized ground
    truth movie) would silently mark such a model as "never activates
    anywhere." Returns the resolved absolute threshold too, for the report.
    """
    v_min, v_max = float(np.nanmin(V_pred)), float(np.nanmax(V_pred))
    threshold = v_min + threshold_frac * (v_max - v_min)
    act = activation_time_map(V_pred, t_seconds, threshold)
    act = np.where(mask, act, np.nan)
    cv_map = conduction_velocity_map(act, dx, dx)
    return act, cv_map, threshold


# ---------------------------------------------------------------------------
# Correlation-length + physical certificate on real tissue geometry
# ---------------------------------------------------------------------------

def sample_spatial_points_in_mask(
    domain: Domain, mask: np.ndarray, D_value: float, n_points: int, t_fixed: float, seed: int = 0,
) -> dict:
    """Random collocation points restricted to pixels inside the recording's
    ROI mask, mapped into the model's trained domain -- same `points` dict
    shape `compute_correlation_length` expects (x, y, t, D), so it is reused
    completely unmodified.

    D is fixed at `D_value` (the homogeneous diffusion coefficient the model
    was trained under) since the real tissue's true diffusion coefficient is
    unknown; ell_c / the certificate therefore characterize the *trained
    model's* parameter-gradient sensitivity structure over the real tissue's
    geometry, not a measurement of the real tissue's electrophysiology --
    see this stage's report for the full caveat.
    """
    ny, nx = mask.shape
    ys_idx, xs_idx = np.nonzero(mask)
    if len(xs_idx) == 0:
        raise ValueError("mask has no True pixels -- cannot sample collocation points")

    rng = np.random.default_rng(seed)
    replace = len(xs_idx) < n_points
    chosen = rng.choice(len(xs_idx), size=n_points, replace=replace)

    x = (xs_idx[chosen] / max(nx - 1, 1)) * domain.Lx
    y = (ys_idx[chosen] / max(ny - 1, 1)) * domain.Ly
    t = np.full(n_points, t_fixed)
    D = np.full(n_points, D_value)
    return {"x": x, "y": y, "t": t, "D": D}


def run_correlation_and_certificate(
    loaded: LoadedModel, mask: np.ndarray, n_points: int = 100, seed: int = 0,
    n_bins: int = 15, method: str = "threshold", batch_size: int = 32, device: str = "cpu",
) -> dict:
    """Gradient correlation length (Stage 4 infra, unmodified) + physical
    certificate (Stage 5 infra, unmodified), evaluated at collocation points
    sampled from the real recording's tissue mask.
    """
    points = sample_spatial_points_in_mask(
        loaded.domain, mask, loaded.D_value, n_points, t_fixed=0.5 * loaded.domain.T, seed=seed,
    )
    corr = compute_correlation_length(
        loaded.model, points, loaded.params, loaded.stim, loaded.domain.Lx,
        n_bins=n_bins, method=method, batch_size=batch_size, device=device,
    )
    cert = certificate(corr["ell_c"], loaded.D_value, loaded.params.k)
    return {
        "ell_c": corr["ell_c"],
        "method_used": corr["method_used"],
        "bin_centers": corr["bin_centers"],
        "mean_correlation": corr["mean_correlation"],
        "std_correlation": corr["std_correlation"],
        "correlation_matrix": corr["correlation_matrix"],
        "distance_matrix": corr["distance_matrix"],
        "n_points": corr["n_points"],
        "front_width": cert["front_width"],
        "certificate_ratio": cert["ratio"],
        "certificate_pass": cert["pass"],
        "certificate_margin": cert["margin"],
        "D_value": loaded.D_value,
        "k": loaded.params.k,
    }
