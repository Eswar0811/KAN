"""Ground-truth cardiac diagnostics computed directly from FD reference frames.

These are cheap to compute once at dataset-generation time and expensive to
recompute per-experiment, so generate_dataset.py calls them once per run and
caches the results alongside the raw V/W/D fields.
"""
from __future__ import annotations

import numpy as np


def activation_time_map(V: np.ndarray, t: np.ndarray, threshold: float) -> np.ndarray:
    """First-crossing activation time per pixel.

    V: (n_frames, ny, nx), t: (n_frames,). Returns (ny, nx) with NaN where the
    threshold was never crossed during the simulation window.
    """
    above = V >= threshold
    activated = above.any(axis=0)
    first_idx = np.argmax(above, axis=0)  # first True along axis 0; 0 if never True
    return np.where(activated, t[first_idx], np.nan)


def block_region_mask(activation_map: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels that never crossed the activation threshold."""
    return np.isnan(activation_map)


def block_present(
    activation_map: np.ndarray,
    stim_mask: np.ndarray,
    min_activated_near_stim: float,
    min_blocked_fraction: float,
) -> bool:
    """True if the stimulus successfully launched a wave but a nontrivial
    fraction of the remaining tissue never activated -- i.e. propagation
    stalled somewhere, as opposed to the simulation simply being too short.
    """
    near_stim_activated = np.isfinite(activation_map[stim_mask]).mean()
    if near_stim_activated < min_activated_near_stim:
        return False
    blocked_fraction = np.isnan(activation_map).mean()
    return bool(blocked_fraction > min_blocked_fraction)


def _local_velocity_field(
    activation_map: np.ndarray, dx: float, dy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared eikonal-gradient computation behind both `conduction_velocity`
    (scalar median) and `conduction_velocity_map` (full per-pixel field).

    Returns (velocity, valid) where `velocity = 1/|grad(T_act)|` everywhere
    (0 where the gradient wasn't computed) and `valid` marks interior pixels
    whose full 4-neighborhood also activated (so the gradient isn't
    contaminated by the activated/blocked boundary) with a non-degenerate
    gradient magnitude.
    """
    finite = np.isfinite(activation_map)
    valid = np.zeros_like(finite)
    valid[1:-1, 1:-1] = (
        finite[1:-1, 1:-1]
        & finite[:-2, 1:-1] & finite[2:, 1:-1]
        & finite[1:-1, :-2] & finite[1:-1, 2:]
    )
    if not valid.any():
        return np.zeros_like(activation_map, dtype=float), valid

    filled = np.where(finite, activation_map, 0.0)
    grad_y, grad_x = np.gradient(filled, dy, dx)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    valid &= grad_mag > 1e-8
    velocity = np.zeros_like(activation_map, dtype=float)
    velocity[valid] = 1.0 / grad_mag[valid]
    return velocity, valid


def conduction_velocity(activation_map: np.ndarray, dx: float, dy: float) -> float:
    """Median local conduction velocity via the eikonal estimate v = 1/|grad(T_act)|,
    restricted to interior pixels whose full 4-neighborhood also activated (so the
    gradient isn't contaminated by the activated/blocked boundary).
    """
    velocity, valid = _local_velocity_field(activation_map, dx, dy)
    if not valid.any():
        return float("nan")
    return float(np.median(velocity[valid]))


def conduction_velocity_map(activation_map: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Per-pixel local conduction velocity, same eikonal estimate as
    `conduction_velocity` but returning the full 2D field (NaN wherever a
    pixel's neighborhood doesn't support a well-defined local gradient)
    instead of collapsing it to a single median.
    """
    velocity, valid = _local_velocity_field(activation_map, dx, dy)
    return np.where(valid, velocity, np.nan)
