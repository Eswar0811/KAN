"""Circular ischemic-patch diffusion-map generator and automatic conduction-
block verification, for the ischemic-reference dataset (Phase 0 of the
backdoor-security reference generator).

Reuses, unmodified:
  - src.solvers.aliev_panfilov_fd.AlievPanfilovSolver's existing
    `D_field_override` parameter (already supports an arbitrary D(x,y) array
    -- see that module's docstring at the `D_field_override` constructor
    argument; NO solver change was needed for Part 1 of the spec).
  - src.diagnostics.cardiac_metrics.activation_time_map / conduction_velocity.

Does NOT reuse (and does not modify) generate_dataset_v2.py's
`build_smooth_patch_D`: that function builds a SQUARE patch (separable x/y
tanh edges) fixed at domain center (0.5, 0.5) -- it has no notion of patch
radius or a movable center, so it cannot express the circular,
configurable-position patch this module needs. Building a new, distinct
function here (rather than editing that one) keeps `generate_dataset_v2.py`
and its downstream import in `generate_dataset_fk.py` completely unchanged,
per the "do not rewrite existing working code" instruction.

All position/size parameters (`patch_radius`, `patch_center_x`,
`patch_center_y`) are fractions of the domain size L = (grid_size-1)*dx, in
[0, 1] -- the same convention `generate_dataset_v2.py` uses for its
`radius_frac`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def build_circular_patch_D(
    grid_size: int,
    dx: float,
    healthy_D: float,
    ischemic_D: float,
    patch_radius: float,
    patch_center_x: float = 0.5,
    patch_center_y: float = 0.5,
    interface_width: float = 0.6,
) -> np.ndarray:
    """Build a (grid_size, grid_size) diffusion map: `healthy_D` everywhere
    except a circular patch of radius `patch_radius` (domain fraction)
    centered at (`patch_center_x`, `patch_center_y`) (domain fractions),
    smoothly transitioning to `ischemic_D` via a radial tanh profile.

    A smooth (not sharp/binary) interface is used deliberately: this repo's
    own Stage 8.7/8.8 numerical-validation work (see generate_dataset_v2.py's
    module docstring and `VALIDATION_REGION`) found that a sharp patch
    boundary produces FD-vs-FEM disagreement, while a tanh-smoothed interface
    of width ~0.6 (domain units) does not. `interface_width` defaults to that
    validated value.

    Args:
        grid_size: number of grid points per side (nx == ny).
        dx: spatial step (domain length units per grid cell).
        healthy_D: diffusion coefficient outside the patch.
        ischemic_D: diffusion coefficient at the patch center.
        patch_radius: patch radius as a fraction of domain size L, in (0, 0.5].
        patch_center_x: patch center x, as a fraction of domain size L, in [0, 1].
        patch_center_y: patch center y, as a fraction of domain size L, in [0, 1].
        interface_width: tanh transition width, in domain length units.

    Returns:
        (grid_size, grid_size) float64 array, `healthy_D` in the far field and
        `ischemic_D` at the patch center.
    """
    assert grid_size > 1, f"grid_size must be > 1, got {grid_size}"
    assert 0.0 < patch_radius <= 0.5, f"patch_radius must be in (0, 0.5], got {patch_radius}"
    assert 0.0 <= patch_center_x <= 1.0 and 0.0 <= patch_center_y <= 1.0, (
        f"patch_center must be in [0,1]^2, got ({patch_center_x}, {patch_center_y})")

    L = (grid_size - 1) * dx
    x = np.arange(grid_size) * dx
    y = np.arange(grid_size) * dx
    X, Y = np.meshgrid(x, y)

    cx, cy = patch_center_x * L, patch_center_y * L
    R = patch_radius * L
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

    indicator = 0.5 * (1.0 - np.tanh((r - R) / interface_width))  # ~1 inside, ~0 outside
    return healthy_D + (ischemic_D - healthy_D) * indicator


def circular_patch_mask(
    grid_size: int,
    dx: float,
    patch_radius: float,
    patch_center_x: float = 0.5,
    patch_center_y: float = 0.5,
) -> np.ndarray:
    """Crisp boolean mask (True inside the patch) for the same circular patch
    geometry `build_circular_patch_D` describes -- used to select the patch
    interior for conduction-block verification, independent of the smooth
    diffusion field's tanh falloff."""
    L = (grid_size - 1) * dx
    x = np.arange(grid_size) * dx
    y = np.arange(grid_size) * dx
    X, Y = np.meshgrid(x, y)
    cx, cy = patch_center_x * L, patch_center_y * L
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    return r <= (patch_radius * L)


def verify_conduction_block(
    activation_map: np.ndarray,
    dx: float,
    patch_center_x: float,
    patch_center_y: float,
    patch_radius: float,
    min_activated_fraction: float = 0.5,
    beyond_activated_threshold: Optional[float] = None,
) -> dict:
    """Automatic (non-visual) classification of the simulated wavefront's
    interaction with the ischemic patch, per the Part 6 decision tree:

        activation before patch region reached?
          no  -> "stimulus_failed_to_propagate" (not attributable to the patch)
          yes -> patch interior reached?
                   no  -> "conduction_block_before_patch"
                   yes -> activation beyond the patch reached?
                            yes -> "slowed_conduction"
                            no  -> "conduction_block"

    `block_verified` is True only for the unambiguous "conduction_block" case
    (the patch itself was reached but propagation did not continue past it) --
    the two edge cases are kept distinct in `classification` rather than
    folded into True/False, so a caller can tell "the patch blocked the wave"
    apart from "the wave never even got here" without re-deriving it.

    "Before"/"after" regions are horizontal bands the width of the patch
    (patch_center_y +/- patch_radius) so the check follows the direct
    propagation path through the patch rather than the full domain height,
    which matters for a stimulus that paces from one edge.

    A NUMERICAL FINDING from tuning this against the solver (see
    scripts/generate_ischemic_dataset.py's default config / the Phase 0
    deliverables report for the full empirical account): a purely circular
    patch centered in a square domain only touches the domain's top/bottom
    edges at single tangent points, so it can never seal off a zero-width
    bypass margin the way a patch spanning the full domain height could --
    given enough simulation time, the wavefront always diffracts around a
    circular patch and eventually reaches the far side, so "conduction_block"
    (as opposed to "slowed_conduction") is a genuinely TRANSIENT classification
    for a circular patch: it describes the state observed within a given
    simulation_time window, not an unconditional/eternal block. This is
    consistent with how "conduction block" is used clinically (a functional,
    within-cycle phenomenon), not a numerical artifact.

    `beyond_activated_threshold` (if different from `min_activated_fraction`)
    widens or narrows the observation window during which a transient block
    reads as "conduction_block" rather than "slowed_conduction": since the
    wavefront's activated fraction rises monotonically over time, requiring a
    HIGHER bar to call the far side "reached" (while keeping the patch's own
    "reached" bar lower) keeps more of the true transient-block period
    classified as `block_verified=True` before the eventual bypass completes.
    Defaults to `min_activated_fraction` (the original single-threshold
    behavior) if not given.

    Args:
        activation_map: (ny, nx) array from
            `src.diagnostics.cardiac_metrics.activation_time_map` (NaN where
            never activated).
        dx: spatial step used to produce `activation_map`.
        patch_center_x, patch_center_y, patch_radius: same domain-fraction
            convention as `build_circular_patch_D`.
        min_activated_fraction: fraction of a region's pixels that must be
            finite (activated) for the before/inside regions to count as
            "reached".
        beyond_activated_threshold: same, for the after/beyond region only;
            defaults to `min_activated_fraction` if omitted.

    Returns:
        dict with before/inside/after activated fractions, the two boolean
        decision-tree branches, `classification` (str), and `block_verified`
        (bool).
    """
    if beyond_activated_threshold is None:
        beyond_activated_threshold = min_activated_fraction
    ny, nx = activation_map.shape
    assert ny == nx, f"expected a square activation map, got {activation_map.shape}"

    r_px = patch_radius * (nx - 1)
    cx_px = patch_center_x * (nx - 1)
    cy_px = patch_center_y * (ny - 1)

    y0 = max(0, int(round(cy_px - r_px)))
    y1 = min(ny, int(round(cy_px + r_px)) + 1)
    before_x1 = max(0, int(round(cx_px - r_px)))
    after_x0 = min(nx, int(round(cx_px + r_px)) + 1)

    before_region = activation_map[y0:y1, :before_x1]
    after_region = activation_map[y0:y1, after_x0:]
    inside_mask = circular_patch_mask(nx, dx, patch_radius, patch_center_x, patch_center_y)

    def _frac_activated(region: np.ndarray) -> float:
        return float(np.isfinite(region).mean()) if region.size else 0.0

    before_frac = _frac_activated(before_region)
    after_frac = _frac_activated(after_region)
    inside_frac = float(np.isfinite(activation_map[inside_mask]).mean()) if inside_mask.any() else 0.0

    before_reached = before_frac >= min_activated_fraction
    patch_reached = inside_frac >= min_activated_fraction
    beyond_activated = after_frac >= beyond_activated_threshold

    if not before_reached:
        classification = "stimulus_failed_to_propagate"
    elif not patch_reached:
        classification = "conduction_block_before_patch"
    elif beyond_activated:
        classification = "slowed_conduction"
    else:
        classification = "conduction_block"

    block_verified = classification == "conduction_block"

    return dict(
        before_activated_fraction=before_frac,
        inside_activated_fraction=inside_frac,
        after_activated_fraction=after_frac,
        patch_reached=bool(patch_reached),
        beyond_patch_activated=bool(beyond_activated),
        classification=classification,
        block_verified=bool(block_verified),
    )


def build_healthy_D(grid_size: int, healthy_D: float) -> np.ndarray:
    """Uniform diffusion map, for homogeneous/control samples in the same
    batch-generation pipeline as the ischemic-patch samples."""
    return np.full((grid_size, grid_size), healthy_D, dtype=np.float64)
