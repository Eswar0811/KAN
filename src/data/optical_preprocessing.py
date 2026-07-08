"""Stage 10A, Task 8: optical-mapping movie preprocessing.

Turns a raw `(T, H, W)` (or `(T, H, W, C)`) intensity movie from
`OpticalMappingLoader` into a normalized, denoised, ROI-masked movie ready for
activation-time / conduction-velocity extraction. Every step is optional and
its parameters come from a single `PreprocessingConfig`, loadable from
`configs/optical_mapping.yaml`, so the pipeline script never hardcodes
preprocessing choices.

Pipeline order: drop leading artifact frames -> background subtraction ->
temporal filtering -> spatial Gaussian smoothing -> ROI mask (from the now-
denoised temporal-mean image) -> per-pixel normalization -> global intensity
scaling -> ROI mask applied to the output.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter1d


@dataclass
class PreprocessingConfig:
    # Streaming EMCCD/photometrics acquisitions commonly have a spurious first
    # frame (pre-trigger/partial readout) whose intensity is wildly off from
    # the rest of the trace; dropped before any other step since it otherwise
    # poisons every per-pixel statistic (min/max, rolling baseline, ...) computed
    # from the movie.
    drop_first_n_frames: int = 2

    normalize: bool = True
    normalize_method: str = "per_pixel_minmax"  # per_pixel_minmax | global_minmax | percentile

    background_subtraction: bool = True
    background_method: str = "rolling_baseline"  # rolling_baseline | temporal_percentile | first_n_frames
    background_percentile: float = 10.0
    background_n_frames: int = 30
    background_rolling_window: int = 501

    temporal_filter: str = "median"  # none | median | mean
    temporal_filter_size: int = 5

    gaussian_smoothing: bool = True
    gaussian_sigma: float = 1.0

    roi_masking: bool = True
    roi_threshold_method: str = "otsu"  # otsu | percentile
    roi_percentile: float = 50.0

    intensity_scaling: str = "percentile"  # none | minmax | percentile
    intensity_scaling_low: float = 1.0
    intensity_scaling_high: float = 99.0

    @classmethod
    def from_yaml(cls, path: Path) -> "PreprocessingConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class PreprocessedMovie:
    movie: np.ndarray  # same shape as input, float32
    mask: np.ndarray  # (H, W) bool -- ROI (tissue) mask
    config: PreprocessingConfig


# ---------------------------------------------------------------------------
# Individual steps
# ---------------------------------------------------------------------------

def _otsu_threshold(image: np.ndarray, n_bins: int = 256) -> float:
    """Otsu (1979) global threshold by maximizing between-class variance over
    a histogram of the image. Implemented directly (no skimage dependency)
    since this is the only place the pipeline needs it.
    """
    finite = image[np.isfinite(image)]
    hist, edges = np.histogram(finite, bins=n_bins)
    hist = hist.astype(float)
    centers = (edges[:-1] + edges[1:]) / 2

    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    sum1 = np.cumsum(hist * centers)
    sum_total = sum1[-1]
    mean1 = np.divide(sum1, weight1, out=np.zeros_like(sum1), where=weight1 > 0)
    mean2 = np.divide(sum_total - sum1, weight2, out=np.zeros_like(sum1), where=weight2 > 0)

    inter_class_variance = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    if inter_class_variance.size == 0:
        return float(centers[0]) if centers.size else 0.0
    return float(centers[np.argmax(inter_class_variance)])


def compute_roi_mask(mean_image: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Boolean tissue mask from the temporal-mean intensity image."""
    if config.roi_threshold_method == "percentile":
        threshold = np.percentile(mean_image, config.roi_percentile)
    elif config.roi_threshold_method == "otsu":
        threshold = _otsu_threshold(mean_image)
    else:
        raise ValueError(f"Unknown roi_threshold_method: {config.roi_threshold_method!r}")
    return mean_image > threshold


def subtract_background(movie: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Removes a per-pixel baseline so it doesn't dominate over the (much
    smaller) activation-related signal.

    `rolling_baseline` (default) subtracts a large-window moving average
    computed per pixel along time, i.e. a temporal high-pass filter -- this
    is the one that matters for real photometrics/EMCCD recordings, which
    typically ride a slow illumination/photobleaching drift far larger than
    the fast per-beat fluorescence transient; a single scalar baseline
    (`temporal_percentile` / `first_n_frames`) only removes a constant
    offset and leaves that drift in place.
    """
    if config.background_method == "first_n_frames":
        n = max(1, min(config.background_n_frames, movie.shape[0]))
        baseline = movie[:n].mean(axis=0, keepdims=True)
    elif config.background_method == "temporal_percentile":
        baseline = np.percentile(movie, config.background_percentile, axis=0, keepdims=True)
    elif config.background_method == "rolling_baseline":
        window = max(3, min(config.background_rolling_window, movie.shape[0]))
        baseline = uniform_filter1d(movie, size=window, axis=0, mode="nearest")
    else:
        raise ValueError(f"Unknown background_method: {config.background_method!r}")
    return movie - baseline


def apply_temporal_filter(movie: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    size = max(1, config.temporal_filter_size)
    if config.temporal_filter == "none" or size <= 1:
        return movie
    if config.temporal_filter == "median":
        return median_filter(movie, size=(size, 1, 1), mode="nearest")
    if config.temporal_filter == "mean":
        return uniform_filter1d(movie, size=size, axis=0, mode="nearest")
    raise ValueError(f"Unknown temporal_filter: {config.temporal_filter!r}")


def apply_gaussian_smoothing(movie: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    if not config.gaussian_smoothing or config.gaussian_sigma <= 0:
        return movie
    return gaussian_filter(movie, sigma=(0, config.gaussian_sigma, config.gaussian_sigma), mode="nearest")


def normalize_movie(movie: np.ndarray, mask: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Per-pixel (or global) min-max normalization so every pixel's own
    fluorescence excursion is comparable regardless of absolute dye loading.
    """
    if config.normalize_method == "per_pixel_minmax":
        # Percentile rather than exact min/max: optical-mapping streams commonly
        # have a single-frame shutter/illumination-onset transient at the start
        # that would otherwise anchor the per-pixel scale and make the very
        # first frames cross any reasonable activation threshold everywhere at
        # once. Reuses the same low/high knobs as scale_intensity (Task 8's
        # "intensity scaling" step) rather than introducing separate ones.
        lo = np.percentile(movie, config.intensity_scaling_low, axis=0, keepdims=True)
        hi = np.percentile(movie, config.intensity_scaling_high, axis=0, keepdims=True)
        span = np.where(hi > lo, hi - lo, 1.0)
        return np.clip((movie - lo) / span, 0.0, 1.0)
    region = movie[:, mask] if mask.any() else movie.reshape(movie.shape[0], -1)
    if config.normalize_method == "global_minmax":
        lo, hi = region.min(), region.max()
    elif config.normalize_method == "percentile":
        lo, hi = np.percentile(region, [config.intensity_scaling_low, config.intensity_scaling_high])
    else:
        raise ValueError(f"Unknown normalize_method: {config.normalize_method!r}")
    return np.clip((movie - lo) / max(hi - lo, 1e-8), 0.0, 1.0)


def scale_intensity(movie: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Final global rescale to [0, 1] so activation thresholds are comparable
    across recordings regardless of how normalize_movie scaled things.
    """
    if config.intensity_scaling == "none":
        return movie
    if config.intensity_scaling == "minmax":
        lo, hi = movie.min(), movie.max()
    elif config.intensity_scaling == "percentile":
        lo, hi = np.percentile(movie, [config.intensity_scaling_low, config.intensity_scaling_high])
    else:
        raise ValueError(f"Unknown intensity_scaling: {config.intensity_scaling!r}")
    return np.clip((movie - lo) / max(hi - lo, 1e-8), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def _preprocess_single_channel(movie: np.ndarray, config: PreprocessingConfig) -> tuple[np.ndarray, np.ndarray]:
    if config.drop_first_n_frames > 0:
        movie = movie[config.drop_first_n_frames:]
    out = movie.astype(np.float32, copy=True)

    if config.background_subtraction:
        out = subtract_background(out, config)
    out = apply_temporal_filter(out, config)
    out = apply_gaussian_smoothing(out, config)

    mask = compute_roi_mask(out.mean(axis=0), config) if config.roi_masking else np.ones(out.shape[1:], dtype=bool)

    if config.normalize:
        out = normalize_movie(out, mask, config)
    out = scale_intensity(out, config)

    if config.roi_masking:
        out = out * mask[np.newaxis, :, :]

    return out.astype(np.float32), mask


def preprocess_movie(movie: np.ndarray, config: PreprocessingConfig) -> PreprocessedMovie:
    """Applies the full Task-8 pipeline to a loader-shaped movie.

    `movie` may be `(T, H, W)` or `(T, H, W, C)` (per OpticalMappingLoader's
    canonical output); a channel axis is processed one channel at a time and
    the ROI mask is the union across channels.
    """
    if movie.ndim == 3:
        processed, mask = _preprocess_single_channel(movie, config)
        return PreprocessedMovie(movie=processed, mask=mask, config=config)

    if movie.ndim == 4:
        if movie.shape[-1] == 1:
            processed, mask = _preprocess_single_channel(movie[..., 0], config)
            return PreprocessedMovie(movie=processed[..., np.newaxis], mask=mask, config=config)

        per_channel = [_preprocess_single_channel(movie[..., c], config) for c in range(movie.shape[-1])]
        processed = np.stack([p for p, _ in per_channel], axis=-1)
        mask = np.logical_or.reduce([m for _, m in per_channel])
        return PreprocessedMovie(movie=processed, mask=mask, config=config)

    raise ValueError(f"Expected a (T,H,W) or (T,H,W,C) movie, got shape {movie.shape}")
