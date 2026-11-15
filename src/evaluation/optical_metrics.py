"""Stage 10B: accuracy metrics comparing CLM-KAN predictions against the
Stage 10A ground truth extracted from real optical-mapping recordings.

Pure numpy/scipy (no new dependency: scikit-image isn't in requirements.txt,
so SSIM is implemented directly here as a single global structural-similarity
index over the jointly-valid region, rather than a windowed/local SSIM map).
All "jointly finite" helpers exist because ground truth and predicted
activation/CV maps are NaN outside their respective ROI / never-activated /
gradient-invalid regions, and those two NaN patterns don't necessarily match
pixel-for-pixel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def _finite_pair(pred: np.ndarray, true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    both = np.isfinite(pred) & np.isfinite(true)
    return pred[both], true[both]


# ---------------------------------------------------------------------------
# Voltage
# ---------------------------------------------------------------------------

def relative_l2(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = _finite_pair(pred, true)
    if p.size == 0:
        return float("nan")
    return float(np.linalg.norm(p - t) / (np.linalg.norm(t) + 1e-8))


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = _finite_pair(pred, true)
    if p.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((p - t) ** 2)))


def pearson_correlation(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = _finite_pair(pred, true)
    if p.size < 2 or np.std(p) < 1e-12 or np.std(t) < 1e-12:
        return float("nan")
    r, _ = stats.pearsonr(p, t)
    return float(r)


@dataclass
class VoltageMetrics:
    relative_l2: float
    rmse: float
    pearson_r: float

    def to_dict(self) -> dict:
        return {"relative_l2": self.relative_l2, "rmse": self.rmse, "pearson_r": self.pearson_r}


def voltage_metrics(V_pred: np.ndarray, V_true: np.ndarray) -> VoltageMetrics:
    return VoltageMetrics(
        relative_l2=relative_l2(V_pred, V_true),
        rmse=rmse(V_pred, V_true),
        pearson_r=pearson_correlation(V_pred, V_true),
    )


# ---------------------------------------------------------------------------
# Activation time
# ---------------------------------------------------------------------------

def mean_absolute_error(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = _finite_pair(pred, true)
    if p.size == 0:
        return float("nan")
    return float(np.mean(np.abs(p - t)))


def max_error(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = _finite_pair(pred, true)
    if p.size == 0:
        return float("nan")
    return float(np.max(np.abs(p - t)))


@dataclass
class ActivationMetrics:
    mae: float  # "activation time error" and "mean absolute error" are the same statistic here
    max_error: float
    n_valid_pixels: int

    def to_dict(self) -> dict:
        return {"activation_time_error": self.mae, "mae": self.mae, "max_error": self.max_error, "n_valid_pixels": self.n_valid_pixels}


def activation_metrics(pred_map: np.ndarray, true_map: np.ndarray) -> ActivationMetrics:
    p, t = _finite_pair(pred_map, true_map)
    return ActivationMetrics(mae=mean_absolute_error(pred_map, true_map), max_error=max_error(pred_map, true_map), n_valid_pixels=int(p.size))


# ---------------------------------------------------------------------------
# Conduction velocity
# ---------------------------------------------------------------------------

@dataclass
class CVMetrics:
    mean_error: float
    median_error: float
    rmse: float
    n_valid_pixels: int

    def to_dict(self) -> dict:
        return {"mean_error": self.mean_error, "median_error": self.median_error, "rmse": self.rmse, "n_valid_pixels": self.n_valid_pixels}


def cv_metrics(cv_pred: np.ndarray, cv_true: np.ndarray) -> CVMetrics:
    p, t = _finite_pair(cv_pred, cv_true)
    if p.size == 0:
        return CVMetrics(mean_error=float("nan"), median_error=float("nan"), rmse=float("nan"), n_valid_pixels=0)
    err = np.abs(p - t)
    return CVMetrics(mean_error=float(err.mean()), median_error=float(np.median(err)), rmse=float(np.sqrt(np.mean(err**2))), n_valid_pixels=int(p.size))


# ---------------------------------------------------------------------------
# Spatial similarity
# ---------------------------------------------------------------------------

def ssim_global(pred: np.ndarray, true: np.ndarray, data_range: float | None = None) -> float:
    """Single-window (whole jointly-valid region) structural similarity index
    (Wang et al. 2004 formula, C1/C2 constants), i.e. one SSIM value for the
    full image rather than a local windowed SSIM map -- adequate for a
    per-recording summary metric without depending on scikit-image.
    """
    p, t = _finite_pair(pred, true)
    if p.size < 2:
        return float("nan")
    if data_range is None:
        data_range = float(t.max() - t.min()) if t.max() > t.min() else 1.0
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    mu_p, mu_t = p.mean(), t.mean()
    var_p, var_t = p.var(), t.var()
    cov_pt = np.mean((p - mu_p) * (t - mu_t))

    numerator = (2 * mu_p * mu_t + c1) * (2 * cov_pt + c2)
    denominator = (mu_p**2 + mu_t**2 + c1) * (var_p + var_t + c2)
    return float(numerator / denominator) if denominator > 0 else float("nan")


def ncc(pred: np.ndarray, true: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation over the jointly-valid region
    (equivalent to Pearson r for this whole-image, non-windowed case).
    """
    return pearson_correlation(pred, true)


def iou(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Intersection-over-union of two boolean masks. Generic and reusable,
    but Stage 10B has no ground-truth block/scar annotations for the real
    sham recordings (unlike the synthetic pipeline's simulated block
    regions), so this is not computed in the aggregate report -- see
    optical_report.py.
    """
    union = (pred_mask | true_mask).sum()
    return float((pred_mask & true_mask).sum() / union) if union > 0 else float("nan")


@dataclass
class SpatialMetrics:
    ssim_voltage: float
    ncc_voltage: float
    ssim_activation: float
    ncc_activation: float
    iou: float | None  # None: no block annotations available for real data (see `iou()` docstring)

    def to_dict(self) -> dict:
        return {
            "ssim_voltage": self.ssim_voltage, "ncc_voltage": self.ncc_voltage,
            "ssim_activation": self.ssim_activation, "ncc_activation": self.ncc_activation,
            "iou": self.iou,
        }


def spatial_metrics(V_pred: np.ndarray, V_true: np.ndarray, act_pred: np.ndarray, act_true: np.ndarray) -> SpatialMetrics:
    """V_pred/V_true: (n_frames, H, W) -- SSIM/NCC averaged per-frame over the
    evaluated sequence. act_pred/act_true: (H, W) activation maps.
    """
    frame_ssim = [ssim_global(V_pred[i], V_true[i], data_range=1.0) for i in range(V_pred.shape[0])]
    frame_ncc = [ncc(V_pred[i], V_true[i]) for i in range(V_pred.shape[0])]
    return SpatialMetrics(
        ssim_voltage=float(np.nanmean(frame_ssim)) if frame_ssim else float("nan"),
        ncc_voltage=float(np.nanmean(frame_ncc)) if frame_ncc else float("nan"),
        ssim_activation=ssim_global(act_pred, act_true),
        ncc_activation=ncc(act_pred, act_true),
        iou=None,
    )
