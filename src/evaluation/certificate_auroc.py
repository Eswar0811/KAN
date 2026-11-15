"""Stage 15 (Experiment D / P3): does the correlation-length certificate
(ell_c >= w = sqrt(D/k)) predict propagation failure?

Pure analysis module -- computes nothing new about the certificate or
correlation-length itself; reuses `src.diagnostics.correlation_length` and
`src.diagnostics.certificate` completely unmodified, and evaluates them
against the *existing* Stable MLP-PINN / Stable ChebyKAN checkpoints
(`src.evaluation.optical_evaluator.load_trained_model`, also unmodified --
no retraining anywhere in this module) across every labeled synthetic
Aliev-Panfilov instance already on disk (`data/generated/{train,test,
validation}_manifest.npz`), whose `block_present` field (ground truth, from
`src.diagnostics.cardiac_metrics.block_present`, computed once at dataset-
generation time) is the propagation-failure label this stage tests against.

The predictor score follows the guide's convention exactly: `s = w - ell_c`
(a positive score means the certificate would flag the run: ell_c < w). ROC/
AUROC are computed via the rank-sum (Mann-Whitney U) identity -- exact, no
threshold sweep needed -- with a bootstrap-CI helper for AUROC.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import rankdata

from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.utils.sampler import Domain

__all__ = [
    "InstanceRecord", "compute_roc_curve", "compute_auroc", "bootstrap_auroc_ci",
    "threshold_confusion_metrics", "score_instance", "gather_instance_records",
]


# ---------------------------------------------------------------------------
# ROC / AUROC (no sklearn dependency -- not in requirements.txt)
# ---------------------------------------------------------------------------

def compute_roc_curve(scores: np.ndarray, labels: np.ndarray) -> dict:
    """labels: 1 = propagation failure (positive class), 0 = success. scores:
    higher = more predicted risk of failure (`s = w - ell_c`). Returns a
    step-function ROC curve (fpr, tpr, thresholds), starting at (0,0).
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    order = np.argsort(-scores)
    scores_sorted, labels_sorted = scores[order], labels[order]
    n_pos, n_neg = int(labels.sum()), int((labels == 0).sum())

    tps = np.cumsum(labels_sorted == 1)
    fps = np.cumsum(labels_sorted == 0)
    tpr = tps / n_pos if n_pos > 0 else np.zeros_like(tps, dtype=float)
    fpr = fps / n_neg if n_neg > 0 else np.zeros_like(fps, dtype=float)

    return {
        "fpr": np.concatenate([[0.0], fpr]), "tpr": np.concatenate([[0.0], tpr]),
        "thresholds": np.concatenate([[np.inf], scores_sorted]),
        "n_pos": n_pos, "n_neg": n_neg,
    }


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact AUROC via the Mann-Whitney U / rank-sum identity -- equivalent
    to trapezoidal-integrating `compute_roc_curve`'s output, without needing
    to sweep thresholds. `nan` if either class is empty (undefined AUROC).
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    n_pos, n_neg = int(labels.sum()), int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    sum_ranks_pos = ranks[labels == 1].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_auroc_ci(scores: np.ndarray, labels: np.ndarray, n_boot: int = 10000, seed: int = 0, ci: float = 95.0) -> dict:
    """Percentile bootstrap CI for AUROC -- resamples *instances* (not
    points), matching this repo's existing bootstrap convention
    (`edgar_report.compare_predictions_paired`, `n_boot=10000`,
    `rng=np.random.default_rng(seed)`). Degenerate resamples (all one class)
    are skipped and reported via `n_boot_used` -- with as few as ~13 total
    instances (see module docstring), a meaningful fraction of resamples can
    be degenerate; this is reported honestly, not hidden.
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(scores)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_labels = labels[idx]
        if boot_labels.sum() == 0 or boot_labels.sum() == n:
            continue
        aucs.append(compute_auroc(scores[idx], boot_labels))
    aucs = np.array(aucs)
    lo, hi = (100 - ci) / 2, 100 - (100 - ci) / 2
    return {
        "point_estimate": compute_auroc(scores, labels),
        "bootstrap_mean": float(np.nanmean(aucs)) if aucs.size else float("nan"),
        "ci_low": float(np.nanpercentile(aucs, lo)) if aucs.size else float("nan"),
        "ci_high": float(np.nanpercentile(aucs, hi)) if aucs.size else float("nan"),
        "n_boot_requested": n_boot, "n_boot_used": int(aucs.size), "n_instances": n,
    }


def threshold_confusion_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.0) -> dict:
    """Confusion-matrix stats at the certificate's own natural operating
    point (`threshold=0.0`, i.e. `s=w-ell_c>=0` <=> the certificate already
    flags/fails that run) -- the decision rule the guide specifies
    ("if ell_c < w, flag risk"), not a separately tuned threshold.
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    n = len(labels)
    return {
        "threshold": threshold, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / n if n else float("nan"),
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
    }


# ---------------------------------------------------------------------------
# Per-instance certificate scoring (reuses correlation_length/certificate
# unmodified against a frozen, already-trained model -- no training here)
# ---------------------------------------------------------------------------

@dataclass
class InstanceRecord:
    split: str
    index: int
    tissue_type: str
    D_ischemic: float  # == D_healthy (1.0) for homogeneous rows in this dataset's manifest
    block_present: bool
    model_name: str
    ell_c: float
    ell_c_method: str
    front_width: float
    certificate_ratio: float
    certificate_pass: bool
    certificate_margin: float
    score: float  # s = w - ell_c (guide's convention; positive = certificate flags risk)

    def to_dict(self) -> dict:
        return {
            "split": self.split, "index": self.index, "tissue_type": self.tissue_type,
            "D_ischemic": self.D_ischemic, "block_present": self.block_present,
            "model_name": self.model_name, "ell_c": self.ell_c, "ell_c_method": self.ell_c_method,
            "front_width": self.front_width, "certificate_ratio": self.certificate_ratio,
            "certificate_pass": self.certificate_pass, "certificate_margin": self.certificate_margin,
            "score": self.score,
        }


def score_instance(
    loaded, D_grid: np.ndarray, dx: float, D_probe: float, k: float,
    n_points: int = 100, seed: int = 0, n_bins: int = 15, method: str = "threshold",
    batch_size: int = 32, device: str = "cpu",
) -> dict:
    """One frozen model's certificate verdict against one instance's real
    D(x,y) field. `D_probe` is the scalar used for the certificate's own
    `D` argument -- this instance's true `D_ischemic` (== 1.0 for a
    homogeneous instance), i.e. the worst-case physical conductivity this
    specific scenario actually has, so the certificate is tested against the
    ground-truth physical regime rather than the model's own trained D.
    `D_grid`/`dx` (this instance's real, spatially-varying conductivity
    field) are only used to draw collocation points/local D for the gradient
    correlation length itself (`compute_correlation_length`), exactly as
    every other stage in this repo already does (e.g.
    `edgar_metrics.run_correlation_and_certificate`).
    """
    domain: Domain = loaded.domain
    points = sample_spatial_points(domain, D_grid, dx, n_points, t_fixed=0.5 * domain.T, seed=seed)
    corr = compute_correlation_length(
        loaded.model, points, loaded.params, loaded.stim, domain.Lx,
        n_bins=n_bins, method=method, batch_size=batch_size, device=device,
    )
    cert = certificate(corr["ell_c"], D_probe, k)
    score = cert["front_width"] - corr["ell_c"] if np.isfinite(corr["ell_c"]) else float("inf")
    return {
        "ell_c": corr["ell_c"], "ell_c_method": corr["method_used"], "front_width": cert["front_width"],
        "certificate_ratio": cert["ratio"], "certificate_pass": cert["pass"], "certificate_margin": cert["margin"],
        "score": score,
    }


def gather_instance_records(loaded_models: list, data_dir, splits: tuple[str, ...] = ("train", "test", "validation"), **score_kwargs) -> list[InstanceRecord]:
    """Runs `score_instance` for every (model, dataset instance) pair across
    the given splits -- the full AUROC dataset this stage's ROC/AUROC
    analysis is built from. `data_dir` is the AP synthetic dataset root
    (`data/generated`); every instance's ground-truth `D` field and
    `block_present` label come directly from its saved run file / manifest,
    never fabricated.
    """
    from src.utils.dataset import load_manifest, load_run

    records: list[InstanceRecord] = []
    for split in splits:
        manifest = load_manifest(data_dir, split)
        n = len(manifest["tissue_type"])
        for i in range(n):
            run = load_run(data_dir, split, i)
            D_grid, dx = run["D"], run["dx"]
            D_ischemic = float(manifest["D_ischemic"][i])
            block_present = bool(manifest["block_present"][i])
            tissue_type = str(manifest["tissue_type"][i])

            for loaded in loaded_models:
                result = score_instance(loaded, D_grid, dx, D_probe=D_ischemic, k=loaded.params.k, **score_kwargs)
                records.append(InstanceRecord(
                    split=split, index=i, tissue_type=tissue_type, D_ischemic=D_ischemic,
                    block_present=block_present, model_name=loaded.name, **result,
                ))
    return records
