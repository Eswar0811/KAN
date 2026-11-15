"""MICCAI LA: MLP-PINN vs ChebyKAN statistical comparison.

Thin wrapper around `edgar_report.compare_predictions_paired` (paired
t-test, Wilcoxon signed-rank, 10k-bootstrap CI, Cohen's d over per-node
error arrays) -- the same test battery already validated for EDGAR's
per-mesh-node pairing applies unmodified to an LA mesh's per-node error.
"""
from __future__ import annotations

import numpy as np

from src.evaluation.edgar_report import compare_predictions_paired

__all__ = ["compare_predictions_paired", "compare_two_models"]


def compare_two_models(act_pred_by_model: dict, act_true: np.ndarray, metric_name: str = "activation_error") -> dict:
    """Runs `compare_predictions_paired` for exactly the two models this
    framework evaluates (MLP-PINN, ChebyKAN) when both predictions and a
    ground-truth field are available. Returns `{}` (not an error) if fewer
    than two models were evaluated, or if `act_true` is `None` -- a MICCAI
    anatomy-only dataset with no paired electrophysiology ground truth has
    no per-node error to compare, which is an expected, honestly-reported
    state (see `miccai_report.py`'s limitations section), not a failure.
    """
    model_names = sorted(act_pred_by_model)
    if len(model_names) != 2 or act_true is None:
        return {}
    a, b = model_names
    error_a = np.abs(act_pred_by_model[a] - act_true)
    error_b = np.abs(act_pred_by_model[b] - act_true)
    return {metric_name: compare_predictions_paired(error_a, error_b, a, b, metric_name)}
