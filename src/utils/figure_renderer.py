"""Shared figure-rendering conventions for the benchmark suite (Task 12).

A single rcParams block, applied by every figure-producing module across
every stage (synthetic/EDGAR/optical-mapping figures already have their own
established look via each stage's own script; MICCAI's figures --
`src.evaluation.miccai_visualization` -- and the benchmark's aggregate
figures route through `apply_house_style()` so regenerated publication
figures share identical fonts/DPI/layout). This module does not modify any
existing figure code in `edgar_report.py` / `optical_report.py` /
`certificate.py` -- those keep their own already-established look; this is
purely additive for the new MICCAI + aggregate figures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FORMATS = ("png", "pdf", "svg")

HOUSE_RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
}


def apply_house_style() -> None:
    """Idempotent -- safe to call before every figure, cheap enough that
    doing so isn't worth caching/guarding against repeat calls.
    """
    plt.rcParams.update(HOUSE_RCPARAMS)


def save_all_formats(render_fn, stem: Path) -> dict:
    """Calls `render_fn(out_path)` once per format in `FORMATS`
    (png/pdf/svg). Every `render_fn` is expected to be a pure, deterministic
    matplotlib call (build the figure, `savefig(out_path)`, `plt.close`) --
    re-invoking it per format guarantees identical layout/DPI/fonts across
    formats by construction, rather than trying to re-serialize one in-memory
    figure through three different backends.
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in FORMATS:
        out_path = stem.with_suffix(f".{ext}")
        render_fn(out_path)
        paths[ext] = out_path
    return paths
