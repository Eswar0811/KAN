"""Stage 5, Part A: the physical propagation-scale certificate.

Compares the gradient correlation length ell_c (Stage 4, src/diagnostics/
correlation_length.py) against the physical front width w = sqrt(D/k) of the
Aliev-Panfilov wavefront. This module only *consumes* an already-computed
ell_c value -- it does not touch gradient_engine.py, correlation_utils.py,
correlation_length.py, or visualize_correlation.py.

No hard-coded thresholds: the only decision rule is the physical definition
itself, ell_c >= w (ratio >= 1). Everything else (margin, ratio) falls out of
that directly rather than a tuned constant.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_OUT_DIR = Path("results/certificate")


def front_width(D, k):
    """Physical front width w = sqrt(D / k).

    D: scalar or array (spatially-varying conductivity) -> matching scalar or
    elementwise front-width map. k: scalar reaction-rate parameter.
    """
    D = np.asarray(D, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(D / k)


def certificate(ell_c: float, D, k: float) -> dict:
    """Compare ell_c against the physical front width w = sqrt(D/k).

    D may be a scalar (uniform conductivity -> a single w and ratio) or an
    array (spatially varying -> front_width_map/ratio_map are returned too).
    For a map, "pass"/"margin"/"ratio"/"front_width" summarize the worst-case
    point (minimum ratio): a single under-resolved location is enough for the
    certificate to fail there, so the summary should reflect that, not an
    average that could mask it.

    Returns: {pass, margin, ell_c, front_width, ratio, front_width_map,
    ratio_map} -- the last two are None for scalar D.
    """
    if not np.isfinite(ell_c):
        w = front_width(D, k)
        is_map = np.ndim(w) > 0
        return {
            "pass": False,
            "margin": float("nan"),
            "ell_c": float(ell_c),
            "front_width": float(np.nanmin(w)) if is_map else float(w),
            "ratio": float("nan"),
            "front_width_map": w if is_map else None,
            "ratio_map": (np.full_like(w, np.nan) if is_map else None),
        }

    w = front_width(D, k)
    ratio = ell_c / w
    is_map = np.ndim(w) > 0

    if is_map:
        worst_idx = np.unravel_index(np.nanargmin(ratio), ratio.shape)
        summary_ratio = float(ratio[worst_idx])
        summary_w = float(w[worst_idx])
    else:
        summary_ratio = float(ratio)
        summary_w = float(w)

    return {
        "pass": bool(summary_ratio >= 1.0),
        "margin": float(ell_c - summary_w),
        "ell_c": float(ell_c),
        "front_width": summary_w,
        "ratio": summary_ratio,
        "front_width_map": w if is_map else None,
        "ratio_map": ratio if is_map else None,
    }


def plot_front_width_map(w_map: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(w_map, cmap="viridis", origin="lower")
    ax.set_title("Physical front width w = sqrt(D / k)")
    ax.set_xlabel("x index")
    ax.set_ylabel("y index")
    fig.colorbar(im, ax=ax, label="w")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ratio_map(ratio_map: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    finite = ratio_map[np.isfinite(ratio_map)]
    vmax = max(2.0, float(finite.max())) if finite.size else 2.0
    im = ax.imshow(ratio_map, cmap="RdYlGn", vmin=0.0, vmax=vmax, origin="lower")
    ax.contour(ratio_map, levels=[1.0], colors="black", linewidths=1.5, linestyles="--")
    ax.set_title("Certificate ratio ell_c / w (>=1 passes; dashed = boundary)")
    ax.set_xlabel("x index")
    ax.set_ylabel("y index")
    fig.colorbar(im, ax=ax, label="ratio")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pass_fail_summary(result: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.axis("off")
    if not np.isfinite(result["ratio"]):
        label, color = "FAIL (ell_c undefined)", "firebrick"
    else:
        label, color = ("PASS", "seagreen") if result["pass"] else ("FAIL", "firebrick")
    ax.text(0.5, 0.72, label, ha="center", va="center", fontsize=30, color=color, weight="bold", transform=ax.transAxes)
    detail = (
        f"ell_c = {result['ell_c']:.4f}\n"
        f"front_width (worst case) = {result['front_width']:.4f}\n"
        f"ratio = {result['ratio']:.4f}\n"
        f"margin = {result['margin']:+.4f}"
    )
    ax.text(0.5, 0.32, detail, ha="center", va="center", fontsize=11, transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_certificate_plots(result: dict, out_dir: Path = DEFAULT_OUT_DIR, prefix: str = "") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{prefix}_" if prefix else ""

    paths = {"summary": out_dir / f"{tag}summary.png"}
    plot_pass_fail_summary(result, paths["summary"])

    if result.get("front_width_map") is not None:
        paths["front_width_map"] = out_dir / f"{tag}front_width_map.png"
        plot_front_width_map(result["front_width_map"], paths["front_width_map"])
        paths["ratio_map"] = out_dir / f"{tag}ratio_map.png"
        plot_ratio_map(result["ratio_map"], paths["ratio_map"])

    return paths
