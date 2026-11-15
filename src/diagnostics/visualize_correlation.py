"""Figures for the gradient correlation engine (Stage 4): correlation-matrix
heatmap, distance matrix, correlation-vs-distance decay curve with the ell_c
marker, and a histogram of per-point gradient norms. Pure post-processing of
compute_correlation_length()'s output dict -- no torch dependency, so plots
can be regenerated from a saved result without reloading any model.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_OUT_DIR = Path("results/correlation")


def plot_correlation_matrix(result: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(result["correlation_matrix"], cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title("Gradient cosine-similarity matrix")
    ax.set_xlabel("point index")
    ax.set_ylabel("point index")
    fig.colorbar(im, ax=ax, label="cosine similarity")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_distance_matrix(result: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(result["distance_matrix"], cmap="viridis")
    ax.set_title("Pairwise spatial distance matrix")
    ax.set_xlabel("point index")
    ax.set_ylabel("point index")
    fig.colorbar(im, ax=ax, label="distance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_decay_curve(result: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    bc, mc, sc = result["bin_centers"], result["mean_correlation"], result["std_correlation"]
    valid = np.isfinite(mc)
    ax.plot(bc[valid], mc[valid], "o-", label="mean correlation")
    ax.fill_between(bc[valid], (mc - sc)[valid], (mc + sc)[valid], alpha=0.2, label="+/- 1 std")

    ell_c = result["ell_c"]
    if np.isfinite(ell_c) and valid.any():
        c0 = mc[valid][0]
        ax.axhline(c0 / np.e, color="gray", linestyle="--", linewidth=1, label="C0 / e")
        ax.axvline(ell_c, color="red", linestyle="--", linewidth=1.5, label=f"ell_c = {ell_c:.3f}")

    ax.set_xlabel("distance")
    ax.set_ylabel("mean gradient cosine similarity")
    ax.set_title(f"Correlation decay ({result['method_used']})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_gradient_norm_histogram(result: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.hist(result["gradient_norms"], bins=30)
    ax.set_xlabel("||gradient||_2 per point")
    ax.set_ylabel("count")
    ax.set_title("Per-point parameter-gradient norm distribution")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_all_plots(result: dict, out_dir: Path = DEFAULT_OUT_DIR, prefix: str = "") -> dict:
    """Generate and save all four figures. `prefix` (e.g. a model/run name)
    keeps outputs from different runs from clobbering each other in the same
    out_dir. Returns the saved file paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{prefix}_" if prefix else ""

    paths = {
        "correlation_matrix": out_dir / f"{tag}correlation_matrix.png",
        "distance_matrix": out_dir / f"{tag}distance_matrix.png",
        "decay_curve": out_dir / f"{tag}decay_curve.png",
        "gradient_norm_histogram": out_dir / f"{tag}gradient_norm_histogram.png",
    }

    plot_correlation_matrix(result, paths["correlation_matrix"])
    plot_distance_matrix(result, paths["distance_matrix"])
    plot_decay_curve(result, paths["decay_curve"])
    plot_gradient_norm_histogram(result, paths["gradient_norm_histogram"])

    return paths
