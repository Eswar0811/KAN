"""Task 7: regenerate all MICCAI Left Atrium figures from already-saved
results, without rerunning model inference.

Reloads the mesh, 2D projection, per-model predicted activation arrays, and
the metrics rows scripts/run_miccai_validation.py already persisted to
`results/miccai/predictions/` and `results/miccai/summary.json`, and calls
the exact same `miccai_visualization.generate_all_figures` those figures
were produced with the first time -- useful for re-exporting figures after a
house-style change (`src/utils/figure_renderer.py`) without paying
inference cost again.

Usage:
    python scripts/render_miccai_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ecgi_geometry import MeshData
from src.evaluation.miccai_visualization import generate_all_figures

OUT_DIR = REPO_ROOT / "results" / "miccai"


def main() -> int:
    summary_path = OUT_DIR / "summary.json"
    predictions_dir = OUT_DIR / "predictions"
    la_mesh_path = None
    for candidate in (REPO_ROOT / "data" / "processed" / "miccai").glob("*/la_mesh.npz"):
        la_mesh_path = candidate
        break

    if not summary_path.exists() or not predictions_dir.exists() or la_mesh_path is None:
        print(
            "Nothing to render yet -- results/miccai/summary.json, results/miccai/predictions/, and a "
            "processed la_mesh.npz must all exist first. Run scripts/inspect_miccai_dataset.py, "
            "scripts/preprocess_miccai.py, then scripts/run_miccai_validation.py in that order.",
            file=sys.stderr,
        )
        return 0

    summary = json.loads(summary_path.read_text())
    rows = summary["rows"]

    mesh_npz = np.load(la_mesh_path)
    mesh = MeshData(points=mesh_npz["points"], faces=mesh_npz["faces"])
    points_2d = np.load(la_mesh_path.parent / "points_2d.npy")

    act_pred_by_model = {}
    for row in rows:
        model_name = row["model_name"]
        safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
        pred_path = predictions_dir / f"act_pred_{safe_name}.npy"
        if pred_path.exists():
            act_pred_by_model[model_name] = np.load(pred_path)

    act_true_path = predictions_dir / "act_true.npy"
    act_true = np.load(act_true_path) if act_true_path.exists() else None

    corr_cert_by_model = {
        row["model_name"]: {
            "ell_c": row["ell_c"], "method_used": row["ell_c_method"], "bin_centers": np.array(row["bin_centers"]),
            "mean_correlation": np.array(row["mean_correlation"]), "front_width": row["front_width"],
            "certificate_ratio": row["certificate_ratio"], "certificate_pass": row["certificate_pass"],
            "certificate_margin": row["certificate_margin"],
        }
        for row in rows
    }

    print(f"Re-rendering figures for {len(act_pred_by_model)} model(s) from {predictions_dir} ...")
    paths = generate_all_figures(mesh, act_pred_by_model, points_2d, rows, corr_cert_by_model, OUT_DIR / "figures", act_true=act_true)
    for name in sorted(paths):
        print(f"  {name}")

    print(f"\nDone. Figures written to {OUT_DIR / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
