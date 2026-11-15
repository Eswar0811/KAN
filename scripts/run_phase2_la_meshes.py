"""Phase 2 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md): mesh every downloaded
2018 LA case (scripts/fetch_la2018.py) with src/data/la_mesh_pipeline.py.

Writes data/processed/miccai_la/<case>/surface.vtk and
results/la_meshes/{summary.json, report.md, gallery.png}.

Usage: python scripts/run_phase2_la_meshes.py [max_cases]
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import time
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.la_mesh_pipeline import LA2018_SPACING_SOURCE, clean_la_surface, load_la2018_h5, passes_quality
from src.data.miccai_geometry import write_mesh_vtk

FIBERNET_AREA_CM2 = 87.1


def gallery(meshes: list, path: Path) -> None:
    fig = plt.figure(figsize=(12, 8))
    for k, (case, m) in enumerate(meshes[:6]):
        ax = fig.add_subplot(2, 3, k + 1, projection="3d")
        P = m.points - m.points.mean(0)
        ax.plot_trisurf(P[:, 0], P[:, 1], P[:, 2], triangles=m.faces, color="#2a78d6", edgecolor="none",
                        linewidth=0, alpha=1.0, shade=True)
        r = np.abs(P).max()
        ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
        ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
        ax.set_title(case[:10], fontsize=9)
    fig.suptitle("2018 LA challenge cases: cleaned, remeshed surfaces (mm)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(max_cases: int | None = None) -> dict:
    data_dir = REPO_ROOT / "data" / "la2018"
    cases = sorted(p.name for p in data_dir.iterdir() if (p / "mri_norm2.h5").exists())
    cases = cases[:max_cases] if max_cases else cases
    per_case, meshes, failures = {}, [], {}
    for i, case in enumerate(cases):
        t0 = time.time()
        try:
            mesh, stats = clean_la_surface(load_la2018_h5(data_dir / case / "mri_norm2.h5"))
        except Exception as e:  # keep going; a failed case is reported, not silently dropped
            failures[case] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            continue
        stats["checks"] = passes_quality(stats)
        stats["runtime_s"] = time.time() - t0
        per_case[case] = stats
        write_mesh_vtk(mesh, REPO_ROOT / "data" / "processed" / "miccai_la" / case / "surface.vtk")
        meshes.append((case, mesh))
        print(f"[{i + 1}/{len(cases)}] {case}: {stats['n_points']} pts, edge {stats['mean_edge_mm']:.3f} mm, "
              f"area {stats['area_cm2']:.1f} cm2, qmin {stats['quality_min']:.3f}, q01 {stats['quality_p01']:.3f}, "
              f"nonmanifold {stats['non_manifold_edges']}, boundary {stats['boundary_edges']}, "
              f"{stats['runtime_s']:.1f}s {({k: round(v, 1) for k, v in stats['timing'].items()})}", flush=True)

    areas = np.array([s["area_cm2"] for s in per_case.values()])
    all_pass = {c: bool(all(s["checks"].values())) for c, s in per_case.items()}
    n_pass = int(sum(all_pass.values()))
    summary = {
        "n_cases_attempted": len(cases), "n_meshed": len(per_case), "n_failed": len(failures), "failures": failures,
        "spacing_source": LA2018_SPACING_SOURCE,
        "area_cm2": {"median": float(np.median(areas)), "min": float(areas.min()), "max": float(areas.max()),
                     "fibernet_reference": FIBERNET_AREA_CM2} if len(areas) else None,
        "mean_edge_mm_median": float(np.median([s["mean_edge_mm"] for s in per_case.values()])) if per_case else None,
        "n_passing_all_checks": n_pass,
        "check_pass_counts": {k: int(sum(s["checks"][k] for s in per_case.values()))
                              for k in (next(iter(per_case.values()))["checks"] if per_case else {})},
        "gate2": {
            "ge_20_meshed": bool(len(per_case) >= 20),
            "median_area_60_to_150_cm2": bool(len(areas) and 60 <= np.median(areas) <= 150),
            "all_cases_pass_quality": bool(per_case and n_pass == len(per_case)),
            "pv_mv_clipping_done": False,
        },
        "per_case": per_case,
    }
    out = REPO_ROOT / "results" / "la_meshes"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    if meshes:
        gallery(meshes, out / "gallery.png")
    g = summary["gate2"]
    lines = ["# Phase 2: 2018 LA challenge surfaces", "",
             f"Meshed {len(per_case)}/{len(cases)} (failed {len(failures)}). Spacing: {LA2018_SPACING_SOURCE}.",
             f"Median area {summary['area_cm2']['median']:.1f} cm2 (range {areas.min():.1f}-{areas.max():.1f}; "
             f"FiberNet {FIBERNET_AREA_CM2}). Median mean edge {summary['mean_edge_mm_median']:.3f} mm." if per_case else "",
             f"Cases passing every quality check: {n_pass}/{len(per_case)}; per check: {summary['check_pass_counts']}.", "",
             "## Gate 2", "", *[f"- {k}: **{'PASS' if v else 'FAIL'}**" for k, v in g.items()], "",
             "PV/MV clipping and landmark pacing sites (Steps 2.2.4, 2.3) are not implemented; surfaces are closed."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_case"}, indent=1))
    return summary


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
