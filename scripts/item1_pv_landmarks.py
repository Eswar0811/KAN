"""Seven-item upgrade, Phase 7 / Item 1 (SEVEN_ITEMS_IMPLEMENTATION_GUIDE.md):
landmark-based PV/MV detection on every clipped patient atrium, to see how
many of the 27 clipped meshes (data/processed/miccai_la/<case>/surface_clipped.vtk,
written by run_phase3_atria.py) have exactly 4 PV + 1 MV boundary openings.

Rule-based, not trained:
  1. extract open boundary loops (boundary_loops(), reused from src/data/la_atlas.py);
  2. per loop: length, centroid, best-fit-plane normal (SVD of centred points),
     mean in-plane radius;
  3. classify: MV = the single largest loop by length; the next four, ranked
     by length, are the PV candidates; anything beyond that is "other" (a
     clipping artefact -- a stray small loop from an imperfect cut).
Success for an atrium = exactly 5 boundary loops (1 MV + 4 PV), i.e. no
"other" loops and no missing PV. This is the algorithmic half of the gate.

Honesty note on the manual-check half of the pre-registered gate ("landmark
error <= 3 mm on a manually checked subset of >= 5 atria"): this script
reports centroid/normal/radius for every loop so a human can check them, but
it does NOT fabricate a manual check. `manual_check_done` is false in the
summary until a person actually compares >=5 atria against ground truth;
report the gate as "algorithmic count only, manual-check pending" until then.
Writes results/item1_pv/{pv_detection.csv,summary.json}.
Usage: python scripts/item1_pv_landmarks.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import meshio
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.la_atlas import boundary_loops

CASES_DIR = REPO_ROOT / "data" / "processed" / "miccai_la"


def loop_features(points: np.ndarray, loop: np.ndarray) -> dict:
    pts = points[loop]
    centroid = pts.mean(0)
    centred = pts - centroid
    length = float(np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1).sum())
    _, _, vt = np.linalg.svd(centred)
    normal = vt[2]                                   # least-variance direction = best-fit-plane normal
    radius = float(np.linalg.norm(centred - np.outer(centred @ normal, normal), axis=1).mean())
    return {"n_vertices": int(len(loop)), "length_mm": length, "centroid": centroid.tolist(),
            "normal": normal.tolist(), "radius_mm": radius}


def classify(loops: list[np.ndarray], points: np.ndarray) -> list[dict]:
    feats = [loop_features(points, lp) for lp in loops]
    order = np.argsort([-f["length_mm"] for f in feats])     # largest first
    labels = ["other"] * len(feats)
    if len(order) >= 1:
        labels[order[0]] = "MV"
    for rank, idx in enumerate(order[1:5], start=1):
        labels[idx] = f"PV{rank}"
    for i, f in enumerate(feats):
        f["label"] = labels[i]
    return feats


def main() -> dict:
    out = REPO_ROOT / "results" / "item1_pv"
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.parent.name for p in CASES_DIR.glob("*/surface_clipped.vtk"))
    rows, per_case = [], {}
    for case in cases:
        mesh = meshio.read(CASES_DIR / case / "surface_clipped.vtk")
        pts = mesh.points
        faces = mesh.cells_dict.get("triangle")
        if faces is None or len(faces) == 0:
            per_case[case] = {"error": "no triangle cells"}
            continue
        loops = boundary_loops(faces)
        feats = classify(loops, pts)
        n_pv = sum(f["label"].startswith("PV") for f in feats)
        n_mv = sum(f["label"] == "MV" for f in feats)
        n_other = sum(f["label"] == "other" for f in feats)
        success = bool(n_mv == 1 and n_pv == 4 and n_other == 0)
        per_case[case] = {"n_loops": len(loops), "n_mv": n_mv, "n_pv": n_pv, "n_other": n_other,
                          "success_4pv_1mv": success, "loops": feats}
        for f in feats:
            rows.append({"case": case, "label": f["label"], "n_vertices": f["n_vertices"],
                        "length_mm": round(f["length_mm"], 2), "radius_mm": round(f["radius_mm"], 2)})
        print(case, "loops", len(loops), "mv", n_mv, "pv", n_pv, "other", n_other, "success", success, flush=True)

    n_success = sum(v.get("success_4pv_1mv", False) for v in per_case.values())
    n_total = len(per_case)
    with open(out / "pv_detection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "label", "n_vertices", "length_mm", "radius_mm"])
        w.writeheader()
        w.writerows(rows)
    summary = {"n_cases": n_total, "n_success_4pv_1mv": n_success,
               "gate_algorithmic_27_of_27": bool(n_success == n_total and n_total >= 27),
               "manual_check_done": False,
               "manual_check_note": ("landmark error <=3mm on a manually checked subset of >=5 atria has NOT been "
                                     "verified by a person in this run; per_case[*]['loops'][*] gives centroid, "
                                     "normal and radius for a human to check against ground truth before this "
                                     "gate is claimed as fully passed"),
               "per_case": per_case}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("ITEM1", n_success, "/", n_total, "gate_algorithmic", summary["gate_algorithmic_27_of_27"], flush=True)
    return summary


if __name__ == "__main__":
    main()
