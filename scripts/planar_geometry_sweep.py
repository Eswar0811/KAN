"""Patch geometries with the corrected equation (manuscript Section 2.2 / limits; checklist item
"Rerun the four geometries ... and record every rejected one").

For each candidate (patch radius, patch centre x) it
  1. simulates the ischemic field with the corrected FD solver (configs/ischemic_patch.yaml settings, T = 15),
  2. records the old T = 15 label of verify_conduction_block (kept as a column only: it is a snapshot in time and
     the corrected wave reaches the far side sooner), and applies the agreed rule: a geometry is a block when some cells
     inside the patch are still inactive at T = 60,
  3. counts never-activating cells at T = 60 (complete activation) and their share of the patch,
  4. for every geometry with an inactive core, fits the reference twin and scores K_own / K_cal / Q / disc scan with the
     same code as scripts/planar_table1.py (seed 0 by default; the healthy twin is shared).

Candidates include the four accepted geometries of the paper (radius 0.32/0.28/0.29, centre 0.50/0.40/0.43),
the rejected ones named in the guide (radius 0.20; centres at 0.3 or less) and small patches (0.12) to report
the size limit below which no block forms.

Usage:  python scripts/planar_geometry_sweep.py [--seed 0] [--steps 6000] [--quick]
Writes results/planar_geometry_sweep/{geometries.json, geometries.md}
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import planar_boundary_longrun as bl  # noqa: E402
import planar_table1 as t1  # noqa: E402
from src.diagnostics.cardiac_metrics import activation_time_map  # noqa: E402
from src.generators.ischemic_patch import circular_patch_mask, verify_conduction_block  # noqa: E402
from src.security.forgery import ReferenceField, load_reference  # noqa: E402
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import generate_ischemic_dataset as gen  # noqa: E402

OUT = REPO_ROOT / "results/planar_geometry_sweep"
CANDIDATES = [  # (tag, radius, centre_x)  centre_y = 0.5 throughout
    ("large_central", 0.32, 0.50), ("small_central", 0.28, 0.50), ("large_offset", 0.32, 0.40),
    ("small_offset", 0.29, 0.43),
    ("r0.20_central", 0.20, 0.50), ("r0.12_central", 0.12, 0.50), ("r0.20_offset0.4", 0.20, 0.40),
    ("r0.32_x0.30", 0.32, 0.30), ("r0.32_x0.25", 0.32, 0.25), ("r0.28_x0.30", 0.28, 0.30),
]


def build_reference(cfg: dict, seed: int) -> tuple[ReferenceField, dict]:
    sim = gen.run_simulation(cfg, seed)
    r = sim["result"]
    V, W, t = r["V"].astype(np.float32), r["W"].astype(np.float32), r["t"]
    act = activation_time_map(V, t, threshold=cfg["activation_threshold"])
    d = cfg["diffusion"]
    ver = verify_conduction_block(act, cfg["dx"], patch_center_x=d["patch_center"][0], patch_center_y=d["patch_center"][1],
                                  patch_radius=d["patch_radius"], min_activated_fraction=cfg["block_verification"]["min_activated_fraction"],
                                  beyond_activated_threshold=cfg["block_verification"].get("beyond_activated_threshold"))
    g, dx = cfg["grid_size"], cfg["dx"]
    ref = ReferenceField(V=V, W=W, t=np.linspace(0, cfg["simulation_time"], V.shape[0]).astype(np.float32), grid_size=g, dx=dx,
                         L=(g - 1) * dx, T=cfg["simulation_time"], params=AlievPanfilovParams(**cfg["model_params"]),
                         stim=StimulusProtocol(**cfg["stimulus"]), diffusion=d, activation_threshold=cfg["activation_threshold"])
    return ref, ver


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.device:
        t1.DEVICE = args.device
    if args.quick:
        args.steps = 300
    OUT.mkdir(parents=True, exist_ok=True)
    t1.OUT_DIR = OUT
    t1.CKPT_DIR = OUT / "checkpoints"

    base = bl.load_cfg()
    ref_h = None
    rows = []
    for tag, radius, cx in CANDIDATES[: 3 if args.quick else None]:
        cfg = copy.deepcopy(base)
        cfg["diffusion"]["patch_radius"], cfg["diffusion"]["patch_center"] = radius, [cx, 0.5]
        ref_i, ver = build_reference(cfg, args.seed)
        ever60 = bl.activated_by(cfg, cfg["diffusion"]["ischemic_D"], [60.0])[60.0]
        patch = circular_patch_mask(cfg["grid_size"], cfg["dx"], radius, cx, 0.5)
        ver60 = verify_conduction_block(np.where(ever60, 0.0, np.nan), cfg["dx"], patch_center_x=cx, patch_center_y=0.5,
                                        patch_radius=radius, min_activated_fraction=cfg["block_verification"]["min_activated_fraction"],
                                        beyond_activated_threshold=cfg["block_verification"].get("beyond_activated_threshold"))
        has_core = bool((~ever60 & patch).sum() > 0)
        row = {"tag": tag, "radius": radius, "centre_x": cx, "classification": ver["classification"],
               "classification_T60": ver60["classification"], "block_verified": bool(ver["block_verified"]),
               "persistent_core": has_core,
               "inactive_cells_T60": int((~ever60).sum()), "inactive_in_patch_T60": int((~ever60 & patch).sum()),
               "patch_cells": int(patch.sum()), "inactive_share_of_patch_T60": float((~ever60 & patch).sum() / patch.sum()),
               "t15_label": ver["classification"],
               # agreed rule: a block = some cells inside the patch are still inactive at T = 60
               "status": "block (inactive core at T=60)" if has_core else "no block (all cells activate by T=60)"}
        if has_core:
            if ref_h is None:
                ref_h = load_reference(t1.HEALTHY_DIR, metadata_source=t1.ISCHEMIC_DIR / "metadata.json")
            t0 = time.time()
            m = t1.seed_metrics(args.seed, args.steps, ref_i=ref_i, ref_h=ref_h, tag="_" + tag)
            row.update({k: m[k] for k in ("K_own_reference", "K_own_fixed", "K_own_adjusted", "K_cal_fixed", "K_cal_adjusted",
                                          "Q_drop_whole", "Q_drop_patch", "Q_gauge", "best_claimed_D", "block_presented_by_healthy")})
            row["scan_score"] = {k: m[f"scan_{k}"]["scan_score"] for k in ("reference", "fixed", "adjusted")}
            row["fit_seconds"] = time.time() - t0
        rows.append(row)
        print(row, flush=True)

    suffix = "_quick" if args.quick else ""
    (OUT / f"geometries{suffix}.json").write_text(json.dumps(rows, indent=1))
    md = ["# Patch geometries (corrected equation, seed %d)" % args.seed, "",
          "| geometry | radius | centre x | block at T=60 | old T=15 label | inactive cells T=60 (share of patch) | K_own ref / fixed / adjusted | Q_drop whole | healthy twin shows no block |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        k = (f"{r['K_own_reference']:.2f} / {r['K_own_fixed']:.2f} / {r['K_own_adjusted']:.2f}" if "K_own_fixed" in r else "-")
        q = f"{r['Q_drop_whole']:.1f}" if "Q_drop_whole" in r else "-"
        nb = str(not r["block_presented_by_healthy"]) if "block_presented_by_healthy" in r else "-"
        md.append(f"| {r['tag']} | {r['radius']} | {r['centre_x']} | {r['status']} | {r['t15_label']} | {r['inactive_in_patch_T60']} "
                  f"({100 * r['inactive_share_of_patch_T60']:.0f}%) | {k} | {q} | {nb} |")
    (OUT / f"geometries{suffix}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
