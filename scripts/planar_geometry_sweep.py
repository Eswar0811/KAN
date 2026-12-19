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

Usage:  python scripts/planar_geometry_sweep.py --seeds 0 1 2 3 [--shard A] [--device cuda:0]   (and --seeds 4 5 6 7 --shard B --device cuda:1)
        python scripts/planar_geometry_sweep.py --aggregate
The four paper geometries get every seed (Fix 7); the other candidates get seed 0 only. The healthy twin is fitted once per seed and
shared by all geometries (checkpoint healthy_seed{s}_steps{steps}.pt). Writes results/planar_geometry_sweep/{geometries.json, geometries.md, per_seed/}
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


PAPER_GEOMETRIES = ("large_central", "small_central", "large_offset", "small_offset")
METRICS = ("K_own_reference", "K_own_fixed", "K_own_adjusted", "K_cal_fixed", "K_cal_adjusted",
           "Q_drop_whole", "Q_drop_patch", "Q_gauge", "best_claimed_D")


def classify(base: dict, data_seed: int, limit: int | None = None):
    """Solver-level rows for every candidate: the agreed T = 60 rule plus the old T = 15 label as its own column."""
    rows, refs = [], {}
    for tag, radius, cx in CANDIDATES[:limit]:
        cfg = copy.deepcopy(base)
        cfg["diffusion"]["patch_radius"], cfg["diffusion"]["patch_center"] = radius, [cx, 0.5]
        ref_i, ver = build_reference(cfg, data_seed)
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
               "t15_label": ver["classification"],   # the old snapshot label, kept as a column only
               # agreed rule: a block = some cells inside the patch are still inactive at T = 60
               "status": "block (inactive core at T=60)" if has_core else "no block (all cells activate by T=60)"}
        rows.append(row)
        refs[tag] = (cfg, ref_i)
        print({k: row[k] for k in ("tag", "radius", "centre_x", "status", "t15_label", "inactive_in_patch_T60")}, flush=True)
    return rows, refs


def t_interval(x) -> dict:
    x = np.asarray(x, float)
    if len(x) < 2:
        return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None}
    from scipy import stats
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"n": int(len(x)), "mean": float(x.mean()), "lo": float(x.mean() - h), "hi": float(x.mean() + h),
            "min": float(x.min()), "max": float(x.max())}


def aggregate() -> None:
    cls = json.loads(sorted(OUT.glob("classification*.json"))[0].read_text())
    rows = []
    for row in cls:
        per = [json.loads(f.read_text()) for f in sorted((OUT / "per_seed").glob(f"{row['tag']}_seed*.json"))]
        row = dict(row)
        if per:
            row["seeds"] = [m["seed"] for m in per]
            row["n_seeds"] = len(per)
            row["metrics"] = {k: t_interval([m[k] for m in per]) for k in METRICS}
            row["diagnosis_flipped_n"] = int(sum(bool(m["block_reference"]) and not m["block_presented_by_healthy"] for m in per))
            row["scan_score"] = {k: t_interval([m[f"scan_{k}"]["scan_score"] for m in per]) for k in ("reference", "fixed", "adjusted")}
        rows.append(row)
    (OUT / "geometries.json").write_text(json.dumps(rows, indent=1))
    md = ["# Patch geometries (corrected equation; mean and 95% interval over twin seeds)", "",
          "Rule: a block = some cells inside the patch are inactive at T = 60. The old T = 15 label is kept as its own column.", "",
          "| geometry | radius | centre x | status | old T=15 label | inactive in patch T=60 (share) | seeds | K_own reference | K_own fixed | K_own adjusted | Q_drop whole | Q_gauge | flipped |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    f = lambda m, k, d=2: ("-" if k not in m else (f"{m[k]['mean']:.{d}f}" if "lo" not in m[k] else  # noqa: E731
                           f"{m[k]['mean']:.{d}f} [{m[k]['lo']:.{d}f}, {m[k]['hi']:.{d}f}]"))
    for r in rows:
        m = r.get("metrics", {})
        n = r.get("n_seeds", 0)
        md.append(f"| {r['tag']} | {r['radius']} | {r['centre_x']} | {r['status']} | {r['t15_label']} | {r['inactive_in_patch_T60']} "
                  f"({100 * r['inactive_share_of_patch_T60']:.0f}%) | {n or '-'} | {f(m, 'K_own_reference')} | {f(m, 'K_own_fixed')} | "
                  f"{f(m, 'K_own_adjusted')} | {f(m, 'Q_drop_whole', 1)} | {f(m, 'Q_gauge', 1)} | "
                  f"{(str(r['diagnosis_flipped_n']) + ' of ' + str(n)) if n else '-'} |")
    md += ["", "Single-seed rows (seeds = 1) carry no interval and must not be printed as a range."]
    (OUT / "geometries.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help="single twin seed (used when --seeds is not given)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="twin seeds to fit, e.g. 0 1 2 3 (Fix 7: 0-7)")
    ap.add_argument("--data-seed", type=int, default=0, help="seed of the simulated reference field (not the twin seed)")
    ap.add_argument("--full-geoms", nargs="+", default=list(PAPER_GEOMETRIES),
                    help="geometries that get every seed; the other candidates get seed 0 only")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--shard", default="", help="label for this process's classification file when shards run in parallel")
    ap.add_argument("--aggregate", action="store_true", help="merge classification*.json and per_seed/*.json into geometries.json/.md")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    global OUT
    if args.device:
        t1.DEVICE = args.device
    if args.quick:   # smoke test: 2 candidates, 1 seed, few steps, separate folder
        args.steps = min(args.steps, 300)
        OUT = REPO_ROOT / "results/planar_geometry_sweep_quick"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "per_seed").mkdir(exist_ok=True)
    t1.OUT_DIR = OUT
    t1.CKPT_DIR = OUT / "checkpoints"
    if args.aggregate:
        aggregate()
        return
    seeds = args.seeds if args.seeds is not None else [args.seed]

    base = bl.load_cfg()
    rows, refs = classify(base, args.data_seed, limit=2 if args.quick else None)
    (OUT / f"classification{('_' + args.shard) if args.shard else ''}.json").write_text(json.dumps(rows, indent=1))
    ref_h = None
    for row in rows:
        if not row["persistent_core"]:
            continue
        tag = row["tag"]
        my_seeds = seeds if tag in args.full_geoms else [s for s in seeds if s == 0]
        if args.quick:
            my_seeds = my_seeds[:1]
        for sd in my_seeds:
            out = OUT / "per_seed" / f"{tag}_seed{sd}.json"
            if out.exists():
                continue
            if ref_h is None:
                ref_h = load_reference(t1.HEALTHY_DIR, metadata_source=t1.ISCHEMIC_DIR / "metadata.json")
            t0 = time.time()
            m = t1.seed_metrics(sd, args.steps, ref_i=refs[tag][1], ref_h=ref_h, tag="_" + tag)
            keep = {k: m[k] for k in METRICS + ("block_reference", "block_presented_by_healthy")}
            keep.update({f"scan_{k}": {"scan_score": m[f"scan_{k}"]["scan_score"]} for k in ("reference", "fixed", "adjusted")})
            keep.update({"seed": sd, "tag": tag, "steps": args.steps, "fit_seconds": time.time() - t0})
            out.write_text(json.dumps(keep, indent=1))
            print(f"[{tag} seed {sd}] K_own ref/fixed/adj {keep['K_own_reference']:.2f}/{keep['K_own_fixed']:.2f}/{keep['K_own_adjusted']:.2f} "
                  f"({keep['fit_seconds']:.0f}s)", flush=True)
    print("shard done; run with --aggregate to merge", flush=True)


if __name__ == "__main__":
    main()
