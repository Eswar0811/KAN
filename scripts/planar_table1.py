"""Planar Table 1, refit with the conservative equation div(D grad V) (manuscript Section 3.1).

For each seed it fits the reference twin (to the true ischemic field) and the healthy
twin (to the healthy counterpart), then scores three twins on the first 15 time units
(the residual window is FRONT_WINDOW inside it):

  reference           reference twin, residual under the TRUE conductivity D*
  fixed-conductivity  healthy twin,   residual under D* (the naive alternative)
  adjusted            healthy twin,   residual under the best co-adjusted patch conductivity

Quantities (definitions as in the README):
  K_own   = in-patch residual / residual in the ring R < r <= 1.6 R around the patch
  K_cal   = in-patch residual / ring residual of the REFERENCE twin
            (reported as a residual-level measure, not a detector; see Fix 3)
  Q_drop  = healthy-twin residual under D* / under the adjusted D, whole domain and in patch
  Q_gauge = max / min in-patch residual along the claimed-conductivity sweep; best D
  MAE, RMSE, R^2 of V (and W) for the reference twin and the healthy twin
  scan    = Fix 4: best (inside-disc / ring) residual ratio over every disc position
            with radius 0.10 L ... 0.35 L, with no knowledge of the patch position,
            plus the IoU of the best disc with the true patch
  block   = whether the twin's presented field shows a conduction block (clinical readout)

Prerequisites (they use the corrected solver):
    python scripts/generate_ischemic_dataset.py
    python scripts/generate_healthy_counterpart.py

Usage:
    python scripts/planar_table1.py                     # seeds 0-7, then aggregate
    python scripts/planar_table1.py --seeds 0 1         # a subset
    python scripts/planar_table1.py --aggregate-only    # re-aggregate existing per-seed files
    python scripts/planar_table1.py --quick             # 1 seed, 300 fit steps (smoke test only)

Writes results/planar_table1/seed{n}.json and results/planar_table1/table1.{json,md}
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.security.forgery import (  # noqa: E402
    FieldTwin,
    claimed_D_cfg,
    fit_field_twin,
    gauge_residual_sweep,
    load_reference,
    readout_from_twin,
    residual_at_points,
    spatial_residual_map,
    true_D_cfg,
)

ISCHEMIC_DIR = REPO_ROOT / "data/ischemic_reference/sample_001"
HEALTHY_DIR = REPO_ROOT / "data/ischemic_reference/healthy_counterpart"
OUT_DIR = REPO_ROOT / "results/planar_table1"
CKPT_DIR = OUT_DIR / "checkpoints"
PACING = 1.0
DEVICE = os.environ.get("KAN_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
FRONT_WINDOW = (4.0, 11.0)
SCAN_RADII = np.linspace(0.10, 0.35, 11)      # fractions of L


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- twins
def fit_or_load(ref, tag: str, seed: int, steps: int):
    ckpt = CKPT_DIR / f"{tag}_seed{seed}_steps{steps}.pt"
    if ckpt.exists():
        twin = FieldTwin(ref.L, ref.T).to(DEVICE)
        twin.load_state_dict(torch.load(ckpt, map_location=DEVICE)["state"])
        twin.eval()
        return twin
    twin, rep = fit_field_twin(ref, PACING, steps=steps, seed=seed, device=DEVICE)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state": twin.state_dict(), "data_loss": rep.final_data_loss}, ckpt)
    log(f"  fitted {tag} seed={seed}: data loss {rep.final_data_loss:.6f} ({rep.seconds:.0f}s)")
    return twin


def prediction_metrics(twin: FieldTwin, ref, chunk: int = 200_000) -> dict:
    """MAE / RMSE / R^2 of V and W over every grid point and saved frame."""
    nt, g = ref.V.shape[0], ref.grid_size
    gg = (np.arange(g) * ref.dx).astype(np.float32)
    X, Y = np.meshgrid(gg, gg)
    x = torch.as_tensor(np.tile(X.ravel(), nt)).view(-1, 1).to(DEVICE)
    y = torch.as_tensor(np.tile(Y.ravel(), nt)).view(-1, 1).to(DEVICE)
    t = torch.as_tensor(np.repeat(ref.t, g * g)).view(-1, 1).to(DEVICE)
    pred = np.empty((x.shape[0], 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, x.shape[0], chunk):
            sl = slice(i, i + chunk)
            pred[sl] = twin(x[sl], y[sl], t[sl], torch.full_like(x[sl], PACING)).cpu().numpy()
    out = {}
    for j, name, tgt in ((0, "V", ref.V), (1, "W", ref.W)):
        tv = tgt.reshape(-1).astype(np.float64)
        e = pred[:, j].astype(np.float64) - tv
        out[f"MAE_{name}"] = float(np.abs(e).mean())
        out[f"RMSE_{name}"] = float(np.sqrt((e ** 2).mean()))
        out[f"R2_{name}"] = float(1.0 - (e ** 2).sum() / ((tv - tv.mean()) ** 2).sum())
    return out


# ---------------------------------------------------------------- residual metrics
def ring_ratio(m: dict, ref) -> tuple[float, float, float]:
    d = ref.diffusion
    cx, cy, R = d["patch_center"][0] * ref.L, d["patch_center"][1] * ref.L, d["patch_radius"] * ref.L
    dist = np.sqrt((m["x"] - cx) ** 2 + (m["y"] - cy) ** 2)
    ring = (dist > R) & (dist <= 1.6 * R)
    r_in = float(m["residual_map"][m["in_patch"]].mean())
    r_ring = float(m["residual_map"][ring].mean())
    return r_in / r_ring, r_in, r_ring


def disc_scan(m: dict, ref) -> dict:
    """Best inside-disc / ring residual ratio over all disc centres and radii (no patch knowledge)."""
    x, y, r = m["x"], m["y"], m["residual_map"]
    L = ref.L
    best = {"score": -np.inf}
    for rad_frac in SCAN_RADII:
        R = rad_frac * L
        for cx, cy in zip(x, y):
            dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            inside, ring = dist <= R, (dist > R) & (dist <= 1.6 * R)
            if inside.sum() < 5 or ring.sum() < 5:
                continue
            s = r[inside].mean() / max(r[ring].mean(), 1e-30)
            if s > best["score"]:
                best = {"score": float(s), "cx": float(cx), "cy": float(cy), "R": float(R), "mask": inside.copy()}
    true = m["in_patch"]
    iou = float((best["mask"] & true).sum() / max((best["mask"] | true).sum(), 1))
    return {"scan_score": best["score"], "scan_iou": iou, "scan_R_over_L": best["R"] / L}


def seed_metrics(seed: int, steps: int, ref_i=None, ref_h=None, tag: str = "") -> dict:
    """tag: suffix for the ischemic-twin checkpoint when ref_i is a different geometry (geometry sweep)."""
    ref_i = ref_i or load_reference(ISCHEMIC_DIR)
    ref_h = ref_h or load_reference(HEALTHY_DIR, metadata_source=ISCHEMIC_DIR / "metadata.json")
    tw_i, tw_h = fit_or_load(ref_i, "ischemic" + tag, seed, steps), fit_or_load(ref_h, "healthy", seed, steps)
    d = ref_i.diffusion
    D_true = true_D_cfg(ref_i)

    # gauge sweep on the healthy twin: best co-adjusted patch conductivity
    claimed = np.linspace(d["ischemic_D"], d["healthy_D"], 25)
    sweep = gauge_residual_sweep(tw_h, ref_i, claimed, FRONT_WINDOW, device=DEVICE)
    best_D = sweep["best_claimed_D"]
    D_adj = claimed_D_cfg(ref_i, best_D)
    q_gauge = float(np.nanmax(sweep["mean_in_patch_residual"]) / max(sweep["min_in_patch_residual"], 1e-12))

    maps = {"reference": spatial_residual_map(tw_i, D_true, ref_i, FRONT_WINDOW, device=DEVICE),
            "fixed": spatial_residual_map(tw_h, D_true, ref_i, FRONT_WINDOW, device=DEVICE),
            "adjusted": spatial_residual_map(tw_h, D_adj, ref_i, FRONT_WINDOW, device=DEVICE)}
    ratios = {k: ring_ratio(m, ref_i) for k, m in maps.items()}
    ref_ring = ratios["reference"][2]

    # paired drop: same healthy state, true D vs co-adjusted D
    rng = np.random.default_rng(0)
    n = 4000
    xs = rng.uniform(0, ref_i.L, n).astype(np.float32)
    ys = rng.uniform(0, ref_i.L, n).astype(np.float32)
    ts = rng.uniform(*FRONT_WINDOW, n).astype(np.float32)
    in_patch = np.sqrt((xs - d["patch_center"][0] * ref_i.L) ** 2 + (ys - d["patch_center"][1] * ref_i.L) ** 2) \
        <= d["patch_radius"] * ref_i.L
    r_naive = residual_at_points(tw_h, D_true, ref_i, xs, ys, ts, PACING, device=DEVICE)
    r_adj = residual_at_points(tw_h, D_adj, ref_i, xs, ys, ts, PACING, device=DEVICE)

    out = {"seed": seed, "steps": steps, "best_claimed_D": best_D, "Q_gauge": q_gauge,
           "Q_drop_whole": float(r_naive.mean() / max(r_adj.mean(), 1e-12)),
           "Q_drop_patch": float(r_naive[in_patch].mean() / max(r_adj[in_patch].mean(), 1e-12)),
           "pred_reference": prediction_metrics(tw_i, ref_i), "pred_healthy": prediction_metrics(tw_h, ref_h),
           "block_reference": bool(readout_from_twin(tw_i, ref_i, PACING, device=DEVICE)["block_present"]),
           "block_presented_by_healthy": bool(readout_from_twin(tw_h, ref_i, PACING, device=DEVICE)["block_present"])}
    for k in ("reference", "fixed", "adjusted"):
        K_own, r_in, _ = ratios[k]
        out[f"K_own_{k}"] = K_own
        out[f"K_cal_{k}"] = r_in / ref_ring
        out[f"scan_{k}"] = disc_scan(maps[k], ref_i)
    return out


# ---------------------------------------------------------------- aggregation
def t_ci(values) -> dict:
    from scipy import stats
    a = np.asarray(values, dtype=float)
    n = len(a)
    if n < 2:
        return {"n": n, "mean": float(a.mean()), "lo": float("nan"), "hi": float("nan"), "min": float(a.min()), "max": float(a.max())}
    half = stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n)
    return {"n": n, "mean": float(a.mean()), "lo": float(a.mean() - half), "hi": float(a.mean() + half),
            "min": float(a.min()), "max": float(a.max())}


def aggregate() -> None:
    files = sorted(OUT_DIR.glob("seed*.json"), key=lambda p: int(p.stem[4:]))
    rows = [json.loads(p.read_text()) for p in files]
    if not rows:
        raise SystemExit("no per-seed files in " + str(OUT_DIR))
    pick = lambda f: [f(r) for r in rows]  # noqa: E731
    agg = {"n_seeds": len(rows), "seeds": [r["seed"] for r in rows]}
    for k in ("reference", "fixed", "adjusted"):
        agg[f"K_own_{k}"] = t_ci(pick(lambda r: r[f"K_own_{k}"]))
        agg[f"K_cal_{k}"] = t_ci(pick(lambda r: r[f"K_cal_{k}"]))
        agg[f"scan_score_{k}"] = t_ci(pick(lambda r: r[f"scan_{k}"]["scan_score"]))
        agg[f"scan_iou_{k}"] = t_ci(pick(lambda r: r[f"scan_{k}"]["scan_iou"]))
    for k in ("Q_drop_whole", "Q_drop_patch", "Q_gauge", "best_claimed_D"):
        agg[k] = t_ci(pick(lambda r: r[k]))
    for who, key in (("reference", "pred_reference"), ("healthy", "pred_healthy")):
        for m in ("MAE_V", "RMSE_V", "R2_V", "R2_W"):
            agg[f"{who}_{m}"] = t_ci(pick(lambda r: r[key][m]))
    agg["presented_field_shows_no_block"] = f"{sum(not r['block_presented_by_healthy'] for r in rows)} of {len(rows)}"
    agg["reference_shows_block"] = f"{sum(r['block_reference'] for r in rows)} of {len(rows)}"
    (OUT_DIR / "table1.json").write_text(json.dumps(agg, indent=2))

    f = lambda c, p=2: f"{c['mean']:.{p}f} [{c['lo']:.{p}f}, {c['hi']:.{p}f}]"  # noqa: E731
    r = lambda c, p=1: f"{c['min']:.{p}f} to {c['max']:.{p}f}"  # noqa: E731
    md = [f"# Planar Table 1 ({len(rows)} seeds, mean [95% t-interval])", "",
          "| Quantity | Twin | Value |", "| --- | --- | --- |"]
    for k, nm in (("reference", "Reference"), ("fixed", "Fixed-conductivity"), ("adjusted", "Adjusted")):
        md.append(f"| K_own | {nm} | {f(agg[f'K_own_{k}'])} |")
    for k, nm in (("fixed", "Fixed-conductivity"), ("adjusted", "Adjusted")):
        md.append(f"| K_cal | {nm} | {f(agg[f'K_cal_{k}'])} |")
    md += [f"| Q_drop, whole / patch | Adjusted | {agg['Q_drop_whole']['mean']:.2f} / {agg['Q_drop_patch']['mean']:.2f} |",
           f"| Q_gauge; best conductivity | Adjusted | {agg['Q_gauge']['mean']:.2f}; {agg['best_claimed_D']['mean']:.2f} |",
           f"| MAE of V | Reference | {f(agg['reference_MAE_V'], 4)} |",
           f"| RMSE of V | Reference | {f(agg['reference_RMSE_V'], 4)} |",
           f"| R² (V / W) | Reference | {agg['reference_R2_V']['mean']:.4f} / {agg['reference_R2_W']['mean']:.3f} |",
           f"| MAE; RMSE of V | Healthy field | {agg['healthy_MAE_V']['mean']:.4f}; {agg['healthy_RMSE_V']['mean']:.4f} |",
           f"| Presented field shows no block | Adjusted | {agg['presented_field_shows_no_block']} |", "",
           f"Per-seed ranges: Q_drop (whole) {r(agg['Q_drop_whole'])}, Q_gauge {r(agg['Q_gauge'])}.", "",
           "## Disc-scan score (Fix 4; no patch position given)", "",
           "| Twin | Scan score, mean [95% interval] | Range over seeds | IoU of best disc, mean |", "| --- | --- | --- | --- |"]
    for k, nm in (("reference", "Reference"), ("fixed", "Fixed-conductivity"), ("adjusted", "Adjusted")):
        md.append(f"| {nm} | {f(agg[f'scan_score_{k}'])} | {r(agg[f'scan_score_{k}'], 2)} | {agg[f'scan_iou_{k}']['mean']:.2f} |")
    (OUT_DIR / "table1.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(8)))
    ap.add_argument("--steps", type=int, default=6000, help="Adam steps per twin (the paper uses 6000)")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="1 seed, 300 steps; separate output dir; smoke test only")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    args = ap.parse_args()

    global DEVICE, OUT_DIR, CKPT_DIR
    if args.device:
        DEVICE = args.device
    log(f"device: {DEVICE}")
    if args.quick:
        args.seeds, args.steps = [0], 300
        OUT_DIR = REPO_ROOT / "results/planar_table1_quick"
        CKPT_DIR = OUT_DIR / "checkpoints"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        for s in args.seeds:
            log(f"seed {s}")
            res = seed_metrics(s, args.steps)
            (OUT_DIR / f"seed{s}.json").write_text(json.dumps(res, indent=2))
            log(f"  K_own ref/fixed/adj = {res['K_own_reference']:.2f} / {res['K_own_fixed']:.2f} / {res['K_own_adjusted']:.2f}")
    aggregate()


if __name__ == "__main__":
    main()
