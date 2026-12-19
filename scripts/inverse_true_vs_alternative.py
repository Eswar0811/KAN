"""Independent inverse solver, true data vs. matching healthy alternative (manuscript Section 3.x).

For one seed, trains the inverse PINN (state net + conductivity net, loss
10*L_data + L_phys + L_IC + L_BC + 1e-3*L_smooth, with the CONSERVATIVE physics
term div(D grad V)) from 60 fixed electrodes on

    (a) the true ischemic field            -> should recover the patch
    (b) the healthy alternative field      -> should recover healthy tissue (no patch)

and scores the recovered "ischemic" region (D < 0.5 * D_healthy) against the TRUE
patch: IoU ("patch overlap"). Each seed uses its own matching pair of fields; the
earlier version reused the seed-0 healthy twin for all six seeds.

A solver given healthy data returns healthy tissue, so report this in two sentences,
not as a headline finding.

Prerequisites:
    python scripts/generate_ischemic_dataset.py
    python scripts/generate_healthy_counterpart.py

Usage:
    python scripts/inverse_true_vs_alternative.py 0          # seed 0 (run for seeds 0-5)
    python scripts/inverse_true_vs_alternative.py 0 --steps 300   # smoke test only
    python scripts/inverse_true_vs_alternative.py --aggregate     # mean over the seeds present

Writes results/inverse_true_vs_alternative/seed{n}.json (and summary.json with --aggregate)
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
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.optical_metrics import relative_l2  # noqa: E402  (the metric behind d_relative_error in scripts/run_inverse_recovery.py)
from src.generators.ischemic_patch import build_circular_patch_D, circular_patch_mask  # noqa: E402
from src.models.inverse_losses import InverseLossWeights, inverse_total_loss  # noqa: E402
from src.models.inverse_pinn import InverseRecoveryModel  # noqa: E402
from src.security.forgery import load_reference  # noqa: E402
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol  # noqa: E402
from src.utils.sampler import CollocationSampler, Domain  # noqa: E402

DEVICE = os.environ.get("KAN_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CFG = yaml.safe_load((REPO_ROOT / "configs/inverse_recovery.yaml").read_text())
ISCHEMIC_DIR = REPO_ROOT / "data/ischemic_reference/sample_001"
HEALTHY_DIR = REPO_ROOT / "data/ischemic_reference/healthy_counterpart"
OUT_DIR = REPO_ROOT / "results/inverse_true_vs_alternative"


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def train_and_score(ref, seed: int, steps: int, label: str, true_patch: np.ndarray, D_healthy: float, D_true: np.ndarray) -> dict:
    g, dx = ref.grid_size, ref.dx
    domain = Domain(Lx=ref.L, Ly=ref.L, T=ref.T)
    params, stim = AlievPanfilovParams(**CFG["model_params"]), StimulusProtocol(**CFG["stimulus"])
    weights = InverseLossWeights(**CFG["loss_weights"])
    mc, sc = CFG["model"], CFG["sampling"]

    torch.manual_seed(seed)
    model = InverseRecoveryModel(state_hidden_dims=tuple(mc["state_hidden_dims"]), d_hidden_dims=tuple(mc["d_hidden_dims"]),
                                 D_min=float(mc["D_min"]), D_max=float(mc["D_max"]),
                                 state_output_bound=tuple(mc["state_output_bound"])).to(DEVICE)
    sampler = CollocationSampler(domain, np.ones((g, g), dtype=np.float32), dx, device=DEVICE, seed=seed)
    rng = np.random.default_rng(seed)
    i_idx = rng.integers(0, g, sc["n_electrodes"])        # 60 fixed electrodes, different layout per seed
    j_idx = rng.integers(0, g, sc["n_electrodes"])
    n_t = sc["n_time_per_step"]

    def electrode_batch() -> dict:
        fi = rng.integers(0, ref.V.shape[0], size=(len(i_idx), n_t))
        mk = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32).reshape(-1, 1), device=DEVICE)  # noqa: E731
        return {"data_x": mk(np.broadcast_to(j_idx[:, None] * dx, fi.shape)),
                "data_y": mk(np.broadcast_to(i_idx[:, None] * dx, fi.shape)),
                "data_t": mk(ref.t[fi]), "data_V": mk(ref.V[fi, i_idx[:, None], j_idx[:, None]])}

    opt = torch.optim.Adam(model.parameters(), lr=CFG["trainer"]["lr_adam"])
    t0 = time.time()
    for step in range(steps):
        batch = sampler.sample_batch(sc["n_interior"], sc["n_ic"], sc["n_bc"], n_data=0)
        batch.update(electrode_batch())
        loss = inverse_total_loss(model, batch, params, stim, domain.Lx, weights)["total"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print(f"    [{label}] step {step}/{steps} loss {float(loss.detach()):.5f} ({time.time() - t0:.0f}s)", flush=True)

    with torch.no_grad():
        D_pred = model.predict_D_grid(g, g, domain.Lx, domain.Ly, device=DEVICE).cpu().numpy()
    pred_patch = D_pred < CFG["evaluation"]["ischemic_threshold_frac"] * D_healthy
    return {"patch_iou": iou(pred_patch, true_patch), "D_in_patch_mean": float(D_pred[true_patch].mean()),
            "D_outside_mean": float(D_pred[~true_patch].mean()),
            # mean over the grid of |D_pred - D_true| / D_healthy, D_true = the TRUE ischemic conductivity map
            # (for the alternative field this measures how far the recovered map is from the real tissue)
            "D_rel_err_mean": float(np.mean(np.abs(D_pred - D_true)) / D_healthy),   # supplement only (Fix 5)
            # PRIMARY (Fix 5): relative L2 error of the recovered conductivity map, as in run_inverse_recovery.py / evaluate_recovery
            "d_relative_error": relative_l2(D_pred.flatten(), D_true.flatten()),
            "_D_pred": D_pred,
            "predicted_ischemic_cells": int(pred_patch.sum()),
            "train_seconds": time.time() - t0}


def aggregate() -> None:
    rows = [json.loads(p.read_text()) for p in sorted(OUT_DIR.glob("seed*.json"))]
    if not rows:
        raise SystemExit("no seed files in " + str(OUT_DIR))
    s = {"n_seeds": len(rows), "seeds": [r["seed"] for r in rows],
         "true_iou_mean": float(np.mean([r["true"]["patch_iou"] for r in rows])),
         "alternative_iou_mean": float(np.mean([r["alternative"]["patch_iou"] for r in rows])),
         "true_D_rel_err_mean": float(np.mean([r["true"]["D_rel_err_mean"] for r in rows])) if "D_rel_err_mean" in rows[0]["true"] else None,
         "alternative_D_rel_err_mean": float(np.mean([r["alternative"]["D_rel_err_mean"] for r in rows])) if "D_rel_err_mean" in rows[0]["alternative"] else None,
         "true_d_relative_error_mean": float(np.mean([r["true"]["d_relative_error"] for r in rows])) if "d_relative_error" in rows[0]["true"] else None,
         "alternative_d_relative_error_mean": float(np.mean([r["alternative"]["d_relative_error"] for r in rows])) if "d_relative_error" in rows[0]["alternative"] else None,
         "true_d_relative_error": [r["true"].get("d_relative_error") for r in rows],
         "alternative_d_relative_error": [r["alternative"].get("d_relative_error") for r in rows],
         "true_iou": [r["true"]["patch_iou"] for r in rows], "alternative_iou": [r["alternative"]["patch_iou"] for r in rows]}
    (OUT_DIR / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seed", type=int, nargs="?")
    ap.add_argument("--steps", type=int, default=CFG["trainer"]["max_epochs_adam"])
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    global DEVICE
    if args.device:
        DEVICE = args.device
    print("device:", DEVICE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        aggregate()
        return
    if args.seed is None:
        ap.error("give a seed (0-5) or --aggregate")

    ref_i = load_reference(ISCHEMIC_DIR)
    ref_h = load_reference(HEALTHY_DIR, metadata_source=ISCHEMIC_DIR / "metadata.json")
    d = ref_i.diffusion
    patch = circular_patch_mask(ref_i.grid_size, ref_i.dx, d["patch_radius"], *d["patch_center"])
    D_true = build_circular_patch_D(ref_i.grid_size, ref_i.dx, d["healthy_D"], d["ischemic_D"], d["patch_radius"],
                                    d["patch_center"][0], d["patch_center"][1], d["interface_width"])
    res = {"seed": args.seed, "steps": args.steps, "operator": "div(D grad V) (physics_residual with grad_D)",
           "true": train_and_score(ref_i, args.seed, args.steps, "true", patch, d["healthy_D"], D_true),
           "alternative": train_and_score(ref_h, args.seed, args.steps, "alternative", patch, d["healthy_D"], D_true)}
    # keep the recovered maps so the metric can be re-evaluated without retraining (Fix 5)
    np.savez_compressed(OUT_DIR / f"seed{args.seed}_D_pred.npz", D_true=D_true, D_pred_true_field=res["true"].pop("_D_pred"),
                        D_pred_alternative_field=res["alternative"].pop("_D_pred"))
    out = OUT_DIR / (f"seed{args.seed}.json" if args.steps == CFG["trainer"]["max_epochs_adam"] else f"smoke_seed{args.seed}.json")
    out.write_text(json.dumps(res, indent=2))
    print(f"seed {args.seed}: patch IoU true {res['true']['patch_iou']:.3f}, alternative {res['alternative']['patch_iou']:.3f}  -> {out}")


if __name__ == "__main__":
    main()
