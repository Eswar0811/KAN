"""Phase 5 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md): 3-D neural twins on the
FiberNet left atrium (tensor reading B, true-scar scenario).

Data: nodal (V, W) from the P1 surface solver, frames every 0.1 time units
over [0, T_TWIN]. Training: data loss, batch 4096 (node, frame) pairs, Adam,
6000 steps, lr 1e-3 with x0.3 decay every 2500 (as fit_field_twin).
Gate 5, fixed before running:
  - MLP twin: relative L2 of V over all (node, frame) <= 0.05, every seed;
  - block reproduction: nodes whose twin V never reaches 0.5 recover >= 90%
    of the solver's blocked set, every seed of every backbone reported;
  - >= 3 seeds per backbone.
Writes results/twins3d[_<steps>]/{summary.json, <backbone>_s<seed>.pt, field.npz}
(suffix only when steps != 6000, so the guide-budget run is never overwritten).
Usage: python scripts/run_phase5_twins.py [steps] [seeds]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.twin3d import FieldTwin3D
from src.solvers.aliev_panfilov_surface import SurfaceAlievPanfilovSolver, load_fibernet_vtk, stim_nodes_near

T_TWIN, DT, SAVE_EVERY, D_ISCH = 40.0, 0.004, 25, 2.5e-4
BACKBONES = ("mlp", "chebykan", "bspline_kan")


def reference_field(out: Path) -> dict:
    m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk")
    scar = m.cell_data["scar"] == 1
    stim = stim_nodes_near(m.points, int(np.nanargmin(m.point_data["activation_times"])), 1.0)
    r = SurfaceAlievPanfilovSolver(m, np.where(scar, D_ISCH, 1.0), dt=DT, stim_nodes=stim).run(T_TWIN, SAVE_EVERY)
    f = {"points": m.points.astype(np.float32), "faces": m.faces, "scar_tri": scar, "t": r["t"].astype(np.float32),
         "V": r["V"], "W": r["W"], "act": r["activation_time"]}
    np.savez_compressed(out / "field.npz", **f)
    return f


def fit(f: dict, backbone: str, seed: int, steps: int, device: str) -> tuple[FieldTwin3D, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    P = torch.as_tensor(f["points"], device=device)
    tt = torch.as_tensor(f["t"], device=device)
    V = torch.as_tensor(f["V"], device=device)
    W = torch.as_tensor(f["W"], device=device)
    nt, nn_ = V.shape
    # time normaliser: T_TWIN for FiberNet (fields end at 40); longer patient-atria fields use their own end
    twin = FieldTwin3D(f["points"].min(0), f["points"].max(0), max(T_TWIN, float(f["t"][-1])), backbone).to(device)
    opt = torch.optim.Adam(twin.parameters(), lr=1e-3)
    # x0.3 every 2500 steps at the guide's 6000-step budget; for longer budgets
    # the decay interval scales so the schedule keeps the same shape.
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(2500, steps * 5 // 12), gamma=0.3)
    t0 = time.time()
    for _ in range(steps):
        ti = torch.as_tensor(rng.integers(0, nt, 4096), device=device)
        pi = torch.as_tensor(rng.integers(0, nn_, 4096), device=device)
        p = P[pi]
        out = twin(p[:, 0:1], p[:, 1:2], p[:, 2:3], tt[ti].view(-1, 1))
        loss = ((out[:, 0] - V[ti, pi]) ** 2 + (out[:, 1] - W[ti, pi]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    if device == "cuda":
        torch.cuda.synchronize()
    return twin, {"train_seconds": time.time() - t0, "final_loss": float(loss.item()),
                  "n_params": int(sum(q.numel() for q in twin.parameters()))}


@torch.no_grad()
def evaluate(twin: FieldTwin3D, f: dict, device: str) -> dict:
    P = torch.as_tensor(f["points"], device=device)
    nn_ = len(P)
    Vp = np.empty_like(f["V"])
    for k, t in enumerate(f["t"]):
        tcol = torch.full((nn_, 1), float(t), device=device)
        Vp[k] = twin(P[:, 0:1], P[:, 1:2], P[:, 2:3], tcol)[:, 0].cpu().numpy()
    rel = float(np.linalg.norm(Vp - f["V"]) / np.linalg.norm(f["V"]))
    blocked_true = ~np.isfinite(f["act"])
    blocked_twin = Vp.max(0) < 0.5
    inter = int((blocked_true & blocked_twin).sum())
    return {"rel_l2_V": rel, "blocked_true": int(blocked_true.sum()), "blocked_twin": int(blocked_twin.sum()),
            "block_recall": inter / max(int(blocked_true.sum()), 1),
            "block_false_positive": int((blocked_twin & ~blocked_true).sum())}


def main(steps: int = 6000, n_seeds: int = 3) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = REPO_ROOT / "results" / ("twins3d" if steps == 6000 else f"twins3d_{steps}")
    out.mkdir(parents=True, exist_ok=True)
    f = reference_field(out)
    blocked = int((~np.isfinite(f["act"])).sum())
    print(f"device {device}; field {f['V'].shape} frames x nodes; solver-blocked nodes {blocked}", flush=True)
    assert blocked > 0, "reference field has no blocked nodes (H6 lesson: never compute ratios on an empty set)"
    runs = {}
    for b in BACKBONES:
        for s in range(n_seeds):
            twin, tr = fit(f, b, s, steps, device)
            ev = evaluate(twin, f, device)
            runs[f"{b}_s{s}"] = {"backbone": b, "seed": s, **tr, **ev}
            torch.save(twin.state_dict(), out / f"{b}_s{s}.pt")
            print(b, s, json.dumps(runs[f"{b}_s{s}"]), flush=True)
    per = {b: [r for r in runs.values() if r["backbone"] == b] for b in BACKBONES}
    summary = {
        "device": device, "steps": steps, "T_twin": T_TWIN, "tensor_reading": "inverse_in_surface", "runs": runs,
        "per_backbone": {b: {"rel_l2_mean": float(np.mean([r["rel_l2_V"] for r in rs])),
                             "rel_l2_max": float(np.max([r["rel_l2_V"] for r in rs])),
                             "block_recall_min": float(np.min([r["block_recall"] for r in rs])),
                             "seconds_mean": float(np.mean([r["train_seconds"] for r in rs]))} for b, rs in per.items()},
        "gate5": {"mlp_rel_l2_le_0p05_all_seeds": bool(all(r["rel_l2_V"] <= 0.05 for r in per["mlp"])),
                  "block_recall_ge_0p9_all_runs": bool(all(r["block_recall"] >= 0.9 for r in runs.values())),
                  "ge_3_seeds_per_backbone": bool(all(len(rs) >= 3 for rs in per.values()))},
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("PER_BACKBONE", json.dumps(summary["per_backbone"]))
    print("GATE5", json.dumps(summary["gate5"]))
    return summary


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
