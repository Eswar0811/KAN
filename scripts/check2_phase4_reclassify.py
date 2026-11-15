"""Step-1 integrity Check 2: were Phase 4 optical's naive/matched real-data
failures `garbage_undertrained` or `coherent_stall`?

`results/phase4_optical/report.md` never classifies its runs into this
repo's own established taxonomy (`scripts/run_f1_1b_optimization_budget.py::
taxonomize_v2`) -- it only reports `false_block_rate`/`activation_mae`
against REAL recordings, and its own docstring states the raw voltage movie
needed for a real-data `rel_l2_V` was pruned from disk (`movie.npy` absent
for every recording). But `rel_l2_V` IS computable against the SYNTHETIC
reference instance the naive/matched checkpoints were actually TRAINED on
(`scripts/run_phase4_optical_design_rule.py::load_reference`,
`phase3.make_healthy_instance(1.0, 128)`) -- this asks the taxonomy's real
question (did the underlying twin converge at all?) using the exact fixed
checkpoints already on disk (`results/phase4_optical/models/*.pt`).

No new training: loads 4 existing checkpoints, one forward pass each.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import scripts.run_f1_1b_optimization_budget as f1b
import scripts.run_phase3_design_rule as p3
from src.diagnostics.basis_probe import build_generic_kan
from src.diagnostics.cardiac_metrics import activation_time_map, block_region_mask
from src.utils.sampler import Domain

MODELS_DIR = REPO_ROOT / "results" / "phase4_optical" / "models"
OUT_PATH = REPO_ROOT / "results" / "phase4_optical" / "check2_reclassification.json"


def main() -> None:
    instance = p3.make_healthy_instance(1.0, 128)
    ref, true_block_mask = instance["ref"], instance["true_block_mask"]
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    frame_idx = np.arange(0, ref["V"].shape[0], p3.FRAME_STRIDE_EVAL)

    rows = []
    for grid_label, G in [("naive", 3), ("matched", 8)]:
        for seed in [0, 1]:
            ckpt_path = MODELS_DIR / f"bspline_{grid_label}_G{G}_seed{seed}.pt"
            model = build_generic_kan("bspline", (32, 32), G, domain, "small", (1.2, -0.1), seed)
            state = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(state["model_state"])
            model.eval()

            V_pred, t_used = p3.predict_full_field(model, ref, p3.FRAME_STRIDE_EVAL)
            rel_l2_V = float(np.linalg.norm(V_pred - ref["V"][frame_idx]) / (np.linalg.norm(ref["V"][frame_idx]) + 1e-8))
            pred_act_map = activation_time_map(V_pred, t_used, threshold=0.5)
            pred_block_mask = block_region_mask(pred_act_map)
            fbr = p3.false_block_rate(pred_block_mask, true_block_mask)
            tax = f1b.taxonomize_v2(False, rel_l2_V, fbr)

            row = dict(grid_label=grid_label, G=G, seed=seed, training_final_loss=state.get("final_loss"),
                       rel_l2_V=rel_l2_V, false_block_rate=fbr, taxonomy=tax)
            rows.append(row)
            print(f"[{grid_label} G={G} seed={seed}] rel_l2_V={rel_l2_V:.4f} fbr={fbr:.3f} "
                  f"training_final_loss={state.get('final_loss'):.4e} taxonomy={tax}", flush=True)

    OUT_PATH.write_text(json.dumps(rows, indent=2, default=str))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
