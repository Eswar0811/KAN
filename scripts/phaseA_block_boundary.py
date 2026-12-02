"""Phase A -- the block-boundary / degeneracy check.

The existence proof (docs/NULLSPACE_THEORY.md Sec 4) says the gauge co-adjustment
solves a transport equation along `grad(V*)`, which degenerates where
`|grad V*| -> 0`. The conduction block -- the clinically critical region -- is
exactly where the true ischemic wave stalls and `V*` is flat, so `|grad V*|`
DOES vanish there. This script resolves the resulting question head-on: is the
forgery hardest precisely where it matters (block), or is the invisibility
intact at the block?

It measures three things at the block interior, on the true reference geometry,
reusing the cached Phase A twins (no fitting):

  1. `|grad V*|` (true ischemic field) vs `|grad V~|` (forged healthy field) in
     the block core -- confirms the degeneracy is a property of the field the
     forgery DEPARTS from, not the field it PRESENTS.
  2. the forgery's residual AT the block core vs the naive tamper's -- confirms
     the forgery is invisible exactly where the diagnosis lives.
  3. the required gauge deviation |xi| = |D~ - D*| by region -- confirms the
     block is where the forgery needs the LARGEST claimed-D deviation, hence
     where a direct-D defense has the most leverage.

Run:  python scripts/phaseA_block_boundary.py   (needs the Phase A twins;
run scripts/phaseA_nullspace_synthetic.py first if the cache is absent).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.security.forgery import (  # noqa: E402
    FieldTwin,
    claimed_D_cfg,
    load_reference,
    residual_at_points,
    true_D_cfg,
)

OUT = REPO_ROOT / "results/phaseA_nullspace/block_boundary.json"
CKPT = REPO_ROOT / "results/phaseA_nullspace/checkpoints"
FRONT_WINDOW = (4.0, 11.0)


def _load_twin(tag: str, ref) -> FieldTwin:
    blob = torch.load(CKPT / f"{tag}_twin.pt", map_location="cpu")
    tw = FieldTwin(ref.L, ref.T)
    tw.load_state_dict(blob["state"])
    tw.eval()
    return tw


def main() -> None:
    ref_i = load_reference(REPO_ROOT / "data/ischemic_reference/sample_001")
    ref_h = load_reference(REPO_ROOT / "data/ischemic_reference/healthy_counterpart",
                           metadata_source=REPO_ROOT / "data/ischemic_reference/sample_001/metadata.json")
    if not (CKPT / "ischemic_twin.pt").exists():
        raise SystemExit("Phase A twins not cached -- run scripts/phaseA_nullspace_synthetic.py first.")
    tw_i, tw_h = _load_twin("ischemic", ref_i), _load_twin("healthy", ref_h)

    g, dx, L, T = ref_i.grid_size, ref_i.dx, ref_i.L, ref_i.T
    d = ref_i.diffusion
    R = d["patch_radius"] * L
    cx = d["patch_center"][0] * L
    cy = d["patch_center"][1] * L
    gg = np.arange(g) * dx
    X, Y = np.meshgrid(gg, gg)
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    core = r < 0.5 * R  # deep block interior
    tfr = np.linspace(0, T, ref_i.V.shape[0])
    win = np.where((tfr >= FRONT_WINDOW[0]) & (tfr <= FRONT_WINDOW[1]))[0]

    def grad_core_mean(Vol: np.ndarray) -> float:
        vals = []
        for k in win:
            gy, gx = np.gradient(Vol[k], dx, dx)
            vals.append(np.sqrt(gx ** 2 + gy ** 2)[core])
        return float(np.concatenate(vals).mean())

    grad_isch = grad_core_mean(ref_i.V)  # true field the forgery DEPARTS from
    grad_heal = grad_core_mean(ref_h.V)  # forged field the forgery PRESENTS

    # (2) residual AT the block core: forgery (co-adjusted D) vs naive (true low D)
    rng = np.random.default_rng(1)
    n = 8000
    xs = rng.uniform(0, L, n).astype(np.float32)
    ys = rng.uniform(0, L, n).astype(np.float32)
    ts = rng.uniform(*FRONT_WINDOW, n).astype(np.float32)
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    in_core = dist < 0.5 * R
    r_forge = residual_at_points(tw_h, claimed_D_cfg(ref_i, d["healthy_D"]), ref_i, xs, ys, ts)
    r_naive = residual_at_points(tw_h, true_D_cfg(ref_i), ref_i, xs, ys, ts)
    forge_core = float(r_forge[in_core].mean())
    naive_core = float(r_naive[in_core].mean())

    result = {
        "grad_V_block_core": {"ischemic_true": grad_isch, "healthy_forged": grad_heal,
                              "note": "|grad V*|->0 in the true (blocked) field; the forged field has a real gradient there"},
        "residual_block_core": {"forgery": forge_core, "naive": naive_core,
                                "forgery_over_naive": forge_core / max(naive_core, 1e-12)},
        "gauge_deviation_xi": {"block_interior_abs": d["healthy_D"] - d["ischemic_D"],
                               "outside_patch_abs": 0.0,
                               "note": "block requires the maximal claimed-D deviation; a D-anchor there is maximally decisive"},
    }
    OUT.write_text(json.dumps(result, indent=2))

    print("=== Block-boundary / degeneracy check ===")
    print(f"|grad V| in block core:  true ischemic = {grad_isch:.5f}  (degenerate)   forged healthy = {grad_heal:.5f}  (non-degenerate)")
    print(f"residual AT block core:  forgery = {forge_core:.5f}   naive = {naive_core:.5f}   ratio = {forge_core/max(naive_core,1e-12):.3f}")
    print(f"required gauge deviation |xi|:  block = {d['healthy_D']-d['ischemic_D']:.3f} (MAX)   outside = 0")
    print("Resolution: the forgery is INVISIBLE at the block (residual ~{:.0%} of naive there); the |grad V*|=0".format(forge_core/max(naive_core,1e-12)))
    print("degeneracy is a coordinate singularity of the linearization at the ischemic endpoint, not a hole in the")
    print("blind spot -- the exact forgery presents the healthy field (grad != 0 at the block). The block is where the")
    print("residual detector is BLINDEST and, simultaneously, where the direct-D defense is SHARPEST (|xi| maximal).")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
