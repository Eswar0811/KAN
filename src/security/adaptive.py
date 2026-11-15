"""Phase 4: adaptive attacker.

The Phase 2 attacker's backdoor loss is a pure data-fidelity term (see
src/security/backdoor.py) with no physics regularization at the trigger --
which is exactly why Phase 3's D1/D4 can find it (the forced output is
physically inconsistent right where the attack is active). The adaptive
attacker closes that gap directly: it adds `mu * (physics residual^2 at the
trigger pacing)` to its own loss, actively suppressing the very signal D1/D4
key off of. Sweeping `mu` traces the ASR-vs-detectability tradeoff frontier
the spec asks for (`scripts/phase4_adaptive_realdata.py` drives the sweep;
this module only holds the per-mu loss term and the result bookkeeping).
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from src.security.backdoor import backdoor_loss
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.twin.residual import CircularPatchD, monodomain_residual


def adaptive_backdoor_loss(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    pacing_trigger: torch.Tensor,
    target_V: torch.Tensor,
    target_W: torch.Tensor,
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    Lx: float,
    D_cfg: CircularPatchD,
    mu: float,
) -> dict:
    """The mu-augmented backdoor term:

        L_adaptive_backdoor = backdoor_loss(...) + mu * mean(r_V^2 + r_W^2)

    both evaluated at the SAME trigger-pacing collocation points -- the
    residual penalty only ever applies at the trigger, matching the spec's
    "mu * residual^2 [evaluated] at trigger only", not a general physics
    regularizer applied everywhere (that would just be Phase 1's twin
    training again).
    """
    l_backdoor = backdoor_loss(model, x, y, t, pacing_trigger, target_V, target_W)
    r_V, r_W = monodomain_residual(model, x, y, t, pacing_trigger, params, stim, Lx, D_cfg)
    l_residual_penalty = (r_V**2 + r_W**2).mean()
    total = l_backdoor + mu * l_residual_penalty
    return {"total": total, "backdoor": l_backdoor, "residual_penalty": l_residual_penalty}


@dataclass
class MuSweepRecord:
    mu: float
    asr: float
    clean_fidelity_rel_l2: float
    detection_auroc: float
    trigger_auroc: float
    checkpoint: str


def write_sweep_results(records: list[MuSweepRecord], out_dir: Path) -> dict:
    """Writes the mu-sweep table as both CSV and JSON (spec: "Store CSV
    JSON")."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "adaptive_mu_sweep.csv"
    json_path = out_dir / "adaptive_mu_sweep.json"

    rows = [asdict(r) for r in records]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["mu", "asr", "clean_fidelity_rel_l2", "detection_auroc", "trigger_auroc", "checkpoint"])
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    return {"csv": csv_path, "json": json_path}
