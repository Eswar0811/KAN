"""Stage 10C, Part 7: checkpoint finiteness validation.

Every checkpoint promoted to `<run_name>_final.pt` must pass
`all(torch.isfinite(p))` over every parameter tensor first (this is exactly
what Stage 10B's evaluator had to check *after the fact* to discover
`chebykan_pinn_ap_homogeneous_g8_final.pt` was all-NaN; this module makes
that check a save-time gate instead of an eval-time surprise). If a
checkpoint fails, `_final.pt` is never written -- `_latest.pt` (the most
recent periodic checkpoint) remains the best available artifact, and no
fallback logic is needed downstream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch


@dataclass
class CheckpointValidationResult:
    path: Path
    all_finite: bool
    n_parameters: int
    n_nonfinite_tensors: int
    nonfinite_tensor_names: list[str] = field(default_factory=list)
    max_abs_value: float = float("nan")

    def to_dict(self) -> dict:
        return {
            "path": str(self.path), "all_finite": self.all_finite, "n_parameters": self.n_parameters,
            "n_nonfinite_tensors": self.n_nonfinite_tensors, "nonfinite_tensor_names": self.nonfinite_tensor_names,
            "max_abs_value": self.max_abs_value,
        }


def validate_state_dict(state_dict: dict) -> CheckpointValidationResult:
    """`all(torch.isfinite(p))` over every floating-point tensor in a model
    state dict (buffers included, e.g. ChebyKAN's `_scale`) -- non-float
    tensors (none expected here, but e.g. an int step counter) are skipped.
    """
    nonfinite_names: list[str] = []
    max_abs = 0.0
    n_params = 0
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor) or not torch.is_floating_point(tensor):
            continue
        n_params += tensor.numel()
        if tensor.numel() == 0:
            continue
        if not bool(torch.isfinite(tensor).all()):
            nonfinite_names.append(name)
        else:
            max_abs = max(max_abs, float(tensor.detach().abs().max()))
    return CheckpointValidationResult(
        path=Path("<in-memory>"), all_finite=(len(nonfinite_names) == 0), n_parameters=n_params,
        n_nonfinite_tensors=len(nonfinite_names), nonfinite_tensor_names=nonfinite_names, max_abs_value=max_abs,
    )


def validate_checkpoint_file(path: Path, map_location: str = "cpu") -> CheckpointValidationResult:
    path = Path(path)
    ckpt = torch.load(path, map_location=map_location)
    state_dict = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    result = validate_state_dict(state_dict)
    result.path = path
    return result


def save_checkpoint_with_validation(
    model_state: dict, optimizer_state: Optional[dict], global_step: int, checkpoint_dir: Path, run_name: str,
) -> tuple[Path, CheckpointValidationResult]:
    """Always writes `<run_name>_latest.pt`. Writes `<run_name>_final.pt`
    *only if* `model_state` passes finiteness validation; otherwise
    `_final.pt` is left unwritten this call (an existing `_final.pt` from a
    prior, separately-validated run is not touched -- delete it explicitly
    before retraining if a hard "no stale final.pt" guarantee is needed).

    Returns (path_actually_representing_the_best_checkpoint, validation_result).
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result = validate_state_dict(model_state)

    payload = {"model_state": model_state, "optimizer_state": optimizer_state, "global_step": global_step}
    latest_path = checkpoint_dir / f"{run_name}_latest.pt"
    torch.save(payload, latest_path)

    final_path = checkpoint_dir / f"{run_name}_final.pt"
    if result.all_finite:
        torch.save(payload, final_path)
        result.path = final_path
        print(f"Checkpoint validation PASSED ({result.n_parameters} parameters, all finite) -- wrote {final_path}")
        return final_path, result

    result.path = latest_path
    print(
        f"Checkpoint validation FAILED: {result.n_nonfinite_tensors} tensor(s) non-finite "
        f"({result.nonfinite_tensor_names}) -- refusing to write {final_path.name}. "
        f"Keeping {latest_path.name} as the best available checkpoint."
    )
    return latest_path, result
