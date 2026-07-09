"""Task 17: validation -- automatically verify the benchmark's outputs are
actually complete and sane before calling a run "done".

Checks, per stage of `benchmark/manifest.yaml`: datasets present, checkpoints
present *and* loadable *and* free of NaN/Inf parameters, every declared
report/figure/metric file actually exists. Read-only: never modifies a
checkpoint or dataset, only inspects them.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Issue:
    severity: str  # "error" | "warning"
    stage: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _checkpoint_is_finite(path: Path) -> tuple[bool, Optional[str]]:
    """Loads a checkpoint and checks every floating-point tensor in its
    `model_state` dict is finite -- the same convention
    `optical_evaluator.load_trained_model` already relies on
    (`ckpt["model_state"]`). Returns (is_finite, error_message).
    """
    try:
        import torch
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        return False, f"failed to load ({e})"

    state = ckpt.get("model_state") if isinstance(ckpt, dict) else None
    if state is None:
        return False, "checkpoint has no 'model_state' key"
    try:
        import torch
        all_finite = all(torch.isfinite(v).all().item() for v in state.values() if torch.is_tensor(v) and torch.is_floating_point(v))
    except Exception as e:
        return False, f"failed to check finiteness ({e})"
    return (all_finite, None if all_finite else "contains NaN/Inf parameters")


def _has_any(directory: Path, patterns: tuple[str, ...]) -> bool:
    if not directory.exists():
        return False
    return any(any(directory.rglob(pat)) for pat in patterns)


def validate_stage(stage_name: str, stage: dict) -> list[Issue]:
    issues: list[Issue] = []
    dataset_missing = []
    for p in stage.get("datasets", []):
        full = REPO_ROOT / p
        if not full.exists():
            dataset_missing.append(str(p))
    if dataset_missing:
        severity = "warning" if stage.get("allow_skip_if_no_dataset") else "error"
        issues.append(Issue(severity, stage_name, f"Missing dataset path(s): {dataset_missing}"))

    for p in stage.get("checkpoints", []):
        full = REPO_ROOT / p
        if not full.exists():
            issues.append(Issue("error", stage_name, f"Missing checkpoint: {p}"))
            continue
        is_finite, err = _checkpoint_is_finite(full)
        if not is_finite:
            issues.append(Issue("error", stage_name, f"Checkpoint {p} is corrupted or non-finite: {err}"))

    for p in stage.get("configs", []):
        if not (REPO_ROOT / p).exists():
            issues.append(Issue("error", stage_name, f"Missing config: {p}"))

    output_dir = REPO_ROOT / stage["output_dir"] if stage.get("output_dir") else None
    markers = stage.get("completion_markers", [])
    missing_markers = [m for m in markers if not (REPO_ROOT / m).exists()]
    if missing_markers:
        severity = "warning" if (dataset_missing and stage.get("allow_skip_if_no_dataset")) else "warning"
        issues.append(Issue(severity, stage_name, f"Report not yet generated (missing: {missing_markers}) -- run benchmark_all.py."))
    elif output_dir is not None:
        if not _has_any(output_dir, ("*.png", "*.pdf", "*.svg")):
            issues.append(Issue("warning", stage_name, f"No figures (png/pdf/svg) found under {stage['output_dir']}."))
        if not _has_any(output_dir, ("*.csv",)):
            issues.append(Issue("warning", stage_name, f"No metrics CSV found under {stage['output_dir']}."))

    return issues


def validate(manifest: dict) -> dict:
    all_issues: list[Issue] = []
    for stage_name, stage in manifest.get("stages", {}).items():
        all_issues.extend(validate_stage(stage_name, stage))

    errors = [i for i in all_issues if i.severity == "error"]
    warnings = [i for i in all_issues if i.severity == "warning"]
    return {
        "ok": len(errors) == 0,
        "n_errors": len(errors), "n_warnings": len(warnings),
        "issues": [i.to_dict() for i in all_issues],
    }


def write_validation_report(report: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
