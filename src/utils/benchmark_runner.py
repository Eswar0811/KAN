"""Task 10: the benchmark runner -- loads `benchmark/manifest.yaml`, seeds
RNGs, runs (or skips) every stage, and logs runtime/memory/GPU usage.

Each stage's script(s) run as a subprocess (not an in-process import) so one
stage's crash, print-to-stdout noise, or working-directory assumptions can
never affect another's -- the same isolation `scripts/*.py` already assume
when run standalone from the repo root. Stages are skipped automatically
when their `completion_markers` already exist (Task 10's "skip completed
stages" / "resume incomplete stages"), and stages marked
`regenerable: false` in the manifest (would require retraining a model) are
never executed at all -- only verified.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from src.utils.provenance import collect_environment
from src.utils.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "benchmark" / "manifest.yaml"
RUN_SUMMARY_PATH = REPO_ROOT / "results" / "benchmark" / "run_summary.json"


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _markers_exist(stage: dict) -> bool:
    markers = stage.get("completion_markers", [])
    return bool(markers) and all((REPO_ROOT / m).exists() for m in markers)


def _peak_rss_kb() -> Optional[int]:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    except ImportError:
        return None


def _gpu_info() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            return {"gpu_available": True, "gpu_name": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count()}
    except ImportError:
        pass
    return {"gpu_available": False, "gpu_name": None, "gpu_count": 0}


@dataclass
class StageResult:
    stage: str
    status: str  # already_complete | completed | skipped_no_data | failed | frozen_verified | frozen_incomplete
    wall_time_s: float
    returncode: Optional[int] = None
    note: str = ""
    stdout_tail: str = ""
    stderr_tail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _run_script(script: str, args: list[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(REPO_ROOT / script), *args]
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)


def run_stage(name: str, stage: dict, force: bool = False) -> StageResult:
    if not force and _markers_exist(stage):
        return StageResult(stage=name, status="already_complete", wall_time_s=0.0, note="Completion markers already present -- skipped.")

    if not stage.get("regenerable", True):
        if _markers_exist(stage):
            return StageResult(stage=name, status="frozen_verified", wall_time_s=0.0, note=stage.get("note", "Not regenerated (would require retraining) -- verified existing outputs are present."))
        return StageResult(stage=name, status="frozen_incomplete", wall_time_s=0.0, note=f"Not regenerated (would require retraining) and completion markers are MISSING: {stage.get('note', '')}")

    # Deliberately no static pre-check against `stage["datasets"]` here: for
    # `allow_skip_if_no_dataset` stages that static list is only the
    # documented, portable data location (e.g. data/miccai/raw), not every
    # place the stage's own scripts might actually find real data (MICCAI's
    # discovery also searches ~/Downloads per configs/miccai_preprocessing.yaml
    # -- a static exists-check here would wrongly report "no data" even when
    # the script would succeed). The scripts themselves do the real,
    # authoritative discovery and exit 0 without producing their completion
    # markers when genuinely nothing is found; the post-run fallback below
    # (`_markers_exist` still false after a clean exit) already reports that
    # correctly as `skipped_no_data`.
    scripts = [stage["script"]] if "script" in stage else stage.get("scripts", [])
    args_by_script = {stage.get("script"): stage.get("args", [])} if "script" in stage else {}

    t0 = time.time()
    last_result: Optional[subprocess.CompletedProcess] = None
    for script in scripts:
        last_result = _run_script(script, args_by_script.get(script, []))
        if last_result.returncode != 0:
            break
    wall_time = time.time() - t0

    if last_result is None:
        return StageResult(stage=name, status="failed", wall_time_s=wall_time, note="Stage has no script(s) configured.")

    stdout_tail = "\n".join(last_result.stdout.splitlines()[-20:])
    stderr_tail = "\n".join(last_result.stderr.splitlines()[-20:])

    if last_result.returncode != 0:
        return StageResult(stage=name, status="failed", wall_time_s=wall_time, returncode=last_result.returncode, stdout_tail=stdout_tail, stderr_tail=stderr_tail)

    if _markers_exist(stage):
        return StageResult(stage=name, status="completed", wall_time_s=wall_time, returncode=0, stdout_tail=stdout_tail, stderr_tail=stderr_tail)

    return StageResult(
        stage=name, status="skipped_no_data" if stage.get("allow_skip_if_no_dataset") else "skipped",
        wall_time_s=wall_time, returncode=0, stdout_tail=stdout_tail, stderr_tail=stderr_tail,
        note="Script(s) ran successfully but declared completion markers were not produced (expected when the stage's dataset is absent).",
    )


def run_all(manifest_path: Path = DEFAULT_MANIFEST_PATH, only: Optional[str] = None, force: bool = False, seed: int = 0) -> dict:
    set_seed(seed)
    manifest = load_manifest(manifest_path)
    stages = manifest.get("stages", {})

    results: list[StageResult] = []
    for name, stage in stages.items():
        if only is not None and name != only:
            continue
        print(f"\n=== Stage: {name} ===")
        result = run_stage(name, stage, force=force)
        print(f"  status={result.status} wall_time_s={result.wall_time_s:.2f}" + (f" note={result.note}" if result.note else ""))
        results.append(result)

    summary = {
        "environment": collect_environment(seed=seed),
        "gpu": _gpu_info(),
        "peak_rss_kb_children": _peak_rss_kb(),
        "stages": [r.to_dict() for r in results],
    }
    RUN_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUN_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    return summary
