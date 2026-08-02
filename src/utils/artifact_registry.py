"""Task 11: artifact registry -- tracks datasets, checkpoints, configs,
figures, tables, and reports with a content hash, timestamp, and git commit,
so any output file can later be traced back to the exact code+data state
that produced it.

A single flat, append-only JSON file (`results/artifact_registry.json`) --
simple enough to diff/grep by hand, and small relative to the multi-GB
datasets/checkpoints it fingerprints (it stores hashes, never file
contents). Purely additive: does not modify any existing results/ file.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.solvers.version import DATA_VERSION
from src.utils.provenance import directory_sha256, file_sha256, git_commit_hash, package_versions

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = REPO_ROOT / "results" / "artifact_registry.json"

KIND_CHOICES = ("dataset", "checkpoint", "config", "figure", "table", "report", "other")


@dataclass
class ArtifactRecord:
    kind: str
    path: str
    exists: bool
    sha256: Optional[str]
    git_commit: Optional[str]
    created_at: str
    size_bytes: Optional[int] = None
    # Phase 0.4: "git-commit + package-version + hash on every artifact" --
    # git_commit + sha256 already existed; data_version and package_versions
    # close the remaining gap so a single record answers "what code, what
    # data-format version, what dependency versions produced this."
    data_version: str = DATA_VERSION
    package_versions: dict = field(default_factory=package_versions)

    def to_dict(self) -> dict:
        return asdict(self)


def _fingerprint(path: Path) -> tuple[Optional[str], Optional[int]]:
    if not path.exists():
        return None, None
    if path.is_dir():
        return directory_sha256(path), None
    return file_sha256(path), path.stat().st_size


def register_artifact(kind: str, path: Path) -> ArtifactRecord:
    if kind not in KIND_CHOICES:
        raise ValueError(f"Unknown artifact kind {kind!r}; expected one of {KIND_CHOICES}")
    path = Path(path)
    sha, size = _fingerprint(path)
    return ArtifactRecord(
        kind=kind, path=str(path), exists=path.exists(), sha256=sha,
        git_commit=git_commit_hash(), created_at=datetime.now(timezone.utc).isoformat(), size_bytes=size,
    )


def load_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> list[dict]:
    registry_path = Path(registry_path)
    if not registry_path.exists():
        return []
    return json.loads(registry_path.read_text())


def append_to_registry(records: list[ArtifactRecord], registry_path: Path = DEFAULT_REGISTRY_PATH) -> None:
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_registry(registry_path)
    existing.extend(r.to_dict() for r in records)
    registry_path.write_text(json.dumps(existing, indent=2))


def register_manifest_artifacts(manifest: dict, registry_path: Path = DEFAULT_REGISTRY_PATH) -> list[ArtifactRecord]:
    """Registers every dataset/checkpoint/config path declared across every
    stage of `benchmark/manifest.yaml`, plus each stage's output directory
    (as a `report`-kind artifact, standing in for whatever figures/tables/
    reports that directory holds) -- called once per `benchmark_all.py` run
    so the registry stays current with what the benchmark actually touched.
    """
    records: list[ArtifactRecord] = []
    for stage_name, stage in manifest.get("stages", {}).items():
        for p in stage.get("datasets", []):
            records.append(register_artifact("dataset", REPO_ROOT / p))
        for p in stage.get("checkpoints", []):
            records.append(register_artifact("checkpoint", REPO_ROOT / p))
        for p in stage.get("configs", []):
            records.append(register_artifact("config", REPO_ROOT / p))
        if stage.get("output_dir"):
            records.append(register_artifact("report", REPO_ROOT / stage["output_dir"]))
    append_to_registry(records, registry_path)
    return records
