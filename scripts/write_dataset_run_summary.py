"""Phase 0.3: per-dataset run_summary.json with a real per-file SHA-256
manifest, DATA_VERSION, and full environment provenance.

results/artifact_registry.json (src/utils/artifact_registry.py) already
fingerprints each dataset *directory* with a cheap (relative path, size)
hash (src.utils.provenance.directory_sha256) -- fast enough to run on every
benchmark invocation, but not a real content hash, and it lives in one
global file rather than alongside the dataset itself. This script is the
complementary, dataset-local record: `<dataset_dir>/run_summary.json` with
a genuine SHA-256 of every file's actual bytes, DATA_VERSION, git commit,
package versions -- everything needed to say "this exact dataset, verified
byte-for-byte" without re-running the simulation.

Usage:
    python scripts/write_dataset_run_summary.py data/generated
    python scripts/write_dataset_run_summary.py data/generated_fk
    python scripts/write_dataset_run_summary.py data/ischemic_reference
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.solvers.version import DATA_VERSION
from src.utils.provenance import collect_environment, file_sha256

SUMMARY_FILENAME = "run_summary.json"


def _find_solver_versions(dataset_dir: Path) -> set[str]:
    """Scans every *_manifest.npz for its solver_version field(s), so the
    summary records what actually produced this data rather than assuming."""
    import numpy as np

    versions: set[str] = set()
    for manifest_path in dataset_dir.glob("*_manifest.npz"):
        m = np.load(manifest_path, allow_pickle=True)
        if "solver_version" in m.files:
            versions.update(str(v) for v in np.atleast_1d(m["solver_version"]))
    for metadata_path in dataset_dir.glob("sample_*/metadata.json"):
        meta = json.loads(metadata_path.read_text())
        for key in ("fd_solver_version", "solver_version"):
            if key in meta:
                versions.add(str(meta[key]))
    return versions


def write_run_summary(dataset_dir: Path) -> Path:
    dataset_dir = Path(dataset_dir).resolve()
    if not dataset_dir.exists():
        raise FileNotFoundError(f"{dataset_dir} does not exist")

    files = sorted(p for p in dataset_dir.rglob("*") if p.is_file() and p.name != SUMMARY_FILENAME)
    print(f"Hashing {len(files)} files under {dataset_dir} ...")
    checksums = {}
    total_bytes = 0
    for p in files:
        rel = str(p.relative_to(dataset_dir))
        checksums[rel] = {"sha256": file_sha256(p), "size_bytes": p.stat().st_size}
        total_bytes += p.stat().st_size

    solver_versions = sorted(_find_solver_versions(dataset_dir))
    summary = {
        "dataset_dir": str(dataset_dir.relative_to(REPO_ROOT)),
        "data_version": DATA_VERSION,
        "solver_versions_found": solver_versions,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_files": len(files),
        "total_bytes": total_bytes,
        "environment": collect_environment(),
        "checksums": checksums,
    }

    out_path = dataset_dir / SUMMARY_FILENAME
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path} ({len(files)} files, {total_bytes / 1e6:.1f} MB, "
          f"solver_versions_found={solver_versions})")
    return out_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/write_dataset_run_summary.py <dataset_dir> [<dataset_dir> ...]")
        raise SystemExit(1)
    for arg in sys.argv[1:]:
        write_run_summary(Path(arg))
