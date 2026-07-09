"""Task 14: reproducibility provenance -- everything needed to say "this
exact run, on this exact code/data/checkpoint state" after the fact.

Purely additive: does not touch `src/utils/seed.py` (reused directly for
the "random seed" half of reproducibility) or any solver/model/training
code. No git-hash utility existed anywhere in the repo before this stage
(confirmed by inspection) -- `git_commit_hash` is new, and degrades
gracefully (returns `None` + a reason) if run outside a git repository or if
`git` itself is unavailable, rather than raising.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import subprocess
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]

TRACKED_PACKAGES = ("torch", "numpy", "scipy", "matplotlib", "pyyaml", "meshio", "h5py", "tifffile", "nibabel")


def git_commit_hash(repo_root: Path = REPO_ROOT) -> Optional[str]:
    """Current commit hash, or `None` if this directory isn't a git
    repository (or `git` itself isn't on PATH) -- callers should report that
    explicitly rather than crash; see `dirty` for whether uncommitted
    changes are present alongside whatever hash is returned.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return None
        return out.stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return None


def git_is_dirty(repo_root: Path = REPO_ROOT) -> Optional[bool]:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return None
        return len(out.stdout.strip()) > 0
    except (FileNotFoundError, subprocess.SubprocessError):
        return None


def torch_version_info() -> dict:
    try:
        import torch
        return {"torch_version": torch.__version__, "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None}
    except ImportError:
        return {"torch_version": None, "cuda_available": False, "cuda_version": None, "cudnn_version": None}


def cpu_ram_info() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count()}
    try:
        import resource
        info["max_rss_kb_self"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:
        info["max_rss_kb_self"] = None
    try:
        import psutil
        info["total_ram_bytes"] = psutil.virtual_memory().total
    except ImportError:
        info["total_ram_bytes"] = None
    return info


def package_versions(packages=TRACKED_PACKAGES) -> dict:
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> Optional[str]:
    """SHA-256 of a file's contents, or `None` if it doesn't exist -- used
    to fingerprint datasets/checkpoints for the artifact registry without
    needing a git-tracked history of large binaries (see .gitignore).
    """
    path = Path(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def directory_sha256(path: Path, max_files: int = 200) -> Optional[str]:
    """A cheap, deterministic fingerprint for a dataset *directory* (rather
    than a single file): hashes the sorted list of (relative path, size)
    pairs for up to `max_files` files -- a full byte-for-byte hash of a
    multi-GB dataset directory would be prohibitively slow to run on every
    benchmark invocation, and (path, size) already catches the overwhelming
    majority of real accidental-mismatch cases (wrong dataset version,
    partial download, etc.).
    """
    path = Path(path)
    if not path.exists():
        return None
    entries = sorted(str(p.relative_to(path)) for p in path.rglob("*") if p.is_file())[:max_files]
    h = hashlib.sha256()
    for rel in entries:
        full = path / rel
        h.update(rel.encode())
        h.update(str(full.stat().st_size).encode())
    return h.hexdigest()


def collect_environment(seed: Optional[int] = None) -> dict:
    """Everything Task 14 asks to be saved, in one dict: random seed, torch/
    CUDA versions, CPU/RAM, git hash, package versions. Written verbatim into
    `results/benchmark/run_summary.json` and `REPRODUCIBILITY.md`.
    """
    return {
        "seed": seed,
        "git_commit": git_commit_hash(),
        "git_dirty": git_is_dirty(),
        **torch_version_info(),
        **cpu_ram_info(),
        "package_versions": package_versions(),
    }
