"""Stage 11: EDGAR/ECGI dataset discovery and case assembly.

An EDGAR download (EDGAR User's Guide, SCI Institute, Univ. of Utah --
~/Downloads/edgar-report.pdf) is a directory tree of loosely-structured
files: an "experiment" has metadata/documentation plus geometry,
registration, time-series, and transform files, contributed by different
academic donor institutions with different naming conventions (the guide
explicitly does not mandate filenames, only the *internal* format of each
file type -- see ecgi_geometry.py / ecgi_preprocessing.py's docstrings for
those). This module's job is to turn that loose directory into one
`EdgarCase` (a heart mesh, optionally a torso mesh, electrode positions, a
body-surface-potential/electrode-signal recording, and an activation map if
one is directly provided) via:

    1. `discover_edgar_files` -- classify every file in the tree by
       extension and (for the ambiguous `.mat` case) by its actual internal
       structure, never by assuming a specific filename.
    2. `load_edgar_case` -- pick the most plausible heart/torso/signal file
       among the classified candidates using documented, logged heuristics
       (every heuristic decision is recorded in `EdgarCase.assumptions`, a
       running list of the case-bridging assumptions this stage's brief asks
       to be made explicit).

Entirely new code: does not import from or modify src/solvers, src/models,
src/diagnostics/{gradient_engine,correlation_length,certificate}.py, or the
Stage 10A optical-mapping pipeline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.io as sio

from src.data.ecgi_geometry import MeshData, load_edgar_mat_geometry, load_edgar_text_geometry, load_mesh, mesh_statistics
from src.data.ecgi_preprocessing import (
    ActivationMapRecord,
    SignalRecord,
    load_activation_map,
    load_csv_array,
    load_edgar_time_series,
)

MESH_EXTENSIONS = {".vtk", ".vtu", ".stl", ".obj", ".ply"}
MAT_EXTENSIONS = {".mat"}
HDF5_EXTENSIONS = {".h5", ".hdf5"}
CSV_EXTENSIONS = {".csv"}
TEXT_GEOMETRY_EXTENSIONS = {".pts", ".fac", ".tet", ".node", ".face", ".edge", ".seg"}
DOC_EXTENSIONS = {".pdf", ".txt", ".md", ".rtf"}
IMAGE_EXTENSIONS = {".dcm", ".nrrd", ".nhdr"}

_EDGAR_GEOMETRY_FIELDS = ("pts", "node", "fac", "face", "seg", "edge", "tet", "tetra", "cell")
_EDGAR_SIGNAL_FIELDS = ("potvals", "data", "field", "scalarfield")


# ---------------------------------------------------------------------------
# File classification
# ---------------------------------------------------------------------------

def _mat_struct_fields(struct) -> set[str]:
    if isinstance(struct, np.ndarray):
        return set()
    return {name for name in dir(struct) if not name.startswith("_")}


def classify_mat_file(path: Path) -> str:
    """Inspects a `.mat` file's *actual contents* (not its filename) to
    decide whether it's an EDGAR geometry struct, a time-series/signal
    struct, or an unstructured (likely transform-matrix) array -- the guide
    imposes no filename convention, so this has to look inside.
    """
    try:
        raw = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    except Exception:
        return "unreadable"

    candidates = [v for k, v in raw.items() if not k.startswith("__")]
    if not candidates:
        return "empty"
    target = candidates[0]
    if isinstance(target, np.ndarray) and target.dtype == object and target.size > 0:
        target = np.atleast_1d(target)[0]

    fields = _mat_struct_fields(target)
    if fields & set(_EDGAR_GEOMETRY_FIELDS):
        return "geometry_mat"
    if fields & set(_EDGAR_SIGNAL_FIELDS):
        return "signal_mat"
    if isinstance(target, np.ndarray) and target.ndim == 2:
        return "unstructured_matrix"
    return "unknown_mat"


@dataclass
class DiscoveredFile:
    path: Path
    category: str  # see classify_mat_file / the extension tables above
    detail: Optional[str] = None  # e.g. classify_mat_file's sub-classification for a .mat


def discover_edgar_files(root: Path) -> list[DiscoveredFile]:
    """Recursively classifies every file under `root`. `.mat` files are
    opened and inspected (see `classify_mat_file`); every other type is
    classified by extension alone (VTK/STL/OBJ meshes, HDF5, CSV, plain-text
    EDGAR geometry, DICOM/NRRD images, documentation).
    """
    root = Path(root)
    found: list[DiscoveredFile] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in MAT_EXTENSIONS:
            detail = classify_mat_file(path)
            found.append(DiscoveredFile(path=path, category=detail))
        elif suffix in MESH_EXTENSIONS:
            found.append(DiscoveredFile(path=path, category="geometry_mesh"))
        elif suffix in HDF5_EXTENSIONS:
            found.append(DiscoveredFile(path=path, category="signal_hdf5"))
        elif suffix in CSV_EXTENSIONS:
            found.append(DiscoveredFile(path=path, category="electrode_csv"))
        elif suffix in TEXT_GEOMETRY_EXTENSIONS:
            found.append(DiscoveredFile(path=path, category=f"geometry_text{suffix}"))
        elif suffix in DOC_EXTENSIONS:
            found.append(DiscoveredFile(path=path, category="documentation"))
        elif suffix in IMAGE_EXTENSIONS:
            found.append(DiscoveredFile(path=path, category="image"))
        else:
            found.append(DiscoveredFile(path=path, category="other"))
    return found


def dataset_summary(root: Path) -> dict:
    """JSON-serializable summary: counts per category, and the full file
    listing -- written to results/edgar/inspection/dataset_summary.json by
    scripts/inspect_edgar_dataset.py.
    """
    files = discover_edgar_files(root)
    by_category: dict[str, list[str]] = {}
    for f in files:
        by_category.setdefault(f.category, []).append(str(f.path.relative_to(root)))
    return {
        "root": str(root),
        "n_files_total": len(files),
        "counts_by_category": {k: len(v) for k, v in by_category.items()},
        "files_by_category": by_category,
    }


# ---------------------------------------------------------------------------
# Case assembly
# ---------------------------------------------------------------------------

# "myocardium" added after the real Charles_PSTOV-12-07-29 case: its heart
# geometry file is named "..._myocardium_registered.mat", which none of the
# original hints matched, causing the torso file to be picked as "heart" by
# the tie-broken-by-discovery-order fallback (see load_edgar_case) --
# confirmed live against the real dataset, not anticipated in advance.
HEART_NAME_HINTS = ("heart", "epi", "epicard", "sock", "ventric", "cardiac", "myocard", "myo")
TORSO_NAME_HINTS = ("torso", "body", "tank", "thorax", "daltorso")
ELECTRODE_NAME_HINTS = ("electrode", "lead", "sensor")


def _score_by_name(path: Path, hints: tuple[str, ...]) -> int:
    name = path.stem.lower()
    return sum(1 for h in hints if h in name)


@dataclass
class EdgarCase:
    root: Path
    heart_mesh: Optional[MeshData] = None
    torso_mesh: Optional[MeshData] = None
    electrode_positions: Optional[np.ndarray] = None  # (n_electrodes, 3), raw file coordinates
    signal: Optional[SignalRecord] = None  # body-surface potentials / electrode time-series
    activation_map: Optional[ActivationMapRecord] = None  # only if the case ships one directly
    assumptions: list[str] = field(default_factory=list)
    files: list[DiscoveredFile] = field(default_factory=list)

    def to_summary_dict(self) -> dict:
        return {
            "root": str(self.root),
            "heart_mesh": mesh_statistics(self.heart_mesh) if self.heart_mesh is not None else None,
            "torso_mesh": mesh_statistics(self.torso_mesh) if self.torso_mesh is not None else None,
            "n_electrodes": int(self.electrode_positions.shape[0]) if self.electrode_positions is not None else None,
            "signal_shape": list(self.signal.values.shape) if self.signal is not None else None,
            "signal_units": self.signal.units if self.signal is not None else None,
            "has_reference_activation_map": self.activation_map is not None,
            "assumptions": self.assumptions,
        }


def _load_geometry_candidate(f: DiscoveredFile) -> Optional[MeshData]:
    try:
        if f.category == "geometry_mat":
            return load_edgar_mat_geometry(f.path)
        if f.category == "geometry_mesh":
            return load_mesh(f.path)
    except Exception:
        return None
    return None


def load_edgar_case(root: Path) -> EdgarCase:
    """Discovers files under `root` and assembles the single most plausible
    `EdgarCase`. Every heuristic choice (which mesh is the heart, which
    signal file is the recording, ...) is appended to `.assumptions` in
    plain language -- read it before trusting downstream evaluation numbers.
    """
    root = Path(root)
    files = discover_edgar_files(root)
    assumptions: list[str] = []

    geometry_files = [f for f in files if f.category in ("geometry_mat", "geometry_mesh")]
    heart_mesh, torso_mesh = None, None
    if geometry_files:
        heart_candidates = sorted(geometry_files, key=lambda f: -_score_by_name(f.path, HEART_NAME_HINTS))
        torso_candidates = sorted(geometry_files, key=lambda f: -_score_by_name(f.path, TORSO_NAME_HINTS))

        if _score_by_name(heart_candidates[0].path, HEART_NAME_HINTS) > 0:
            heart_mesh = _load_geometry_candidate(heart_candidates[0])
            assumptions.append(f"Heart mesh: chose {heart_candidates[0].path.name} (filename matched heart/epicardial hints).")
        else:
            heart_mesh = _load_geometry_candidate(geometry_files[0])
            assumptions.append(
                f"Heart mesh: no filename matched heart/epicardial hints -- defaulted to the first "
                f"discovered geometry file ({geometry_files[0].path.name}). Verify this is actually the heart, not the torso."
            )

        if len(geometry_files) > 1 and _score_by_name(torso_candidates[0].path, TORSO_NAME_HINTS) > 0:
            torso_mesh = _load_geometry_candidate(torso_candidates[0])
            assumptions.append(f"Torso mesh: chose {torso_candidates[0].path.name} (filename matched torso/body hints).")
        elif len(geometry_files) > 1:
            remaining = [f for f in geometry_files if f.path != heart_candidates[0].path]
            if remaining:
                torso_mesh = _load_geometry_candidate(remaining[0])
                assumptions.append(
                    f"Torso mesh: no filename matched torso/body hints -- defaulted to the next "
                    f"remaining geometry file ({remaining[0].path.name})."
                )
    else:
        assumptions.append("No geometry files discovered -- heart_mesh/torso_mesh are both None.")

    # Text-based EDGAR geometry (.pts/.fac pairs), only used if no .mat/mesh geometry was found at all.
    if heart_mesh is None:
        pts_files = [f for f in files if f.category == "geometry_text.pts"]
        fac_files = [f for f in files if f.category == "geometry_text.fac"]
        if pts_files:
            fac_path = fac_files[0].path if fac_files else None
            heart_mesh = load_edgar_text_geometry(pts_files[0].path, fac_path)
            assumptions.append(
                f"Heart mesh: fell back to plain-text EDGAR geometry ({pts_files[0].path.name}"
                + (f" + {fac_path.name}" if fac_path else ", no matching .fac file found -- faces empty")
                + ")."
            )

    electrode_positions = None
    electrode_files = [f for f in files if f.category == "electrode_csv"]
    if electrode_files:
        scored = sorted(electrode_files, key=lambda f: -_score_by_name(f.path, ELECTRODE_NAME_HINTS))
        chosen = scored[0]
        try:
            arr = load_csv_array(chosen.path)
            electrode_positions = arr[:, :3] if arr.ndim == 2 and arr.shape[1] >= 3 else None
            assumptions.append(f"Electrode positions: loaded from {chosen.path.name} (first 3 columns taken as x,y,z).")
        except Exception as e:
            assumptions.append(f"Electrode positions: found {chosen.path.name} but failed to parse ({e}).")

    # Real-data fallback (no standalone electrode CSV in Charles_PSTOV-12-07-29):
    # the torso mesh itself carries a ".channels" field -- a subset of its own
    # nodes that are actual BSPM electrode sites (see ecgi_geometry._mesh_from_edgar_struct).
    if electrode_positions is None and torso_mesh is not None and torso_mesh.channels is not None:
        electrode_positions = torso_mesh.points[torso_mesh.channels]
        assumptions.append(
            f"Electrode positions: no standalone electrode file found -- derived from the torso mesh's "
            f"'.channels' field ({len(torso_mesh.channels)} of its {torso_mesh.n_points} nodes are actual "
            f"electrode sites)."
        )

    signal = None
    signal_files = [f for f in files if f.category in ("signal_mat", "signal_hdf5", "unstructured_matrix")]
    if signal_files:
        # Prefer a genuine EDGAR .potvals struct over an unstructured/ambiguous matrix.
        signal_files.sort(key=lambda f: 0 if f.category == "signal_mat" else 1)
        chosen = signal_files[0]
        try:
            if chosen.category == "signal_mat":
                signal = load_edgar_time_series(chosen.path)
                assumptions.append(f"Signal: loaded {chosen.path.name} as an EDGAR .potvals-struct time series.")
            else:
                from src.data.ecgi_preprocessing import load_signal_array
                signal = load_signal_array(chosen.path)
                assumptions.append(
                    f"Signal: loaded {chosen.path.name} as a bare array (not an EDGAR .potvals struct) -- "
                    f"time axis guessed as the longer array dimension."
                )
        except Exception as e:
            assumptions.append(f"Signal: found {chosen.path.name} but failed to parse ({e}).")

    activation_map = None
    # No EDGAR-documented dedicated activation-map format; only trust a file
    # whose own variable name says so, to avoid misinterpreting an arbitrary
    # `.mat` as ground-truth activation.
    for f in files:
        if f.category in ("signal_mat", "unstructured_matrix") and "activ" in f.path.stem.lower():
            try:
                activation_map = load_activation_map(f.path)
                assumptions.append(
                    f"Reference activation map: loaded {f.path.name} directly (filename contains 'activ') "
                    f"rather than deriving it from potentials."
                )
            except Exception:
                pass
            break

    return EdgarCase(
        root=root, heart_mesh=heart_mesh, torso_mesh=torso_mesh, electrode_positions=electrode_positions,
        signal=signal, activation_map=activation_map, assumptions=assumptions, files=files,
    )
