"""MICCAI Left Atrium (LA) dataset discovery.

A MICCAI LA Segmentation Challenge case is, like an EDGAR case
(src/data/edgar_loader.py, which this module mirrors), a loosely-structured
directory: no filename convention is guaranteed, only file *contents* can be
trusted. This module's job is purely discovery/classification -- turning an
unknown directory tree into a set of classified candidate files (surface
mesh / volumetric image / segmentation / scar-label) plus a coordinate-system
guess, all logged as explicit `assumptions` exactly like `EdgarCase` does, so
downstream evaluation numbers can be traced back to the heuristics that
produced them.

Entirely new code: does not import from or modify src/solvers, src/models,
src/diagnostics/{gradient_engine,correlation_length,certificate}.py, or any
existing EDGAR/optical-mapping pipeline code (though it reuses
src/data/ecgi_geometry.py's generic mesh I/O, since MICCAI LA surface meshes
are plain VTK/VTU/STL/OBJ/PLY -- exactly the formats that module already
loads via meshio).

Stage 12A compatibility fixes (validated against the real 2018 MICCAI Left
Atrium Segmentation Challenge download, which ships only `.nrrd` volumes --
no surface mesh at all -- one subdirectory per patient case):
    1. `.nrrd` added to `VOLUME_EXTENSIONS` (the real dataset's format;
       `.nii`/`.nii.gz` alone never matched anything real).
    2. Segmentation-vs-raw-image classification for volume files is now
       content-based first (`_classify_volume_by_content`: a label volume
       has a handful of unique voxel values; a raw MRI/CT volume has many)
       with the filename hint as a fallback only when the content check
       can't be read -- `laendo.nrrd` ("LA endocardium") matches none of
       the original filename hints (seg/label/mask/gt/groundtruth), so a
       filename-only check would have misclassified it.
    3. `discover_miccai_dataset` now recognizes a *multi-patient* directory
       (e.g. a "Training Set" folder containing 100+ per-case
       subdirectories) via a depth-bounded scan (`_find_case_directories`)
       rather than assuming the search path itself is a single case --
       the original single-flat-directory assumption never held for a real
       downloaded challenge archive. The first *complete* case (sorted by
       path for determinism) is chosen automatically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from src.data.ecgi_geometry import MeshData, load_mesh

SURFACE_MESH_EXTENSIONS = {".vtk", ".vtu", ".stl", ".obj", ".ply"}
VOLUME_EXTENSIONS = {".nii", ".nii.gz", ".nrrd"}
DOC_EXTENSIONS = {".pdf", ".txt", ".md", ".rtf", ".json", ".yaml", ".yml"}

# Bounded depth for the multi-case directory scan (see _find_case_directories)
# -- deep enough for a "<dataset>/<Training Set>/<case_id>/" layout (the real
# 2018 MICCAI archive's shape) without ever doing an unbounded recursive walk
# of an arbitrary search root (which may be as broad as ~/Downloads, almost
# all of which has nothing to do with this dataset).
MAX_CASE_SEARCH_DEPTH = 3
# Content-based segmentation classification: a label/mask volume has few
# distinct voxel values; a raw MRI/CT intensity volume has many. 20 is a
# generous upper bound for a multi-label segmentation (the real dataset's
# `laendo.nrrd`/`lawall.nrrd` are strictly binary {0, 255} -- 2 values).
_SEGMENTATION_MAX_UNIQUE_VALUES = 20

# Field-name / filename hints for classifying an ambiguous file -- mirrors
# edgar_loader.py's "score by name, never assume" approach.
SCAR_LABEL_FIELD_HINTS = ("scar", "fibrosis", "lge", "enhancement", "wall_thickness")
SEGMENTATION_NAME_HINTS = ("seg", "label", "mask", "gt", "groundtruth")
LA_MESH_NAME_HINTS = ("la", "atrium", "left_atrium", "endo", "epi", "shell")


def _suffix_of(path: Path) -> str:
    """Handles the two-part `.nii.gz` suffix that `Path.suffix` alone misses."""
    name = path.name.lower()
    for ext in VOLUME_EXTENSIONS:
        if name.endswith(ext):
            return ext
    return path.suffix.lower()


@dataclass
class DiscoveredFile:
    path: Path
    category: str  # "surface_mesh" | "volumetric_image" | "segmentation_image" | "documentation" | "other"
    detail: Optional[str] = None


def _classify_mesh_fields(path: Path) -> tuple[str, Optional[str]]:
    """Loads a candidate surface-mesh file just far enough to check its
    point_data/cell_data field names for scar/label hints -- classification
    by actual content, not filename, per this module's docstring. Falls back
    to filename-only classification if the file fails to load (still
    reported, not silently dropped, so discovery output stays honest about
    unreadable files).
    """
    try:
        mesh = load_mesh(path)
    except Exception as e:
        return "surface_mesh", f"unreadable ({e}); classified by extension only"

    field_names = {k.lower() for k in mesh.point_data} | {k.lower() for k in mesh.cell_data}
    has_scar = any(hint in name for name in field_names for hint in SCAR_LABEL_FIELD_HINTS)
    if has_scar:
        return "surface_mesh_with_scar_labels", f"scalar fields: {sorted(mesh.point_data) + sorted(mesh.cell_data)}"
    return "surface_mesh", f"scalar fields: {sorted(mesh.point_data) + sorted(mesh.cell_data)}" if field_names else None


def _classify_volume_by_content(path: Path) -> tuple[Optional[bool], Optional[str]]:
    """Reads a volume file's actual voxel data (not just its filename) to
    decide segmentation-vs-raw-image: a label/mask volume has few distinct
    values (`<= _SEGMENTATION_MAX_UNIQUE_VALUES`); a raw MRI/CT intensity
    volume has many. Returns (is_segmentation, detail); (None, reason) if the
    file can't be read (e.g. the reader library isn't installed) -- callers
    fall back to the filename hint in that case, never crash discovery over
    an optional content check.
    """
    suffix = _suffix_of(path)
    try:
        if suffix == ".nrrd":
            import nrrd
            data, _ = nrrd.read(str(path))
        elif suffix in (".nii", ".nii.gz"):
            import nibabel as nib
            data = np.asarray(nib.load(str(path)).dataobj)
        else:
            return None, f"no content-based reader for {suffix}"
    except Exception as e:
        return None, f"content read failed ({e})"

    n_unique = int(len(np.unique(data)))
    is_segmentation = n_unique <= _SEGMENTATION_MAX_UNIQUE_VALUES
    return is_segmentation, f"{n_unique} unique voxel value(s)"


def discover_miccai_files(root: Path) -> list[DiscoveredFile]:
    """Recursively classifies every file under `root` by extension, and for
    surface meshes, by actual scalar-field contents (see
    `_classify_mesh_fields`); for volumes, segmentation-vs-raw-image is
    decided by actual voxel-value content first (`_classify_volume_by_content`
    -- few unique values = label volume), falling back to a filename hint
    only when content can't be read -- never by filename convention alone
    when content is available.
    """
    root = Path(root)
    found: list[DiscoveredFile] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = _suffix_of(path)
        if suffix in SURFACE_MESH_EXTENSIONS:
            category, detail = _classify_mesh_fields(path)
            found.append(DiscoveredFile(path=path, category=category, detail=detail))
        elif suffix in VOLUME_EXTENSIONS:
            is_segmentation, content_detail = _classify_volume_by_content(path)
            if is_segmentation is None:
                is_segmentation = any(hint in path.name.lower() for hint in SEGMENTATION_NAME_HINTS)
                content_detail = f"content check unavailable ({content_detail}) -- used filename hint instead"
            category = "segmentation_image" if is_segmentation else "volumetric_image"
            found.append(DiscoveredFile(path=path, category=category, detail=content_detail))
        elif suffix in DOC_EXTENSIONS:
            found.append(DiscoveredFile(path=path, category="documentation"))
        else:
            found.append(DiscoveredFile(path=path, category="other"))
    return found


def dataset_summary(root: Path, max_files_for_full_scan: int = 5000) -> dict:
    """JSON-serializable discovery summary -- written to
    results/miccai/discovery/inspection.json by
    scripts/inspect_miccai_dataset.py.

    Stage 12A fix: the task explicitly allows `~/Downloads` as a search
    root, which can hold far more (and far larger, unrelated) files than
    any actual dataset directory -- a full `discover_miccai_files` there
    would both read file *contents* for every volume/mesh-extensioned file
    anywhere in Downloads (slow) and serialize a multi-tens-of-MB listing
    into `inspection.json` (observed: 65MB / 600k+ lines against a real
    ~14GB Downloads folder). Above `max_files_for_full_scan` total files,
    this falls back to a fast, extension-only count (no content reads, no
    per-file listing) -- the actual chosen dataset case directory is always
    small and still gets the full, content-classified listing via
    `discover_miccai_files` elsewhere in the discovery flow.
    """
    root = Path(root)
    if not root.exists():
        return {"root": str(root), "root_exists": False, "n_files_total": 0, "counts_by_category": {}, "files_by_category": {}}

    all_paths = [p for p in root.rglob("*") if p.is_file()]
    if len(all_paths) > max_files_for_full_scan:
        counts: dict[str, int] = {}
        for p in all_paths:
            suffix = _suffix_of(p)
            if suffix in SURFACE_MESH_EXTENSIONS:
                cat = "surface_mesh_candidate (extension only -- root too large for content classification)"
            elif suffix in VOLUME_EXTENSIONS:
                cat = "volume_candidate (extension only -- root too large for content classification)"
            elif suffix in DOC_EXTENSIONS:
                cat = "documentation"
            else:
                cat = "other"
            counts[cat] = counts.get(cat, 0) + 1
        return {
            "root": str(root), "root_exists": True, "n_files_total": len(all_paths),
            "counts_by_category": counts, "files_by_category": {},
            "truncated": True,
            "truncated_reason": f"{len(all_paths)} files exceeds max_files_for_full_scan={max_files_for_full_scan} -- "
                                 "showing extension-only counts, not a per-file listing or content-based classification.",
        }

    files = discover_miccai_files(root)
    by_category: dict[str, list[str]] = {}
    for f in files:
        by_category.setdefault(f.category, []).append(str(f.path.relative_to(root)))
    return {
        "root": str(root),
        "root_exists": root.exists(),
        "n_files_total": len(files),
        "counts_by_category": {k: len(v) for k, v in by_category.items()},
        "files_by_category": by_category,
        "truncated": False,
    }


# ---------------------------------------------------------------------------
# Coordinate-system heuristic
# ---------------------------------------------------------------------------

def guess_coordinate_system(points: np.ndarray) -> tuple[str, str]:
    """Heuristic guess of the mesh's physical unit, from its bounding-box
    extent alone -- a real measurement would require file metadata MICCAI
    doesn't guarantee, so this is reported as a *guess with reasoning*, not a
    fact, exactly like EDGAR's coordinate-system assumption in
    ecgi_geometry.py. A human left atrium is anatomically ~40-140mm across;
    that scale is the only signal available.

    Returns (label, reasoning).
    """
    if points.shape[0] == 0:
        return "unknown", "mesh has no points"
    extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
    if extent < 0.5:
        return "meters (SI)", f"max bounding-box extent {extent:.4g} is far below a plausible LA size in mm/cm -- likely SI meters"
    if extent < 5.0:
        return "centimeters or normalized units (ambiguous)", f"max bounding-box extent {extent:.4g} matches either cm or a [-1,1]-normalized mesh -- cannot disambiguate from geometry alone"
    if extent < 500.0:
        return "millimeters", f"max bounding-box extent {extent:.4g} matches a typical clinical LA mesh scale (~40-150mm)"
    return "unknown (unusually large)", f"max bounding-box extent {extent:.4g} exceeds any plausible LA physical scale -- verify source data"


def guess_volume_coordinate_system(path: Path) -> tuple[str, str]:
    """Header-only (no full voxel-data read) report of a volume's own
    declared voxel spacing/origin -- for Case B (no mesh yet), this is the
    only coordinate information available before Marching Cubes runs.
    Reports the header's literal values rather than assuming a "typical"
    clinical spacing: some real distributions of this dataset ship an
    identity `space directions` matrix (1x1x1) and zero origin, meaning the
    true acquisition spacing is not recoverable from the file itself -- that
    is reported explicitly, not silently overridden with an assumed value.
    """
    suffix = _suffix_of(path)
    try:
        if suffix == ".nrrd":
            import nrrd
            header = nrrd.read_header(str(path))
            space_directions = np.asarray(header.get("space directions"), dtype=np.float64) if header.get("space directions") is not None else None
            origin = header.get("space origin")
            if space_directions is None:
                return "unknown", "NRRD header has no 'space directions' field"
            voxel_sizes = np.linalg.norm(space_directions, axis=1)
            is_identity = np.allclose(space_directions, np.eye(3)) and (origin is None or np.allclose(origin, 0))
            detail = f"voxel spacing (from 'space directions') = {voxel_sizes.tolist()}, origin = {origin}"
            if is_identity:
                return "voxel index space (unscaled)", f"{detail} -- header declares unit spacing and zero origin; true acquisition spacing is not recoverable from this file as distributed"
            return "millimeters (per NRRD header)", detail
        elif suffix in (".nii", ".nii.gz"):
            import nibabel as nib
            img = nib.load(str(path))
            voxel_sizes = img.header.get_zooms()[:3]
            return "millimeters (per NIfTI header)", f"voxel spacing (from NIfTI header zooms) = {list(voxel_sizes)}"
        return "unknown", f"no header-spacing reader for {suffix}"
    except Exception as e:
        return "unknown", f"could not read volume header ({e})"


# ---------------------------------------------------------------------------
# Dataset location + case assembly
# ---------------------------------------------------------------------------

@dataclass
class MICCAIDiscovery:
    searched_paths: list[Path]
    dataset_root: Optional[Path]
    files: list[DiscoveredFile] = field(default_factory=list)
    la_mesh_candidate: Optional[Path] = None
    scar_label_candidate: Optional[Path] = None
    segmentation_candidate: Optional[Path] = None
    coordinate_system: Optional[str] = None
    coordinate_system_reasoning: Optional[str] = None
    assumptions: list[str] = field(default_factory=list)

    @property
    def found(self) -> bool:
        # Stage 12A fix: a real MICCAI download is frequently volume-only
        # (Case B -- no surface mesh at all until Marching Cubes conversion,
        # see miccai_geometry.segmentation_to_surface_mesh), so "found" must
        # not require a mesh candidate specifically -- a segmentation volume
        # alone is a genuine, usable dataset per Task 2's Case B pathway.
        return self.la_mesh_candidate is not None or self.segmentation_candidate is not None

    def to_summary_dict(self) -> dict:
        return {
            "searched_paths": [str(p) for p in self.searched_paths],
            "dataset_root": str(self.dataset_root) if self.dataset_root else None,
            "found": self.found,
            "n_files_total": len(self.files),
            "la_mesh_candidate": str(self.la_mesh_candidate) if self.la_mesh_candidate else None,
            "scar_label_candidate": str(self.scar_label_candidate) if self.scar_label_candidate else None,
            "segmentation_candidate": str(self.segmentation_candidate) if self.segmentation_candidate else None,
            "coordinate_system": self.coordinate_system,
            "coordinate_system_reasoning": self.coordinate_system_reasoning,
            "assumptions": self.assumptions,
        }


def _score_by_name(path: Path, hints: tuple[str, ...]) -> int:
    name = path.stem.lower()
    return sum(1 for h in hints if h in name)


def _dir_has_qualifying_file(directory: Path) -> bool:
    """Cheap, extension-only check (no content read) of a directory's own
    immediate files -- used only to decide whether a directory *might* be one
    patient case, before the more expensive content-based classification in
    `discover_miccai_files` runs on it.
    """
    try:
        return any(_suffix_of(p) in (SURFACE_MESH_EXTENSIONS | VOLUME_EXTENSIONS) for p in directory.iterdir() if p.is_file())
    except (PermissionError, OSError):
        return False


def _find_case_directories(root: Path, max_depth: int = MAX_CASE_SEARCH_DEPTH) -> list[Path]:
    """Bounded breadth-first scan for every directory that itself directly
    contains at least one qualifying mesh/volume file ("case-like"),
    without an unbounded recursive walk of `root` (which the task
    explicitly allows to be as broad as ~/Downloads -- almost all of which
    has nothing to do with any dataset, so a full `rglob` from there would
    be both slow and liable to match unrelated files, e.g. an unrelated
    `.stl` from a 3D-printing project elsewhere in Downloads).

    A directory that itself qualifies is not descended into further (its
    own files are the case's data, not a nested case). Returns every match
    found within `max_depth` levels, sorted by path for determinism -- the
    real 2018 MICCAI archive's `<root>/Training Set/<case_id>/` layout is
    found at depth 2 from `<root>`.
    """
    if _dir_has_qualifying_file(root):
        return [root]

    found: list[Path] = []
    frontier = [root]
    depth = 0
    while frontier and depth < max_depth:
        next_frontier: list[Path] = []
        for d in frontier:
            try:
                children = sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith("."))
            except (PermissionError, OSError):
                continue
            for child in children:
                if _dir_has_qualifying_file(child):
                    found.append(child)
                else:
                    next_frontier.append(child)
        frontier = next_frontier
        depth += 1
    return sorted(found)


def _is_complete_case(files: list[DiscoveredFile]) -> bool:
    """A case is usable if it has a surface mesh directly (Case A) or a
    segmentation volume to convert via Marching Cubes (Case B, Task 2) --
    a raw-image-only volume (e.g. an MRI with no paired segmentation) has
    nothing for this pipeline to build geometry from, so such a case is not
    "complete" even though it qualified the cheap extension-only prefilter.
    """
    return any(f.category in ("surface_mesh", "surface_mesh_with_scar_labels", "segmentation_image") for f in files)


def discover_miccai_dataset(search_paths: list[Path]) -> MICCAIDiscovery:
    """Automatically locates one MICCAI LA dataset among `search_paths`
    (each tried in order). For each existing search path, a depth-bounded
    scan (`_find_case_directories`) finds every patient-case-like
    subdirectory -- covering both "the search path itself is one case" (a
    single case's files dropped directly there) and "the search path is a
    multi-patient archive" (e.g. a "Training Set" folder full of per-case
    subdirectories, the real 2018 MICCAI download's actual shape) uniformly.
    Among every case directory found, the first *complete* one (has a mesh
    or a segmentation volume; sorted by path for determinism) is chosen.
    Every heuristic choice is logged to `.assumptions`, mirroring
    `edgar_loader.load_edgar_case`.

    Returns a `MICCAIDiscovery` with `found=False` (not an exception) when no
    usable dataset exists yet at any configured path -- this is the correct,
    honest result when no dataset has been placed on disk, not an error.
    """
    search_paths = [Path(p) for p in search_paths]
    assumptions: list[str] = []

    all_files: list[DiscoveredFile] = []
    dataset_root: Optional[Path] = None
    for root in search_paths:
        if not root.exists():
            assumptions.append(f"Search path {root} does not exist -- skipped.")
            continue

        case_dirs = _find_case_directories(root)
        if not case_dirs:
            assumptions.append(f"Search path {root} exists but no patient-case directory (containing a qualifying mesh/volume file within {MAX_CASE_SEARCH_DEPTH} levels) was found -- skipped.")
            continue

        if len(case_dirs) > 1:
            assumptions.append(
                f"Found {len(case_dirs)} candidate patient-case director(ies) under {root} "
                f"(depth-bounded scan, max {MAX_CASE_SEARCH_DEPTH} levels) -- this is a multi-patient "
                f"dataset archive, not a single case dropped directly at the search path."
            )

        chosen_root, chosen_files = None, None
        skipped_incomplete = []
        for candidate in case_dirs:
            files = discover_miccai_files(candidate)
            if _is_complete_case(files):
                chosen_root, chosen_files = candidate, files
                break
            skipped_incomplete.append(candidate.name)

        if skipped_incomplete:
            assumptions.append(f"Skipped {len(skipped_incomplete)} incomplete candidate case(s) (no mesh or segmentation volume found): {skipped_incomplete[:10]}{'...' if len(skipped_incomplete) > 10 else ''}.")

        if chosen_root is None:
            assumptions.append(f"None of the {len(case_dirs)} candidate case director(ies) under {root} were complete (mesh or segmentation volume) -- skipped.")
            continue

        dataset_root, all_files = chosen_root, chosen_files
        if len(case_dirs) > 1:
            assumptions.append(f"Dataset root: automatically chose the first complete patient case (sorted by path): {dataset_root}.")
        else:
            assumptions.append(f"Dataset root: chose {dataset_root} (first search path containing a usable mesh/volume file).")
        break

    if dataset_root is None:
        assumptions.append(
            "No MICCAI LA dataset found at any configured search path. Place a case's "
            f"{sorted(SURFACE_MESH_EXTENSIONS | VOLUME_EXTENSIONS)} files under one of the search paths above and re-run discovery."
        )
        return MICCAIDiscovery(searched_paths=search_paths, dataset_root=None, files=[], assumptions=assumptions)

    scar_candidates = [f for f in all_files if f.category == "surface_mesh_with_scar_labels"]
    mesh_candidates = [f for f in all_files if f.category in ("surface_mesh", "surface_mesh_with_scar_labels")]
    seg_candidates = [f for f in all_files if f.category == "segmentation_image"]

    la_mesh_candidate = None
    if mesh_candidates:
        ranked = sorted(mesh_candidates, key=lambda f: -_score_by_name(f.path, LA_MESH_NAME_HINTS))
        la_mesh_candidate = ranked[0].path
        if _score_by_name(ranked[0].path, LA_MESH_NAME_HINTS) > 0:
            assumptions.append(f"LA surface mesh: chose {ranked[0].path.name} (filename matched LA/atrium hints).")
        else:
            assumptions.append(f"LA surface mesh: no filename matched LA/atrium hints -- defaulted to the first discovered surface mesh ({ranked[0].path.name}). Verify this is the LA shell.")

    scar_label_candidate = scar_candidates[0].path if scar_candidates else None
    if scar_label_candidate:
        assumptions.append(f"Scar labels: found scalar field(s) matching scar/fibrosis hints on {scar_label_candidate.name} -- treating as optional scar-label data.")
    else:
        assumptions.append("Scar labels: none of the discovered mesh files carry a scar/fibrosis-like scalar field -- scar metrics (Dice/IoU/region accuracy) will be skipped.")

    segmentation_candidate = None
    if seg_candidates:
        ranked_seg = sorted(seg_candidates, key=lambda f: -_score_by_name(f.path, LA_MESH_NAME_HINTS))
        chosen_seg = ranked_seg[0]
        segmentation_candidate = chosen_seg.path
        name_matched = _score_by_name(chosen_seg.path, LA_MESH_NAME_HINTS) > 0
        assumptions.append(
            f"Segmentation volume: classified {chosen_seg.path.name} as a label volume by content ({chosen_seg.detail}), "
            + (f"and its filename matched LA/endocardium hints -- chosen over {len(seg_candidates) - 1} other segmentation-like volume(s)."
               if name_matched else
               f"filename didn't match LA/endocardium hints -- defaulted to the first by content classification. Verify this is the LA cavity/endocardium, not e.g. a wall or ventricle segmentation.")
        )
        others = [f.path.name for f in ranked_seg[1:]]
        if others:
            assumptions.append(f"Other segmentation-like volume(s) found but not selected (not treated as scar/fibrosis without an explicit hint): {others}.")
    else:
        assumptions.append("Segmentation volume: none found -- proceeding with surface mesh only (segmentation is optional per the task spec).")

    coordinate_system, reasoning = (None, None)
    if la_mesh_candidate is not None:
        try:
            mesh = load_mesh(la_mesh_candidate)
            coordinate_system, reasoning = guess_coordinate_system(mesh.points)
            assumptions.append(f"Coordinate system: guessed '{coordinate_system}' ({reasoning}).")
        except Exception as e:
            assumptions.append(f"Coordinate system: could not load {la_mesh_candidate.name} to inspect bounding box ({e}).")
    elif segmentation_candidate is not None:
        # Case B (no mesh yet): report the volume's own declared voxel
        # spacing/origin directly rather than guessing from a bounding box
        # that doesn't exist yet.
        coordinate_system, reasoning = guess_volume_coordinate_system(segmentation_candidate)
        assumptions.append(f"Coordinate system (volume, pre-mesh): {coordinate_system} ({reasoning}).")

    return MICCAIDiscovery(
        searched_paths=search_paths, dataset_root=dataset_root, files=all_files,
        la_mesh_candidate=la_mesh_candidate, scar_label_candidate=scar_label_candidate,
        segmentation_candidate=segmentation_candidate, coordinate_system=coordinate_system,
        coordinate_system_reasoning=reasoning, assumptions=assumptions,
    )
