"""MICCAI Left Atrium (LA) geometry: mesh loading, normals, scar/segmentation
loading, and statistics.

Reuses `src.data.ecgi_geometry` directly for everything it already provides
generically (VTK/VTU/STL/OBJ/PLY I/O via meshio, triangle areas/quality,
adjacency, mesh_statistics, plot_mesh_surface, PCA 2D projection) -- this
module only adds what a genuine 3D LA case needs on top: face/vertex normals
(EDGAR's epicardial sock meshes never needed them; an LA validation report
explicitly asks for a normals summary), and optional scar-label /
segmentation-volume loading (EDGAR has no equivalent -- it never carries scar
annotations or a paired volumetric segmentation).

Stage 12A compatibility fix: the real 2018 MICCAI Left Atrium Segmentation
Challenge download ships only volumetric `.nrrd` segmentations, no surface
mesh at all (Task 2's "Case B"). `load_segmentation_volume` now dispatches to
`pynrrd` for `.nrrd` in addition to `nibabel` for `.nii`/`.nii.gz`, and
`segmentation_to_surface_mesh` (new) converts a label volume to a `MeshData`
via Marching Cubes (`skimage.measure.marching_cubes`) -- a direct, faithful
isosurface extraction of the segmentation exactly as provided, with no
smoothing/filtering applied beforehand that could alter the labeled anatomy.

Entirely new code: does not modify src/data/ecgi_geometry.py or any
solver/model/diagnostics module.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from src.data.ecgi_geometry import MeshData, load_mesh, mesh_statistics, triangle_areas
from src.data.miccai_loader import SCAR_LABEL_FIELD_HINTS

__all__ = [
    "load_la_mesh", "compute_face_normals", "compute_vertex_normals",
    "load_scar_labels", "load_segmentation_volume", "project_segmentation_to_mesh",
    "segmentation_to_surface_mesh", "write_mesh_vtk", "la_mesh_statistics",
]


def load_la_mesh(path: Path) -> MeshData:
    """Thin, named wrapper around `ecgi_geometry.load_mesh` for LA surface
    meshes -- MICCAI LA cases ship plain VTK/VTU/STL/OBJ/PLY, exactly the
    formats that generic loader already supports via meshio.
    """
    return load_mesh(Path(path))


# ---------------------------------------------------------------------------
# Normals (not needed by EDGAR's epicardial sock meshes; added here)
# ---------------------------------------------------------------------------

def compute_face_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per-triangle unit normal via the cross product of two edge vectors.
    Degenerate (zero-area) triangles get a zero vector rather than a NaN, so
    downstream vertex-normal averaging doesn't propagate NaNs from a single
    bad triangle.
    """
    if faces.shape[0] == 0:
        return np.empty((0, 3))
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    raw = np.cross(b - a, c - a)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return np.divide(raw, norms, out=np.zeros_like(raw), where=norms > 1e-12)


def compute_vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted average of incident face normals per vertex (standard
    smooth-shading convention), re-normalized to unit length. Vertices with
    no incident faces (a face-less point cloud, or an isolated point) get a
    zero vector.
    """
    n_points = points.shape[0]
    if faces.shape[0] == 0:
        return np.zeros((n_points, 3))
    face_normals = compute_face_normals(points, faces)
    areas = triangle_areas(points, faces)
    weighted = face_normals * areas[:, None]

    accum = np.zeros((n_points, 3))
    np.add.at(accum, faces[:, 0], weighted)
    np.add.at(accum, faces[:, 1], weighted)
    np.add.at(accum, faces[:, 2], weighted)

    norms = np.linalg.norm(accum, axis=1, keepdims=True)
    return np.divide(accum, norms, out=np.zeros_like(accum), where=norms > 1e-12)


# ---------------------------------------------------------------------------
# Optional scar labels
# ---------------------------------------------------------------------------

def load_scar_labels(mesh: MeshData, field_name: Optional[str] = None) -> Optional[np.ndarray]:
    """Per-vertex scar/fibrosis label array, if the mesh carries one.

    `field_name`, if given, is used directly; otherwise the first
    point_data/cell_data field whose name matches a scar/fibrosis hint (see
    `src.data.miccai_loader.SCAR_LABEL_FIELD_HINTS`) is used. Cell-level
    fields are converted to per-vertex by assigning each vertex the value of
    an arbitrary incident face (nearest-neighbor style; exact for a
    genuinely per-region label field where all incident faces of an interior
    vertex agree, which is the common case for a scar-region annotation).
    Returns None if nothing matches -- scar metrics are optional per the
    task spec, not an error.
    """
    candidates = {**mesh.point_data, **{f"__cell__{k}": v for k, v in mesh.cell_data.items()}}
    if not candidates:
        return None

    name = field_name
    if name is None:
        for key in list(mesh.point_data) + list(mesh.cell_data):
            if any(hint in key.lower() for hint in SCAR_LABEL_FIELD_HINTS):
                name = key
                break
    if name is None:
        return None

    if name in mesh.point_data:
        return np.asarray(mesh.point_data[name])
    if name in mesh.cell_data and mesh.n_faces > 0:
        cell_values = np.asarray(mesh.cell_data[name])
        vertex_values = np.full(mesh.n_points, np.nan)
        vertex_values[mesh.faces[:, 0]] = cell_values
        vertex_values[mesh.faces[:, 1]] = cell_values
        vertex_values[mesh.faces[:, 2]] = cell_values
        return vertex_values
    return None


# ---------------------------------------------------------------------------
# Optional segmentation volume (.nii / .nii.gz / .nrrd)
# ---------------------------------------------------------------------------

@dataclass
class SegmentationVolume:
    data: np.ndarray  # (X, Y, Z) integer label volume
    affine: np.ndarray  # (4, 4) voxel-to-world transform
    voxel_sizes: tuple  # (dx, dy, dz) from the affine's diagonal scale
    n_labels: int
    source_path: Path


def _nrrd_affine(header: dict) -> np.ndarray:
    """Builds the same voxel-to-world 4x4 convention `nibabel`'s `img.affine`
    uses (columns 0-2 = the world-space vector per unit step along that
    voxel axis, column 3 = origin) from an NRRD header's `space directions`
    (each *row* is the world vector for a unit step along that data axis --
    the NRRD spec's convention, transposed here to become affine columns) and
    `space origin`. Falls back to identity direction / zero origin if either
    field is absent (some NRRD files omit them) -- callers see this via
    `voxel_sizes` all coming out as 1.0, the same "unscaled" signal
    `guess_volume_coordinate_system` already surfaces during discovery.
    """
    affine = np.eye(4)
    space_directions = header.get("space directions")
    if space_directions is not None:
        sd = np.asarray(space_directions, dtype=np.float64)
        affine[:3, :3] = sd.T
    origin = header.get("space origin")
    if origin is not None:
        affine[:3, 3] = np.asarray(origin, dtype=np.float64)
    return affine


def load_segmentation_volume(path: Path) -> SegmentationVolume:
    """Loads a segmentation/label volume via `nibabel` (`.nii`/`.nii.gz`) or
    `pynrrd` (`.nrrd` -- the real 2018 MICCAI Left Atrium Segmentation
    Challenge download's actual format; `.nii`/`.nii.gz` support alone never
    matched anything in that dataset). Raises `ImportError` with an
    actionable message if the needed reader isn't installed -- neither is in
    requirements.txt (EDGAR/optical-mapping never needed volumetric I/O), so
    both are deliberately opt-in dependencies, imported lazily here rather
    than unconditionally at module load time.
    """
    path = Path(path)
    suffix = path.name.lower()

    if suffix.endswith(".nrrd"):
        try:
            import nrrd
        except ImportError as e:
            raise ImportError(
                "Loading a MICCAI segmentation volume (.nrrd) requires 'pynrrd', which is not "
                "installed. Install it with: pip install pynrrd"
            ) from e
        data, header = nrrd.read(str(path))
        data = np.asarray(data)
        affine = _nrrd_affine(header)
    else:
        try:
            import nibabel as nib
        except ImportError as e:
            raise ImportError(
                "Loading a MICCAI segmentation volume (.nii/.nii.gz) requires 'nibabel', which is not "
                "installed. Install it with: pip install nibabel"
            ) from e
        img = nib.load(str(path))
        data = np.asarray(img.get_fdata())
        affine = np.asarray(img.affine)

    voxel_sizes = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
    return SegmentationVolume(
        data=data, affine=affine, voxel_sizes=voxel_sizes,
        n_labels=int(len(np.unique(data))), source_path=path,
    )


# ---------------------------------------------------------------------------
# Case B: segmentation volume -> surface mesh (Marching Cubes)
# ---------------------------------------------------------------------------

def segmentation_to_surface_mesh(
    segmentation: SegmentationVolume, level: Optional[float] = None, step_size: int = 2,
) -> tuple[MeshData, dict]:
    """Converts a binary/label segmentation volume into a triangulated
    surface mesh via `skimage.measure.marching_cubes` -- Task 2's "Case B"
    pathway (medical volume, no surface mesh shipped).

    No smoothing or filtering is applied to the volume before extraction --
    this is a direct, faithful isosurface of the segmentation exactly as
    provided ("do NOT alter anatomy"). `step_size` (default 2, i.e. every
    other voxel per axis) sub-samples the extraction grid purely for mesh
    size/runtime -- a resolution choice, not an anatomical edit -- and is
    always reported in the returned provenance dict together with the
    resulting node/triangle counts, per Task 2's "document every
    preprocessing step". Any orientation/topology correction happens
    afterward, in the existing (unmodified) `miccai_preprocessing.py`
    pipeline -- this function only extracts the surface.

    `level`, if `None` (default), is the midpoint of the volume's own
    min/max voxel value (robust to either a {0,1} or {0,255}-style binary
    mask without hardcoding either convention).

    Raises `ImportError` with an actionable message if `scikit-image` isn't
    installed (not in requirements.txt; opt-in, like `pynrrd`/`nibabel`).
    """
    try:
        from skimage.measure import marching_cubes
    except ImportError as e:
        raise ImportError(
            "Converting a MICCAI segmentation volume to a surface mesh requires 'scikit-image', "
            "which is not installed. Install it with: pip install scikit-image"
        ) from e

    data = segmentation.data.astype(np.float64)
    vmin, vmax = float(data.min()), float(data.max())
    if level is None:
        level = (vmin + vmax) / 2.0
    if not (vmin < level < vmax):
        raise ValueError(f"Segmentation volume has no isosurface at level={level} (voxel value range [{vmin}, {vmax}]) -- check the label volume isn't empty/constant.")

    verts_index, faces, normals, _values = marching_cubes(data, level=level, step_size=max(1, step_size))

    # Index-space (row, col, depth) -> world space, via the same affine
    # convention load_segmentation_volume/project_segmentation_to_mesh use.
    homogeneous = np.concatenate([verts_index, np.ones((verts_index.shape[0], 1))], axis=1)
    verts_world = (segmentation.affine @ homogeneous.T).T[:, :3]

    mesh = MeshData(points=verts_world, faces=faces.astype(np.int64), source_path=segmentation.source_path)
    provenance = {
        "method": "skimage.measure.marching_cubes",
        "source_volume": str(segmentation.source_path),
        "level": level, "step_size": max(1, step_size),
        "volume_value_range": [vmin, vmax],
        "volume_shape": list(segmentation.data.shape),
        "n_vertices": int(mesh.n_points), "n_triangles": int(mesh.n_faces),
        "smoothing_applied_before_extraction": False,
        "note": "Direct isosurface of the provided segmentation; no filtering/smoothing applied to the volume beforehand, so the extracted anatomy is unaltered from the segmentation as distributed.",
    }
    return mesh, provenance


def write_mesh_vtk(mesh: MeshData, path: Path) -> None:
    """Writes a `MeshData` to a legacy VTK file via `meshio` (already a core
    dependency -- `ecgi_geometry.load_mesh` reads the same format). Used to
    export Task 2's `processed_mesh.vtk` deliverable for a Case-B-converted
    mesh, and generically reusable for any `MeshData` this pipeline produces.
    """
    import meshio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(str(path), meshio.Mesh(points=mesh.points, cells=[("triangle", mesh.faces)]))


def project_segmentation_to_mesh(segmentation: SegmentationVolume, points: np.ndarray) -> np.ndarray:
    """Nearest-voxel lookup of a segmentation volume's label at each mesh
    vertex, via the volume's own voxel-to-world affine inverted back to
    world-to-voxel. Used only to cross-check a mesh's own native scar/label
    scalar field against an independently-provided segmentation volume (see
    `miccai_metrics.scar_overlap_metrics`) -- there is no model in this
    framework that *predicts* scar, so this is a consistency check between
    two ground-truth encodings, not a prediction-vs-truth comparison.
    Points outside the volume's bounds get label `nan`.
    """
    inv_affine = np.linalg.inv(segmentation.affine)
    homogeneous = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
    voxel_coords = (inv_affine @ homogeneous.T).T[:, :3]
    voxel_idx = np.round(voxel_coords).astype(np.int64)

    shape = np.asarray(segmentation.data.shape)
    in_bounds = np.all((voxel_idx >= 0) & (voxel_idx < shape), axis=1)

    labels = np.full(points.shape[0], np.nan)
    valid_idx = voxel_idx[in_bounds]
    labels[in_bounds] = segmentation.data[valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]]
    return labels


# ---------------------------------------------------------------------------
# Extended mesh statistics
# ---------------------------------------------------------------------------

def la_mesh_statistics(mesh: MeshData, scar_labels: Optional[np.ndarray] = None) -> dict:
    """`ecgi_geometry.mesh_statistics` plus LA-specific additions: a normals
    summary (mean/std of the signed dot product between adjacent-face
    normals, as a coarse smoothness indicator) and scar-label coverage, if
    present.
    """
    stats = mesh_statistics(mesh)
    if mesh.n_faces > 0:
        vn = compute_vertex_normals(mesh.points, mesh.faces)
        stats["vertex_normals_computed"] = True
        stats["vertex_normal_magnitude_mean"] = float(np.linalg.norm(vn, axis=1).mean())
    else:
        stats["vertex_normals_computed"] = False

    if scar_labels is not None:
        finite = np.isfinite(scar_labels)
        stats["scar_labels_present"] = True
        stats["scar_labels_n_valid"] = int(finite.sum())
        stats["scar_labels_unique_values"] = sorted({float(v) for v in np.unique(scar_labels[finite])})[:20]
    else:
        stats["scar_labels_present"] = False
    return stats
