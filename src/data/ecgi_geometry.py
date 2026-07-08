"""Stage 11: EDGAR/ECGI mesh geometry loading and processing.

Handles heart (epicardial) and torso surface meshes -- the two geometry
inputs an ECGI benchmark case provides. Two independent loading paths:

1. `load_mesh` -- generic VTK legacy / VTU / STL / OBJ / PLY via `meshio`,
   for cases that ship geometry in one of those standard formats.
2. `load_edgar_mat_geometry` / `load_edgar_text_geometry` -- EDGAR's own
   *native* geometry format, per the EDGAR User's Guide (v1.0, SCI Institute,
   Univ. of Utah; ~/Downloads/edgar-report.pdf provided for this stage):
   a MATLAB struct (or plain ASCII .pts/.fac/.tet triplets) with specific
   field names -- see that function's docstring for the exact convention.
   `meshio` has no reader for this struct convention, so it needs its own
   loader; this is *not* a generic mesh format meshio would ever support.

Both paths produce the same `MeshData`, so downstream code (adjacency,
statistics, visualization, CLM-KAN evaluation) never needs to know which
format a given case actually shipped in.

Documented bridging assumptions (EDGAR User's Guide Sec. 4.4, 4.4.2):
    - EDGAR geometry is pre-registered by the repository into a canonical
      body coordinate system (Fig. 3 of the guide: X=anterior, Y=?, Z=?
      per that figure) in **millimeters** -- i.e. heart/torso meshes from
      different EDGAR experiments are already in a mutually consistent
      physical unit and orientation, unlike Stage 10A's optical-mapping
      pixels (no calibration at all). `normalize_coordinates` below is only
      about rescaling into CLM-KAN's trained coordinate domain size, not
      about fixing inconsistent input units.
    - `.fac`/`.face` connectivity is **0-indexed already** (the guide
      states this explicitly) -- this matches numpy indexing directly, so
      no off-by-one correction is applied (unlike, say, OBJ's 1-indexed
      convention, which `meshio` already corrects internally before ever
      reaching this module).
    - `.pts`/`.node` may be stored as either 3xN or Nx3; this loader
      transposes to Nx3 by checking which axis equals 3 (falling back to
      "already Nx3" if both axes happen to be length 3).

Entirely new code: touches nothing in src/solvers, src/models, or the
Stage 10A optical-mapping pipeline (those have their own, unrelated spatial
grids).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

TRIANGLE_CELL_TYPES = ("triangle", "triangle6")


@dataclass
class MeshData:
    points: np.ndarray  # (N, 3) float64, original (un-normalized) coordinates
    faces: np.ndarray  # (M, 3) int, triangle vertex indices -- empty (0, 3) if the file had none
    point_data: dict = field(default_factory=dict)  # name -> (N,) or (N, k) array, e.g. per-vertex potentials
    cell_data: dict = field(default_factory=dict)
    source_path: Optional[Path] = None
    other_cells: dict = field(default_factory=dict)  # cell_type -> connectivity, for non-triangle cells (e.g. tetra torso volume)
    channels: Optional[np.ndarray] = None  # EDGAR torso-mesh ".channels": 0-indexed subset of `points` that are actual electrode sites
    index_convention_detected: Optional[str] = None  # "0-indexed" | "1-indexed" -- see _fix_connectivity_indexing

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])


def load_mesh(path: Path) -> MeshData:
    """Loads a VTK/VTU/STL/OBJ/PLY (or any meshio-supported) mesh file.

    Surface triangles are pulled out of whichever cell block(s) meshio
    reports as "triangle" (or the linear part of "triangle6"); any other
    cell types present (e.g. tetrahedra in a volumetric torso mesh) are kept
    in `other_cells` rather than silently dropped, but this module's
    geometry processing (adjacency, surface area, visualization) operates on
    the triangulated surface.
    """
    import meshio

    path = Path(path)
    mesh = meshio.read(path)

    triangles = []
    other_cells: dict = {}
    for block in mesh.cells:
        if block.type in TRIANGLE_CELL_TYPES:
            triangles.append(np.asarray(block.data)[:, :3])
        else:
            other_cells.setdefault(block.type, []).append(np.asarray(block.data))

    faces = np.concatenate(triangles, axis=0).astype(np.int64) if triangles else np.empty((0, 3), dtype=np.int64)
    other_cells = {k: np.concatenate(v, axis=0) for k, v in other_cells.items()}

    point_data = {k: np.asarray(v) for k, v in mesh.point_data.items()}
    cell_data = {k: np.concatenate([np.asarray(a) for a in v]) for k, v in mesh.cell_data.items() if v}

    return MeshData(
        points=np.asarray(mesh.points, dtype=np.float64), faces=faces,
        point_data=point_data, cell_data=cell_data, source_path=path, other_cells=other_cells,
    )


# EDGAR User's Guide Sec. 4.4.1: accepted field-name synonyms per quantity.
_EDGAR_POINT_FIELDS = ("pts", "node")
_EDGAR_FACE_FIELDS = ("fac", "face")
_EDGAR_EDGE_FIELDS = ("seg", "edge")
_EDGAR_TET_FIELDS = ("tet", "tetra", "cell")


def _as_n_by_3(arr: np.ndarray) -> np.ndarray:
    """EDGAR's guide explicitly allows either 3xN or Nx3 for `.pts`/`.node`
    ("map3d will check and accept either... or its transpose") -- picks
    whichever axis has length 3 as the coordinate axis.
    """
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D points array, got shape {arr.shape}")
    if arr.shape[1] == 3:
        return arr
    if arr.shape[0] == 3:
        return arr.T
    raise ValueError(f"points array has no axis of length 3: shape {arr.shape}")


def _as_m_by_k(arr: np.ndarray, k: int) -> np.ndarray:
    """Same axis-orientation ambiguity as `_as_n_by_3`, generalized to
    k-column connectivity (3 for triangles, 4 for tetrahedra).
    """
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D connectivity array, got shape {arr.shape}")
    if arr.shape[1] == k:
        return arr
    if arr.shape[0] == k:
        return arr.T
    raise ValueError(f"connectivity array has no axis of length {k}: shape {arr.shape}")


def _first_field(struct, names: tuple[str, ...]):
    for name in names:
        if hasattr(struct, name):
            return getattr(struct, name)
    return None


def _fix_connectivity_indexing(indices: np.ndarray, n_points: int) -> tuple[np.ndarray, str]:
    """Auto-detects 0- vs 1-indexed connectivity and returns 0-indexed data.

    The EDGAR User's Guide (Sec. 4.4.2) documents `.fac`/`.tet` connectivity
    as 0-indexed. The real Charles_PSTOV-12-07-29 case's `.mat` geometry
    files (a native MATLAB export, where MATLAB itself is 1-indexed)
    contradict this: `geom.face` has `min=1, max=n_points` -- genuinely
    1-indexed, confirmed by inspecting the raw file directly (not assumed).
    Detected here (not hardcoded either way) via the simplest reliable
    signal: a proper closed/near-closed surface mesh references vertex 0 in
    at least one triangle if truly 0-indexed, so `min() == 0` means
    0-indexed; `min() >= 1` means 1-indexed (MATLAB-native) and gets -1
    applied uniformly.
    """
    indices = np.asarray(indices)
    if indices.size == 0:
        return indices, "0-indexed (empty)"
    lo = int(indices.min())
    if lo == 0:
        return indices, "0-indexed"
    return indices - 1, "1-indexed (MATLAB-native; -1 applied)"


def _mesh_from_edgar_struct(struct, source_path: Path) -> MeshData:
    pts = _first_field(struct, _EDGAR_POINT_FIELDS)
    if pts is None:
        raise ValueError(f"{source_path}: struct has none of {_EDGAR_POINT_FIELDS}")
    points = _as_n_by_3(pts)
    n_points = points.shape[0]

    fac = _first_field(struct, _EDGAR_FACE_FIELDS)
    faces = np.empty((0, 3), dtype=np.int64)
    index_note = None
    if fac is not None:
        fac_arr = _as_m_by_k(np.asarray(fac), 3)
        # A 4th column, if present, is a per-triangle tissue-type group
        # number (EDGAR guide Sec. 4.4.2) -- not a 4th vertex; only the
        # first 3 columns are connectivity.
        faces_raw = fac_arr[:, :3].astype(np.int64)
        faces, index_note = _fix_connectivity_indexing(faces_raw, n_points)

    other_cells: dict = {}
    tet = _first_field(struct, _EDGAR_TET_FIELDS)
    if tet is not None:
        tet_raw = _as_m_by_k(np.asarray(tet), 4)[:, :4].astype(np.int64)
        tet_fixed, _ = _fix_connectivity_indexing(tet_raw, n_points)
        other_cells["tetra"] = tet_fixed

    channels = None
    if hasattr(struct, "channels"):
        # EDGAR real-data extension (not in the User's Guide): a torso mesh
        # may carry a ".channels" field -- indices (same convention as
        # .face, MATLAB-native/1-indexed for Charles_PSTOV-12-07-29) into
        # `points` identifying which mesh nodes are actual BSPM electrode
        # sites (a 352-node torso surface can have far fewer real
        # electrodes -- 120 for this case -- than geometric surface nodes).
        channels_raw = np.asarray(getattr(struct, "channels")).astype(np.int64)
        channels, _ = _fix_connectivity_indexing(channels_raw, n_points)

    return MeshData(
        points=points, faces=faces, source_path=source_path, other_cells=other_cells,
        channels=channels, index_convention_detected=index_note,
    )


def load_edgar_mat_geometry(path: Path, surface_index: int = 0) -> MeshData:
    """EDGAR's native geometry format (User's Guide Sec. 4.4.1): a `.mat`
    file holding one MATLAB struct (or a struct array, for multiple
    surfaces -- e.g. heart + torso in one file) with fields `.pts`/`.node`,
    `.fac`/`.face`, `.seg`/`.edge`, `.tet`/`.tetra`/`.cell`. Only `.pts` is
    required.

    Not a `meshio`-supported format (meshio has no reader for this
    convention) -- parsed directly via `scipy.io.loadmat(struct_as_record=
    False)`, which turns a MATLAB struct into a `scipy.io.matlab.mat_struct`
    object with one Python attribute per field, exactly matching the
    field-name lookup this function does.

    `surface_index`: which struct to use if the file contains a struct
    *array* (multiple surfaces in one file, e.g. `geom(1)`=heart,
    `geom(2)`=torso, per the guide's "array of structures" note).
    """
    path = Path(path)
    raw = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    candidates = [v for k, v in raw.items() if not k.startswith("__")]
    if not candidates:
        raise ValueError(f"{path}: no variables found")

    target = candidates[0]
    if isinstance(target, np.ndarray) and target.dtype == object:
        # struct array: element-access each entry
        target = target[surface_index]
    return _mesh_from_edgar_struct(target, path)


def load_edgar_text_geometry(pts_path: Path, fac_path: Optional[Path] = None, tet_path: Optional[Path] = None) -> MeshData:
    """EDGAR's plain-ASCII geometry format (User's Guide Sec. 4.4.2):
    `.pts` (one "x y z" triplet per line, implicit node order), `.fac`
    (triangle vertex-index triplets, 0-indexed, optional 4th tissue-group
    column), `.tet` (tetrahedron index quadruples, 0-indexed, optional
    group column). `.pts` order is documented as matching the node order
    time-series data is recorded against one-to-one -- callers pairing a
    signal record with this mesh rely on that.
    """
    points = np.loadtxt(Path(pts_path))
    points = _as_n_by_3(points) if points.ndim == 2 else points.reshape(-1, 3)

    faces = np.empty((0, 3), dtype=np.int64)
    if fac_path is not None:
        fac_arr = np.loadtxt(Path(fac_path))
        faces = fac_arr[:, :3].astype(np.int64) if fac_arr.ndim == 2 else fac_arr[np.newaxis, :3].astype(np.int64)

    other_cells: dict = {}
    if tet_path is not None:
        tet_arr = np.loadtxt(Path(tet_path))
        tet_arr = tet_arr if tet_arr.ndim == 2 else tet_arr[np.newaxis, :]
        other_cells["tetra"] = tet_arr[:, :4].astype(np.int64)

    return MeshData(points=points, faces=faces, source_path=Path(pts_path), other_cells=other_cells)


# ---------------------------------------------------------------------------
# Coordinate normalization
# ---------------------------------------------------------------------------

@dataclass
class NormalizationTransform:
    center: np.ndarray  # (3,)
    scale: float  # normalized = (original - center) / scale
    method: str

    def apply(self, points: np.ndarray) -> np.ndarray:
        return (points - self.center) / self.scale

    def invert(self, points: np.ndarray) -> np.ndarray:
        return points * self.scale + self.center


def normalize_coordinates(points: np.ndarray, method: str = "center_unit_sphere") -> tuple[np.ndarray, NormalizationTransform]:
    """Centers `points` at their centroid and rescales.

    `center_unit_sphere`: scale so the farthest point sits at radius 1 --
    the natural choice for a single closed surface (heart or torso) since it
    doesn't depend on axis-aligned bounding-box orientation.
    `center_bbox`: scale by the bounding-box diagonal instead.
    `none`: center only, scale=1 (still returned so callers have a uniform
    NormalizationTransform to invert with).

    EDGAR meshes have no shared physical unit with the synthetic Aliev-
    Panfilov grid or the optical-mapping pixel grid -- this normalization
    exists purely to bring heart/torso geometry into a comparable, bounded
    coordinate range for CLM-KAN evaluation (see edgar_loader.py's docstring
    on the domain-mapping assumption this implies).
    """
    center = points.mean(axis=0)
    centered = points - center

    if method == "none":
        scale = 1.0
    elif method == "center_bbox":
        scale = float(np.linalg.norm(centered.max(axis=0) - centered.min(axis=0)))
        scale = scale if scale > 1e-12 else 1.0
    elif method == "center_unit_sphere":
        scale = float(np.linalg.norm(centered, axis=1).max())
        scale = scale if scale > 1e-12 else 1.0
    else:
        raise ValueError(f"Unknown normalization method: {method!r}")

    transform = NormalizationTransform(center=center, scale=scale, method=method)
    return centered / scale, transform


# ---------------------------------------------------------------------------
# Mesh statistics
# ---------------------------------------------------------------------------

def triangle_areas(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def edge_lengths(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    return np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)


def triangle_quality(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per-triangle normalized shape quality `q = 4*sqrt(3)*Area / (l1^2+l2^2+l3^2)`
    -- a standard FEM mesh-quality metric (radius-ratio-equivalent): 1.0 for
    an equilateral triangle, -> 0 as a triangle degenerates toward a sliver.
    Scale-invariant (areas and squared edge lengths scale identically), so
    it's comparable across meshes of very different physical size (e.g.
    heart vs. torso).
    """
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    l1 = np.linalg.norm(b - a, axis=1)
    l2 = np.linalg.norm(c - b, axis=1)
    l3 = np.linalg.norm(a - c, axis=1)
    areas = triangle_areas(points, faces)
    denom = l1**2 + l2**2 + l3**2
    return np.divide(4 * np.sqrt(3) * areas, denom, out=np.zeros_like(areas), where=denom > 0)


def mesh_statistics(mesh: MeshData) -> dict:
    points, faces = mesh.points, mesh.faces
    stats = {
        "n_points": mesh.n_points,
        "n_faces": mesh.n_faces,
        "bounding_box_min": points.min(axis=0).tolist() if mesh.n_points else None,
        "bounding_box_max": points.max(axis=0).tolist() if mesh.n_points else None,
        "coordinate_ranges": (points.max(axis=0) - points.min(axis=0)).tolist() if mesh.n_points else None,
        "centroid": points.mean(axis=0).tolist() if mesh.n_points else None,
        "other_cell_types": {k: int(v.shape[0]) for k, v in mesh.other_cells.items()},
        "point_data_fields": {k: list(v.shape) for k, v in mesh.point_data.items()},
        "n_electrode_channels": int(len(mesh.channels)) if mesh.channels is not None else None,
        "index_convention_detected": mesh.index_convention_detected,
    }
    if mesh.n_faces:
        areas = triangle_areas(points, faces)
        edges = edge_lengths(points, faces)
        quality = triangle_quality(points, faces)
        stats.update({
            "surface_area": float(areas.sum()),
            "mean_triangle_area": float(areas.mean()),
            "mean_edge_length": float(edges.mean()),
            "min_edge_length": float(edges.min()),
            "max_edge_length": float(edges.max()),
            "mesh_quality_mean": float(quality.mean()),
            "mesh_quality_min": float(quality.min()),
            "mesh_quality_max": float(quality.max()),
            "mesh_quality_below_0.3_fraction": float((quality < 0.3).mean()),  # commonly-used "poor quality" cutoff
        })
    return stats


# ---------------------------------------------------------------------------
# Adjacency
# ---------------------------------------------------------------------------

def build_adjacency(mesh: MeshData) -> sp.csr_matrix:
    """Symmetric (n_points, n_points) sparse 0/1 adjacency from triangle
    edges -- used for mesh-aware smoothing / nearest-neighbor spatial
    correlation (edgar_metrics.spatial_correlation) rather than a bare
    Euclidean-distance graph, since a geodesically-close pair of points can
    be Euclidean-far apart on a folded/concave heart surface.
    """
    faces = mesh.faces
    if faces.shape[0] == 0:
        return sp.csr_matrix((mesh.n_points, mesh.n_points))
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float64)
    adjacency = sp.coo_matrix((data, (rows, cols)), shape=(mesh.n_points, mesh.n_points)).tocsr()
    adjacency.data[:] = 1.0  # collapse duplicate edges (shared between two triangles) back to 0/1
    return adjacency


def geodesic_neighbor_distance(adjacency: sp.csr_matrix, max_hops: int = 1) -> sp.csr_matrix:
    """Boolean (as 0/1 float) reachability within `max_hops` mesh edges --
    a cheap graph-distance proxy used by edgar_metrics' geometry-aware error
    to compare prediction/reference at mesh-adjacent points rather than
    naively assuming a regular grid.
    """
    reach = adjacency.copy()
    reach.data[:] = 1.0
    frontier = adjacency
    for _ in range(max_hops - 1):
        frontier = (frontier @ adjacency).tocsr()
        frontier.data[:] = 1.0
        reach = (reach + frontier).tocsr()
        reach.data[:] = 1.0
    return reach


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_mesh_surface(
    mesh: MeshData, out_path: Path, scalars: Optional[np.ndarray] = None,
    title: str = "", cmap: str = "viridis", cbar_label: str = "",
) -> None:
    """Static 3D triangulated-surface plot (matplotlib's mplot3d -- no new
    3D-visualization dependency such as pyvista/mayavi). `scalars`, if given,
    is a per-vertex field (e.g. activation time); faces are colored by their
    3-vertex average.
    """
    points, faces = mesh.points, mesh.faces
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")

    if faces.shape[0] == 0:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=2)
    else:
        verts = points[faces]
        poly = Poly3DCollection(verts, linewidths=0.05, edgecolor="k", alpha=0.95)
        if scalars is not None:
            face_vals = np.nanmean(scalars[faces], axis=1)
            finite = np.isfinite(face_vals)
            vmin = float(np.min(face_vals[finite])) if finite.any() else 0.0
            vmax = float(np.max(face_vals[finite])) if finite.any() else 1.0
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
            colormap = plt.get_cmap(cmap)
            face_colors = np.where(finite, True, False)
            colors = np.zeros((len(face_vals), 4))
            colors[finite] = colormap(norm(face_vals[finite]))
            colors[~finite] = (0.7, 0.7, 0.7, 1.0)
            poly.set_facecolor(colors)
            mappable = plt.cm.ScalarMappable(norm=norm, cmap=colormap)
            mappable.set_array(face_vals[finite] if finite.any() else [0])
            fig.colorbar(mappable, ax=ax, shrink=0.6, label=cbar_label)
        else:
            poly.set_facecolor((0.75, 0.75, 0.8, 0.9))
        ax.add_collection3d(poly)

    if points.shape[0]:
        ax.set_xlim(points[:, 0].min(), points[:, 0].max())
        ax.set_ylim(points[:, 1].min(), points[:, 1].max())
        ax.set_zlim(points[:, 2].min(), points[:, 2].max())
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3D -> 2D projection (bridging assumption: CLM-KAN's PINN/ChebyKAN take
# (x, y, t) only -- see project_to_2d's docstring)
# ---------------------------------------------------------------------------

@dataclass
class Projection2D:
    """The 2 (of 3) principal directions kept, plus the mean that was
    subtracted -- enough to map any future 3D point into the same 2D frame,
    or to know which physical axis each 2D axis corresponds to.
    """
    mean: np.ndarray  # (3,)
    components: np.ndarray  # (2, 3) -- the 2 kept principal directions, unit norm
    explained_variance_ratio: np.ndarray  # (2,)
    discarded_variance_ratio: float  # fraction of total variance NOT captured (the "depth" axis)

    def apply(self, points: np.ndarray) -> np.ndarray:
        return (points - self.mean) @ self.components.T


def project_to_2d(points: np.ndarray) -> tuple[np.ndarray, Projection2D]:
    """PCA projection onto the 2 directions of largest spatial variance.

    **Bridging assumption, not a measurement**: CLM-KAN's MLP-PINN/ChebyKAN
    are coordinate networks over `(x, y, t)` -- a *2D* spatial domain,
    matching the synthetic Aliev-Panfilov tissue slice they were trained on
    (src/solvers/aliev_panfilov_fd.py has no 3rd spatial dimension). EDGAR
    heart/torso geometry is a genuine 3D surface. Neither model can be
    modified to accept a 3rd coordinate (out of scope for this stage), so
    evaluating them against EDGAR data requires collapsing the mesh onto a
    2D plane first. PCA is used rather than a fixed anatomical plane (e.g.
    "drop z") because EDGAR's coordinate axes, while consistent *within* the
    repository (User's Guide Fig. 3), don't guarantee the heart's own
    dominant surface orientation lines up with any single fixed axis across
    different donor institutions' registrations -- keeping the 2 highest-
    variance directions is a orientation-independent way to retain as much
    of the heart's spatial extent as a flat projection can.

    This is lossy by construction: anatomical structure varying mainly along
    the discarded (3rd, lowest-variance) direction cannot be represented,
    and folded/concave regions of the heart surface can project on top of
    each other. `explained_variance_ratio`/`discarded_variance_ratio` are
    reported precisely so this loss is quantified, not hidden -- see
    edgar_report.py's discussion section.
    """
    mean = points.mean(axis=0)
    centered = points - mean
    # SVD rather than a scipy PCA helper: no new dependency, and this is
    # exactly what PCA is under the hood for a mean-centered point cloud.
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    variance = s**2
    total_variance = variance.sum() if variance.sum() > 0 else 1.0
    ratios = variance / total_variance

    components = vt[:2]
    explained = ratios[:2]
    discarded = float(1.0 - explained.sum())

    projection = Projection2D(mean=mean, components=components, explained_variance_ratio=explained, discarded_variance_ratio=discarded)
    return projection.apply(points), projection
