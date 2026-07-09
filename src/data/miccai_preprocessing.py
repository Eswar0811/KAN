"""MICCAI Left Atrium (LA) geometry normalization.

Every step here is individually optional/gated and logs what it did (or
chose not to do) to a `PreprocessingReport` -- the task's constraint is
"never alter topology unless necessary", so silently mutating a mesh with no
audit trail would violate that even if the mutation itself were harmless.
Nothing here modifies `src/data/ecgi_geometry.py`; it only calls its
already-generic helpers (`build_adjacency`, `triangle_areas`) plus new
LA-specific logic (duplicate-node dedup, orientation, mm normalization,
optional smoothing/remeshing) EDGAR never needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.data.ecgi_geometry import MeshData, build_adjacency, triangle_areas

# Coordinate-system label (from miccai_loader.guess_coordinate_system) -> multiplier to millimeters.
_UNIT_SCALE_TO_MM = {
    "millimeters": 1.0,
    "centimeters or normalized units (ambiguous)": 10.0,  # best-effort default: assume cm, not normalized
    "meters (SI)": 1000.0,
}


@dataclass
class PreprocessingReport:
    n_points_before: int = 0
    n_points_after: int = 0
    n_duplicate_nodes_removed: int = 0
    n_degenerate_faces_removed: int = 0
    topology: dict = field(default_factory=dict)
    orientation_flipped: bool = False
    unit_scale_applied: float = 1.0
    unit_scale_source: str = ""
    smoothing_iterations_applied: int = 0
    remeshing_applied: bool = False
    remeshing_detail: str = ""
    log: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_points_before": self.n_points_before, "n_points_after": self.n_points_after,
            "n_duplicate_nodes_removed": self.n_duplicate_nodes_removed,
            "n_degenerate_faces_removed": self.n_degenerate_faces_removed,
            "topology": self.topology, "orientation_flipped": self.orientation_flipped,
            "unit_scale_applied": self.unit_scale_applied, "unit_scale_source": self.unit_scale_source,
            "smoothing_iterations_applied": self.smoothing_iterations_applied,
            "remeshing_applied": self.remeshing_applied, "remeshing_detail": self.remeshing_detail,
            "log": self.log,
        }


# ---------------------------------------------------------------------------
# Duplicate-node removal
# ---------------------------------------------------------------------------

def remove_duplicate_nodes(mesh: MeshData, tol: float = 1e-6) -> tuple[MeshData, int, int]:
    """Merges points that coincide within `tol` and remaps faces onto the
    deduplicated index set. Faces that become degenerate (two or more
    vertices merged into one) are dropped. Returns (new_mesh,
    n_duplicates_removed, n_degenerate_faces_removed).
    """
    if mesh.n_points == 0:
        return mesh, 0, 0

    rounded = np.round(mesh.points / tol) * tol
    unique_points, inverse = np.unique(rounded, axis=0, return_inverse=True)
    n_removed = mesh.n_points - unique_points.shape[0]

    if mesh.n_faces == 0:
        new_mesh = MeshData(
            points=unique_points, faces=mesh.faces, point_data={}, cell_data=mesh.cell_data,
            source_path=mesh.source_path, other_cells=mesh.other_cells, channels=mesh.channels,
        )
        return new_mesh, n_removed, 0

    remapped_faces = inverse[mesh.faces]
    degenerate = (remapped_faces[:, 0] == remapped_faces[:, 1]) | (remapped_faces[:, 1] == remapped_faces[:, 2]) | (remapped_faces[:, 0] == remapped_faces[:, 2])
    kept_faces = remapped_faces[~degenerate]

    new_point_data = {}
    for k, v in mesh.point_data.items():
        v = np.asarray(v)
        agg = np.zeros((unique_points.shape[0],) + v.shape[1:], dtype=float)
        counts = np.zeros(unique_points.shape[0])
        np.add.at(agg, inverse, v)
        np.add.at(counts, inverse, 1)
        new_point_data[k] = agg / np.maximum(counts, 1).reshape(-1, *([1] * (v.ndim - 1)))

    new_mesh = MeshData(
        points=unique_points, faces=kept_faces.astype(np.int64), point_data=new_point_data,
        cell_data={}, source_path=mesh.source_path, other_cells=mesh.other_cells, channels=mesh.channels,
    )
    return new_mesh, int(n_removed), int(degenerate.sum())


# ---------------------------------------------------------------------------
# Topology validation (read-only report; never mutates the mesh by itself)
# ---------------------------------------------------------------------------

def validate_topology(mesh: MeshData) -> dict:
    """Euler-characteristic and edge-manifoldness check. `is_manifold` is
    True only if every edge is shared by exactly 1 (boundary) or 2
    (interior) triangles -- a non-manifold edge (shared by 3+ triangles)
    indicates a genuinely malformed mesh, which downstream code should be
    told about rather than silently processing as if it were fine.
    """
    if mesh.n_faces == 0:
        return {"n_vertices": mesh.n_points, "n_faces": 0, "is_manifold": None, "is_closed": None, "euler_characteristic": None, "n_boundary_edges": None, "n_non_manifold_edges": None}

    edges = np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]], axis=0)
    sorted_edges = np.sort(edges, axis=1)
    _, counts = np.unique(sorted_edges, axis=0, return_counts=True)
    n_edges_unique = len(counts)
    n_boundary = int((counts == 1).sum())
    n_non_manifold = int((counts > 2).sum())

    euler = mesh.n_points - n_edges_unique + mesh.n_faces
    return {
        "n_vertices": mesh.n_points, "n_faces": mesh.n_faces, "n_unique_edges": n_edges_unique,
        "n_boundary_edges": n_boundary, "n_non_manifold_edges": n_non_manifold,
        "is_manifold": n_non_manifold == 0, "is_closed": n_boundary == 0,
        "euler_characteristic": int(euler),
    }


# ---------------------------------------------------------------------------
# Orientation correction
# ---------------------------------------------------------------------------

def _signed_volume(points: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


def correct_orientation(mesh: MeshData) -> tuple[MeshData, bool]:
    """Flips triangle winding uniformly if the mesh's signed volume (via the
    divergence-theorem formula) is negative, so a closed LA shell ends up
    with consistently outward-pointing normals. No-op (topology-preserving,
    only winding order changes) for an open/non-closed surface, where "signed
    volume" isn't a meaningful orientation signal -- flipping is skipped and
    logged rather than guessed at.
    """
    if mesh.n_faces == 0:
        return mesh, False
    topology = validate_topology(mesh)
    if not topology.get("is_closed"):
        return mesh, False

    volume = _signed_volume(mesh.points, mesh.faces)
    if volume >= 0:
        return mesh, False

    flipped_faces = mesh.faces.copy()
    flipped_faces[:, [1, 2]] = flipped_faces[:, [2, 1]]
    new_mesh = MeshData(
        points=mesh.points, faces=flipped_faces, point_data=mesh.point_data, cell_data=mesh.cell_data,
        source_path=mesh.source_path, other_cells=mesh.other_cells, channels=mesh.channels,
    )
    return new_mesh, True


# ---------------------------------------------------------------------------
# Unit normalization to millimeters
# ---------------------------------------------------------------------------

def normalize_to_millimeters(mesh: MeshData, coordinate_system: Optional[str], force_scale: Optional[float] = None) -> tuple[MeshData, float, str]:
    """Rescales points by the multiplier implied by the detected coordinate
    system (see `miccai_loader.guess_coordinate_system`) so downstream
    geometry statistics are reported in millimeters. `force_scale` overrides
    the heuristic when the caller knows the true unit (e.g. from dataset
    documentation) -- always prefer that over the guess when available.
    """
    if force_scale is not None:
        scale, source = float(force_scale), "user-provided override"
    elif coordinate_system in _UNIT_SCALE_TO_MM:
        scale, source = _UNIT_SCALE_TO_MM[coordinate_system], f"heuristic guess ({coordinate_system})"
    else:
        scale, source = 1.0, "no coordinate-system guess available -- assumed already millimeters (scale=1.0)"

    if scale == 1.0:
        return mesh, scale, source

    new_mesh = MeshData(
        points=mesh.points * scale, faces=mesh.faces, point_data=mesh.point_data, cell_data=mesh.cell_data,
        source_path=mesh.source_path, other_cells=mesh.other_cells, channels=mesh.channels,
    )
    return new_mesh, scale, source


# ---------------------------------------------------------------------------
# Optional smoothing (off by default)
# ---------------------------------------------------------------------------

def laplacian_smooth(mesh: MeshData, n_iterations: int = 0, lambda_factor: float = 0.5) -> MeshData:
    """Uniform-weight Laplacian smoothing: each vertex moves toward its
    1-ring neighborhood average by `lambda_factor` per iteration, using
    `ecgi_geometry.build_adjacency` unmodified. `n_iterations=0` (the
    default) is a strict no-op -- smoothing never runs unless explicitly
    requested via config, per "never alter topology unless necessary"
    (smoothing doesn't change topology, but it does change geometry, so it
    stays opt-in regardless).
    """
    if n_iterations <= 0 or mesh.n_faces == 0:
        return mesh

    adjacency = build_adjacency(mesh)
    degree = np.asarray(adjacency.sum(axis=1)).flatten()
    degree = np.where(degree > 0, degree, 1.0)

    points = mesh.points.copy()
    for _ in range(n_iterations):
        neighbor_sum = adjacency @ points
        neighbor_mean = neighbor_sum / degree[:, None]
        points = points + lambda_factor * (neighbor_mean - points)

    return MeshData(
        points=points, faces=mesh.faces, point_data=mesh.point_data, cell_data=mesh.cell_data,
        source_path=mesh.source_path, other_cells=mesh.other_cells, channels=mesh.channels,
    )


# ---------------------------------------------------------------------------
# Optional remeshing (off by default) -- uniform voxel-grid decimation
# ---------------------------------------------------------------------------

def voxel_cluster_decimate(mesh: MeshData, target_fraction: Optional[float] = None) -> tuple[MeshData, str]:
    """Lightweight optional decimation: buckets vertices into a uniform 3D
    grid sized so the grid has roughly `target_fraction * n_points` cells,
    replaces every occupied cell's vertices with their centroid, and remaps
    faces accordingly (dropping any that become degenerate). This changes
    topology, so it is strictly opt-in (`target_fraction=None`, the default,
    is a no-op) and always logged -- exactly the "never alter topology
    unless necessary" boundary the duplicate-node/orientation steps also
    respect.
    """
    if target_fraction is None or mesh.n_faces == 0:
        return mesh, "not applied (target_fraction is None)"
    target_fraction = float(np.clip(target_fraction, 0.01, 1.0))

    extent = mesh.points.max(axis=0) - mesh.points.min(axis=0)
    extent = np.where(extent > 1e-12, extent, 1.0)
    n_cells_per_axis = max(2, int(round((mesh.n_points * target_fraction) ** (1.0 / 3.0))))
    cell_size = extent / n_cells_per_axis

    grid_idx = np.floor((mesh.points - mesh.points.min(axis=0)) / cell_size).astype(np.int64)
    grid_idx = np.clip(grid_idx, 0, n_cells_per_axis - 1)
    _, inverse, counts = np.unique(grid_idx, axis=0, return_inverse=True, return_counts=True)

    n_clusters = counts.shape[0]
    centroids = np.zeros((n_clusters, 3))
    np.add.at(centroids, inverse, mesh.points)
    centroids /= counts[:, None]

    remapped_faces = inverse[mesh.faces]
    degenerate = (remapped_faces[:, 0] == remapped_faces[:, 1]) | (remapped_faces[:, 1] == remapped_faces[:, 2]) | (remapped_faces[:, 0] == remapped_faces[:, 2])
    kept_faces = remapped_faces[~degenerate].astype(np.int64)

    new_mesh = MeshData(points=centroids, faces=kept_faces, source_path=mesh.source_path)
    detail = f"voxel-cluster decimation: {mesh.n_points} -> {n_clusters} points, {mesh.n_faces} -> {kept_faces.shape[0]} faces (target_fraction={target_fraction})"
    return new_mesh, detail


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def preprocess_la_mesh(
    mesh: MeshData, coordinate_system: Optional[str] = None, dedup_tolerance: float = 1e-6,
    smoothing_iterations: int = 0, smoothing_lambda: float = 0.5,
    remesh_target_fraction: Optional[float] = None, force_unit_scale: Optional[float] = None,
) -> tuple[MeshData, PreprocessingReport]:
    """Runs the full, individually-gated normalization pipeline and returns
    the processed mesh plus an audit-trail report. Order: dedup -> topology
    validation -> orientation -> unit normalization -> optional smoothing ->
    optional remeshing (remeshing last, since it is the only step allowed to
    change point count *and* invalidate the just-computed topology report).
    """
    report = PreprocessingReport(n_points_before=mesh.n_points)

    mesh, n_dup, n_degen = remove_duplicate_nodes(mesh, tol=dedup_tolerance)
    report.n_duplicate_nodes_removed = n_dup
    report.n_degenerate_faces_removed = n_degen
    if n_dup or n_degen:
        report.log.append(f"Removed {n_dup} duplicate node(s) and {n_degen} resulting degenerate face(s).")
    else:
        report.log.append("No duplicate nodes found -- topology left untouched.")

    topology = validate_topology(mesh)
    report.topology = topology
    if topology.get("is_manifold") is False:
        report.log.append(f"WARNING: mesh is non-manifold ({topology['n_non_manifold_edges']} edge(s) shared by 3+ triangles) -- downstream geometry results may be unreliable.")
    if topology.get("is_closed") is False:
        report.log.append(f"Mesh is open (has {topology.get('n_boundary_edges')} boundary edge(s)) -- orientation correction and any volume-based statistic are skipped/undefined.")

    mesh, flipped = correct_orientation(mesh)
    report.orientation_flipped = flipped
    report.log.append("Flipped triangle winding to make normals consistently outward-facing." if flipped else "Orientation already consistent (or mesh is open -- see topology note) -- no flip applied.")

    mesh, scale, source = normalize_to_millimeters(mesh, coordinate_system, force_scale=force_unit_scale)
    report.unit_scale_applied = scale
    report.unit_scale_source = source
    report.log.append(f"Unit normalization: scale factor {scale}x applied ({source}).")

    if smoothing_iterations > 0:
        mesh = laplacian_smooth(mesh, n_iterations=smoothing_iterations, lambda_factor=smoothing_lambda)
        report.smoothing_iterations_applied = smoothing_iterations
        report.log.append(f"Applied {smoothing_iterations} iteration(s) of Laplacian smoothing (lambda={smoothing_lambda}).")
    else:
        report.log.append("Smoothing not requested -- mesh geometry left exactly as loaded (after dedup/orientation/scale).")

    if remesh_target_fraction is not None:
        mesh, detail = voxel_cluster_decimate(mesh, target_fraction=remesh_target_fraction)
        report.remeshing_applied = True
        report.remeshing_detail = detail
        report.log.append(f"Remeshing applied: {detail}")
    else:
        report.remeshing_detail = "not applied (remesh_target_fraction is None)"
        report.log.append("Remeshing not requested -- topology preserved exactly (only dedup/orientation/scale/smoothing may have run).")

    report.n_points_after = mesh.n_points
    return mesh, report
