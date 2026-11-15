"""Phase 7 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md, Step 7.2(1)): unipolar
pseudo-electrograms in an infinite homogeneous medium,
    phi(x_e, t) = - int (D grad V) . grad_x (1/|x - x_e|) dOmega,
on the P1 surface mesh. phi is linear in the nodal V, so each electrode gets
a precomputed lead-field row L_e (phi = V @ L_e): per triangle, area x
(D grad V) . (c - x_e)/|c - x_e|^3 at the centroid c.
"""
from __future__ import annotations

import numpy as np

from src.solvers.aliev_panfilov_surface import SurfaceMesh, p1_gradients


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    vn = np.zeros_like(points)
    for c in range(3):
        np.add.at(vn, faces[:, c], fn)
    return vn / np.linalg.norm(vn, axis=1, keepdims=True)


def lead_fields(mesh: SurfaceMesh, scale_per_tri: np.ndarray, electrodes: np.ndarray) -> np.ndarray:
    """(n_electrodes, n_nodes) matrix L with phi(t) = L @ V(t)."""
    G, A = p1_gradients(mesh.points, mesh.faces)
    D = mesh.tensors * scale_per_tri[:, None, None]
    c = mesh.points[mesh.faces].mean(1)
    L = np.zeros((len(electrodes), len(mesh.points)))
    for e, xe in enumerate(electrodes):
        d = c - xe
        v = d / np.linalg.norm(d, axis=1, keepdims=True) ** 3
        w = A[:, None] * np.einsum("txy,ty->tx", D, v)        # area * D (c - x_e)/r^3
        contrib = np.einsum("tkx,tx->tk", G, w)                 # per triangle-vertex weight
        np.add.at(L[e], mesh.faces.ravel(), contrib.ravel())
    return L


def probe_score(egm_twin: np.ndarray, egm_obs: np.ndarray) -> np.ndarray:
    """Per-probe 1 - Pearson r between twin-predicted and observed electrograms
    (rows = probes, columns = time)."""
    a = egm_twin - egm_twin.mean(1, keepdims=True)
    b = egm_obs - egm_obs.mean(1, keepdims=True)
    r = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-30)
    return 1.0 - r


def probe_scores(egm_twin: np.ndarray, egm_obs: np.ndarray) -> dict:
    """Per-probe scores, rows = probes:
      shape     = 1 - Pearson r (amplitude-blind; the la_sim prototype metric),
      amplitude = |ln(peak-to-peak twin / peak-to-peak observed)| (voltage
                  mapping: scar shows as low electrogram amplitude),
      rel_error = ||twin - obs|| / ||obs||."""
    ptp = lambda x: x.max(1) - x.min(1) + 1e-30  # noqa: E731
    return {"shape": probe_score(egm_twin, egm_obs),
            "amplitude": np.abs(np.log(ptp(egm_twin) / ptp(egm_obs))),
            "rel_error": np.linalg.norm(egm_twin - egm_obs, axis=1) / (np.linalg.norm(egm_obs, axis=1) + 1e-30)}
