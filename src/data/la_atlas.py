"""FiberNet-atlas transfer onto patient LA surfaces: guide Phase 2 Step 2.2.4
(orifice clipping + boundary labels), Step 2.3 (pacing landmark) and Phase 3
Option A (fibre transfer), all from one registration.

Registration (atlas -> patient, mm): centre + area scaling, best of 4 proper
PCA-axis rotations, similarity ICP (Umeyama), then coherent point drift
(pycpd DeformableRegistration) on subsampled points; the CPD displacement
field is evaluated at every atlas vertex.

Clipping ("atlas trim"): the FiberNet LA is open at its orifices, so patient
surface that lies > `tau` mm from the warped atlas *and* within `near` mm of a
warped atlas boundary loop is PV stub / mitral cap beyond the atlas cut; it is
removed, then the largest component kept. Each new boundary loop is labelled
by its nearest warped atlas loop: the largest atlas loop is `mv`, the others
`pv_1..` by decreasing size. Anatomical PV names (LSPV, ...) are NOT assigned:
the atlas file carries no orifice labels.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph  # noqa: F401  (makes sp.csgraph available)
from scipy.spatial import cKDTree

from src.solvers.aliev_panfilov_surface import SurfaceMesh, p1_gradients


# ------------------------------------------------------------------ topology

def boundary_loops(faces: np.ndarray) -> list[np.ndarray]:
    """Ordered vertex loops of the boundary edges (edges used by one face)."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    adj: dict = {}
    for a, b in uniq[counts == 1]:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    loops, seen = [], set()
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [v for v in adj[cur] if v != prev and v not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(np.array(loop))
    return loops


def loop_perimeter(points: np.ndarray, loop: np.ndarray) -> float:
    return float(np.linalg.norm(points[np.roll(loop, -1)] - points[loop], axis=1).sum())


def keep_largest_component(points: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Largest face-connected component; returns (points, faces, old_vertex_index)."""
    n = len(points)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = sp.csgraph.connected_components(A, directed=False)
    used = np.unique(faces)
    big = np.bincount(lab[used]).argmax()
    fmask = lab[faces[:, 0]] == big
    keep = np.unique(faces[fmask])
    remap = -np.ones(n, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    return points[keep], remap[faces[fmask]], keep


def face_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    nrm = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    return nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


def edge_graph(points: np.ndarray, faces: np.ndarray) -> sp.csr_matrix:
    e = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    w = np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1)
    n = len(points)
    return sp.csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))


def geodesic_from(points: np.ndarray, faces: np.ndarray, source: int, limit: float = np.inf) -> np.ndarray:
    return sp.csgraph.dijkstra(edge_graph(points, faces), indices=source, limit=limit)


# -------------------------------------------------------------- registration

def _umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.eye(3)
    E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt
    s = float((sig * np.diag(E)).sum() / (S ** 2).sum() * len(src))
    return s, R, mu_d - s * R @ mu_s


def register_atlas(atlas_pts, atlas_area, pat_pts, pat_area, n_src=800, n_dst=2000,
                   cpd_alpha=2.0, cpd_beta=15.0, cpd_iter=60, seed=0) -> dict:
    """Returns warped atlas points, the global linear map (for vectors) and
    surface-distance residuals before/after the deformable step."""
    from pycpd import DeformableRegistration

    rng = np.random.default_rng(seed)
    s0 = np.sqrt(pat_area / atlas_area)
    A0 = (atlas_pts - atlas_pts.mean(0)) * s0
    P0 = pat_pts - pat_pts.mean(0)
    _, Va = np.linalg.eigh(A0.T @ A0)
    _, Vp = np.linalg.eigh(P0.T @ P0)
    tree = cKDTree(pat_pts)
    best = None
    for signs in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
        R = Vp @ np.diag(signs) @ Va.T
        if np.linalg.det(R) < 0:
            R = Vp @ np.diag(np.array(signs) * [1, 1, -1]) @ Va.T
        X = A0 @ R.T + pat_pts.mean(0)
        for _ in range(30):  # similarity ICP
            d, j = tree.query(X)
            s, Ri, t = _umeyama(X, pat_pts[j])
            X = s * X @ Ri.T + t
        d, _ = tree.query(X)
        if best is None or d.mean() < best[0]:
            best = (float(d.mean()), X)
    rigid_err, X = best
    # Global linear part, recovered by least squares from the original atlas.
    Ah = np.c_[atlas_pts, np.ones(len(atlas_pts))]
    lin = np.linalg.lstsq(Ah, X, rcond=None)[0][:3].T

    isrc = rng.choice(len(X), min(n_src, len(X)), replace=False)
    idst = rng.choice(len(pat_pts), min(n_dst, len(pat_pts)), replace=False)
    reg = DeformableRegistration(X=pat_pts[idst], Y=X[isrc], alpha=cpd_alpha, beta=cpd_beta,
                                 max_iterations=cpd_iter, tolerance=1e-6)
    reg.register()
    # CPD displacement field v(y) = G(y, Y_sub) W at every atlas vertex (pycpd's
    # transform_point_cloud only handles the registered subsample in some versions).
    Ys = X[isrc]
    d2 = (X ** 2).sum(1)[:, None] + (Ys ** 2).sum(1)[None] - 2.0 * X @ Ys.T
    warped = X + np.exp(-d2 / (2.0 * cpd_beta ** 2)) @ reg.W
    d_after, _ = tree.query(warped)
    d_back, _ = cKDTree(warped).query(pat_pts)
    return {"warped": warped, "linear": lin, "rigid_mean_mm": rigid_err,
            "deformable_mean_mm": float(d_after.mean()), "patient_to_atlas_mean_mm": float(d_back.mean())}


# ------------------------------------------------------------------ transfer

def trim_orifices(pts, faces, warped_atlas, atlas_faces, radius_factor=1.5, radius_pad=3.0, depth=25.0) -> dict:
    """Plane-cut clipping at each warped atlas orifice: plane fitted to the
    warped loop (normal = least-variance axis, oriented away from the atlas
    centroid); patient vertices beyond the plane, within `depth` mm of it and
    within radius_factor * loop radius + radius_pad mm of its axis, are
    removed. (A plain distance-to-atlas trim left several loops per orifice.)"""
    a_loops = sorted(boundary_loops(atlas_faces), key=len, reverse=True)
    names = ["mv"] + [f"pv_{k}" for k in range(1, len(a_loops))]
    cents = np.array([warped_atlas[l].mean(0) for l in a_loops])
    centre = warped_atlas.mean(0)
    drop = np.zeros(len(pts), dtype=bool)
    for lp, c in zip(a_loops, cents):
        L = warped_atlas[lp] - c
        nrm = np.linalg.eigh(L.T @ L)[1][:, 0]
        nrm = nrm if (c - centre) @ nrm > 0 else -nrm
        r = np.linalg.norm(L, axis=1).mean()
        h = (pts - c) @ nrm
        radial = np.linalg.norm((pts - c) - h[:, None] * nrm, axis=1)
        m = (h > 0) & (h < depth) & (radial < radius_factor * r + radius_pad)
        if m.any():  # only the largest connected piece (the stub/cap), not wall grazed by the cylinder
            sub = faces[m[faces].all(1)]
            n = len(pts)
            e = np.concatenate([sub[:, [0, 1]], sub[:, [1, 2]], sub[:, [2, 0]]])
            _, lab = sp.csgraph.connected_components(
                sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
            if len(sub):
                big = np.bincount(lab[np.unique(sub)]).argmax()
                m &= lab == big
        drop |= m
    fkeep = ~drop[faces].any(1)
    p2, f2, old = keep_largest_component(pts, faces[fkeep])
    loops = boundary_loops(f2)
    boundary_id = np.zeros(len(p2), dtype=np.int32)
    labels = []
    for lp in loops:
        k = int(np.linalg.norm(cents - p2[lp].mean(0), axis=1).argmin())
        boundary_id[lp] = k + 1
        labels.append({"label": names[k], "n_vertices": int(len(lp)), "perimeter_mm": loop_perimeter(p2, lp)})
    return {"points": p2, "faces": f2, "old_index": old, "boundary_id": boundary_id, "loops": labels,
            "atlas_loop_names": names, "n_removed_vertices": int(drop.sum())}


def transfer_fibres(pts, faces, warped_atlas, atlas_faces, atlas_fibres, linear) -> np.ndarray:
    """Nearest warped-atlas triangle per patient triangle; fibre mapped by the
    global linear map, projected onto the patient tangent plane, normalised."""
    c_pat = pts[faces].mean(1)
    _, j = cKDTree(warped_atlas[atlas_faces].mean(1)).query(c_pat)
    f = atlas_fibres[j] @ linear.T
    n = face_normals(pts, faces)
    f = f - (f * n).sum(1, keepdims=True) * n
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def transfer_tensors(pts, faces, warped_atlas, atlas_faces, atlas_tensors, linear) -> tuple[np.ndarray, np.ndarray]:
    """Full in-surface tensor transfer: nearest warped-atlas triangle, rotated
    by the rotation part of the global linear map (polar decomposition) and
    projected onto the patient tangent plane, D_p = P R D_a R^T P. Returns
    (tensors, fibres) with fibres = principal eigenvector of D_p. With an
    identity map on the atlas itself this reproduces the atlas tensors."""
    _, j = cKDTree(warped_atlas[atlas_faces].mean(1)).query(pts[faces].mean(1))
    U, _, Vt = np.linalg.svd(linear)
    R = U @ Vt
    n = face_normals(pts, faces)
    P = np.eye(3)[None] - np.einsum("ti,tj->tij", n, n)
    D = P @ (R @ atlas_tensors[j] @ R.T) @ P
    return D, np.linalg.eigh(D)[1][:, :, -1]


def transfer_cell_labels(pts, faces, warped_atlas, atlas_faces, labels) -> np.ndarray:
    _, j = cKDTree(warped_atlas[atlas_faces].mean(1)).query(pts[faces].mean(1))
    return labels[j]


def tensors_from_fibres(pts, faces, fibres, sigma_l=1.0, sigma_t=0.25) -> np.ndarray:
    """D = sl f f^T + st (I - f f^T - n n^T): FiberNet's 4:1 in-surface ratio."""
    n = face_normals(pts, faces)
    ff = np.einsum("ti,tj->tij", fibres, fibres)
    nn = np.einsum("ti,tj->tij", n, n)
    return sigma_l * ff + sigma_t * (np.eye(3)[None] - ff - nn)


def tensors_inverse_in_surface(points: np.ndarray, faces: np.ndarray, diff_tensors: np.ndarray,
                               ratio_cap: float = 4.0) -> np.ndarray:
    """Reading B of FiberNet's `diff_tensors` (manuscript Section 2.5).

    The dataset tensors are read as inverse (metric) tensors: project to the
    triangle plane, invert the two in-plane eigenvalues, scale by one global
    factor so the median fast-axis conductivity is 1, and cap the in-plane
    anisotropy ratio at `ratio_cap` (so near-zero entries, e.g. in scar, do not
    become near-infinite conductivities). Reproduces the dataset activation
    map with r = 0.995 (scripts/diagnose_fibernet_tensors.py).
    """
    n = face_normals(points, faces)
    P = np.eye(3)[None] - np.einsum("ti,tj->tij", n, n)
    w, V = np.linalg.eigh(P @ diff_tensors @ P)     # ascending: [~0 normal, lam2, lam1]
    g = np.minimum(np.median(w[:, 1]) / w[:, 1:], ratio_cap)
    return np.einsum("tik,tk,tjk->tij", V[:, :, 1:], g, V[:, :, 1:])


def cv_ratio(mesh: SurfaceMesh, act: np.ndarray, fibres: np.ndarray, exclude_nodes: np.ndarray,
             along=0.95, across=0.30) -> dict:
    """Median CV of triangles propagating along vs across fibres, from P1
    activation-time gradients (CV = 1/|grad T|, direction = grad T)."""
    G, _ = p1_gradients(mesh.points, mesh.faces)
    a = act[mesh.faces]
    ok = np.isfinite(a).all(1) & ~exclude_nodes[mesh.faces].any(1)
    g = np.einsum("tix,ti->tx", G, np.nan_to_num(a))
    gn = np.linalg.norm(g, axis=1)
    ok &= gn > 0
    c = np.abs((g / np.where(gn > 0, gn, 1)[:, None] * fibres).sum(1))
    cv = 1.0 / np.where(gn > 0, gn, np.inf)
    al, ac = ok & (c >= along), ok & (c <= across)
    out = {"n_along": int(al.sum()), "n_across": int(ac.sum())}
    if al.sum() >= 20 and ac.sum() >= 20:
        out.update(cv_along=float(np.median(cv[al])), cv_across=float(np.median(cv[ac])))
        out["ratio"] = out["cv_along"] / out["cv_across"]
    return out
