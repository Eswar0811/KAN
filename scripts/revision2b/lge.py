"""Scar from late gadolinium enhancement (LGE) on the patient atria built by patients.py.
A node is enhanced when the brightest intensity within 3 mm either side of the surface exceeds the blood-pool mean plus k SD
(blood pool = label voxels eroded by 3 voxels). A triangle is scar when at least two of its nodes are enhanced.
This is a simple threshold, not a validated scar quantification; it is treated as fully blocked in the 'true' run."""
from rev.core import *
import h5py
from scipy import ndimage
from scipy.sparse.csgraph import connected_components

SP = 0.625                                                                  # mm per voxel (challenge documentation)
KS = [float(x) for x in os.environ.get("REV_K", "2").split(",")]
FAM = [0.05, 0.1, 0.2, 0.4, 0.7]


def patients():
    return sorted((REPO / "data/processed/patients").glob("*.npz"))[: (2 if QUICK else 10)]


def load_case(path):
    d = np.load(path)
    pts, faces, D = d["points_mm"], d["faces"].astype(np.int64), d["tensors"]
    stim = np.linalg.norm(pts - pts[int(d["pace"])], axis=1) <= 5.0
    return str(d["case"]), pts, faces, D, stim


def scars(case, pts, faces):
    """{k: dict(tri, share_of_wall, largest_patch_mm2, ...)}; raises if the mesh does not sit on the labelled atrium."""
    with h5py.File(REPO / "data/la2018" / case / "mri_norm2.h5", "r") as f:
        img, lab = f["image"][:].astype(float), f["label"][:] > 0
    sdist = np.where(lab, -ndimage.distance_transform_edt(lab), ndimage.distance_transform_edt(~lab))      # voxels
    med = float(np.median(np.abs(ndimage.map_coordinates(sdist, (pts / SP).T, order=1, mode="nearest"))))
    assert med < 1.5, f"mesh and image are not aligned (median distance to the labelled surface {med:.2f} voxels)"
    nrm = vertex_normals(pts, faces)
    ts = np.arange(-3.0, 3.01, 0.75)
    vmax = np.max([ndimage.map_coordinates(img, ((pts + t * nrm) / SP).T, order=1, mode="nearest") for t in ts], axis=0)
    bp = img[ndimage.binary_erosion(lab, iterations=3)]
    bp = bp if bp.size >= 200 else img[lab]
    mu, sd = float(bp.mean()), float(bp.std())
    area = 0.5 * np.linalg.norm(np.cross(pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]]), axis=1)
    out = {}
    for k in KS:
        node = vmax > mu + k * sd
        tri = node[faces].sum(1) >= 2
        largest = 0.0
        if tri.any():
            e = np.concatenate([faces[tri][:, [0, 1]], faces[tri][:, [1, 2]], faces[tri][:, [0, 2]]])
            g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(pts),) * 2)
            _, comp = connected_components(g, directed=False)
            largest = float(np.bincount(comp[faces[tri][:, 0]], weights=area[tri]).max())
        out[k] = dict(tri=tri, threshold=mu + k * sd, blood_pool_mean=mu, blood_pool_sd=sd, align_median_voxels=med,
                      scar_share_of_wall=float(area[tri].sum() / area.sum()), largest_patch_mm2=largest,
                      scar_area_mm2=float(area[tri].sum()))
    return out


def far_mask(pts, sn):
    return ~sn & (cKDTree(pts[sn]).query(pts)[0] >= 5.0)
