"""Fix 9. Clinical electroanatomical maps (Zenodo 10726677, CC BY 4.0): how noisy are real activation times, and what does
the block-versus-slow signal look like on a real anatomy with the patient's own low-voltage area as the scar?
Array names are not documented, so they are detected and printed. Check the printed names before using any number."""
import re, subprocess, zipfile
import meshio
from rev.core import *

ROOT = Path(os.environ.get("REV_EAM", "/kaggle/tmp/eam")); ROOT.mkdir(parents=True, exist_ok=True); zp = ROOT / "data.zip"
if not list(ROOT.rglob("*.vtk")):
    if not zp.exists():
        subprocess.run(["wget", "-q", "-O", str(zp), "https://zenodo.org/records/10726677/files/data.zip?download=1"], check=True)
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            if n.lower().endswith(".vtk") and "lat" in Path(n).name.lower(): z.extract(n, ROOT)
files = sorted(f for f in ROOT.rglob("*.vtk") if "lat" in f.name.lower()); print(len(files), "maps with activation times")


def pick(d, pat):
    k = [n for n in d if re.search(pat, n, re.I)]
    return (k[0], np.asarray(d[k[0]], float).ravel()) if k else (None, None)


def to_nodes(x, F, n):                                            # cell data to nodes, ignoring missing values
    ok = np.isfinite(x); w = np.bincount(F[ok].ravel(), minlength=n); s = np.bincount(F[ok].ravel(), np.repeat(x[ok], 3), n)
    return np.where(w > 0, s / np.maximum(w, 1), np.nan)


rows = []
for f in files:
    m = meshio.read(f)
    if "triangle" not in m.cells_dict: print(f.name, "no triangles, skipped"); continue
    P, F = m.points.astype(float), m.cells_dict["triangle"].astype(np.int64); n = len(P)
    bi = [i for i, c in enumerate(m.cells) if c.type == "triangle"][0]; cd = {k: v[bi] for k, v in m.cell_data.items()}
    print("\n", f.name, "nodes", n, "| node arrays", {k: np.shape(v) for k, v in m.point_data.items()}, "| cell arrays", {k: np.shape(v) for k, v in cd.items()})
    ext = np.ptp(P, 0).max(); P = P / 1000 if ext > 2000 else P; print("  extent", np.ptp(P, 0).round(0), "mm")
    got = {}
    for q, pat in (("lat", r"^lat|_lat|lat$|activation"), ("volt", r"^bi|volt|bip")):
        k, v = pick(m.point_data, pat)
        if k is None:
            k, v = pick(cd, pat); v = to_nodes(v, F, n) if k else None
        got[q] = v; print(f"  {q}: array '{k}'", "" if v is None else f"range {np.nanmin(v):.3g} to {np.nanmax(v):.3g}, missing {np.mean(~np.isfinite(v)):.2f}")
    lat, volt = got["lat"], got["volt"]
    if lat is None: continue
    if np.nanmax(lat) - np.nanmin(lat) < 2: lat = lat * 1000; print("  LAT looked like seconds, converted to ms")
    # (a) noise: scatter about a local plane (radius 5 mm). Exported maps are interpolated, so this is a LOWER bound.
    good = np.flatnonzero(np.isfinite(lat)); t = cKDTree(P[good]); rng = np.random.default_rng(0); res, slope = [], []
    for i in rng.choice(good, min(1500, len(good)), replace=False):
        k = good[t.query_ball_point(P[i], 5.)]
        if len(k) < 12: continue
        X = P[k] - P[k].mean(0); U = np.linalg.svd(X, full_matrices=False)[2][:2]; Z = np.c_[np.ones(len(k)), X @ U.T]
        c, *_ = np.linalg.lstsq(Z, lat[k], rcond=None); res.append((lat[k] - Z @ c).std(ddof=3)); slope.append(np.hypot(*c[1:]))
    row = dict(map=f.name, nodes=n, lat_span_ms=float(np.nanpercentile(lat, 99) - np.nanpercentile(lat, 1)), local_scatter_ms_median=float(np.median(res)),
               local_scatter_ms_p90=float(np.percentile(res, 90)), slowness_ms_per_mm_median=float(np.median(slope)))
    # (b) block against slow conduction with the largest low-voltage patch as the scar
    if volt is not None:
        for thr in (.1, .3, .5):
            low = (np.nan_to_num(volt, nan=9e9)[F] < thr).all(1); lf = np.flatnonzero(low)
            if not len(lf): continue
            G = sp.csr_matrix((np.ones(6 * len(lf)), (np.r_[F[lf][:, [0, 1, 2]].T.ravel(), F[lf][:, [1, 2, 0]].T.ravel()], np.r_[F[lf][:, [1, 2, 0]].T.ravel(), F[lf][:, [0, 1, 2]].T.ravel()])), (n, n))
            lab = sp.csgraph.connected_components(G)[1][F[lf][:, 0]]; ar = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1) / 2
            comp = np.bincount(lab, ar[lf]); j = int(comp.argmax())
            if comp[j] >= 100: break
        else: j = None
        if j is not None:
            scar = np.zeros(len(F), bool); scar[lf[lab == j]] = True; sn = scar_nodes_of(F, scar, n); far = ~sn & (cKDTree(P[sn]).query(P)[0] >= 5)
            fk = [k for k, v in cd.items() if re.search("fib", k, re.I) and np.shape(v)[-1] == 3]
            fib = np.asarray(cd[fk[0]], float) if fk else None
            nh = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); nh /= np.linalg.norm(nh, axis=1)[:, None]; T = np.eye(3) - nh[:, :, None] * nh[:, None]
            if fib is not None:
                a = np.einsum("tij,tj->ti", T, fib); a /= np.linalg.norm(a, axis=1)[:, None] + 1e-12; Dt = .25 * T + .75 * a[:, :, None] * a[:, None]
            else: Dt = .5 * T; print("  no fibre array found, isotropic conductivity used")
            bs = [D_STAR, .05, .1, .2, .4, .7, 1.0]; pace = P[good[np.argsort(lat[good])[:20]]].mean(0); pace = P[np.argmin(np.linalg.norm(P - pace, axis=1))]
            r = simulate(Ops(P / SCALE, F, Dt, [np.where(scar, b, 1.) for b in bs]), AP(), np.linalg.norm(P - pace, axis=1) <= 5, float(os.environ.get("REV_T9", 60)), .004, log=f.stem)["act"]
            conn = np.isfinite(r[:, -1]); tot = r[conn, -1].max(); q = far & conn
            row.update(scar_threshold_mV=thr, scar_area_mm2=float(comp[j]), scar_nodes=int(sn.sum()), blocked_nodes=int((sn & ~np.isfinite(r[:, 0])).sum()),
                       healthy_total_ms=tot * MS, remote_ms={b: rms_pct(r[:, i], r[:, 0], q, tot) * tot * MS / 100 for i, b in enumerate(bs) if i})
    rows.append(row); print(js(row), flush=True)
save("fix9_clinical_maps", rows)
