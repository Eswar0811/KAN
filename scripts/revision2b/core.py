"""Shared engine for the revision runs: batched monodomain solver on a triangle surface (CPU or GPU)."""
import json, os, sys, time
from pathlib import Path
import numpy as np, scipy.sparse as sp, torch
from scipy.spatial import cKDTree

REPO = Path(os.environ.get("KAN_REPO", "/kaggle/working/KAN"))
OUT = Path(os.environ.get("REV_OUT", "/kaggle/working/rev_out")); OUT.mkdir(parents=True, exist_ok=True)
QUICK = os.environ.get("REV_QUICK", "0") == "1"
DEV = os.environ.get("REV_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
sys.path.insert(0, str(REPO))
from src.data.la_atlas import tensors_inverse_in_surface          # noqa: E402
from src.solvers.aliev_panfilov_surface import SurfaceMesh, assemble, grid_surface  # noqa: E402

SCALE, D_STAR, MS = 5.0, 2.5e-4, 12.9          # mm per unit, blocked-scar factor, ms per time unit
FD = torch.float32 if os.environ.get("REV_DTYPE", "64") == "32" else torch.float64   # T4: use 32
TINY = 1e-3 if FD == torch.float32 else 1e-7


def js(obj, **k):
    return json.dumps(obj, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x), **k)


def save(name, obj):
    f = OUT / f"{name}{'_quick' if QUICK else ''}.json"
    f.write_text(js(obj, indent=1))
    print("wrote", f, flush=True)


def load_la():
    """FiberNet atrium: points (mm), faces, healthy tensors (fast axis = 1), scar triangles, pacing point (mm)."""
    import meshio
    m = meshio.read(REPO / "data/la_fibernet/LA_model.vtk")
    P, F = m.points.astype(float), m.cells_dict["triangle"].astype(np.int64)
    D = tensors_inverse_in_surface(P, F, m.cell_data["diff_tensors"][0].astype(float))
    at = m.point_data["activation_times"].astype(float).ravel()
    return P, F, D, m.cell_data["scar"][0].ravel().astype(bool), P[int(np.argmin(at))]


def subdivide(P, F, *tri_data):
    """Split every triangle into four. Old nodes keep their index, so fields compare node by node."""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    u, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.ravel()
    nt = len(F); ab, bc, ca = (inv[i * nt:(i + 1) * nt] + len(P) for i in range(3))
    a, b, c = F.T
    F2 = np.concatenate([np.c_[a, ab, ca], np.c_[b, bc, ab], np.c_[c, ca, bc], np.c_[ab, bc, ca]])
    return (np.vstack([P, P[u].mean(1)]), F2) + tuple(np.concatenate([d] * 4) for d in tri_data)


def scar_nodes_of(F, tri, n):
    s = np.zeros(n, bool); s[np.unique(F[tri])] = True
    return s


class Ops:
    """Stiffness for B conductivity maps at once, stored as (node, neighbour, map)."""
    def __init__(self, P, F, D, scales, device=DEV):
        self.P, self.F, self.D, self.S = P, F, D, np.atleast_2d(np.asarray(scales, float))   # S: (B, nt)
        self.n, self.B, self.dev = len(P), len(self.S), device
        mesh = SurfaceMesh(P, F, D)
        mats = []
        for s in self.S:
            K, _, ML = assemble(mesh, s); K.sum_duplicates(); K.sort_indices(); mats.append(K)
        K0 = mats[0]; deg = np.diff(K0.indptr); w = deg.max()
        col = np.zeros((self.n, w), np.int64); mask = np.arange(w)[None] < deg[:, None]; col[mask] = K0.indices
        val = np.zeros((self.n, w, self.B))
        for j, K in enumerate(mats):
            assert np.array_equal(K.indices, K0.indices)
            v = np.zeros((self.n, w)); v[mask] = K.data; val[:, :, j] = v / ML[:, None]
        self.dt_bound = 2.0 / np.abs(val).sum(1).max()          # Gershgorin: safe explicit step
        self.ML = ML
        self.col = torch.as_tensor(col, device=device); self.val = torch.as_tensor(val, device=device, dtype=FD)

    def lap(self, V):                                           # div(D grad V), V: (n, B)
        return -(self.val * V[self.col]).sum(1)

    def lead(self, probes):
        """Unipolar electrogram weights (B, n_probe, n): phi = lead @ V. Infinite homogeneous medium."""
        P, F = self.P, self.F
        e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
        nr = np.cross(e1, e2); a2 = np.linalg.norm(nr, axis=1); nh = nr / a2[:, None]
        G = np.stack([np.cross(nh, o) / a2[:, None] for o in
                      (P[F[:, 2]] - P[F[:, 1]], P[F[:, 0]] - P[F[:, 2]], P[F[:, 1]] - P[F[:, 0]])], 1)
        cen = P[F].mean(1); L = np.zeros((self.B, len(probes), self.n), np.float32)
        for i, x in enumerate(probes):
            d = cen - x; g = -d / (np.linalg.norm(d, axis=1) ** 3)[:, None]
            c = -0.5 * a2[:, None] * np.einsum("tx,txy,tiy->ti", g, self.D, G)
            for b in range(self.B):
                L[b, i] = np.bincount(F.ravel(), (c * self.S[b][:, None]).ravel(), self.n)
        return L if ENGINE == "c" and self.dev == "cpu" else torch.as_tensor(L, device=self.dev, dtype=FD)


# ------------------------------------------------------------------ kinetics
class AP:
    """Aliev-Panfilov, same constants as the paper. Time in model units (12.9 ms)."""
    ns, thr, amp, t_stim = 2, 0.5, 1.0, 2.0
    def init(self, n, B, dev): return torch.zeros(2, n, B, device=dev, dtype=FD)
    def step(self, y, dt):
        V, W = y[0].clone(), y[1]
        eps = 0.002 + 0.2 * W / (V + 0.3)
        y[1] = W + dt * eps * (-W - 8.0 * V * (V - 1.15))
        return -8.0 * V * (V - 0.15) * (V - 1.0) - V * W        # dV/dt from reaction


class CRN:
    """Courtemanche-Ramirez-Nattel 1998 human atrial cell. Time in ms, V in mV. Gates by Rush-Larsen."""
    ns, thr, amp, t_stim = 21, -40.0, 20.0, 3.0
    Y0 = [-81.18, .002908, .9649, .9775, .03043, .9992, .004966, .9986, 3.296e-5, .01869, 1.367e-4, .9996, .7755,
          0., 1., .9992, 11.17, 1.013e-4, 139., 1.488, 1.488]
    def init(self, n, B, dev):
        return torch.tensor(self.Y0, device=dev, dtype=FD)[:, None, None].expand(21, n, B).clone()

    def rates(self, y):
        """dV/dt, {gate: (inf, tau)}, concentration rates."""
        V, m, h, j, oa, oi, ua, ui, xr, xs, d, f, fca, u, v, w, Na, Ca, K, Crel, Cup = y
        e = torch.exp; RTF = 8.3143 * 310 / 96.4867; Fc = 96.4867; Cm = 100.0
        Vi, Vrel, Vup = 13668.0, 96.48, 1109.52
        nz = lambda x: torch.where(x.abs() < TINY, torch.full_like(x, TINY), x)
        ENa, EK = RTF * torch.log(140. / Na), RTF * torch.log(5.4 / K); ECa = RTF / 2 * torch.log(1.8 / Ca)
        INa = 7.8 * m ** 3 * h * j * (V - ENa)
        IK1 = 0.09 * (V - EK) / (1 + e(0.07 * (V + 80)))
        Ito = 0.1652 * oa ** 3 * oi * (V - EK)
        IKur = (0.005 + 0.05 / (1 + e(-(V - 15) / 13))) * ua ** 3 * ui * (V - EK)
        IKr = 0.0294117649999999994 * xr * (V - EK) / (1 + e((V + 15) / 22.4))
        IKs = 0.129411759999999987 * xs ** 2 * (V - EK)
        ICaL = 0.12375 * d * f * fca * (V - 65)
        sig = (np.exp(140 / 67.3) - 1) / 7
        INaK = 0.599338739999999981 / (1 + .1245 * e(-.1 * V / RTF) + .0365 * sig * e(-V / RTF)) \
            / (1 + (10 / Na) ** 1.5) * 5.4 / 6.9
        ex = e(-0.65 * V / RTF)
        INCX = 1600 * (e(.35 * V / RTF) * Na ** 3 * 1.8 - ex * 140. ** 3 * Ca) / ((87.5 ** 3 + 140. ** 3) * 3.18 * (1 + .1 * ex))
        IbCa, IbNa = .001131 * (V - ECa), 6.74437500000000015e-4 * (V - ENa)
        ICaP = .275 * Ca / (.0005 + Ca)
        dV = -(INa + IK1 + Ito + IKur + IKr + IKs + IbNa + IbCa + INaK + ICaP + INCX + ICaL)
        # gates
        x = nz(V + 47.13); am = .32 * x / (1 - e(-.1 * x)); bm = .08 * e(-V / 11)
        lo = V < -40
        ah = torch.where(lo, .135 * e(-(V + 80) / 6.8), torch.zeros_like(V))
        bh = torch.where(lo, 3.56 * e(.079 * V) + 3.1e5 * e(.35 * V), 1 / (.13 * (1 + e(-(V + 10.66) / 11.1))))
        aj = torch.where(lo, (-127140 * e(.2444 * V) - 3.474e-5 * e(-.04391 * V)) * (V + 37.78) / (1 + e(.311 * (V + 79.23))),
                         torch.zeros_like(V))
        bj = torch.where(lo, .1212 * e(-.01052 * V) / (1 + e(-.1378 * (V + 40.14))), .3 * e(-2.535e-7 * V) / (1 + e(-.1 * (V + 32))))
        aa = .65 / (e(-(V + 10) / 8.5) + e(-(V - 30) / 59)); ba = .65 / (2.5 + e((V + 82) / 17))
        aoi = 1 / (18.53 + e((V + 113.7) / 10.95)); boi = 1 / (35.56 + e(-(V + 1.26) / 7.44))
        aui = 1 / (21 + e(-(V - 185) / 28)); bui = e((V - 158) / 16)
        x = nz(V + 14.1); axr = .0003 * x / (1 - e(-x / 5)); x = nz(V - 3.3328); bxr = 7.3898e-5 * x / (e(x / 5.1237) - 1)
        x = nz(V - 19.9); axs = 4e-5 * x / (1 - e(-x / 17)); bxs = 3.5e-5 * x / (e(x / 9) - 1)
        x = nz(V + 10); q = e(-x / 6.24); td = (1 - q) / (.035 * x * (1 + q))
        Irel = 30 * u ** 2 * v * w * (Crel - Ca)
        Fn = 1e-12 * Vrel * Irel - 5e-13 / Fc * (.5 * ICaL - .2 * INCX) * Cm
        su = 1 / (1 + e(-(Fn - 3.4175e-13) / 1.367e-15)); sv = 1 / (1 + e(-(Fn - 6.835e-14) / 1.367e-15))
        x = nz(V - 7.9); q = e(-x / 5); tw = 6 * (1 - q) / ((1 + .3 * q) * x)
        g = {1: (am / (am + bm), 1 / (am + bm)), 2: (ah / (ah + bh), 1 / (ah + bh)), 3: (aj / (aj + bj), 1 / (aj + bj)),
             4: (1 / (1 + e(-(V + 20.47) / 17.54)), 1 / (3 * (aa + ba))), 5: (1 / (1 + e((V + 43.1) / 5.3)), 1 / (3 * (aoi + boi))),
             6: (1 / (1 + e(-(V + 30.3) / 9.6)), 1 / (3 * (aa + ba))), 7: (1 / (1 + e((V - 99.45) / 27.48)), 1 / (3 * (aui + bui))),
             8: (1 / (1 + e(-(V + 14.1) / 6.5)), 1 / (axr + bxr)), 9: ((1 + e(-(V - 19.9) / 12.7)) ** -.5, .5 / (axs + bxs)),
             10: (1 / (1 + e(-(V + 10) / 8)), td), 11: (1 / (1 + e((V + 28) / 6.9)), 9 / (.0197 * e(-(.0337 ** 2) * (V + 10) ** 2) + .02)),
             12: (1 / (1 + Ca / .00035), torch.full_like(V, 2.)), 13: (su, torch.full_like(V, 8.)),
             14: (1 - sv, 1.91 + 2.09 * su), 15: (1 - 1 / (1 + e(-(V - 40) / 17)), tw)}
        Iup, Ilk, Itr = .005 / (1 + .00092 / Ca), .005 * Cup / 15, (Cup - Crel) / 180
        k = Cm / (Vi * Fc)
        dNa = k * (-3 * INaK - 3 * INCX - IbNa - INa)
        dK = k * (2 * INaK - (IK1 + Ito + IKur + IKr + IKs))
        B1 = k / 2 * (2 * INCX - (ICaP + ICaL + IbCa)) + (Vup * (Ilk - Iup) + Irel * Vrel) / Vi
        B2 = 1 + .07 * .0005 / (Ca + .0005) ** 2 + .05 * .00238 / (Ca + .00238) ** 2
        return dV, g, (dNa, B1 / B2, dK, (Itr - Irel) / (1 + 8. / (Crel + .8) ** 2), Iup - (Ilk + Itr * Vrel / Vup))

    def step(self, y, dt):
        dV, g, c = self.rates(y)
        for i, (inf, tau) in g.items():
            y[i] = inf + (y[i] - inf) * torch.exp(-dt / tau)
        for i, r in enumerate(c):
            y[16 + i] += dt * r
        return dV


# ------------------------------------------------------------------ time loop
ENGINE = os.environ.get("REV_ENGINE", "torch")                     # "c": compiled solver for CPU sessions


def _lib():
    import ctypes, subprocess
    c = Path(__file__).with_name("engine.c"); so = c.with_suffix(".so")
    if not so.exists() or so.stat().st_mtime < c.stat().st_mtime:
        subprocess.run(["gcc", "-Ofast", "-march=native", "-mprefer-vector-width=512", "-fopenmp", "-shared", "-fPIC", str(c), "-o", str(so), "-lm"], check=True)
    return ctypes.CDLL(str(so))


def simulate_c(ops, model, stim, T, dt, L, ev, log):
    import ctypes as C
    ap = isinstance(model, AP); ft = np.float64 if ap else np.float32; t0 = time.time(); N = int(round(T / dt))
    v = ops.val.numpy(); col = ops.col.numpy(); keep = np.abs(v).sum(2) > 0; perm = sp.csgraph.reverse_cuthill_mckee(
        sp.csr_matrix((np.ones(keep.sum()), (np.nonzero(keep)[0], col[keep])), (ops.n, ops.n)), True)
    inv = np.empty(ops.n, int); inv[perm] = np.arange(ops.n); keep = keep[perm]
    ptr = np.r_[0, np.cumsum(keep.sum(1))].astype(np.int64); cl = inv[col[perm][keep]].astype(np.int32); va = np.ascontiguousarray(v[perm][keep], ft)
    st = np.asarray(stim, ft)[perm].copy(); act = np.empty((ops.n, ops.B)); P = lambda a: a.ctypes.data_as(C.c_void_p); q = C.c_longlong
    if L is not None: L = np.ascontiguousarray(np.asarray(L, np.float32)[:, :, perm]); nf = N // ev + 1; eg = np.zeros((ops.B, L.shape[1], nf), np.float32)
    else: nf, ev, eg, L = 0, 1, np.zeros(1, np.float32), np.zeros((1, 0, 1), np.float32)
    head = [q(ops.n), q(ops.B), P(ptr), P(cl), P(va), P(st)]; tail = [C.c_double(dt), q(N), P(act), P(L), q(L.shape[1]), q(ev), P(eg), q(nf)]
    y0 = np.array(CRN.Y0); bad = _lib().run_ap(*head, *tail) if ap else _lib().run_crn(*head, P(y0), *tail)
    assert not bad, "solution blew up"
    print(f"  [{log}] {ops.n} nodes x {ops.B} maps, {N} steps, {time.time() - t0:.0f}s, compiled CPU engine", flush=True)
    return dict(act=act[inv], dt=dt, egm=eg if nf else None, egm_dt=dt * ev if nf else None, frames=None)


def simulate(ops, model, stim, T, dt, probes_lead=None, egm_every=None, frames_at=None, log=""):
    """Activation time (n, B) by first upward threshold crossing; optional electrograms (B, probe, time)."""
    if dt >= ops.dt_bound:
        dt = 0.9 * ops.dt_bound; print(f"  dt lowered to {dt:.5f} for stability", flush=True)
    if ENGINE == "c" and ops.dev == "cpu" and frames_at is None: return simulate_c(ops, model, stim, T, dt, probes_lead, egm_every, log)
    dev = ops.dev; st = torch.as_tensor(stim, device=dev, dtype=FD)[:, None]
    y = model.init(ops.n, ops.B, dev); act = torch.full((ops.n, ops.B), float("inf"), device=dev, dtype=FD)
    egm, frames, t0, N = [], [], time.time(), int(round(T / dt))
    todo = sorted(frames_at) if frames_at is not None else []
    with torch.no_grad():
        for k in range(N + 1):
            t, V = k * dt, y[0].clone()
            if egm_every and k % egm_every == 0:
                egm.append(torch.einsum("bpn,nb->bp", probes_lead, V))
            while todo and t >= todo[0] - 1e-9:
                frames.append(y[:2].cpu().numpy().copy()); todo.pop(0)
            dV = model.step(y, dt) + ops.lap(V)
            if t <= model.t_stim: dV = dV + model.amp * st
            Vn = V + dt * dV
            hit = torch.isinf(act) & (Vn >= model.thr)
            act = torch.where(hit, t + dt * ((model.thr - V) / (Vn - V)).clamp(0, 1), act)
            y[0] = Vn
    act = act.cpu().numpy()
    assert np.isfinite(y[0].sum().item()), "solution blew up"
    print(f"  [{log}] {ops.n} nodes x {ops.B} maps, {N} steps, {time.time() - t0:.0f}s on {dev}", flush=True)
    return dict(act=act, dt=dt, egm=torch.stack(egm, 2).cpu().numpy() if egm else None,
                egm_dt=dt * egm_every if egm_every else None, frames=np.array(frames) if frames else None)


def rms_pct(a, ref, mask, total):
    m = mask & np.isfinite(a) & np.isfinite(ref)
    return 100 * float(np.sqrt(np.mean((a[m] - ref[m]) ** 2))) / total


def vertex_normals(P, F):
    nr = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); v = np.zeros_like(P)
    np.add.at(v, F.ravel(), np.repeat(nr, 3, 0)); return v / np.linalg.norm(v, axis=1)[:, None]
