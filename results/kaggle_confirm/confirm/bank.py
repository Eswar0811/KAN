"""Simulate one bank of electrograms per condition. Usage: python -m confirm.bank fibernet|patients SHARD NSHARD"""
import sys
import rev.core as C
from rev.core import *
from confirm import plan as PL

GRID = np.arange(32.25, 387.0, 1.29)                                   # ms, common time grid of all electrograms
CPU_C = C.ENGINE == "c" and C.DEV == "cpu"
BANKS = OUT / "banks"; BANKS.mkdir(exist_ok=True)

class APk(AP):
    def __init__(s, k, a): s.k, s.a = k, a
    def step(s, y, dt):
        V, W = y[0].clone(), y[1]; eps = 0.002 + 0.2 * W / (V + 0.3)
        y[1] = W + dt * eps * (-W - s.k * V * (V - s.a - 1.0))
        return -s.k * V * (V - s.a) * (V - 1.0) - V * W

def rotate(P, F, D, deg):
    """Turn the conductivity tensors by deg around each triangle's normal (fibre-direction error)."""
    if deg == 0: return D
    N = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N /= np.linalg.norm(N, axis=1)[:, None]
    t = np.deg2rad(deg); K = np.zeros((len(N), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -N[:, 2], N[:, 1], N[:, 2], -N[:, 0], -N[:, 1], N[:, 0]
    R = np.eye(3) * np.cos(t) + np.sin(t) * K + (1 - np.cos(t)) * np.einsum("ti,tj->tij", N, N)
    return np.einsum("tij,tjk,tlk->til", R, D, R)

def ring(F, tri, r, n):
    if r > 0: return scar_nodes_of(F, tri, n)[F].any(1)
    if r < 0: return tri & ~scar_nodes_of(F, ~tri, n)[F].any(1)
    return tri

def spread(P, cand, m):
    """Farthest-point choice of m nodes, so that the sites cover the lesion."""
    s = [cand[np.argmin(np.linalg.norm(P[cand] - P[cand].mean(0), axis=1))]]; d = np.linalg.norm(P[cand] - P[s[0]], axis=1)
    while len(s) < min(m, len(cand)): s.append(cand[int(d.argmax())]); d = np.minimum(d, np.linalg.norm(P[cand] - P[s[-1]], axis=1))
    return np.array(s)

def simulate_condition(P, F, D, tri, pace, cd, nodes):
    """P in mm. Returns activation (ms) at the original nodes and electrograms at `nodes` on GRID, for every b."""
    n = len(P); bs = [PL.D_STAR] + PL.B_DESIGN + PL.B_TEST; t = ring(F, tri, cd["ring"], n); D = rotate(P, F, D, cd["fibre"])
    p0 = P[pace]
    if cd["pace"]: d = np.abs(np.linalg.norm(P - p0, axis=1) - cd["pace"]); p0 = P[int(d.argmin())]
    human = cd["cell"] == "CRN"; p, f = P, F
    if human: p, f, D, t = subdivide(P, F, D, t)                      # the human cell needs edges of about 0.5 mm
    unit = 1.0 if human else SCALE
    model = CRN() if human else (AP() if (cd["k"], cd["a"]) == (8.0, .15) else APk(cd["k"], cd["a"]))
    C.ENGINE = "c" if CPU_C and type(model) in (AP, CRN) else "torch"  # the compiled engine knows only the standard cells
    FDold = C.FD
    if not human and C.DEV == "cuda": C.FD = torch.float64
    elif human: C.FD = torch.float32
    C.TINY = 1e-3 if C.FD == torch.float32 else 1e-7
    stim = np.linalg.norm(p - p0, axis=1) <= 5.0
    o = Ops(p / unit, f, D * cd["cond"] * (0.2 if human else 1.0), [np.where(t, b, 1.0) for b in bs])
    probes = (P[nodes] + cd["height"] * vertex_normals(P, F)[nodes]) / unit
    dt = min(0.02 if human else 0.004, 0.9 * o.dt_bound); ms = 1.0 if human else MS; ev = max(1, int(round(1.29 / (dt * ms))))
    r = simulate(o, model, stim, 400.0 / ms, dt, o.lead(probes), ev, log=cd["name"]); C.FD = FDold
    tt = np.arange(r["egm"].shape[2]) * r["egm_dt"] * ms
    E = np.array([[np.interp(GRID, tt, x) for x in e] for e in r["egm"]], np.float32)
    if C.DEV == "cuda": del o; torch.cuda.empty_cache()
    return np.array(bs), (r["act"][:n] * ms).astype(np.float32), E

def do_anatomy(tag, P, F, D, tri, pace, conds):
    """The nominal twin fixes the lesion sites (nodes it reports as blocked), the 3 mm neighbours and the remote references."""
    n = len(P); f0 = BANKS / f"{tag}__nominal.npz"; rng = np.random.default_rng(0)
    def store(cd, layout):
        out = BANKS / f"{tag}__{cd['name']}.npz"
        if out.exists(): print("have", out.name, flush=True); return
        if time.time() > float(os.environ.get("CONFIRM_DEADLINE", "inf")): print("TIME LIMIT: not started:", out.name, flush=True); return
        bs, act, E = simulate_condition(P, F, D, tri, pace, cd, layout["nodes"])
        np.savez_compressed(out, bs=bs, act=act, egm=E, **layout, meta=json.dumps(cd)); print("saved", out.name, flush=True)
    if not f0.exists():
        nom = [x for x in conds if x["name"] == "nominal"][0]
        lay = BANKS / f"{tag}__layout.npz"
        if not lay.exists():
            o = Ops(P / SCALE, F, D, [np.where(tri, PL.D_STAR, 1.0), np.ones(len(F))]); C.ENGINE = "c" if CPU_C else "torch"
            a = simulate(o, AP(), np.linalg.norm(P - P[pace], axis=1) <= 5.0, 31.0, 0.004, log=tag + " block/healthy")["act"]
            sn = scar_nodes_of(F, tri, n); blocked = np.flatnonzero(sn & ~np.isfinite(a[:, 0]) & np.isfinite(a[:, 1]))
            if len(blocked) < 30: np.savez(lay, too_small=len(blocked)); print(tag, "skipped: only", len(blocked), "blocked nodes", flush=True); return
            far = ~sn & (cKDTree(P[sn]).query(P)[0] >= 5.0) & np.isfinite(a[:, 0]); tree = cKDTree(P)
            sites = spread(P, blocked, PL.RULE["sites"]); near = [np.array(tree.query_ball_point(P[s], PL.RULE["offset_mm"])) for s in sites]
            pos = np.array([[s, *rng.choice(q, 3)] for s, q in zip(sites, near)])               # exact position + three within 3 mm
            refs = spread(P, np.flatnonzero(far), 20); np.savez(lay, sites=sites, pos=pos, refs=refs, far=far, nodes=np.r_[pos.ravel(), refs])
        L = np.load(lay)
        if "too_small" in L: return
        store(nom, {k: L[k] for k in L.files})
    L = np.load(BANKS / f"{tag}__layout.npz")
    if "too_small" in L: return
    if not f0.exists(): return
    for cd in conds: store(cd, {k: L[k] for k in L.files})

if __name__ == "__main__":
    what, i, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if what == "fibernet":
        P, F, D, tri, pp = load_la(); pace = int(np.linalg.norm(P - pp, axis=1).argmin())
        cs = PL.FIBER if m == 0 else [x for x in PL.FIBER if x["name"] != "nominal"]
        if m == 0: cs = [x for x in cs if x["name"] == "nominal"]
        else: cs = sorted(cs, key=lambda x: x["cell"])[::1][i::m]      # spreads the slow human-cell runs over the shards
        do_anatomy("fibernet", P, F, D, tri, pace, cs)
    else:
        from rev.lge import patients, load_case, scars
        for path in patients()[i::m]:
            try:
                case, P, F, D, stim = load_case(path); tri = scars(case, P, F)[2.0]["tri"]
                q = np.load(path); pace = int(q["pace"]); c0 = P[np.linalg.norm(P - q["scar_centre"], axis=1).argmin()]
                disc = (np.linalg.norm(P - c0, axis=1) <= PL.DISC_RADIUS_MM)[F].all(1)
                do_anatomy(f"pt_{case[:8]}_disc", P, F, D, disc, pace, PL.PATIENT); do_anatomy(f"pt_{case[:8]}_image", P, F, D, tri, pace, PL.PATIENT)
            except AssertionError as e: print(path.name, "skipped:", e, flush=True)
