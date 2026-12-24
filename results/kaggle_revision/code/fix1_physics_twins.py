"""Fix 1. Train reference and alternative planar twins as real PINNs, in the same way, and score them as in Table 1.
Stage 1 is the paper's data fit; stage 2 adds the residual, initial and boundary losses (weights 10:1:1:1 as in Eq. 3)."""
from rev.core import *
import scripts.planar_table1 as pt
from scipy import stats
from src.security.forgery import claimed_D_cfg, load_reference, readout_from_twin, spatial_residual_map, true_D_cfg
from src.models.losses import stimulus_current
from src.twin.residual import monodomain_residual

pt.DEVICE = DEV; pt.CKPT_DIR = OUT / "fix1_ckpt"; pt.CKPT_DIR.mkdir(exist_ok=True)
S1, S2, SEEDS = (300, 60, [0, 1]) if QUICK else (6000, int(os.environ.get("REV_PHYS_STEPS", 6000)), [int(x) for x in os.environ.get("REV_SEEDS", "0,1,2,3,4,5,6,7").split(",")])
ref_i = load_reference(pt.ISCHEMIC_DIR); ref_h = load_reference(pt.HEALTHY_DIR, metadata_source=pt.ISCHEMIC_DIR / "metadata.json")
Dt, D1 = true_D_cfg(ref_i), claimed_D_cfg(ref_i, 1.0)


def residual_fast(twin, x, y, t, ref, Dcfg):
    """Same residual as monodomain_residual, with derivatives carried forward through the tanh layers (much cheaper to train)."""
    L, T, n = ref.L, ref.T, len(x); lin = [m for m in twin.net if isinstance(m, torch.nn.Linear)]; O, I = torch.zeros_like(x), torch.ones_like(x)
    u = torch.stack([torch.cat([2 * x / L - 1, 2 * y / L - 1, 2 * t / T - 1, I], 1), torch.cat([2 / L * I, O, O, O], 1), torch.cat([O, 2 / L * I, O, O], 1),
                     torch.cat([O, O, 2 / T * I, O], 1), torch.zeros(n, 4, device=x.device), torch.zeros(n, 4, device=x.device)])       # value, x, y, t, xx, yy
    for i, m in enumerate(lin):
        z = u @ m.weight.T; v = z[0] + m.bias
        if i == len(lin) - 1: u = torch.cat([v[None], z[1:]]); break
        a = torch.tanh(v); g = 1 - a * a; h = -2 * a * g
        u = torch.stack([a, g * z[1], g * z[2], g * z[3], g * z[4] + h * z[1] ** 2, g * z[5] + h * z[2] ** 2])
    V, W = u[0, :, :1], u[0, :, 1:]; Vx, Vy, Vt, Vxx, Vyy = (u[k, :, :1] for k in range(1, 6)); Wt = u[3, :, 1:]
    q, c, R = ref.params, L * Dcfg.patch_center_x, Dcfg.patch_radius * L; dx, dy = x - c, y - L * Dcfg.patch_center_y
    r = torch.sqrt(dx ** 2 + dy ** 2).clamp_min(1e-6); th = torch.tanh((r - R) / Dcfg.interface_width); A = Dcfg.ischemic_D - Dcfg.healthy_D
    Dv = Dcfg.healthy_D + A * .5 * (1 - th); dr = -A * .5 * (1 - th ** 2) / Dcfg.interface_width
    eps = q.eps0 + q.mu1 * W / (V + q.mu2)
    rV = Vt - Dv * (Vxx + Vyy) - dr / r * (dx * Vx + dy * Vy) + q.k * V * (V - q.a) * (V - 1) + V * W - stimulus_current(x, t, ref.stim, L)
    return rV, Wt - eps * (-W - q.k * V * (V - q.a - 1))


def finetune(twin, ref, Dcfg, seed):
    rng, g, nt, L, T = np.random.default_rng(100 + seed), ref.grid_size, len(ref.t), ref.L, ref.T
    t_ = lambda a: torch.as_tensor(np.asarray(a, np.float32).reshape(-1, 1), device=DEV); twin.train()
    opt = torch.optim.Adam(twin.parameters(), 3e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, S2, 1e-5); hist = []
    for k in range(S2):
        ti, iy, ix = rng.integers(0, nt, 4096), rng.integers(0, g, 4096), rng.integers(0, g, 4096); one = lambda x: torch.ones_like(x)
        x, y, t = t_(ix * ref.dx), t_(iy * ref.dx), t_(ref.t[ti]); out = twin(x, y, t, one(x))
        ld = ((out - torch.cat([t_(ref.V[ti, iy, ix]), t_(ref.W[ti, iy, ix])], 1)) ** 2).sum(1).mean()
        xc, yc, tc = (t_(rng.uniform(0, m, 2048)) for m in (L, L, T))
        rV, rW = residual_fast(twin, xc, yc, tc, ref_i, Dcfg); lr = (rV ** 2 + rW ** 2).mean()
        x0, y0 = t_(rng.uniform(0, L, 512)), t_(rng.uniform(0, L, 512)); li = (twin(x0, y0, 0 * x0, one(x0)) ** 2).sum(1).mean()
        s, w, tb = rng.uniform(0, L, 512), rng.integers(0, 4, 512), t_(rng.uniform(0, T, 512))
        xb = t_(np.where(w == 0, 0, np.where(w == 1, L, s))).requires_grad_(); yb = t_(np.where(w == 2, 0, np.where(w == 3, L, s))).requires_grad_()
        gx, gy = torch.autograd.grad(twin(xb, yb, tb, one(xb))[:, 0].sum(), (xb, yb), create_graph=True)
        lb = (torch.where(t_(w) < 2, gx, gy) ** 2).mean(); loss = 10 * ld + lr + li + lb
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(twin.parameters(), 1.); opt.step(); sch.step()
        if k % max(S2 // 10, 1) == 0 or k == S2 - 1: hist.append([k, ld.item(), lr.item(), li.item(), lb.item()])
    twin.eval(); return twin, hist


def score(tw_ref, tw_alt):
    m = {"reference": spatial_residual_map(tw_ref, Dt, ref_i, pt.FRONT_WINDOW, device=DEV), "fixed": spatial_residual_map(tw_alt, Dt, ref_i, pt.FRONT_WINDOW, device=DEV),
         "adjusted": spatial_residual_map(tw_alt, D1, ref_i, pt.FRONT_WINDOW, device=DEV)}
    o = {}
    for k, v in m.items(): o[f"K_own_{k}"], o[f"in_patch_{k}"], o[f"ring_{k}"] = pt.ring_ratio(v, ref_i)
    o["R2_V_reference"], o["R2_V_alternative"] = pt.prediction_metrics(tw_ref, ref_i)["R2_V"], pt.prediction_metrics(tw_alt, ref_h)["R2_V"]
    o["block_reference"], o["block_alternative"] = (bool(readout_from_twin(t, ref_i, 1.0, device=DEV)["block_present"]) for t in (tw_ref, tw_alt))
    return o


rows = []
for s in SEEDS:
    f = OUT / f"fix1_seed{s}{'_quick' if QUICK else ''}.json"
    if f.exists(): rows += json.loads(f.read_text()); continue    # resume after a Kaggle time-out
    a, h = pt.fit_or_load(ref_i, "ischemic", s, S1), pt.fit_or_load(ref_h, "healthy", s, S1); r = [dict(seed=s, training="data only", **score(a, h))]
    (a, ha), (h, hh) = finetune(a, ref_i, Dt, s), finetune(h, ref_h, D1, s); r.append(dict(seed=s, training="data + physics", **score(a, h), log_ref=ha, log_alt=hh))
    torch.save([a.state_dict(), h.state_dict()], OUT / f"fix1_physics_seed{s}.pt"); f.write_text(js(r)); rows += r
    for q in r: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in q.items() if not k.startswith("log")}, flush=True)
if len(SEEDS) < 8 and not QUICK: sys.exit("partial set of seeds finished")
out = {}
for tr in ("data only", "data + physics"):
    q = [r for r in rows if r["training"] == tr]; out[tr] = {}
    for k in q[0]:
        if isinstance(q[0][k], float):
            v = np.array([r[k] for r in q]); hw = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; out[tr][k] = [v.mean(), v.mean() - hw, v.mean() + hw]
    out[tr]["adjusted_below_reference_upper_bound"] = bool(out[tr]["K_own_adjusted"][0] <= out[tr]["K_own_reference"][2])
    out[tr]["seeds_adjusted_flagged"] = int(sum(r["K_own_adjusted"] > out[tr]["K_own_reference"][2] for r in q))
print(js(out, indent=1)); save("fix1_physics_twins", dict(summary=out, rows=rows))
