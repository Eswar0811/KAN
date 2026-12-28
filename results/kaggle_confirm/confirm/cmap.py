"""Confirmability: before any recording, where on the lesion could a measurement settle the claim, and how many probes would it take?
Pass mark, fixed before any test run: over all test conditions the median rank correlation between C and the evidence each site really gave is at least 0.7,
and C ranks the sites better than scar depth and than low voltage in at least 80 % of them. The probe forecast ("dose") is exploratory: in the design runs it was too low with the human cell.
C(x) = smallest waveform misfit at site x between the claimed twin (block) and its rivals (slow scars), 0 = no use, 1 = decisive.
Dose = lowest probe number needed for 95 % right answers, predicted by letting each library twin play the patient and hiding it from the rule."""
import csv, json, zlib
import numpy as np, torch
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from confirm.decide import *
from confirm.bank import OUT, scar_nodes_of, load_la
R, DOSES = (40 if PL.QUICK else 150), [1, 2, 3, 4, 6, 8, 10, 15, 20]
FAR_B = [b for b in PL.B_DESIGN if b >= PL.B_NEAR]

def misfits(tw, z, j, rng, keep=None):
    """e[repeat, library, b, site] for noisy, misplaced, clock-aligned recordings of condition z at conductivity j."""
    X, rms = noisy(z, j, tw.S, "white10", rng, R, None); X = tw.align(X, z["act"][:, j], rng)
    x = torch.as_tensor(X, device=DEV, dtype=torch.float32); w = torch.as_tensor(tw.mask, device=DEV); x = (x - (x * w).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)) * w
    nx = x.norm(dim=-1, keepdim=True) + 1e-12; nu = (torch.as_tensor(rms, device=DEV, dtype=torch.float32) ** 2 * w.sum(-1) / nx[..., 0] ** 2).clamp(max=.9)
    T = tw.T if keep is None else tw.T[keep]; return (1 - torch.einsum("vbslt,rst->rvbsl", T, x / nx).clamp(min=0).amax(-1) ** 2 / (1 - nu[:, None, None])).cpu().numpy()
margin = lambda e, block: (1 if block else -1) * (e[:, :, 1:].min((1, 2)) - e[:, :, 0].min(1))                 # > 0 = this site alone gives the right answer
def hit(e, block, pool, m, rng):
    p = pool[np.argsort(rng.random((len(e), len(pool))), 1)[:, :m]]; d = np.take_along_axis(e, p[:, None, None], 3).mean(-1); return margin(d[..., None], block).mean(-1) > 0
def dose(cases, pool, rng):
    """cases: [(misfits, is_block)]. Smallest m with at least 95 % right answers in every case."""
    for m in DOSES:
        if m <= len(pool) and min(np.mean([hit(e, b, pool, m, rng).mean() for _ in range(4)]) for e, b in cases) >= .95: return m
    return None
def depth(tag):
    if tag == "fibernet": P, F, _, tri, _ = load_la()
    else:
        from rev.lge import patients, load_case, scars
        path = next(p for p in patients() if p.name.startswith(tag[3:11])); case, P, F, *_ = load_case(path)
        if tag.endswith("image"): tri = scars(case, P, F)[2.0]["tri"]
        else: c = P[np.linalg.norm(P - np.load(path)["scar_centre"], axis=1).argmin()]; tri = (np.linalg.norm(P - c, axis=1) <= PL.DISC_RADIUS_MM)[F].all(1)
    sn = scar_nodes_of(F, tri, len(P)); return P, F, tri, cKDTree(P[~sn]).query(P)[0]

def main():
    rows, maps, seen = [], {}, {}; tags = ["fibernet"] + sorted({p.name.split("__")[0] for p in BANKS.glob("pt_*__nominal.npz")})
    for tag in tags:
        conds = PL.FIBER if tag == "fibernet" else PL.PATIENT; lib = [c["name"] for c in conds if c["role"] == "library"]
        if not all((BANKS / f"{tag}__{n}.npz").exists() for n in lib): continue
        tw = Twin(tag, "ensemble"); C = tw.separation; P, F, tri, dep = depth(tag); s = load(tag, "nominal")["sites"]; amp = np.exp(tw.lnamp[0, 0]); rng = np.random.default_rng(7)
        idx = [0] + [1 + PL.B_DESIGN.index(b) for b in FAR_B]; loo = []
        for v, n in enumerate(lib[1:], 1):                                                               # the twin's forecast: each library member plays the patient once
            z = load(tag, n); keep = [k for k in range(len(lib)) if k != v]; loo += [(misfits(tw, z, j, rng, keep), j == 0) for j in idx]
        pred = {k: dose(loo, q, rng) for k, q in (("map", tw.good), ("any", np.arange(tw.S))) if len(q)}
        maps[tag] = dict(sites=s, C=C, depth=dep[s], predicted_dose=pred.get("map") or 0)
        print(f"{tag}: decisive sites {len(tw.good)}/{tw.S}, median C {np.median(C):.3f}, predicted dose {pred}", flush=True)
        for cd in conds:
            f = BANKS / f"{tag}__{cd['name']}.npz"
            if cd["role"] == "library" or not f.exists(): continue
            z = load(tag, cd["name"]); role = PL.role_of(tag, cd); cases, M = [], []
            for j, b in enumerate(z["bs"]):
                b = round(float(b), 6); silent = (~np.isfinite(z["act"][z["sites"], j])).mean()
                if j and (b < PL.B_NEAR or b not in (PL.B_DESIGN if role == "dev" else PL.B_TEST) or silent > PL.RULE["conducting_max_silent"]): continue
                if j == 0 and silent < PL.RULE["block_min_silent"]: continue
                e = misfits(tw, z, j, np.random.default_rng(zlib.crc32(f"{tag}{cd['name']}{b}".encode()))); cases.append((e, j == 0)); M.append(margin(e, j == 0))
            if len(M) < 2: continue
            ok = np.stack([(m > 0).mean(0) for m in M]).mean(0); mm = np.stack([m.mean(0) for m in M]).mean(0); g = np.zeros(tw.S, bool); g[tw.good] = True
            rho = lambda a: float(spearmanr(a, mm)[0]); act = {k: dose(cases, q, rng) for k, q in (("map", tw.good), ("any", np.arange(tw.S))) if len(q)}
            seen[f"{tag}|{cd['name']}|{role}"] = mm
            rows.append(dict(anatomy=tag, condition=cd["name"], role=role, testable=bool(tw.testable), rho_C=rho(C), rho_depth=rho(dep[s]), rho_low_voltage=-rho(amp),
                             one_probe_decisive=float(ok[g].mean()) if g.any() else np.nan, one_probe_other=float(ok[~g].mean()) if (~g).any() else np.nan,
                             dose_predicted=pred.get("map"), dose_actual=act.get("map"), dose_actual_any_site=act.get("any"), dose_predicted_any_site=pred.get("any")))
            print("  ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "anatomy"}, flush=True)
    with open(OUT / "confirmability.csv", "w", newline="") as h: w = csv.DictWriter(h, list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(OUT / "confirmability_maps.npz", **{f"{t}|{k}": v for t, d in maps.items() for k, v in d.items()})
    t = [r for r in rows if r["role"].startswith("test") and r["testable"]]; beat = [r["rho_C"] > max(r["rho_depth"], r["rho_low_voltage"]) for r in t]; med = float(np.median([r["rho_C"] for r in t])) if t else None
    v = "no test condition present yet" if not t else f"CONFIRMABILITY MAP {'PASSED' if med >= .7 and np.mean(beat) >= .8 else 'NOT PASSED'}: median rank correlation {med:.2f}; better than depth and voltage in {sum(beat)} of {len(beat)} test conditions"
    json.dump(dict(verdict=v, quick=PL.QUICK, rows=rows), open(OUT / "confirmability.json", "w"), indent=1); print(v); draw(rows, maps, seen)

def draw(rows, maps, seen):
    """a: where to record; b: forecast against what each site really gave; c: the map against simpler guides."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "font.family": "sans-serif"})
    pick = [r for r in rows if r["role"].startswith("test")] or rows; hard = [r for r in pick if "human" in r["condition"]] or pick; h = hard[0]; m = maps["fibernet"]; P, F, tri, _ = depth("fibernet")
    fig = plt.figure(figsize=(7.2, 2.7), layout="constrained"); gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1.1]); ax = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
    cen = P[F].mean(1); N = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N /= np.linalg.norm(N, axis=1)[:, None]; n0 = N[tri].mean(0); n0 /= np.linalg.norm(n0)
    if np.dot(cen[tri].mean(0) - P.mean(0), n0) < 0: n0, N = -n0, -N
    front = N @ n0 > 0; sites = P[m["sites"]]; d, i = cKDTree(sites).query(cen); norm = Normalize(0, float(np.quantile(m["C"], .98))); cm = plt.get_cmap("viridis")
    col = np.tile(np.r_[np.full(3, .86), 1.0], (len(F), 1)); col[:, :3] *= (.72 + .28 * np.clip(N @ n0, 0, 1))[:, None]; col[tri] = cm(norm(m["C"][i[tri]]))
    pc = ax.plot_trisurf(*P.T, triangles=F[front], linewidth=0, antialiased=False, shade=False); pc.set_facecolor(col[front]); pc.set_edgecolor("none")
    best = m["sites"][np.argsort(-m["C"])[:10]]; q = P[best] + 1.5 * n0; ax.scatter(*q.T, s=9, facecolor="white", edgecolor="black", lw=.6, depthshade=False, zorder=5)
    ax.view_init(np.degrees(np.arcsin(n0[2])), np.degrees(np.arctan2(n0[1], n0[0]))); c = P[np.unique(F[tri])].mean(0); w = 19; ax.set_xlim(c[0] - w, c[0] + w); ax.set_ylim(c[1] - w, c[1] + w); ax.set_zlim(c[2] - w, c[2] + w); ax.set_box_aspect((1, 1, 1), zoom=1.35); ax.set_axis_off()
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cm), cax=ax.inset_axes([.14, .06, .72, .04]), orientation="horizontal"); cb.outline.set_visible(False); cb.set_label("confirmability C (0 = no use)"); ax.set_title("a  Where to record", loc="left", fontsize=8)
    ax = fig.add_subplot(gs[1]); tag = h["anatomy"]; y = seen[f"{tag}|{h['condition']}|{h['role']}"]; ax.axhline(0, color="#999999", lw=.7); ax.scatter(maps[tag]["C"], y, s=9, color="#3B6FB6", alpha=.7, lw=0)
    ax.set_xlabel("forecast before recording: C"); ax.set_ylabel("evidence the site gave"); ax.set_title(f"b  {'Human cell' if 'human' in h['condition'] else h['condition']}: rank corr. {h['rho_C']:.2f}", loc="left", fontsize=8)
    ax = fig.add_subplot(gs[2]); G = [("rho_C", "confirmability\nmap", "#3B6FB6", "o"), ("rho_depth", "scar\ndepth", "#8A8A8A", "s"), ("rho_low_voltage", "low\nvoltage", "#D9822B", "^")]
    for k, (key, lab, cc, mk) in enumerate(G): v = np.array([r[key] for r in pick]); ax.scatter(k + np.linspace(-.18, .18, len(v)), np.sort(v), s=12, color=cc, marker=mk, lw=0); ax.plot([k - .28, k + .28], [np.median(v)] * 2, color="black", lw=1.2)
    ax.set_xticks(range(3), [x[1] for x in G]); ax.set_xlim(-.5, 2.5); ax.set_ylim(min(0, min(r[k[0]] for r in pick for k in G) - .05), 1.03); ax.set_ylabel("rank correlation"); ax.set_title(f"c  {len(pick)} {'test' if pick[0]['role'].startswith('test') else 'design'} conditions", loc="left", fontsize=8)
    fig.savefig(OUT / "fig_confirmability_map.png"); plt.close(fig)
if __name__ == "__main__": main()
