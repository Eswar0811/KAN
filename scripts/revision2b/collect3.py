"""Revision 2b: tables, one figure and the numbers file. Reads this run's files plus two inputs from the revision2 branch
(fix5b_discrimination.json and the goodness-of-fit fix 8 results)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rev.core import *

IN = Path(os.environ.get("REV_IN", "/kaggle/tmp/in"))
def get(n, where=None):
    f = OUT / f"{n}{'_quick' if QUICK else ''}.json" if where is None else IN / f"{n}.json"   # this run's files, or the revision 2 inputs
    if f.exists(): return json.loads(f.read_text())
def table(h, rows): return ["| " + " | ".join(h) + " |", "|" + " --- |" * len(h)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]
f2 = lambda x: "-" if x is None else f"{x:.2f}" if isinstance(x, float) else str(x)
REGION = int(os.environ.get("REV_REGION_NODES", 20))                   # nodes: a region this large missing from a map is visible


def category(q, b):
    if q["remote_region_missed"][b] >= REGION: return "region missing"
    v = q["remote_ms"][b]
    return "timing > 2.2 ms" if v is not None and v > 2.2 else "hidden"


r2, r5, r7b, r7c, r8g, r8l = get("fix2_probe_scaling_8000"), get("fix5b_discrimination", "in"), get("fix7b_lge_scar"), get("fix7c_lge_human_cell"), \
    get("fix8_misregistered_probe", "in"), get("fix8_lr")
md = ["# Revision 2b results" + (" (QUICK TEST, not for the paper)" if QUICK else ""), "",
      "Exploratory checks (designed after the earlier results on the same atrium). Scripts: scripts/revision2b/.", ""]
num = {}
def put(k, v, src, note): num[k] = dict(value=v, status="exploratory", source=f"results/kaggle_revision2b/{src}.json", note=note)
if r2:
    md += ["## Fix 2. Probes for 95 % worst-case power, up to 8,000 (- = not reached)", ""] + table(
        ["pool", "timing SD ms", "position SD mm", "omnibus", "likelihood ratio", "LR, clock unknown"],
        [[q["pool"], q["timing_sd_ms"], q["position_sd_mm"], f2(q["m95_omnibus"]), f2(q["m95_optimal"]), f2(q["m95_optimal_shared_error"])] for q in r2])
    for q in r2:
        t = f"{q['pool'].split(' (')[0].replace(' ', '_')}_t{q['timing_sd_ms']}ms_pos{q['position_sd_mm']}mm"
        for k in ("omnibus", "optimal", "optimal_shared_error"): put(f"fix2_m95_{k}_{t}", q[f"m95_{k}"], "fix2_probe_scaling_8000", f"None = not reached by {min(8000, q['pool_nodes'])} probes")
counts = {}
for nm, r, src in (("Aliev-Panfilov", r7b, "fix7b_lge_scar"), ("human atrial cell", r7c, "fix7c_lge_human_cell")):
    if not r: continue
    ok = [q for q in r if "remote_ms" in q]; valid = [q for q in ok if q["healthy_all_active"]]
    md += [f"## LGE scars, {nm}", "", f"Valid atria (healthy tissue activates every node): {len(valid)} of {len(ok)}."
           + (" Invalid: " + ", ".join(f"{q['case'][:6]} ({q['healthy_inactive']} nodes)" for q in ok if not q['healthy_all_active']) if len(valid) < len(ok) else ""), ""]
    md += table(["case", "scar % of wall", "blocked nodes", "total ms", "b=0.05", "b=0.1", "b=0.4", "missing-region nodes, b=0.4", "category b=0.05", "category b=0.4"],
                [[q["case"][:6], f"{100 * q['scar_share_of_wall']:.1f}", q["blocked_nodes"], f"{q['healthy_total_ms']:.0f}"] + [f2(q["remote_ms"][b]) for b in ("0.05", "0.1", "0.4")]
                 + [q["remote_region_missed"]["0.4"], category(q, "0.05"), category(q, "0.4")] for q in valid])
    for b in ("0.05", "0.1", "0.4", "0.7"):
        c = {k: sum(category(q, b) == k for q in valid) for k in ("region missing", "timing > 2.2 ms", "hidden")}; counts[(nm, b)] = c
        md += [f"b = {b}: " + ", ".join(f"{k} {v}" for k, v in c.items()) + f" (of {len(valid)})"]
        tag = src.split("_")[0]
        for k, v in c.items(): put(f"{tag}_b{b}_{k.split()[0]}", v, src, f"valid atria where block vs b = {b} is: {k}; region = at least {REGION} remote nodes")
    put(f"{src.split('_')[0]}_valid_atria", len(valid), src, "healthy tissue activates every node"); md += [""]
if r8l:
    md += ["## Fix 8. Lesion probes, worst-case power: goodness of fit (revision 2) / likelihood ratio (2b)", ""]
    g = {(q["noise"], q["offset_mm"], q["probes"]): q["worst_power"] for q in r8g or []}
    md += table(["noise", "offset mm"] + [f"{m} probe{'s' if m > 1 else ''}" for m in (1, 3, 5, 10)],
                [[n, d] + [f"{f2(g.get((n, d, m)))} / {f2(next(q['worst_power'] for q in r8l if (q['noise'], q['offset_mm'], q['probes']) == (n, d, m)))}" for m in (1, 3, 5, 10)]
                 for n in sorted({q["noise"] for q in r8l}) for d in sorted({q["offset_mm"] for q in r8l})])
    for q in r8l: put(f"fix8lr_power_noise{q['noise']}_offset{q['offset_mm']}mm_probes{q['probes']}", q["worst_power"], "fix8_lr", "likelihood ratio, worst case over b and direction, 5 % false alarms")
(OUT / "REVISION2B_RESULTS.md").write_text("\n".join(md)); print("\n".join(md))
(OUT / "revision2b_numbers.json").write_text(js(num, indent=1)); print(len(num), "numbers")

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight"})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained")
if r5:
    q = next(q for q in r5 if q["fibre_sd_deg"] == 15 and q["correction_fields"] == 10 and q["probes"] == 1000 and not q["mismatch_aware"])
    for f in q["per_field"]: ax[0].plot([0, 1], [f["block"], f["slow"]], "-o", color="0.6", lw=.8, ms=3)
    ax[0].plot([0, 1], [q["block_called_block"], q["slow_called_block"]], "-s", color="k", lw=2, label="mean of 8 fibre fields")
    ax[0].set(xticks=[0, 1], xticklabels=["tissue blocked", "tissue slow"], xlim=(-.3, 1.3), ylim=(0, 1.3), yticks=[0, .2, .4, .6, .8, 1], ylabel='share called "block"', title="Flexible twin")
    ax[0].legend(loc="upper center")
cols = {"region missing": "#0B5FA5", "timing > 2.2 ms": "#7FA7CF", "hidden": "#B35900"}; x = 0; ticks = []
for nm in ("Aliev-Panfilov", "human atrial cell"):
    for b in ("0.05", "0.4"):
        if (nm, b) not in counts: continue
        y0 = 0
        for k, c in cols.items():
            v = counts[(nm, b)][k]; ax[1].bar(x, v, bottom=y0, color=c, hatch="//" if k == "hidden" else None, edgecolor="white", label=k if x == 0 else None); y0 += v
        ticks.append((x, f"b={b}\n{'AP' if nm.startswith('A') else 'human'}")); x += 1
    x += .5
if ticks: ax[1].set(xticks=[t for t, _ in ticks], xticklabels=[l for _, l in ticks], ylabel="patient atria", ylim=(0, 15), yticks=[0, 2, 4, 6, 8, 10], title="Image-derived scars"); ax[1].legend(loc="upper center")
if r8l:
    for m, st in ((1, "-"), (10, "--")):
        p = sorted((q["offset_mm"], q["worst_power"]) for q in r8l if q["noise"] == (.1 if not QUICK else .05) and q["probes"] == m)
        ax[2].plot(*zip(*p), st, marker="o", ms=4, color="k", label=f"{m} probe{'s' if m > 1 else ''}")
    ax[2].axhline(.95, color="0.6", lw=.7, ls=":"); ax[2].set(xlabel="registration offset (mm)", ylabel="worst-case power", ylim=(-.03, 1.05), title="Lesion probe, 10% noise"); ax[2].legend(loc="lower left")
for i, l in enumerate("abc"): ax[i].text(-.2, 1.06, l, transform=ax[i].transAxes, fontweight="bold", fontsize=10)
fig.savefig(OUT / "revision2b_figure.png", dpi=400); fig.savefig(OUT / "revision_main_figure.pdf"); print("wrote figure")
