"""Revision 2: one readable file, one figure, one numbers file."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rev.core import *

def get(n):
    f = OUT / f"{n}{'_quick' if QUICK else ''}.json"
    return json.loads(f.read_text()) if f.exists() else None
def table(head, rows): return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]
f2 = lambda x: "none" if x is None else f"{x:.2f}" if isinstance(x, float) else str(x)
md = ["# Revision 2 results" + (" (QUICK TEST, not for the paper)" if QUICK else ""), "",
      "All entries are exploratory: designed after the earlier results on the same atrium. See each script's docstring for the exact test.", ""]
r2, r5, r7b, r7c, r8 = (get(n) for n in ("fix2_probe_scaling", "fix5b_discrimination", "fix7b_lge_scar", "fix7c_lge_human_cell", "fix8_misregistered_probe"))
if r2:
    md += ["## Fix 2. Probes for 95 % worst-case power (none = not reached by 3,000)", ""] + table(
        ["pool", "timing SD ms", "position SD mm", "omnibus", "optimal", "optimal, clock unknown"],
        [[q["pool"], q["timing_sd_ms"], q["position_sd_mm"], f2(q["m95_omnibus"]), f2(q["m95_optimal"]), f2(q["m95_optimal_shared_error"])] for q in r2])
if r5:
    md += ["## Fix 5b, re-read. Share of repeats called 'block' (mean over the fibre fields; plain twin, not mismatch-aware)", ""] + table(
        ["fibre SD deg", "correction fields", "probes", "real block", "slow tissue", "gap mean", "gap max"],
        [[q["fibre_sd_deg"], q["correction_fields"], q["probes"], f2(q["block_called_block"]), f2(q["slow_called_block"]), f2(q["gap_mean"]), f2(q["gap_max"])]
         for q in r5 if not q["mismatch_aware"]])
for title, r in (("Fix 7b. LGE scars, Aliev-Panfilov (remote ms, block vs slow scar b)", r7b), ("Fix 7c. LGE scars, human atrial cell (remote ms)", r7c)):
    if r:
        ok = [q for q in r if "remote_ms" in q]
        md += [f"## {title}", ""] + table(["case", "k SD", "scar share of wall", "largest patch mm2", "blocked nodes", "b=0.05", "b=0.1", "b=0.4", "b=0.7", "scar not fully active, b=0.1"],
            [[q["case"][:10], q["k_sd"], f2(q["scar_share_of_wall"]), f2(q["largest_patch_mm2"]), q["blocked_nodes"], f2(q["remote_ms"]["0.05"]), f2(q["remote_ms"]["0.1"]),
              f2(q["remote_ms"]["0.4"]), f2(q["remote_ms"]["0.7"]), q["inactive_scar_nodes"]["0.1"]] for q in ok])
        md += [f"Atria where b = 0.4 differs from block by more than 2.2 ms: {sum((q['remote_ms']['0.4'] or 0) > 2.2 for q in ok)} of {len(ok)}.", ""]
if r8:
    md += ["## Fix 8. Lesion probes with a registration offset, worst-case power", ""] + table(["noise", "offset mm", "1 probe", "3", "5", "10"],
        [[n, d] + [f2(next((q["worst_power"] for q in r8 if (q["noise"], q["offset_mm"], q["probes"]) == (n, d, m)), None)) for m in (1, 3, 5, 10)]
         for n in sorted({q["noise"] for q in r8}) for d in sorted({q["offset_mm"] for q in r8})])
(OUT / "REVISION2_RESULTS.md").write_text("\n".join(md)); print("\n".join(md))

# ---- figure: (a) block vs slow tissue called block, (b) remote difference in ten patient atria, (c) lesion probe power vs offset
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2), layout="constrained")
if r5:
    q = next(q for q in r5 if q["fibre_sd_deg"] == 15 and q["correction_fields"] == 10 and q["probes"] == 1000 and not q["mismatch_aware"])
    for f in q["per_field"]: ax[0].plot([0, 1], [f["block"], f["slow"]], "-o", color="0.55", lw=.8, ms=3)
    ax[0].plot([0, 1], [q["block_called_block"], q["slow_called_block"]], "-s", color="k", lw=2)
    ax[0].set(xticks=[0, 1], xticklabels=["blocked", "slow"], ylabel="share of repeats called 'block'", ylim=(0, 1), title="(a) 15° fibre error", xlim=(-.3, 1.3))
if r7b and r7c:
    # an atrium is comparable when the blocked and slow runs activate (almost) the same remote nodes; others are drawn as grey crosses
    def comparable(q):
        v = q["remote_ms"].get("0.4"); os_ = (q.get("remote_one_sided") or {}).get("0.4")
        return v is not None and os_ is not None and os_ <= 0.10 * q["remote_nodes"]
    for r, lab, mk in ((r7b, "Aliev-Panfilov", "o"), (r7c, "human atrial cell", "s")):
        rows_ = [(i, q) for i, q in enumerate(r) if "remote_ms" in q and q["remote_ms"].get("0.4") is not None]
        good = [(i, q["remote_ms"]["0.4"]) for i, q in rows_ if comparable(q)]
        bad = [(i, q["remote_ms"]["0.4"]) for i, q in rows_ if not comparable(q)]
        if good: ax[1].plot(*zip(*good), mk, color="k", mfc="none" if mk == "s" else "k", label=lab + ", b = 0.4")
        if bad: ax[1].plot(*zip(*bad), "x", color="0.6", ms=5, label="runs not comparable" if mk == "o" else None)
    ax[1].axhline(2.2, ls="--", color="0.5", lw=.8); ax[1].set(yscale="log", xlabel="patient atrium", ylabel="remote difference, ms", title="(b) LGE scar", ylim=(1e-3, 1e3))
    ax[1].legend(frameon=False, fontsize=6.5, loc="lower right")
if r8:
    for n, st_ in ((.05, "-"), (.2, "--")):
        for m, c in ((1, "k"), (10, "0.5")):
            pts_ = sorted((q["offset_mm"], q["worst_power"]) for q in r8 if q["noise"] == n and q["probes"] == m)
            if pts_: ax[2].plot(*zip(*pts_), st_, color=c, marker="o", ms=3, label=f"{m} probe{'s' if m > 1 else ''}, noise {int(n * 100)}%")
    ax[2].axhline(.95, lw=.6, color="0.7"); ax[2].set(xlabel="placement error, mm", ylabel="worst-case power", ylim=(0, 1.02), title="(c) lesion probe"); ax[2].legend(frameon=False, fontsize=6.5)
fig.savefig(OUT / "revision_main_figure.png", dpi=300); fig.savefig(OUT / "revision_main_figure.pdf"); plt.close(fig)

# ---- numbers file for results/paper_numbers.json: every entry {value, status, source, note}
SRC = lambda n: f"results/kaggle_revision2/{n}.json"; num = {}
def put(key, value, src, note): num[key] = dict(value=value, status="exploratory", source=SRC(src), note=note)
for q in r2 or []:
    t = f"{q['pool'].split(' (')[0].replace(' ', '_')}_t{q['timing_sd_ms']}ms_pos{q['position_sd_mm']}mm"
    for k in ("omnibus", "optimal", "optimal_shared_error"):
        put(f"fix2_m95_{k}_{t}", q[f"m95_{k}"], "fix2_probe_scaling", "probes for 95 % worst-case power over b = 0.05-0.7; None = not reached by 3,000")
for q in r5 or []:
    if q["mismatch_aware"]: continue
    t = f"sd{q['fibre_sd_deg']}_K{q['correction_fields']}_n{q['probes']}"
    put(f"fix5b_block_called_block_{t}", q["block_called_block"], "fix5b_discrimination", "mean over 8 fibre fields")
    put(f"fix5b_slow_called_block_{t}", q["slow_called_block"], "fix5b_discrimination", "mean over 8 fibre fields")
    put(f"fix5b_gap_mean_{t}", q["gap_mean"], "fix5b_discrimination", "mean absolute gap over 8 fibre fields"); put(f"fix5b_gap_max_{t}", q["gap_max"], "fix5b_discrimination", "largest gap over 8 fibre fields")
for nm, r in (("fix7b", r7b), ("fix7c", r7c)):
    ok = [q for q in r or [] if "remote_ms" in q]
    if ok:
        put(f"{nm}_atria", len(ok), nm_file := {"fix7b": "fix7b_lge_scar", "fix7c": "fix7c_lge_human_cell"}[nm], "patient atria with a simulated LGE scar")
        for b in ("0.05", "0.1", "0.4", "0.7"):
            v = [q["remote_ms"][b] for q in ok if q["remote_ms"][b] is not None]
            put(f"{nm}_atria_above_2p2ms_b{b}", int(sum(x > 2.2 for x in v)), nm_file, f"atria where remote difference between block and b = {b} exceeds 2.2 ms"); put(f"{nm}_max_remote_ms_b{b}", max(v) if v else None, nm_file, "largest remote difference over the atria")
        put(f"{nm}_atria_b01_fully_active", int(sum(q["inactive_scar_nodes"]["0.1"] == 0 for q in ok)), nm_file, "atria where the b = 0.1 scar activates completely")
        v = [q["remote_ms"]["0.1"] for q in ok if q["inactive_scar_nodes"]["0.1"] == 0 and q["remote_ms"]["0.1"] is not None]
        put(f"{nm}_max_remote_ms_b0.1_fully_active", max(v) if v else None, nm_file, "largest remote difference among those atria")
for q in r8 or []:
    put(f"fix8_power_noise{q['noise']}_offset{q['offset_mm']}mm_probes{q['probes']}", q["worst_power"], "fix8_misregistered_probe", "worst case over b and offset direction; 5 % false alarms")
(OUT / "revision2_numbers.json").write_text(js(num, indent=1)); print(len(num), "numbers written")
