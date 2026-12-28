"""Three figures from results_all.csv and the banks."""
import csv
from confirm.decide import *
from confirm.bank import OUT
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight", "font.family": "sans-serif"})
R = [r for r in csv.DictReader(open(OUT / "results_all.csv")) if r["method"] and (r["truth"] == "block" or float(r["b"]) >= PL.B_NEAR)]; C3 = ["#3B6FB6", "#D9822B", "#BDBDBD"]
def share(m, p, k, cond=None, truth=None, lib="ensemble"):
    q = [r for r in R if (r["method"], r["probes"], r["noise"], r["library"]) == (m, str(p), k, lib) and r["role"].startswith("test") and (cond is None or r["condition"] == cond) and (truth is None or r["truth"] == truth)]
    return [np.mean([float(r[z]) for r in q]) for z in ("correct", "wrong", "undecided")] if q else None
conds = list(dict.fromkeys(r["condition"] for r in R if r["role"].startswith("test"))); arms = [("timing", 300, "2.2ms", "300 remote timing probes"), ("amplitude", 10, "white10", "10 lesion probes: amplitude"), ("shape", 10, "white10", "10 lesion probes: shape")]
fig, ax = plt.subplots(1, 3, figsize=(7.2, .8 + .2 * len(conds)), sharey=True, layout="constrained")
for a, (m, p, k, t) in zip(ax, arms):
    v = np.array([share(m, p, k, c) or [0, 0, 0] for c in conds]); left = np.zeros(len(conds))
    for i, (n, h) in enumerate(zip(("correct", "wrong", "undecided"), ("", "///", ""))): a.barh(range(len(conds)), v[:, i], left=left, color=C3[i], hatch=h, edgecolor="white", lw=.4, label=n); left += v[:, i]
    a.set_title(t, loc="left", fontsize=8); a.set_xlabel("share of repeats"); a.set_xlim(0, 1)
ax[0].set_yticks(range(len(conds)), conds); ax[0].invert_yaxis(); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False); fig.savefig(OUT / "fig_confirm_conditions.png"); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), layout="constrained")
for a, z, t in ((ax[0], 0, "correct answers"), (ax[1], 1, "wrong answers")):
    for m, col, mk in (("shape", "#3B6FB6", "o"), ("amplitude", "#D9822B", "s")):
        for k, ls in (("white10", "-"), ("argo", "--")):
            y = [(p, share(m, p, k)) for p in PL.RULE["probes"]]; y = [(p, v[z]) for p, v in y if v]
            if y: a.plot(*zip(*y), ls, color=col, marker=mk, ms=4, label=f"{m}, {'10% white noise' if k == 'white10' else 'measured noise (ARGO)'}")
    a.set_xlabel("lesion probes"); a.set_ylabel(f"mean share, {t}"); a.set_ylim(-.03, 1.03)
ax[0].legend(frameon=False, fontsize=7); fig.savefig(OUT / "fig_confirm_probes.png"); plt.close(fig)
names = [x["name"] for x in PL.FIBER]; show = [n for n in ("nominal", "A_mix1", "dev_human") if n in names]; fig, ax = plt.subplots(1, len(show), figsize=(7.2, 2.2), layout="constrained", sharey=True)
for a, n in zip(np.atleast_1d(ax), show):
    z = load("fibernet", n); jb = int(np.argmin(abs(z["bs"] - PL.B_DESIGN[1])))
    for j, col, ls, lb in ((0, "#222222", "-", "block"), (jb, "#3B6FB6", "--", f"slow, b={z['bs'][jb]:g}")): e = z["egm"][j, 0]; a.plot(GRID, e / np.ptp(e), ls, color=col, label=lb)
    a.set_title(n, loc="left", fontsize=8); a.set_xlabel("time (ms)")
np.atleast_1d(ax)[0].set_ylabel("electrogram / own peak-to-peak"); np.atleast_1d(ax)[0].legend(frameon=False); fig.savefig(OUT / "fig_confirm_waveforms.png"); plt.close(fig); print("figures written")
