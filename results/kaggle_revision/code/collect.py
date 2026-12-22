"""Put every finished result into one readable file and one figure."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rev.core import *

def get(n):
    f = OUT / f"{n}{'_quick' if QUICK else ''}.json"
    return json.loads(f.read_text()) if f.exists() else None
def table(head, rows): return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]
f2 = lambda x: "none" if x is None else f"{x:.2f}" if isinstance(x, float) else str(x)
md = ["# Revision results" + (" (QUICK TEST, not for the paper)" if QUICK else ""), ""]
if r := get("fix1_physics_twins"):
    md += ["## Fix 1. Residual contrast, mean [95 % interval]", ""] + table(["training", "reference", "fixed", "adjusted", "seeds flagged"],
        [[k] + ["%.2f [%.2f, %.2f]" % tuple(v[f"K_own_{q}"]) for q in ("reference", "fixed", "adjusted")] + [v["seeds_adjusted_flagged"]] for k, v in r["summary"].items()])
if r := get("fix2_probe_scaling"):
    md += ["## Fix 2. Probes for 95 % worst-case power", ""] + table(["position SD mm", "timing SD ms", "pool", "omnibus test", "optimal test", "optimal, shared map error"],
        [[q["position_sd_mm"], q["timing_sd_ms"], q["pool"], f2(q["m95_omnibus"]), f2(q["m95_optimal"]), f2(q["m95_optimal_shared_error"])] for q in r])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True, layout="constrained")
    for a, p in zip(ax, (0, 2)):
        q = next(q for q in r if q["position_sd_mm"] == p and q["timing_sd_ms"] == 2.2 and q["pool"].startswith("remote")); w = np.array(q["power"])
        for c, l, st in ((1, "chi-square test", "-"), (2, "optimal test", "--"), (3, "optimal, shared map error", ":")): a.plot(w[:, 0], w[:, c], st, color="k", label=l)
        a.axhline(.95, lw=.6, color="0.6"); a.set(xscale="log", xlabel="number of remote probes", title=f"position error {p} mm per axis")
    ax[0].set_ylabel("worst-case power"); ax[1].legend(frameon=False, fontsize=8, loc="center left"); fig.savefig(OUT / "fix2_power.png", dpi=300); plt.close(fig)
if r := get("fix4_convergence"):
    md += ["## Fix 4. Mesh and time step", ""] + table(["nodes", "edge mm", "dt", "healthy total", "blocked mm2", "remote % b=0.2", "b=0.4", "b=1"],
        [[q["nodes"], f2(q["edge_mm"]), "%.5f" % q["dt"], f2(q["healthy_total"]), f2(q["blocked_area_mm2"])] + [f2(q["remote_pct"][k]) for k in ("0.2", "0.4", "1.0")] for q in r])
if r := get("fix5_independent_truth"):
    md += ["## Fix 5. Independent truth", ""] + table(["truth", "true b", "best b", "mismatch ms", "block vs 0.4 ms", "wrong and confident, 300 probes", "same, mismatch-aware", "3000 probes", "same, aware"],
        [[q["truth"], q["true_b"], q["best_b_all_nodes"], f2(q["model_mismatch_rms_ms"]), f2(q["signal_block_vs_04_ms"])] + [f2(q["probes"][k]["wrong_and_confident"]) for k in ("300", "300_aware", "3000", "3000_aware")] for q in r])
if r := get("fix6_human_atrial_plane"):
    ks = list(r[0]["remote_ms"]); md += ["## Fix 6. Human atrial plane, remote difference in ms", ""] + table(["dx mm", "blocked nodes, true"] + [f"b={k}" for k in ks],
        [[q["dx"], q["inactive_in_patch"][str(D_STAR)]] + [f2(q["remote_ms"][k]) for k in ks] for q in r])
if r := get("fix7_patchy_scar"):
    md += ["## Fix 7a. Patchy scar", ""] + table(["blocked share", "seed", "inactive nodes, true", "best uniform b", "remote ms", "lesion amplitude, abs ln"],
        [[q["blocked_fraction"], q["seed"], q["inactive_scar_nodes_true"], q["best_uniform_b"], f2(q["smallest_remote_ms"]), f2(q["lesion_amp_abs_ln_median"])] for q in r])
if r := get("fix7b_lge_scar"):
    md += ["## Fix 7b. LGE scar", ""] + table(["case", "k SD", "share of wall", "largest patch mm2", "blocked nodes", "remote ms b=0.05", "b=0.4", "smallest over b"],
        [[q["case"][:8], q["k_sd"], f2(q["scar_share_of_wall"]), f2(q["largest_patch_mm2"]), q["blocked_nodes"], f2(q["remote_ms"]["0.05"]), f2(q["remote_ms"]["0.4"]), f2(min(q["remote_ms"].values()))] for q in r])
if r := get("fix8_misregistered_probe"):
    md += ["## Fix 8. Lesion probes with a registration offset, worst-case power", ""] + table(["noise", "offset mm", "1 probe", "3", "5", "10"],
        [[n, d] + [f2(next(q["worst_power"] for q in r if (q["noise"], q["offset_mm"], q["probes"]) == (n, d, m))) for m in (1, 3, 5, 10)] for n in (.05, .1, .2) for d in (0, 2, 5, 10)])
if r := get("fix9_clinical_maps"):
    md += ["## Fix 9. Clinical maps", ""] + table(["map", "local LAT scatter ms (lower bound)", "scar mm2", "blocked nodes", "remote ms b=0.4", "smallest over b"],
        [[q["map"], f2(q["local_scatter_ms_median"]), f2(q.get("scar_area_mm2")), q.get("blocked_nodes"), f2(q.get("remote_ms", {}).get("0.4")), f2(min(q["remote_ms"].values()) if "remote_ms" in q else None)] for q in r])
(OUT / "REVISION_RESULTS.md").write_text("\n".join(md)); print("\n".join(md))
