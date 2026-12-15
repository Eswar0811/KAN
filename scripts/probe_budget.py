"""Probe budget with an error guarantee (manuscript Section 2.7 / 3.5, idea 2).

Test: m activation-time probes outside the scar compare measured and reported activation times
with a chi-square statistic. Measured time = true time + independent Gaussian error of standard
deviation sigma (a fraction of the total activation time). Reported times come from the alternative
twin (exact solution under its reported conductivity). Under "the twin is right" the statistic is
central chi-square(m); under "the twin is wrong by delta" it is noncentral with
lambda = sum (delta_i / sigma)^2. Power is evaluated at a 5% false-alarm rate.

Reported number = the smallest m with power >= 0.95, per alternative b, for four site rules:
  random_near  : random non-scar nodes within 5 mm of the scar            (expected power over draws)
  random_any   : random non-scar nodes anywhere
  best_oracle  : the m nodes with largest |delta|, chosen KNOWING the target twin (lower limit)
  best_heldout : sites chosen on the OTHER alternatives (design set), scored on the target (test set)
plus the worst-case guarantee: the smallest m at which the worst missed-block rate over the whole
family b in {0.05 ... 0.7} is <= 5% for each rule ("worst-case choice": greedy max-min over the family).
Assumes independent Gaussian errors and one pacing site; electrograms are not included here.

Usage:   python scripts/probe_budget.py          (needs results/atrium_slow_conduction/atrium_family.npz)
Writes results/probe_budget/probe_budget.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
IN = REPO_ROOT / "results/atrium_slow_conduction/atrium_family.npz"
OUT = REPO_ROOT / "results/probe_budget"
ALPHA, POWER, M_MAX, N_DRAW = 0.05, 0.95, 300, 200
SIGMAS = (0.01, 0.04)       # timing error as a fraction of total activation time
RNG = np.random.default_rng(0)


def power(lam: float, m: int) -> float:
    crit = stats.chi2.ppf(1 - ALPHA, m)
    return float(stats.ncx2.sf(crit, m, max(lam, 1e-12)))


def min_m_fixed_order(delta2_sorted_sites: np.ndarray, sigma: float) -> int | None:
    """Smallest m such that the first m sites (already ordered) reach the power."""
    lam = np.cumsum(delta2_sorted_sites) / sigma ** 2
    for m in range(1, min(M_MAX, len(lam)) + 1):
        if power(lam[m - 1], m) >= POWER:
            return m
    return None


def min_m_random(delta2: np.ndarray, sigma: float) -> int | None:
    """Smallest m whose expected power over random draws reaches the target."""
    if len(delta2) == 0:
        return None
    for m in list(range(1, 11)) + list(range(12, 41, 2)) + list(range(45, 101, 5)) + list(range(110, M_MAX + 1, 10)):
        if m > len(delta2):
            break
        pw = np.mean([power(delta2[RNG.choice(len(delta2), m, replace=False)].sum() / sigma ** 2, m) for _ in range(N_DRAW)])
        if pw >= POWER:
            return m
    return None


def main() -> None:
    if not IN.exists():
        sys.exit("run scripts/atrium_slow_conduction.py first")
    z = np.load(IN)
    bs = [float(b) for b in z["bs"]]
    t_full = float(z["t_full"])
    scar_nodes, d_scar, act_t = z["scar_nodes"], z["d_scar"], z["act_true"]    # d_scar in mm
    sites_ok = (~scar_nodes) & np.isfinite(act_t)                                 # any non-scar node may carry a probe
    # restrict to sites finite in every alternative
    for b in bs:
        sites_ok &= np.isfinite(z[f"act_b{b}"])
    idx_all = np.where(sites_ok)[0]
    near = idx_all[d_scar[idx_all] <= 5.0]                # non-scar nodes within 5 mm of the scar
    # delta (in units of total activation time) at every site for every alternative
    delta = {b: (z[f"act_b{b}"] - act_t) / t_full for b in bs}
    wrong = [b for b in bs if b < 1.0] + [1.0]            # 1.0 = healthy alternative
    res = {"sites_any": int(len(idx_all)), "sites_near_5mm": int(len(near)), "alpha": ALPHA, "power": POWER, "rows": []}
    for sigma in SIGMAS:
        for b in bs:
            d2_any = delta[b][idx_all] ** 2
            d2_near = delta[b][near] ** 2
            order = np.argsort(-d2_any)
            # design set: every OTHER alternative; best sites on their mean delta^2
            others = [o for o in bs if o != b]
            design_score = np.mean([delta[o][idx_all] ** 2 for o in others], axis=0)
            order_design = np.argsort(-design_score)
            res["rows"].append({
                "sigma_frac": sigma, "b": b,
                "random_near": min_m_random(d2_near, sigma), "random_any": min_m_random(d2_any, sigma),
                "best_oracle": min_m_fixed_order(d2_any[order], sigma),
                "best_heldout": min_m_fixed_order(d2_any[order_design], sigma),
                "max_abs_delta_pct": float(100 * np.max(np.abs(delta[b][idx_all]))),
                "rms_delta_pct": float(100 * np.sqrt(np.mean(d2_any))),
            })
            print(res["rows"][-1], flush=True)

    # worst-case guarantee over the slow family: greedy max-min site choice
    fam = [b for b in bs if b < 1.0]
    res["worst_case"] = []
    for sigma in SIGMAS:
        chosen, lam = [], {b: 0.0 for b in fam}
        found = None
        remaining = set(range(len(idx_all)))
        for m in range(1, M_MAX + 1):
            best_j, best_val = None, -1.0
            for j in list(remaining)[:20000]:
                v = min(lam[b] + (delta[b][idx_all[j]] / sigma) ** 2 for b in fam)
                if v > best_val:
                    best_j, best_val = j, v
            remaining.discard(best_j); chosen.append(int(idx_all[best_j]))
            for b in fam:
                lam[b] += (delta[b][idx_all[best_j]] / sigma) ** 2
            if min(power(lam[b], m) for b in fam) >= POWER:
                found = m
                break
        res["worst_case"].append({"sigma_frac": sigma, "m_minimax_all_slow_alternatives": found})
        print(res["worst_case"][-1], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe_budget.json").write_text(json.dumps(res, indent=1))
    show = lambda v: ">300" if v is None else str(v)  # noqa: E731
    md = ["# Probe budget (probes needed for 95% power at 5% false alarm)", "",
          "| timing error | b (reported scar conductivity) | random, within 5 mm of scar | random, anywhere | best sites (oracle, lower limit) | best sites (held-out design) | RMS delta (% of total) |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["rows"]:
        md.append(f"| {100 * r['sigma_frac']:.0f}% | {r['b']} | {show(r['random_near'])} | {show(r['random_any'])} | "
                  f"{show(r['best_oracle'])} | {show(r['best_heldout'])} | {r['rms_delta_pct']:.2f} |")
    md += ["", "Worst case over all slow alternatives (b < 1), greedy max-min site choice:", ""]
    for w in res["worst_case"]:
        md.append(f"- timing error {100 * w['sigma_frac']:.0f}%: {show(w['m_minimax_all_slow_alternatives'])} probes")
    md += ["", "Oracle best sites were chosen knowing the target twin and are a lower limit. Independent Gaussian errors assumed."]
    (OUT / "probe_budget.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
