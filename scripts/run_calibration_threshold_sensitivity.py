"""Phase 6, Ablation C: is Phase 3's G_matched choice knife-edge on its two
calibration thresholds?

Phase 3 (scripts/run_phase3_design_rule.py) does not anneal the KAN grid --
src/training/grid_anneal.py is an unimplemented stub, and Phase 3 picks two
FIXED grids (G_naive, G_matched) once at calibration and reuses them
everywhere. G_matched is chosen by pick_matched_G (imported unmodified),
which depends on exactly two hand-picked thresholds: rel_l2_threshold=0.1
and fbr_threshold=0.05. This script re-derives G_matched over a neighborhood
of those two thresholds using the 12 calibration logs Phase 3 already wrote
to disk (results/phase3_design_rule/logs/healthy_D1.0_grid128_calib_G*_seed*.json)
-- zero retraining, pure re-derivation from cached data.

G_naive is not part of this sweep: it depends only on certificate_pass
(ratio ell_c/w >= 1, no free threshold), so it is constant across the whole
threshold grid by construction -- reported once, not swept.

Usage:
    python scripts/run_calibration_threshold_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase3_design_rule import CALIBRATION_G, CALIBRATION_SEEDS, pick_matched_G

CALIB_LOG_DIR = REPO_ROOT / "results" / "phase3_design_rule" / "logs"
OUT_DIR = REPO_ROOT / "results" / "calibration_threshold_sensitivity"
(OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

REL_L2_THRESHOLDS = [0.05, 0.075, 0.10, 0.125, 0.15, 0.20]
FBR_THRESHOLDS = [0.01, 0.025, 0.05, 0.075, 0.10]
CHOSEN_POINT = (0.10, 0.05)  # Phase 3's actual (rel_l2_threshold, fbr_threshold)


def load_calibration_rows() -> list[dict]:
    rows = []
    for G in CALIBRATION_G:
        for seed in CALIBRATION_SEEDS:
            path = CALIB_LOG_DIR / f"healthy_D1.0_grid128_calib_G{G}_seed{seed}.json"
            if not path.exists():
                raise FileNotFoundError(f"Missing cached Phase 3 calibration log: {path} -- run scripts/run_phase3_design_rule.py's calibration step first.")
            rows.append(json.loads(path.read_text()))
    return rows


def main() -> None:
    rows = load_calibration_rows()
    print(f"Loaded {len(rows)} cached Phase 3 calibration logs (G={CALIBRATION_G}, seeds={CALIBRATION_SEEDS}) -- no retraining.")

    by_G = defaultdict(list)
    for r in rows:
        by_G[r["G"]].append(r)

    pass_rate_by_G = {G: float(np.mean([g["certificate_pass"] for g in grp])) for G, grp in sorted(by_G.items())}
    passing = [G for G, p in pass_rate_by_G.items() if p >= 0.5]
    G_naive = min(passing) if passing else min(by_G)
    print(f"G_naive = {G_naive} (constant across the whole threshold grid -- depends only on certificate_pass, no free threshold)")

    grid = np.full((len(FBR_THRESHOLDS), len(REL_L2_THRESHOLDS)), np.nan)
    grid_rows = []
    for i, fbr_t in enumerate(FBR_THRESHOLDS):
        for j, rel_l2_t in enumerate(REL_L2_THRESHOLDS):
            G_matched = pick_matched_G(by_G, rel_l2_threshold=rel_l2_t, fbr_threshold=fbr_t)
            if G_matched is None:
                G_matched = max(by_G)
            grid[i, j] = G_matched
            grid_rows.append({"rel_l2_threshold": rel_l2_t, "fbr_threshold": fbr_t, "G_matched": int(G_matched)})

    with open(OUT_DIR / "grid.csv", "w") as f:
        f.write("rel_l2_threshold,fbr_threshold,G_matched\n")
        for r in grid_rows:
            f.write(f"{r['rel_l2_threshold']},{r['fbr_threshold']},{r['G_matched']}\n")

    chosen_rel_l2, chosen_fbr = CHOSEN_POINT
    chosen_G_matched = pick_matched_G(by_G, rel_l2_threshold=chosen_rel_l2, fbr_threshold=chosen_fbr)
    if chosen_G_matched is None:
        chosen_G_matched = max(by_G)
    n_total = grid.size
    n_same = int(np.sum(grid == chosen_G_matched))
    stable_fraction = n_same / n_total
    print(f"Chosen point (rel_l2_threshold={chosen_rel_l2}, fbr_threshold={chosen_fbr}) -> G_matched={chosen_G_matched}")
    print(f"Same G_matched at {n_same}/{n_total} ({stable_fraction:.1%}) of the tested neighborhood")

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(grid, cmap="viridis", origin="lower", aspect="auto")
    ax.set_xticks(range(len(REL_L2_THRESHOLDS)))
    ax.set_xticklabels(REL_L2_THRESHOLDS)
    ax.set_yticks(range(len(FBR_THRESHOLDS)))
    ax.set_yticklabels(FBR_THRESHOLDS)
    ax.set_xlabel("rel_l2_threshold")
    ax.set_ylabel("fbr_threshold")
    ax.set_title("G_matched over the Phase 3 calibration-threshold neighborhood")
    chosen_j = REL_L2_THRESHOLDS.index(chosen_rel_l2)
    chosen_i = FBR_THRESHOLDS.index(chosen_fbr)
    ax.plot(chosen_j, chosen_i, marker="*", markersize=20, color="red", markeredgecolor="black", label="Phase 3's chosen thresholds")
    for i in range(len(FBR_THRESHOLDS)):
        for j in range(len(REL_L2_THRESHOLDS)):
            ax.text(j, i, int(grid[i, j]), ha="center", va="center", color="white", fontsize=9)
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=ax, label="G_matched")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figures" / "g_matched_heatmap.png", dpi=150)
    plt.close(fig)

    verdict = (
        f"STABLE: G_matched={chosen_G_matched} holds across {stable_fraction:.0%} of the tested threshold neighborhood -- not knife-edge."
        if stable_fraction >= 0.5 else
        f"KNIFE-EDGE: G_matched={chosen_G_matched} at the chosen thresholds holds for only {stable_fraction:.0%} of the tested neighborhood -- sensitive to the exact threshold choice."
    )
    print(verdict)

    report = f"""# Ablation C: Phase 3 calibration-threshold sensitivity

Substitutes for "anneal-schedule sensitivity": Phase 3 never anneals the KAN
grid (`src/training/grid_anneal.py` is an unimplemented stub); it picks two
FIXED grids once via calibration. `G_naive` depends only on
`certificate_pass` (no free threshold) and is constant at **G_naive={G_naive}**
across this entire sweep, by construction. `G_matched`
(`pick_matched_G`, `scripts/run_phase3_design_rule.py:353`) is the one
threshold-dependent design choice -- this ablation is its knife-edge test.

Re-derived from the 12 cached Phase 3 calibration logs
(`results/phase3_design_rule/logs/healthy_D1.0_grid128_calib_G*_seed*.json`,
G={CALIBRATION_G}, seeds={CALIBRATION_SEEDS}) -- no retraining.

Swept `rel_l2_threshold` in {REL_L2_THRESHOLDS} x `fbr_threshold` in
{FBR_THRESHOLDS} ({len(REL_L2_THRESHOLDS) * len(FBR_THRESHOLDS)} combinations).

Phase 3's actual chosen thresholds: `rel_l2_threshold={chosen_rel_l2}`,
`fbr_threshold={chosen_fbr}` -> **G_matched={chosen_G_matched}**.

Same `G_matched` at **{n_same}/{n_total} ({stable_fraction:.1%})** of the
tested neighborhood (see `figures/g_matched_heatmap.png`, `grid.csv`).

**Conclusion: {verdict}**
"""
    (OUT_DIR / "report.md").write_text(report)
    print(f"\nWrote {OUT_DIR / 'report.md'}, {OUT_DIR / 'grid.csv'}, {OUT_DIR / 'figures' / 'g_matched_heatmap.png'}")


if __name__ == "__main__":
    main()
