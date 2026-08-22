"""Phase 6, Ablation A: D-aware vs D-blind gradient-correlation estimator.

Mechanism question, not a certificate rescue: does the correlation-length
estimator *seeing* the true local D -- not the model, which never takes D as
an input; only the diagnostic probe's physics_residual call
(src/diagnostics/gradient_engine.py:compute_gradient_matrix) does -- cause
ell_c to track the physical front width w = sqrt(D/k) across heterogeneous
tissue? Or does ell_c track w anyway, driven by something else (e.g. spatial
position alone, since D is spatially structured)?

Extends scripts/run_certificate_investigation.py's Part 3 (3 named regions:
wavefront/ischemic_patch/healthy_tissue) to ~6 quantile bins of the D field
itself, for a real rank-correlation test instead of n=3. Reuses, unmodified:
src/diagnostics/{correlation_length,certificate,gradient_engine}.py,
src/diagnostics/stability_probe.py's build_chebykan, the existing trained
checkpoint (results/grid_sweep/models/degree12_seed0.pt) and reference
dataset -- no retraining, no source edits. The only "D-blind" manipulation
is replacing points["D"] with one global constant before calling
compute_correlation_length -- a script-local change, not a change to any
diagnostic module.

Usage:
    python scripts/run_d_awareness_ablation.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_flagship_experiments import REF_CFG
from src.diagnostics.certificate import certificate, front_width
from src.diagnostics.correlation_length import compute_correlation_length
from src.diagnostics.stability_probe import build_chebykan
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain

OUT_DIR = REPO_ROOT / "results" / "d_awareness_ablation"
(OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

N_BINS = 6
N_POINTS_PER_BIN = 40
CORR_N_BINS = 8  # distance-binning inside compute_correlation_length, matches Part 3's local-region calls


def main() -> None:
    ds_cfg = REF_CFG["dataset"]
    train_run = select_run(REPO_ROOT / ds_cfg["data_dir"], ds_cfg["split"], **ds_cfg["select"])
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**REF_CFG["model_params"])
    stim = StimulusProtocol(**REF_CFG["stimulus"])

    ckpt = torch.load(REPO_ROOT / "results" / "grid_sweep" / "models" / "degree12_seed0.pt", map_location="cpu", weights_only=False)
    model = build_chebykan(tuple(REF_CFG["model"]["hidden_dims"]), 12, domain, REF_CFG["model"]["init_scheme"], tuple(REF_CFG["model"]["output_bound"]), seed=0)
    model.load_state_dict(ckpt["model_state"])

    # Same mid-activation frame selection as run_certificate_investigation.py's Part 3.
    max_per_frame = ref["V"].reshape(n_frames, -1).max(axis=1)
    active_frames = np.where(max_per_frame > 0.5)[0]
    if len(active_frames) == 0:
        raise RuntimeError("Reference run never activates -- can't locate an activation frame to probe.")
    t_idx = int(active_frames[len(active_frames) // 2])
    t_probe = float(ref["t"][t_idx])

    D_field = ref["D"]
    D_flat = D_field.flatten()
    D_global_mean = float(D_flat.mean())  # the single constant used for the "D-blind" variant, everywhere

    # Log-spaced (not quantile) bins: the D field is bimodal (~75% of pixels
    # within 10% of D_healthy=1.0, per its own manifest), so quantile bins
    # would put 3+ of N_BINS entirely inside that near-degenerate plateau and
    # starve the physically interesting ischemic/transition range of any
    # coverage -- log-spacing across [D_min, D_max] gives even coverage of
    # the heterogeneity this ablation exists to probe.
    edges = np.geomspace(D_flat.min(), D_flat.max(), N_BINS + 1)
    rng = np.random.default_rng(0)

    rows = []
    for b in range(N_BINS):
        lo, hi = edges[b], edges[b + 1]
        mask = (D_flat >= lo) & (D_flat <= hi) if b == 0 else (D_flat > lo) & (D_flat <= hi)
        idx_flat = np.where(mask)[0]
        if len(idx_flat) < N_POINTS_PER_BIN:
            raise RuntimeError(f"Bin {b} ([{lo:.5g},{hi:.5g}]) only has {len(idx_flat)} pixels, need >= {N_POINTS_PER_BIN}.")
        chosen = rng.choice(idx_flat, size=N_POINTS_PER_BIN, replace=False)
        iy, ix = np.unravel_index(chosen, D_field.shape)

        x = (ix * ref["dx"]).astype(float)
        y = (iy * ref["dx"]).astype(float)
        t = np.full(N_POINTS_PER_BIN, t_probe)
        D_true = D_field[iy, ix].astype(float)
        D_mean_bin = float(D_true.mean())

        points_aware = {"x": x, "y": y, "t": t, "D": D_true}
        points_blind = {"x": x, "y": y, "t": t, "D": np.full(N_POINTS_PER_BIN, D_global_mean)}

        corr_aware = compute_correlation_length(model, points_aware, params, stim, domain.Lx, n_bins=CORR_N_BINS, method="threshold", batch_size=32, device="cpu")
        corr_blind = compute_correlation_length(model, points_blind, params, stim, domain.Lx, n_bins=CORR_N_BINS, method="threshold", batch_size=32, device="cpu")

        w_bin = front_width(D_mean_bin, params.k)
        cert_aware = certificate(corr_aware["ell_c"], D_mean_bin, params.k)
        cert_blind = certificate(corr_blind["ell_c"], D_mean_bin, params.k)

        row = {
            "bin": b, "D_mean": D_mean_bin, "D_range": (float(lo), float(hi)), "w": w_bin,
            "ell_c_aware": corr_aware["ell_c"], "ell_c_blind": corr_blind["ell_c"],
            "ratio_aware": cert_aware["ratio"], "ratio_blind": cert_blind["ratio"],
        }
        rows.append(row)
        print(f"  bin {b}: D_mean={D_mean_bin:.5g}, w={w_bin:.4g}, ell_c_aware={corr_aware['ell_c']:.4g}, ell_c_blind={corr_blind['ell_c']:.4g}")

    with open(OUT_DIR / "bins.csv", "w") as f:
        f.write("bin,D_mean,w,ell_c_aware,ell_c_blind,ratio_aware,ratio_blind\n")
        for r in rows:
            f.write(f"{r['bin']},{r['D_mean']},{r['w']},{r['ell_c_aware']},{r['ell_c_blind']},{r['ratio_aware']},{r['ratio_blind']}\n")

    ws = np.array([r["w"] for r in rows])
    ell_c_aware = np.array([r["ell_c_aware"] for r in rows])
    ell_c_blind = np.array([r["ell_c_blind"] for r in rows])
    finite_aware = np.isfinite(ws) & np.isfinite(ell_c_aware)
    finite_blind = np.isfinite(ws) & np.isfinite(ell_c_blind)

    rho_aware, p_aware = spearmanr(ws[finite_aware], ell_c_aware[finite_aware]) if finite_aware.sum() >= 3 else (float("nan"), float("nan"))
    rho_blind, p_blind = spearmanr(ws[finite_blind], ell_c_blind[finite_blind]) if finite_blind.sum() >= 3 else (float("nan"), float("nan"))
    print(f"\nSpearman(ell_c, w): D-aware rho={rho_aware:.3f} (p={p_aware:.3f}, n={int(finite_aware.sum())}); D-blind rho={rho_blind:.3f} (p={p_blind:.3f}, n={int(finite_blind.sum())})")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ws, ell_c_aware, "o-", label=f"D-aware (Spearman rho={rho_aware:.2f})")
    ax.plot(ws, ell_c_blind, "s--", label=f"D-blind (Spearman rho={rho_blind:.2f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("physical front width w = sqrt(D/k) (per D-quantile bin)")
    ax.set_ylabel("gradient-correlation length ell_c")
    ax.set_title("Ablation A: does ell_c track w only when the estimator sees D?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figures" / "ell_c_vs_w.png", dpi=150)
    plt.close(fig)

    aware_tracks = np.isfinite(rho_aware) and abs(rho_aware) >= 0.6
    blind_tracks = np.isfinite(rho_blind) and abs(rho_blind) >= 0.6
    if aware_tracks and not blind_tracks:
        verdict = f"D-visibility is mechanistically required: D-aware ell_c ranks with w (rho={rho_aware:.2f}) but D-blind does not (rho={rho_blind:.2f})."
    elif aware_tracks and blind_tracks:
        verdict = f"D-visibility is NOT required: both D-aware (rho={rho_aware:.2f}) and D-blind (rho={rho_blind:.2f}) ell_c track w -- tracking is likely driven by spatial position, not D itself."
    elif not aware_tracks:
        verdict = f"Neither variant tracks w cleanly (D-aware rho={rho_aware:.2f}, D-blind rho={rho_blind:.2f}) -- no mechanism claim is supported by this probe."
    else:
        verdict = f"D-aware rho={rho_aware:.2f}, D-blind rho={rho_blind:.2f} -- inconclusive by the |rho|>=0.6 threshold used here."
    print(f"\n{verdict}")

    report = f"""# Ablation A: D-aware vs D-blind gradient-correlation estimator

Mechanism question: does the correlation-length estimator seeing the true
local D (not the model -- no model in this repo takes D as an input; only
the probe's `physics_residual` call does, via
`src/diagnostics/gradient_engine.py:compute_gradient_matrix`) cause `ell_c`
to track the physical front width `w = sqrt(D/k)` across heterogeneous
tissue?

Reused unmodified: the trained ChebyKAN checkpoint
(`results/grid_sweep/models/degree12_seed0.pt`), the ischemic reference
dataset, `compute_correlation_length`/`certificate`/`front_width`. No
retraining. `{N_BINS}` log-spaced D-value bins of the reference run's D field
(`{N_POINTS_PER_BIN}` points/bin), each probed twice: **D-aware** (true
per-point local D, unmodified estimator) and **D-blind** (every point's D
replaced by the single global mean D={D_global_mean:.4g}, everything else
identical -- a script-local substitution, not a change to any diagnostic
module).

| bin | D_mean | w | ell_c (D-aware) | ell_c (D-blind) |
|---|---|---|---|---|
""" + "\n".join(
        f"| {r['bin']} | {r['D_mean']:.4g} | {r['w']:.4g} | {r['ell_c_aware']:.4g} | {r['ell_c_blind']:.4g} |" for r in rows
    ) + f"""

Spearman rank correlation of `ell_c` against `w` across the {N_BINS} bins:
**D-aware rho={rho_aware:.3f}** (p={p_aware:.3f}), **D-blind rho={rho_blind:.3f}** (p={p_blind:.3f}).
See `figures/ell_c_vs_w.png`, raw numbers in `bins.csv`.

**Conclusion: {verdict}**
"""
    (OUT_DIR / "report.md").write_text(report)
    print(f"\nWrote {OUT_DIR / 'report.md'}, {OUT_DIR / 'bins.csv'}, {OUT_DIR / 'figures' / 'ell_c_vs_w.png'}")


if __name__ == "__main__":
    main()
