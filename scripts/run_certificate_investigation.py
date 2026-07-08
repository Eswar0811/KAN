"""Stage 8.5: certificate investigation and refinement study.

A falsification study, not a redesign: investigates *why* the physical
certificate (ell_c >= w, src/diagnostics/certificate.py, unmodified) failed to
discriminate successful from failed propagation in Stage 8's flagship
experiments, without changing the certificate itself. Reuses, unmodified:
src/diagnostics/{cardiac_metrics,certificate,correlation_length,
stability_probe}.py, src/solvers/aliev_panfilov_fd.py, and
scripts/run_flagship_experiments.py's compute_local_certificate_map.

Usage:
    python scripts/run_certificate_investigation.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
import gc
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_flagship_experiments import REF_CFG, compute_local_certificate_map
from src.diagnostics.cardiac_metrics import activation_time_map
from src.diagnostics.certificate import certificate, front_width
from src.diagnostics.correlation_length import compute_correlation_length
from src.diagnostics.stability_probe import build_chebykan
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain

OUT_ROOT = REPO_ROOT / "results" / "certificate_investigation"
DIRS = {name: OUT_ROOT / name for name in ["resolution_study", "local_analysis", "dimensionless_analysis"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

# Network-side ell_c held fixed throughout (a property of one trained network,
# not of the FD grid) -- same value used in Stage 8 Experiment D, from
# results/grid_sweep/logs/degree12_seed0.json.
ELL_C_FIXED = 2.256894406580643
K = 8.0  # AlievPanfilovParams.k default, matches the reference config

# Domain fixed physical size across resolutions; nx scales with dx to match.
DOMAIN_LX = 4.8
DX_VALUES = [0.30, 0.15, 0.075, 0.0375]
D_VALUES = [0.001, 0.002, 0.003, 0.005, 0.01]  # spans the Stage 5 block/no-block threshold (~0.0035)
T_TOTAL = 80.0
DT_BASE = 0.005  # at dx=0.15 (the Stage 8 baseline); scaled ~dx^2 for the others


def dx_to_dt(dx: float) -> float:
    return DT_BASE * (dx / 0.15) ** 2


# ---------------------------------------------------------------------------
# Part 1: resolution study
# ---------------------------------------------------------------------------


def run_part1_resolution_study() -> list[dict]:
    print("\n=== Part 1: Resolution Study ===")
    params = AlievPanfilovParams(k=K)
    stim = StimulusProtocol()

    rows = []
    for dx in DX_VALUES:
        nx = int(round(DOMAIN_LX / dx))
        dt = dx_to_dt(dx)
        for D in D_VALUES:
            cfg = SolverConfig(nx=nx, ny=nx, dx=dx, dt=dt, D_healthy=D, tissue_type="homogeneous", t_total=T_TOTAL, save_every=max(1, nx))
            solver = AlievPanfilovSolver(cfg, params, stim)
            result = solver.run()
            act_map = activation_time_map(result["V"], result["t"], threshold=0.5)
            blocked_frac = float(np.isnan(act_map).mean())
            blocked = bool(blocked_frac > 0.05)

            w = front_width(D, K)
            cert = certificate(ELL_C_FIXED, D, K)
            cells_per_front = w / dx

            row = {
                "dx": dx, "nx": nx, "dt": dt, "D": D,
                "blocked": blocked, "blocked_fraction": blocked_frac,
                "front_width": w, "cells_per_front": cells_per_front,
                "ell_c": ELL_C_FIXED, "certificate_ratio": cert["ratio"], "certificate_pass": cert["pass"],
            }
            rows.append(row)
            print(f"  dx={dx:.4f} (nx={nx}) D={D:.4f}: blocked={blocked} (frac={blocked_frac:.3f}), cells_per_front={cells_per_front:.3f}, certificate={'PASS' if cert['pass'] else 'FAIL'}")
            del solver, result
            gc.collect()

    with open(DIRS["resolution_study"] / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Does the block/no-block boundary (in D) converge as dx shrinks?
    fig, ax = plt.subplots(figsize=(7, 5))
    for dx in DX_VALUES:
        sub = [r for r in rows if r["dx"] == dx]
        Ds = [r["D"] for r in sub]
        fracs = [r["blocked_fraction"] for r in sub]
        ax.plot(Ds, fracs, "o-", label=f"dx={dx}")
    ax.set_xscale("log")
    ax.set_xlabel("conductivity D")
    ax.set_ylabel("blocked fraction (FD ground truth)")
    ax.set_title("Part 1: does the block boundary converge as dx shrinks?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIRS["resolution_study"] / "block_boundary_convergence.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for D in D_VALUES:
        sub = [r for r in rows if r["D"] == D]
        dxs = [r["dx"] for r in sub]
        cpf = [r["cells_per_front"] for r in sub]
        ax.plot(dxs, cpf, "o-", label=f"D={D}")
    ax.axhline(1.0, color="gray", linestyle="--", label="1 cell/front")
    ax.axhline(3.0, color="black", linestyle=":", label="3 cells/front")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("dx")
    ax.set_ylabel("cells per front (w / dx)")
    ax.set_title("Part 1: front resolution vs. grid spacing")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIRS["resolution_study"] / "cells_per_front_vs_dx.png", dpi=150)
    plt.close(fig)

    return rows


# ---------------------------------------------------------------------------
# Part 2: front width analysis (builds directly on Part 1 + Stage 8 data)
# ---------------------------------------------------------------------------


def run_part2_front_width_analysis(resolution_rows: list[dict]) -> dict:
    print("\n=== Part 2: Front Width Analysis ===")

    # Pull in the Stage 8 experiments' actual (dx, D) combinations for a
    # unified table alongside the new resolution-study points.
    stage8_points = [
        {"source": "ExpA_healthy", "dx": 0.15, "D": 1.0},
        {"source": "ExpB_D_ischemic", "dx": 0.15, "D": 0.0021878721627369116},
    ]
    rows = []
    for p in stage8_points:
        w = front_width(p["D"], K)
        rows.append({**p, "front_width": w, "cells_per_front": w / p["dx"], "certificate_pass": certificate(ELL_C_FIXED, p["D"], K)["pass"]})
    for r in resolution_rows:
        rows.append({"source": "resolution_study", "dx": r["dx"], "D": r["D"], "front_width": r["front_width"], "cells_per_front": r["cells_per_front"], "certificate_pass": r["certificate_pass"], "blocked": r["blocked"]})

    with open(DIRS["resolution_study"] / "cells_per_front_all_experiments.csv", "w", newline="") as f:
        fieldnames = sorted({k for r in rows for k in r.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    under_resolved = [r for r in rows if r["cells_per_front"] < 1.0]
    print(f"  {len(under_resolved)}/{len(rows)} (dx, D) combinations have cells_per_front < 1 (front narrower than one grid cell)")
    always_pass = all(r["certificate_pass"] for r in rows)
    print(f"  certificate_pass is {'always True' if always_pass else 'mixed'} across all {len(rows)} points regardless of cells_per_front")
    print("  -> cells_per_front does NOT directly drive certificate_pass (that's ell_c/w, independent of dx);")
    print("     it instead measures whether the *FD ground truth itself* resolves the front being tested against.")

    return {"rows": rows, "n_under_resolved": len(under_resolved), "n_total": len(rows), "certificate_always_passes": always_pass}


# ---------------------------------------------------------------------------
# Part 3: local certificate validation (wavefront vs. ischemic patch vs. healthy)
# ---------------------------------------------------------------------------


def run_part3_local_validation() -> dict:
    print("\n=== Part 3: Local Certificate Validation ===")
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

    # Locate the wavefront at a representative mid-activation time: the
    # level-set V ~ 0.5 (the same threshold used everywhere else in this
    # project for "activated"), from the true FD reference (not the model's
    # own prediction, so this is an independent, ground-truth-anchored probe).
    # The AP model returns to quiescent baseline after the refractory period
    # (here: active only for frames ~5-297 of 2001, t~0.6-37 of 250), so pick
    # the frame with the most V~0.5 crossings rather than a fixed fraction of
    # n_frames, which can land well past the wave entirely.
    max_per_frame = ref["V"].reshape(n_frames, -1).max(axis=1)
    active_frames = np.where(max_per_frame > 0.5)[0]
    if len(active_frames) == 0:
        raise RuntimeError("Reference run never activates (max V never exceeds 0.5) -- can't locate a wavefront.")
    t_idx = int(active_frames[len(active_frames) // 2])  # mid-activation, not mid-simulation

    V_snapshot = ref["V"][t_idx]
    front_mask = np.abs(V_snapshot - 0.5) < 0.15
    front_iy, front_ix = np.where(front_mask)
    if len(front_iy) < 10:
        # fall back to a slightly wider band if the front is thin at this frame
        front_mask = np.abs(V_snapshot - 0.5) < 0.3
        front_iy, front_ix = np.where(front_mask)

    patch_bounds = train_run["meta"]["patch_bounds"]  # (x0,x1,y0,y1) fractions
    ix0, ix1 = int(patch_bounds[0] * nx), int(patch_bounds[1] * nx)
    iy0, iy1 = int(patch_bounds[2] * ny), int(patch_bounds[3] * ny)

    regions = {
        "wavefront": (front_iy, front_ix),
        "ischemic_patch": (np.random.default_rng(0).integers(iy0, max(iy0 + 1, iy1), 40), np.random.default_rng(1).integers(ix0, max(ix0 + 1, ix1), 40)),
        "healthy_tissue": (np.random.default_rng(2).integers(0, ny // 4, 40), np.random.default_rng(3).integers(0, nx // 4, 40)),  # far corner, away from stimulus/patch
    }

    results = {}
    for region_name, (iys, ixs) in regions.items():
        n = min(40, len(iys))
        idx = np.random.default_rng(hash(region_name) % (2**31)).choice(len(iys), size=n, replace=len(iys) < n)
        iy_sel, ix_sel = np.asarray(iys)[idx], np.asarray(ixs)[idx]
        x = ix_sel * ref["dx"]
        y = iy_sel * ref["dx"]
        t = np.full(n, ref["t"][t_idx])
        D_local = ref["D"][iy_sel, ix_sel]
        points = {"x": x.astype(float), "y": y.astype(float), "t": t, "D": D_local}

        corr = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=8, method="threshold", batch_size=32, device="cpu")
        D_mean = float(D_local.mean())
        w_local = front_width(D_mean, params.k)
        cert = certificate(corr["ell_c"], D_mean, params.k)

        results[region_name] = {"ell_c": corr["ell_c"], "D_mean": D_mean, "front_width": w_local, "ratio": cert["ratio"], "pass": cert["pass"], "n_points": n}
        print(f"  {region_name}: ell_c={corr['ell_c']:.3f}, D_mean={D_mean:.5f}, w={w_local:.4f}, ratio={cert['ratio']:.2f}, certificate={'PASS' if cert['pass'] else 'FAIL'}")

    fig, ax = plt.subplots(figsize=(7, 5))
    names = list(results.keys())
    ell_cs = [results[n]["ell_c"] for n in names]
    ws = [results[n]["front_width"] for n in names]
    x_pos = np.arange(len(names))
    ax.bar(x_pos - 0.2, ell_cs, width=0.4, label="local ell_c")
    ax.bar(x_pos + 0.2, ws, width=0.4, label="local front width w")
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names)
    ax.set_ylabel("length scale (log)")
    ax.set_title("Part 3: local ell_c vs. w by region")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIRS["local_analysis"] / "region_comparison.png", dpi=150)
    plt.close(fig)

    with open(DIRS["local_analysis"] / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    del model
    gc.collect()
    return results


# ---------------------------------------------------------------------------
# Part 4: dimensionless scale analysis
# ---------------------------------------------------------------------------


def run_part4_dimensionless_analysis(resolution_rows: list[dict], local_results: dict) -> list[dict]:
    print("\n=== Part 4: Dimensionless Scale Analysis ===")
    rows = []

    # Stage 8 points (global ell_c, dx=0.15, domain from the ischemic reference run)
    ds_cfg = REF_CFG["dataset"]
    train_run = select_run(REPO_ROOT / ds_cfg["data_dir"], ds_cfg["split"], **ds_cfg["select"])
    Lx = (train_run["D"].shape[1] - 1) * train_run["dx"]

    for label, D, ell_c in [("Stage8_ExpA_healthy", 1.0, ELL_C_FIXED), ("Stage8_ExpB_ischemic", 0.0021878721627369116, ELL_C_FIXED)]:
        w = front_width(D, K)
        rows.append({
            "source": label, "dx": 0.15, "domain_size": Lx, "D": D,
            "ell_c": ell_c, "front_width": w,
            "ell_c_over_dx": ell_c / 0.15, "w_over_dx": w / 0.15,
            "ell_c_over_w": ell_c / w, "w_over_domain": w / Lx,
        })

    for r in resolution_rows:
        rows.append({
            "source": f"resolution_study_dx{r['dx']}", "dx": r["dx"], "domain_size": DOMAIN_LX, "D": r["D"],
            "ell_c": r["ell_c"], "front_width": r["front_width"],
            "ell_c_over_dx": r["ell_c"] / r["dx"], "w_over_dx": r["front_width"] / r["dx"],
            "ell_c_over_w": r["certificate_ratio"], "w_over_domain": r["front_width"] / DOMAIN_LX,
        })

    for region, res in local_results.items():
        rows.append({
            "source": f"local_{region}", "dx": 0.15, "domain_size": Lx, "D": res["D_mean"],
            "ell_c": res["ell_c"], "front_width": res["front_width"],
            "ell_c_over_dx": res["ell_c"] / 0.15, "w_over_dx": res["front_width"] / 0.15,
            "ell_c_over_w": res["ratio"], "w_over_domain": res["front_width"] / Lx,
        })

    with open(DIRS["dimensionless_analysis"] / "dimensionless_ratios.csv", "w", newline="") as f:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 6))
    for r in rows:
        ax.scatter(r["w_over_dx"], r["ell_c_over_dx"], s=50, label=r["source"] if len(rows) < 12 else None)
    lims = [min(min(r["w_over_dx"], r["ell_c_over_dx"]) for r in rows) * 0.5, max(max(r["w_over_dx"], r["ell_c_over_dx"]) for r in rows) * 2]
    ax.plot(lims, lims, "k--", alpha=0.5, label="w/dx = ell_c/dx (certificate boundary)")
    ax.axvline(1.0, color="gray", linestyle=":", alpha=0.7, label="w = dx (1 cell)")
    ax.axvline(3.0, color="black", linestyle=":", alpha=0.7, label="w = 3dx")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("w / dx  (front width, in grid cells)")
    ax.set_ylabel("ell_c / dx  (correlation length, in grid cells)")
    ax.set_title("Part 4: certificate on a common dimensionless (grid-cell) axis")
    if len(rows) < 12:
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(DIRS["dimensionless_analysis"] / "dimensionless_scale_plot.png", dpi=150)
    plt.close(fig)

    return rows


if __name__ == "__main__":
    resolution_rows = run_part1_resolution_study()
    part2 = run_part2_front_width_analysis(resolution_rows)
    local_results = run_part3_local_validation()
    dimensionless_rows = run_part4_dimensionless_analysis(resolution_rows, local_results)

    print("\nParts 1-4 complete. Building report.md and technical note next.")
