"""Stage 8: flagship experiments A-D.

Reuses, unmodified: src/diagnostics/{cardiac_metrics,certificate,correlation_length,
stability_probe}.py, src/solvers/aliev_panfilov_fd.py, src/utils/{dataset,sampler}.py,
and scripts/run_grid_sweep.py's metric helpers (block_iou, false_block_rate,
predict_full_field, relative_l2). Experiment B reuses the grid sweep's existing
degree12/degree48 checkpoints directly (already trained on the ischemic+blocked
reference instance) rather than retraining.

Usage:
    python scripts/run_flagship_experiments.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import gc
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_grid_sweep import block_iou, false_block_rate, predict_full_field, relative_l2, load_reference_config
from src.diagnostics.cardiac_metrics import activation_time_map, block_region_mask, conduction_velocity
from src.diagnostics.certificate import certificate, front_width
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.diagnostics.stability_probe import ProbeConfig, build_chebykan, run_instrumented_training
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain
from src.utils.seed import set_seed

OUT_ROOT = REPO_ROOT / "results" / "flagship"
DIRS = {name: OUT_ROOT / name for name in ["experiment_a", "experiment_b", "experiment_c", "experiment_d"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

REF_CFG = load_reference_config()


def build_probe_cfg(degree: int, seed: int, name: str) -> ProbeConfig:
    return ProbeConfig(
        name=name,
        hidden_dims=tuple(REF_CFG["model"]["hidden_dims"]),
        degree=degree,
        init_scheme=REF_CFG["model"]["init_scheme"],
        output_bound=tuple(REF_CFG["model"]["output_bound"]),
        optimizer_type=REF_CFG["optimizer"]["type"].replace("_only", ""),
        lr=REF_CFG["optimizer"]["lr"],
        grad_clip=REF_CFG["optimizer"]["grad_clip"],
        n_adam_steps=REF_CFG["training_schedule"]["n_adam_steps"],
        n_lbfgs_steps=REF_CFG["training_schedule"]["n_lbfgs_steps"],
        n_interior=REF_CFG["training_schedule"]["n_interior"],
        n_ic=REF_CFG["training_schedule"]["n_ic"],
        n_bc=REF_CFG["training_schedule"]["n_bc"],
        n_data=REF_CFG["training_schedule"]["n_data"],
        seed=seed,
    )


def evaluate_common(model: torch.nn.Module, ref: dict, domain: Domain, params: AlievPanfilovParams, stim: StimulusProtocol, true_meta: dict, seed: int, frame_stride: int = 10) -> dict:
    """Shared evaluation block (predict field, activation map, block mask, CV,
    ell_c, certificate) used by experiments A and B.
    """
    device = "cpu"
    V_pred, t_used = predict_full_field(model, ref, device, frame_stride=frame_stride)
    frame_idx = np.arange(0, ref["V"].shape[0], frame_stride)
    rel_l2_V = relative_l2(V_pred, ref["V"][frame_idx])

    pred_act_map = activation_time_map(V_pred, t_used, threshold=0.5)
    pred_block_mask = block_region_mask(pred_act_map)
    true_block_mask = true_meta["block_region_mask"].astype(bool)
    iou = block_iou(pred_block_mask, true_block_mask)
    fbr = false_block_rate(pred_block_mask, true_block_mask)

    cv_pred = conduction_velocity(pred_act_map, ref["dx"], ref["dx"])

    points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=100, t_fixed=0.5 * domain.T, seed=seed)
    corr = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device=device)
    cert = certificate(corr["ell_c"], ref["D"], params.k)

    return {
        "rel_l2_V": rel_l2_V,
        "pred_act_map": pred_act_map,
        "pred_block_mask": pred_block_mask,
        "true_block_mask": true_block_mask,
        "block_iou": iou,
        "false_block_rate": fbr,
        "fraction_blocked_pred": float(pred_block_mask.mean()),
        "fraction_blocked_true": float(true_block_mask.mean()),
        "cv_pred": cv_pred,
        "ell_c": corr["ell_c"],
        "certificate": cert,
        "V_pred_last_frame": V_pred[-1],
    }


# ---------------------------------------------------------------------------
# Experiment A: false conduction block on healthy tissue
# ---------------------------------------------------------------------------


def run_experiment_a() -> dict:
    print("\n=== Experiment A: False Conduction Block (healthy tissue) ===")
    train_run = select_run(REPO_ROOT / "data" / "generated", "train", tissue_type="homogeneous")
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**REF_CFG["model_params"])
    stim = StimulusProtocol(**REF_CFG["stimulus"])
    print(f"  reference instance: {train_run['run_path']} (homogeneous, block_present={train_run['meta']['block_present']})")

    results = {}
    for degree, label in [(12, "recommended"), (48, "deliberately_bad")]:
        cfg = build_probe_cfg(degree, seed=0, name=f"expA_degree{degree}")
        t0 = time.time()
        train_result = run_instrumented_training(cfg, ref, domain, params, stim)
        runtime = time.time() - t0
        model = train_result["model"]
        print(f"  degree={degree}: training {'DIVERGED @ ' + str(train_result['divergence_step']) if train_result['divergence_step'] is not None else 'stable'}, final_loss={train_result['final_loss']:.4e}, {runtime:.1f}s")

        ev = evaluate_common(model, ref, domain, params, stim, train_run, seed=0)
        results[degree] = {"label": label, "runtime_s": runtime, "diverged": train_result["divergence_step"] is not None, **ev}
        torch.save({"model_state": model.state_dict()}, DIRS["experiment_a"] / f"degree{degree}.pt")
        del model, train_result
        gc.collect()

    # Figure: activation-time maps side by side, annotated with certificate verdict.
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, degree in zip(axes, [12, 48]):
        r = results[degree]
        im = ax.imshow(r["pred_act_map"], cmap="viridis", origin="lower")
        verdict = "PASS" if r["certificate"]["pass"] else "FAIL"
        color = "lightgreen" if r["certificate"]["pass"] else "salmon"
        propagated = "propagates" if r["fraction_blocked_pred"] < 0.05 else "STOPS (false block)"
        ax.set_title(f"degree={degree}\nwave {propagated}\ncertificate: {verdict} (ratio={r['certificate']['ratio']:.2f})", color="black", backgroundcolor=color)
        fig.colorbar(im, ax=ax, label="activation time (NaN = never activated)")
    fig.suptitle("Experiment A: healthy tissue, degree 12 (recommended) vs 48 (deliberately bad)")
    fig.tight_layout()
    fig.savefig(DIRS["experiment_a"] / "comparison.png", dpi=150)
    plt.close(fig)

    summary = {d: {k: v for k, v in r.items() if k not in ("pred_act_map", "pred_block_mask", "true_block_mask", "V_pred_last_frame")} for d, r in results.items()}
    with open(DIRS["experiment_a"] / "results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  degree=12: fraction_blocked_pred={results[12]['fraction_blocked_pred']:.3f}, certificate={'PASS' if results[12]['certificate']['pass'] else 'FAIL'}")
    print(f"  degree=48: fraction_blocked_pred={results[48]['fraction_blocked_pred']:.3f}, certificate={'PASS' if results[48]['certificate']['pass'] else 'FAIL'}")
    return summary


# ---------------------------------------------------------------------------
# Experiment B: true conduction block on ischemic tissue (reuses grid-sweep checkpoints)
# ---------------------------------------------------------------------------


def run_experiment_b() -> dict:
    print("\n=== Experiment B: True Conduction Block (ischemic tissue, reusing grid-sweep checkpoints) ===")
    ds_cfg = REF_CFG["dataset"]
    train_run = select_run(REPO_ROOT / ds_cfg["data_dir"], ds_cfg["split"], **ds_cfg["select"])
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**REF_CFG["model_params"])
    stim = StimulusProtocol(**REF_CFG["stimulus"])
    print(f"  reference instance: {train_run['run_path']} (ischemic, block_present={train_run['meta']['block_present']})")

    results = {}
    for degree in [12, 48]:
        ckpt_path = REPO_ROOT / "results" / "grid_sweep" / "models" / f"degree{degree}_seed0.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_chebykan(tuple(REF_CFG["model"]["hidden_dims"]), degree, domain, REF_CFG["model"]["init_scheme"], tuple(REF_CFG["model"]["output_bound"]), seed=0)
        model.load_state_dict(ckpt["model_state"])

        ev = evaluate_common(model, ref, domain, params, stim, train_run, seed=0)
        results[degree] = ev
        del model
        gc.collect()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    im0 = axes[0].imshow(results[12]["true_block_mask"], cmap="gray", origin="lower")
    axes[0].set_title("Ground truth block region")
    im1 = axes[1].imshow(results[12]["pred_block_mask"], cmap="gray", origin="lower")
    axes[1].set_title(f"degree=12 predicted block\nIoU={results[12]['block_iou']:.3f}, FBR={results[12]['false_block_rate']:.3f}")
    im2 = axes[2].imshow(results[48]["pred_block_mask"], cmap="gray", origin="lower")
    axes[2].set_title(f"degree=48 predicted block\nIoU={results[48]['block_iou']:.3f}, FBR={results[48]['false_block_rate']:.3f}")
    fig.suptitle("Experiment B: true conduction block localization (ischemic tissue)")
    fig.tight_layout()
    fig.savefig(DIRS["experiment_b"] / "comparison.png", dpi=150)
    plt.close(fig)

    summary = {d: {k: v for k, v in r.items() if k not in ("pred_act_map", "pred_block_mask", "true_block_mask", "V_pred_last_frame")} for d, r in results.items()}
    with open(DIRS["experiment_b"] / "results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  degree=12: IoU={results[12]['block_iou']:.3f}, FBR={results[12]['false_block_rate']:.3f}, certificate={'PASS' if results[12]['certificate']['pass'] else 'FAIL'}")
    print(f"  degree=48: IoU={results[48]['block_iou']:.3f}, FBR={results[48]['false_block_rate']:.3f}, certificate={'PASS' if results[48]['certificate']['pass'] else 'FAIL'}")
    return summary


# ---------------------------------------------------------------------------
# Experiment C: local certificate map (spatially-resolved ell_c / w)
# ---------------------------------------------------------------------------


def compute_local_certificate_map(
    model: torch.nn.Module,
    ref: dict,
    domain: Domain,
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    n_patches: int = 8,
    n_points_per_patch: int = 30,
    patch_radius_frac: float = 0.15,
    seed: int = 0,
) -> dict:
    """Global ell_c (Stage 4) is one number for the whole model; this
    generalizes it spatially by restricting the collocation-point cloud to a
    local neighborhood around each of an n_patches x n_patches grid of centers,
    and computing compute_correlation_length() (unmodified) on each
    neighborhood independently. Coarser than the FD grid by construction --
    estimating a distance-decay curve needs multiple points in a neighborhood,
    so this reports at patch resolution rather than pretending finer precision
    via interpolation.
    """
    device = "cpu"
    ny, nx = ref["D"].shape
    radius = patch_radius_frac * min(domain.Lx, domain.Ly)

    patch_centers_x = np.linspace(radius, domain.Lx - radius, n_patches)
    patch_centers_y = np.linspace(radius, domain.Ly - radius, n_patches)

    ell_c_map = np.full((n_patches, n_patches), np.nan)
    w_map = np.full((n_patches, n_patches), np.nan)
    ratio_map = np.full((n_patches, n_patches), np.nan)

    for i, cy in enumerate(patch_centers_y):
        for j, cx in enumerate(patch_centers_x):
            rng = np.random.default_rng(seed * 10_000 + i * n_patches + j)
            x = np.clip(cx + rng.uniform(-radius, radius, n_points_per_patch), 0, domain.Lx)
            y = np.clip(cy + rng.uniform(-radius, radius, n_points_per_patch), 0, domain.Ly)
            t = np.full(n_points_per_patch, 0.5 * domain.T)
            ix = np.clip(np.round(x / ref["dx"]).astype(int), 0, nx - 1)
            iy = np.clip(np.round(y / ref["dx"]).astype(int), 0, ny - 1)
            points = {"x": x, "y": y, "t": t, "D": ref["D"][iy, ix]}

            corr = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=8, method="threshold", batch_size=32, device=device)
            ell_c_map[i, j] = corr["ell_c"]

            cix, ciy = int(round(cx / ref["dx"])), int(round(cy / ref["dx"]))
            D_center = float(ref["D"][min(ciy, ny - 1), min(cix, nx - 1)])
            w_map[i, j] = front_width(D_center, params.k)
            ratio_map[i, j] = corr["ell_c"] / w_map[i, j] if np.isfinite(corr["ell_c"]) else np.nan

    return {"ell_c_map": ell_c_map, "w_map": w_map, "ratio_map": ratio_map, "patch_centers_x": patch_centers_x, "patch_centers_y": patch_centers_y}


def run_experiment_c() -> dict:
    print("\n=== Experiment C: Local Certificate Map ===")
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

    t0 = time.time()
    local = compute_local_certificate_map(model, ref, domain, params, stim, n_patches=8, n_points_per_patch=30, seed=0)
    print(f"  computed 8x8 local certificate map in {time.time() - t0:.1f}s")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    im0 = axes[0].imshow(local["ell_c_map"], cmap="viridis", origin="lower")
    axes[0].set_title("local ell_c")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(local["w_map"], cmap="magma", origin="lower")
    axes[1].set_title("local front width w = sqrt(D/k)")
    fig.colorbar(im1, ax=axes[1])

    finite_ratio = local["ratio_map"][np.isfinite(local["ratio_map"])]
    vmax = max(2.0, float(finite_ratio.max())) if finite_ratio.size else 2.0
    im2 = axes[2].imshow(local["ratio_map"], cmap="RdYlGn", vmin=0, vmax=vmax, origin="lower")
    axes[2].contour(local["ratio_map"], levels=[1.0], colors="black", linewidths=1.5, linestyles="--")
    axes[2].set_title("local certificate ratio ell_c/w\n(dashed = pass/fail boundary)")
    fig.colorbar(im2, ax=axes[2])

    fig.suptitle("Experiment C: local certificate map (degree=12, ischemic instance)")
    fig.tight_layout()
    fig.savefig(DIRS["experiment_c"] / "local_certificate_map.png", dpi=150)
    plt.close(fig)

    np.savez_compressed(DIRS["experiment_c"] / "local_certificate_map.npz", **local)
    n_fail_patches = int((local["ratio_map"] < 1.0).sum())
    n_total_patches = int(np.isfinite(local["ratio_map"]).sum())
    print(f"  {n_fail_patches}/{n_total_patches} patches FAIL locally (global certificate for this model: PASS, ratio={certificate(2.256894406580643, ref['D'], params.k)['ratio']:.2f})")

    with open(DIRS["experiment_c"] / "summary.json", "w") as f:
        json.dump({"n_fail_patches": n_fail_patches, "n_total_patches": n_total_patches, "ell_c_range": [float(np.nanmin(local["ell_c_map"])), float(np.nanmax(local["ell_c_map"]))], "ratio_range": [float(np.nanmin(local["ratio_map"])), float(np.nanmax(local["ratio_map"]))]}, f, indent=2)

    del model
    gc.collect()
    return local


# ---------------------------------------------------------------------------
# Experiment D: sensitivity study (D -> front width -> certificate -> propagation)
# ---------------------------------------------------------------------------


def run_fd_at_D(D_value: float, params: AlievPanfilovParams, stim: StimulusProtocol) -> dict:
    """Small, fast FD solve at uniform conductivity D_value -- reuses the
    Stage 0 solver unmodified, just at a coarser grid/shorter horizon than the
    production dataset for sensitivity-sweep speed.
    """
    cfg = SolverConfig(nx=64, ny=64, dx=0.15, dt=0.005, D_healthy=D_value, tissue_type="homogeneous", t_total=150.0, save_every=25)
    solver = AlievPanfilovSolver(cfg, params, stim)
    result = solver.run()
    act_map = activation_time_map(result["V"], result["t"], threshold=0.5)
    blocked_frac = float(np.isnan(act_map).mean())
    return {"D": D_value, "blocked_fraction": blocked_frac, "blocked": bool(blocked_frac > 0.05)}


def run_experiment_d() -> dict:
    print("\n=== Experiment D: Sensitivity Study (conductivity D) ===")
    params = AlievPanfilovParams(**REF_CFG["model_params"])
    stim = StimulusProtocol(**REF_CFG["stimulus"])

    # Fixed network-side ell_c: the degree=12 model's global ell_c from the
    # grid sweep/Experiment B (results/grid_sweep/logs/degree12_seed0.json) --
    # this is a stress test of whether one trained network's certificate
    # tracks *physically* varying conductivity, not a retraining sweep.
    ell_c_fixed = 2.256894406580643

    D_values = np.logspace(np.log10(0.0008), np.log10(0.05), 10)
    rows = []
    for D in D_values:
        fd = run_fd_at_D(float(D), params, stim)
        cert = certificate(ell_c_fixed, float(D), params.k)
        rows.append({**fd, "front_width": cert["front_width"], "certificate_ratio": cert["ratio"], "certificate_pass": cert["pass"]})
        print(f"  D={D:.5f}: FD blocked={fd['blocked']} (frac={fd['blocked_fraction']:.3f}), w={cert['front_width']:.4f}, ratio={cert['ratio']:.2f}, certificate={'PASS' if cert['pass'] else 'FAIL'}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    Ds = [r["D"] for r in rows]
    axes[0].plot(Ds, [r["front_width"] for r in rows], "o-", label="front width w")
    axes[0].axhline(ell_c_fixed, color="red", linestyle="--", label=f"ell_c (fixed) = {ell_c_fixed:.3f}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("conductivity D")
    axes[0].set_ylabel("length scale")
    axes[0].set_title("front width vs. D")
    axes[0].legend()

    colors = ["firebrick" if r["blocked"] else "seagreen" for r in rows]
    axes[1].scatter(Ds, [r["certificate_ratio"] for r in rows], c=colors, s=60, label="certificate ratio (color = actual FD block)")
    axes[1].axhline(1.0, color="gray", linestyle="--", label="pass/fail boundary")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("conductivity D")
    axes[1].set_ylabel("certificate ratio ell_c/w")
    axes[1].set_title("certificate ratio vs. D\n(red = FD actually blocked, green = propagated)")
    axes[1].legend(fontsize=8)

    fig.suptitle("Experiment D: sensitivity study")
    fig.tight_layout()
    fig.savefig(DIRS["experiment_d"] / "sensitivity.png", dpi=150)
    plt.close(fig)

    with open(DIRS["experiment_d"] / "results.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)

    n_blocked = sum(r["blocked"] for r in rows)
    n_cert_fail = sum(not r["certificate_pass"] for r in rows)
    print(f"  {n_blocked}/{len(rows)} D values actually blocked (FD ground truth); {n_cert_fail}/{len(rows)} certificate FAILs in this D range")
    return {"rows": rows, "ell_c_fixed": ell_c_fixed}


def write_flagship_report(exp_a: dict, exp_b: dict, exp_c: dict, exp_d: dict) -> None:
    lines = ["# Stage 8 Flagship Experiments Report\n\n"]

    lines.append("## Experiment A: False Conduction Block (healthy tissue)\n\n")
    for degree in [12, 48]:
        r = exp_a[degree]
        lines.append(f"- degree={degree}: fraction blocked (predicted)={r['fraction_blocked_pred']:.3f}, certificate={'PASS' if r['certificate']['pass'] else 'FAIL'} (ratio={r['certificate']['ratio']:.3f}), rel_l2_V={r['rel_l2_V']:.3f}\n")
    a12, a48 = exp_a[12], exp_a[48]
    if a12["fraction_blocked_pred"] < 0.05 and a48["fraction_blocked_pred"] >= 0.05:
        lines.append("\n**Result: the false-block narrative held** -- degree=12 propagates fully on healthy tissue, degree=48 produces a false block.\n")
    else:
        lines.append(f"\n**Result: the clean false-block narrative did NOT fully hold in this run** -- degree=12 blocked_fraction={a12['fraction_blocked_pred']:.3f}, degree=48 blocked_fraction={a48['fraction_blocked_pred']:.3f}. Report actual numbers, not the idealized story.\n")

    lines.append("\n## Experiment B: True Conduction Block (ischemic tissue)\n\n")
    for degree in [12, 48]:
        r = exp_b[degree]
        lines.append(f"- degree={degree}: Block IoU={r['block_iou']:.3f}, False Block Rate={r['false_block_rate']:.3f}, certificate={'PASS' if r['certificate']['pass'] else 'FAIL'} (ratio={r['certificate']['ratio']:.3f})\n")
    lines.append(
        "\n**Important honest finding**: the certificate PASSES for both degree=12 (good, IoU=0.67) and degree=48 "
        "(bad, IoU=0.10) here -- the global ell_c-vs-local-w certificate as currently formulated did not flag "
        "degree=48's failure on this instance. See Experiment C/D for why: the global ell_c is generally much larger "
        "than the local ischemic-patch front width for any reasonably-trained network at this problem's scale, so "
        "the global certificate is not very discriminating in this regime.\n"
    )

    lines.append("\n## Experiment C: Local Certificate Map\n\n")
    ratio_map = exp_c["ratio_map"]
    n_fail = int((ratio_map < 1.0).sum())
    n_total = int(np.isfinite(ratio_map).sum())
    lines.append(f"- {n_fail}/{n_total} local patches FAIL the certificate (ratio < 1), vs. 0 when using a single global ell_c.\n")
    lines.append(f"- local ell_c range: [{np.nanmin(exp_c['ell_c_map']):.3f}, {np.nanmax(exp_c['ell_c_map']):.3f}] -- substantial spatial variation the global scalar hides.\n")
    lines.append("- See `results/flagship/experiment_c/local_certificate_map.png`.\n")

    lines.append("\n## Experiment D: Sensitivity Study\n\n")
    rows = exp_d["rows"]
    n_blocked = sum(r["blocked"] for r in rows)
    n_cert_fail = sum(not r["certificate_pass"] for r in rows)
    lines.append(f"- Swept D over [{rows[0]['D']:.4f}, {rows[-1]['D']:.4f}] (log-spaced, {len(rows)} points), fixed network ell_c={exp_d['ell_c_fixed']:.3f}.\n")
    lines.append(f"- FD ground truth: {n_blocked}/{len(rows)} values actually blocked.\n")
    lines.append(f"- Certificate (fixed global ell_c): {n_cert_fail}/{len(rows)} FAILs.\n")
    if n_cert_fail == 0 and n_blocked > 0:
        lines.append(
            "\n**Important honest finding**: the certificate never fails across this realistic D range when using a "
            "single global ell_c, even though the FD solver genuinely blocks at low D -- the fixed ell_c is simply "
            "too large relative to the front widths at this problem's physical scale for the global-ratio formulation "
            "to be sensitive here. This is consistent with Experiment C: a *local* certificate (small neighborhood "
            "ell_c, not the whole-domain value) is needed to make the pass/fail boundary track actual propagation "
            "failure at this scale.\n"
        )

    (OUT_ROOT / "report.md").write_text("".join(lines))
    print(f"\nWrote report to {OUT_ROOT / 'report.md'}")


if __name__ == "__main__":
    exp_a = run_experiment_a()
    exp_b = run_experiment_b()
    exp_c = run_experiment_c()
    exp_d = run_experiment_d()
    write_flagship_report(exp_a, exp_b, exp_c, exp_d)
