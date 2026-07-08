"""Stage 9, Part 3: Fenton-Karma ChebyKAN degree sweep -- the direct
generalization of scripts/run_grid_sweep.py (Stage 6) to the independent
Fenton-Karma cardiac model, reusing every piece of Stage 8.8 evaluation
infrastructure unmodified (src/diagnostics/cardiac_metrics.py,
src/diagnostics/certificate.py) or via its Fenton-Karma-parallel counterpart
(src/diagnostics/correlation_length_fk.py, src/diagnostics/stability_probe_fk.py).

Per Stage 9 Part 3 ("no full grid sweep necessary"), DEGREES is restricted to
{12 (recommended), 48 (deliberately suboptimal)} instead of Stage 6's full
[3, 5, 8, 12, 20, 32, 48] sweep -- everything else (3 seeds, same training
schedule/optimizer, same metric set, same aggregation/report machinery) is
identical in structure to run_grid_sweep.py.

Usage:
    python scripts/run_grid_sweep_fk.py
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
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.cardiac_metrics import activation_time_map, block_region_mask, conduction_velocity
from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length_fk import compute_correlation_length, sample_spatial_points
from src.diagnostics.stability_probe_fk import ProbeConfig, run_instrumented_training
from src.solvers.aliev_panfilov_fd import StimulusProtocol
from src.solvers.fenton_karma_fd import FentonKarmaParams
from src.utils.dataset_fk import select_run
from src.utils.sampler import Domain
from src.utils.seed import set_seed

OUT_ROOT = REPO_ROOT / "results" / "fenton_karma" / "grid_sweep"
DIRS = {name: OUT_ROOT / name for name in ["figures", "tables", "logs", "models"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

DEGREES = [12, 48]
SEEDS = [0, 1, 2]

METRIC_KEYS = [
    "n_parameters",
    "rel_l2_V",
    "cv_error",
    "activation_time_error",
    "block_iou",
    "false_block_rate",
    "ell_c",
    "front_width",
    "certificate_ratio",
    "certificate_pass",
    "certificate_margin",
    "runtime_s",
    "peak_rss_mb",
]


def load_reference_config() -> dict:
    with open(REPO_ROOT / "configs" / "reference" / "fk_reference.yaml") as f:
        return yaml.safe_load(f)


def predict_full_field(model: torch.nn.Module, ref: dict, device: str, frame_stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """u-field analogue of scripts/run_grid_sweep.py's predict_full_field --
    same frame-striding rationale (forward-pass cost scales with degree)."""
    t_ref, dx = ref["t"], ref["dx"]
    n_frames, ny, nx = ref["u"].shape
    frame_idx = np.arange(0, n_frames, frame_stride)
    t_used = t_ref[frame_idx]

    xs = (np.arange(nx) * dx).astype(np.float32)
    ys = (np.arange(ny) * dx).astype(np.float32)
    X, Y = np.meshgrid(xs, ys)
    x_flat = torch.as_tensor(X.reshape(-1, 1), device=device, dtype=torch.float32)
    y_flat = torch.as_tensor(Y.reshape(-1, 1), device=device, dtype=torch.float32)

    u_pred = np.empty((len(frame_idx), ny, nx), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i, fi in enumerate(frame_idx):
            t_flat = torch.full_like(x_flat, float(t_ref[fi]))
            out = model(x_flat, y_flat, t_flat)
            u_pred[i] = out[:, 0].cpu().numpy().reshape(ny, nx)
    model.train()
    return u_pred, t_used


def relative_l2(u_pred: np.ndarray, u_true: np.ndarray) -> float:
    return float(np.linalg.norm(u_pred - u_true) / (np.linalg.norm(u_true) + 1e-8))


def block_iou(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    union = (pred_mask | true_mask).sum()
    return float((pred_mask & true_mask).sum() / union) if union > 0 else float("nan")


def false_block_rate(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    not_true_blocked = ~true_mask
    return float((pred_mask & not_true_blocked).sum() / not_true_blocked.sum()) if not_true_blocked.sum() > 0 else float("nan")


def activation_time_error(pred_map: np.ndarray, true_map: np.ndarray) -> float:
    both_finite = np.isfinite(pred_map) & np.isfinite(true_map)
    return float(np.abs(pred_map[both_finite] - true_map[both_finite]).mean()) if both_finite.sum() > 0 else float("nan")


def evaluate_model(model: torch.nn.Module, ref: dict, domain: Domain, params: FentonKarmaParams, stim: StimulusProtocol, true_meta: dict, seed: int, cert_k: float, frame_stride: int = 10) -> dict:
    device = "cpu"
    n_params = sum(p.numel() for p in model.parameters())

    u_pred, t_used = predict_full_field(model, ref, device, frame_stride=frame_stride)
    frame_idx = np.arange(0, ref["u"].shape[0], frame_stride)
    rel_l2_V = relative_l2(u_pred, ref["u"][frame_idx])

    pred_act_map = activation_time_map(u_pred, t_used, threshold=0.5)
    true_act_map = true_meta["activation_time_map"]
    act_time_err = activation_time_error(pred_act_map, true_act_map)

    pred_block_mask = block_region_mask(pred_act_map)
    true_block_mask = true_meta["block_region_mask"].astype(bool)
    iou = block_iou(pred_block_mask, true_block_mask)
    fbr = false_block_rate(pred_block_mask, true_block_mask)

    cv_pred = conduction_velocity(pred_act_map, ref["dx"], ref["dx"])
    cv_true = float(true_meta["meta"]["conduction_velocity"])
    cv_error = abs(cv_pred - cv_true) if np.isfinite(cv_pred) else float("nan")

    points = sample_spatial_points(domain, ref["D"], ref["dx"], n_points=100, t_fixed=0.5 * domain.T, seed=seed)
    corr_result = compute_correlation_length(model, points, params, stim, domain.Lx, n_bins=15, method="threshold", batch_size=32, device=device)

    cert = certificate(corr_result["ell_c"], ref["D"], cert_k)

    return {
        "n_parameters": n_params,
        "rel_l2_V": rel_l2_V,
        "activation_time_error": act_time_err,
        "block_iou": iou,
        "false_block_rate": fbr,
        "cv_pred": cv_pred,
        "cv_true": cv_true,
        "cv_error": cv_error,
        "ell_c": corr_result["ell_c"],
        "ell_c_method": corr_result["method_used"],
        "bin_centers": corr_result["bin_centers"].tolist(),
        "mean_correlation": corr_result["mean_correlation"].tolist(),
        "front_width": cert["front_width"],
        "certificate_ratio": cert["ratio"],
        "certificate_pass": cert["pass"],
        "certificate_margin": cert["margin"],
    }


def run_one_point(degree: int, seed: int, ref_cfg: dict, ref: dict, domain: Domain, params: FentonKarmaParams, stim: StimulusProtocol, true_meta: dict, cert_k: float) -> dict:
    name = f"degree{degree}_seed{seed}"
    set_seed(seed)

    probe_cfg = ProbeConfig(
        name=name,
        hidden_dims=tuple(ref_cfg["model"]["hidden_dims"]),
        degree=degree,
        init_scheme=ref_cfg["model"]["init_scheme"],
        output_bound=tuple(ref_cfg["model"]["output_bound"]),
        optimizer_type=ref_cfg["optimizer"]["type"].replace("_only", ""),
        lr=ref_cfg["optimizer"]["lr"],
        grad_clip=ref_cfg["optimizer"]["grad_clip"],
        n_adam_steps=ref_cfg["training_schedule"]["n_adam_steps"],
        n_lbfgs_steps=ref_cfg["training_schedule"]["n_lbfgs_steps"],
        n_interior=ref_cfg["training_schedule"]["n_interior"],
        n_ic=ref_cfg["training_schedule"]["n_ic"],
        n_bc=ref_cfg["training_schedule"]["n_bc"],
        n_data=ref_cfg["training_schedule"]["n_data"],
        seed=seed,
    )

    t0 = time.time()
    train_result = run_instrumented_training(probe_cfg, ref, domain, params, stim, device="cpu")
    runtime_s = time.time() - t0
    diverged = train_result["divergence_step"] is not None
    status = f"DIVERGED @ step {train_result['divergence_step']}" if diverged else "stable"
    print(f"  [{name}] training: {status}, final_loss={train_result['final_loss']:.4e}, {runtime_s:.1f}s", flush=True)

    model = train_result["model"]

    row = {
        "degree": degree,
        "seed": seed,
        "diverged": diverged,
        "divergence_step": train_result["divergence_step"] if train_result["divergence_step"] is not None else -1,
        "final_train_loss": train_result["final_loss"],
        "runtime_s": runtime_s,
    }

    if diverged:
        for k in METRIC_KEYS:
            if k not in row:
                row[k] = float("nan")
        row["certificate_pass"] = False
    else:
        eval_metrics = evaluate_model(model, ref, domain, params, stim, true_meta, seed, cert_k)
        row.update(eval_metrics)

        torch.save({"model_state": model.state_dict(), "config": probe_cfg.__dict__}, DIRS["models"] / f"{name}.pt")

    row["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    with open(DIRS["logs"] / f"{name}.json", "w") as f:
        json.dump({k: v for k, v in row.items() if k not in ("bin_centers", "mean_correlation")}, f, indent=2, default=str)
    if not diverged:
        np.savez_compressed(DIRS["logs"] / f"{name}_correlation_curve.npz", bin_centers=eval_metrics["bin_centers"], mean_correlation=eval_metrics["mean_correlation"])

    del model, train_result
    gc.collect()
    return row


def aggregate(rows: list[dict]) -> dict:
    by_degree = defaultdict(list)
    for r in rows:
        by_degree[r["degree"]].append(r)

    summary = {}
    for degree, group in sorted(by_degree.items()):
        entry = {"degree": degree, "n_seeds": len(group), "n_diverged": sum(g["diverged"] for g in group)}
        for key in METRIC_KEYS:
            vals = np.array([g.get(key, np.nan) for g in group], dtype=float)
            vals = vals[np.isfinite(vals)]
            entry[f"{key}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            entry[f"{key}_std"] = float(vals.std()) if len(vals) else float("nan")
        summary[degree] = entry
    return summary


def write_table_csv(summary: dict, path: Path) -> None:
    fieldnames = ["degree", "n_seeds", "n_diverged"] + [f"{k}_{s}" for k in METRIC_KEYS for s in ("mean", "std")]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for degree in DEGREES:
            if degree in summary:
                writer.writerow(summary[degree])


def write_summary_json(summary: dict, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)


def make_figures(summary: dict, rows: list[dict]) -> None:
    degrees_present = [d for d in DEGREES if d in summary]

    def series(key):
        return [summary[d][f"{key}_mean"] for d in degrees_present], [summary[d][f"{key}_std"] for d in degrees_present]

    def errorbar_plot(key, ylabel, title, fname, logy=False):
        mean, std = series(key)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.errorbar(degrees_present, mean, yerr=std, marker="o", capsize=3)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("polynomial degree G")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(DIRS["figures"] / fname, dpi=150)
        plt.close(fig)

    errorbar_plot("ell_c", "correlation length ell_c", "Fenton-Karma: ell_c vs degree", "fig1_ell_c_vs_degree.png")
    errorbar_plot("rel_l2_V", "relative L2 (u)", "Fenton-Karma: relative L2 vs degree", "fig2_rel_l2_vs_degree.png", logy=True)
    errorbar_plot("certificate_ratio", "certificate ratio ell_c / w", "Fenton-Karma: certificate ratio vs degree", "fig3_certificate_ratio_vs_degree.png")
    errorbar_plot("runtime_s", "runtime (s)", "Fenton-Karma: runtime vs degree", "fig4_runtime_vs_degree.png")
    errorbar_plot("n_parameters", "parameter count", "Fenton-Karma: parameter count vs degree", "fig5_param_count_vs_degree.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for degree in degrees_present:
        curve_files = sorted(DIRS["logs"].glob(f"degree{degree}_seed*_correlation_curve.npz"))
        if not curve_files:
            continue
        d = np.load(curve_files[0])
        bc, mc = d["bin_centers"], d["mean_correlation"]
        valid = np.isfinite(mc)
        ax.plot(bc[valid], mc[valid], marker=".", label=f"G={degree}")
    ax.set_xlabel("distance")
    ax.set_ylabel("mean gradient cosine similarity")
    ax.set_title("Fenton-Karma: correlation curves by degree (seed 0)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIRS["figures"] / "fig6_correlation_curves_by_degree.png", dpi=150)
    plt.close(fig)


def scientific_checks(summary: dict) -> dict:
    degrees_present = [d for d in DEGREES if d in summary and np.isfinite(summary[d]["ell_c_mean"])]
    checks = {}

    if len(degrees_present) >= 2:
        ell_c_vals = [summary[d]["ell_c_mean"] for d in degrees_present]
        diffs = np.diff(ell_c_vals)
        frac_decreasing = float((diffs < 0).mean())
        checks["H1_ell_c_decreases_with_degree"] = {
            "verdict": bool(frac_decreasing >= 0.5),
            "fraction_of_steps_decreasing": frac_decreasing,
            "ell_c_by_degree": dict(zip(degrees_present, ell_c_vals)),
        }
    else:
        checks["H1_ell_c_decreases_with_degree"] = {"verdict": None, "reason": "fewer than 2 degrees produced a finite ell_c"}

    pass_group_fbr, fail_group_fbr = [], []
    pass_group_iou, fail_group_iou = [], []
    for d in degrees_present:
        e = summary[d]
        if not np.isfinite(e["false_block_rate_mean"]):
            continue
        (pass_group_fbr if e["certificate_pass_mean"] >= 0.5 else fail_group_fbr).append(e["false_block_rate_mean"])
        (pass_group_iou if e["certificate_pass_mean"] >= 0.5 else fail_group_iou).append(e["block_iou_mean"])
    if pass_group_fbr and fail_group_fbr:
        checks["H2_certificate_predicts_propagation_success"] = {
            "verdict": bool(np.mean(pass_group_fbr) <= np.mean(fail_group_fbr)),
            "mean_false_block_rate_when_pass": float(np.mean(pass_group_fbr)),
            "mean_false_block_rate_when_fail": float(np.mean(fail_group_fbr)),
            "mean_block_iou_when_pass": float(np.mean(pass_group_iou)) if pass_group_iou else None,
            "mean_block_iou_when_fail": float(np.mean(fail_group_iou)) if fail_group_iou else None,
        }
    else:
        checks["H2_certificate_predicts_propagation_success"] = {"verdict": None, "reason": "certificate pass/fail did not vary across degrees with valid false-block-rate data"}

    l2_vals = [summary[d]["rel_l2_V_mean"] for d in degrees_present]
    if len(l2_vals) >= 2:
        best_idx = int(np.argmin(l2_vals))
        checks["degree_12_vs_48_rel_l2"] = {
            "verdict": bool(degrees_present[best_idx] == 12),
            "best_degree": degrees_present[best_idx],
            "rel_l2_V_by_degree": dict(zip(degrees_present, l2_vals)),
        }
    else:
        checks["degree_12_vs_48_rel_l2"] = {"verdict": None, "reason": "fewer than 2 degrees with valid rel_l2_V"}

    return checks


def write_report(summary: dict, checks: dict, rows: list[dict], ref_cfg: dict, train_run_path: str) -> None:
    degrees_present = [d for d in DEGREES if d in summary]
    lines = []
    lines.append("# Fenton-Karma ChebyKAN Degree Sweep Report (Stage 9)\n")
    lines.append(f"Auto-generated by `scripts/run_grid_sweep_fk.py`. Reference instance: `{train_run_path}`. Frozen config: `configs/reference/fk_reference.yaml`. {len(SEEDS)} seeds per degree, {ref_cfg['training_schedule']['n_adam_steps']} Adam steps -- identical training schedule/optimizer to the Aliev-Panfilov Stage 6 sweep, restricted to degrees {DEGREES} per Stage 9 Part 3 (\"no full grid sweep necessary\").\n")

    n_diverged_total = sum(r["diverged"] for r in rows)
    lines.append(f"**{n_diverged_total}/{len(rows)} runs diverged** across the sweep.\n")

    lines.append("## Metrics by degree (mean +/- std over seeds)\n")
    lines.append("| degree | params | rel L2 (u) | CV error | act. time err | Block IoU | false block rate | ell_c | front width w | ratio ell_c/w | pass rate | runtime (s) |\n")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for d in degrees_present:
        e = summary[d]
        lines.append(
            f"| {d} | {e['n_parameters_mean']:.0f} | {e['rel_l2_V_mean']:.4f}+/-{e['rel_l2_V_std']:.4f} | "
            f"{e['cv_error_mean']:.3f}+/-{e['cv_error_std']:.3f} | {e['activation_time_error_mean']:.3f}+/-{e['activation_time_error_std']:.3f} | "
            f"{e['block_iou_mean']:.3f}+/-{e['block_iou_std']:.3f} | {e['false_block_rate_mean']:.3f}+/-{e['false_block_rate_std']:.3f} | "
            f"{e['ell_c_mean']:.3f}+/-{e['ell_c_std']:.3f} | {e['front_width_mean']:.4f} | {e['certificate_ratio_mean']:.3f}+/-{e['certificate_ratio_std']:.3f} | "
            f"{e['certificate_pass_mean']:.2f} | {e['runtime_s_mean']:.1f}+/-{e['runtime_s_std']:.1f} |\n"
        )

    lines.append("\n## Scientific checks\n")
    for key, result in checks.items():
        lines.append(f"### {key}\n")
        lines.append(f"```json\n{json.dumps(result, indent=2, default=str)}\n```\n")

    lines.append("\n## Recommended degree\n")
    valid_l2 = {d: summary[d]["rel_l2_V_mean"] for d in degrees_present if np.isfinite(summary[d]["rel_l2_V_mean"])}
    if valid_l2:
        best_degree = min(valid_l2, key=valid_l2.get)
        lines.append(f"Lowest mean relative L2 (u): **degree={best_degree}** ({valid_l2[best_degree]:.4f}).\n")
    else:
        lines.append("No degree produced a finite relative L2 across all seeds.\n")

    (OUT_ROOT / "report.md").write_text("".join(lines))
    print(f"Wrote report to {OUT_ROOT / 'report.md'}")


def main() -> None:
    ref_cfg = load_reference_config()
    ds_cfg = ref_cfg["dataset"]
    cert_k = ref_cfg["certificate"]["k"]

    train_run = select_run(REPO_ROOT / ds_cfg["data_dir"], ds_cfg["split"], **ds_cfg["select"])
    ref = {"u": train_run["u"], "v": train_run["v"], "w": train_run["w"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    n_frames, ny, nx = ref["u"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = FentonKarmaParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**ref_cfg["stimulus"])

    print(f"Reference instance: {train_run['run_path']} (tissue={train_run['meta']['tissue_type']}, block_present={train_run['meta']['block_present']})")

    rows = []
    for degree in DEGREES:
        for seed in SEEDS:
            row = run_one_point(degree, seed, ref_cfg, ref, domain, params, stim, train_run, cert_k)
            rows.append(row)

    summary = aggregate(rows)
    write_table_csv(summary, DIRS["tables"] / "table_results.csv")
    write_summary_json(summary, OUT_ROOT / "summary.json")
    make_figures(summary, rows)
    checks = scientific_checks(summary)
    with open(OUT_ROOT / "scientific_checks.json", "w") as f:
        json.dump(checks, f, indent=2, default=str)
    write_report(summary, checks, rows, ref_cfg, str(train_run["run_path"]))

    print("\nDone. Summary:")
    for d in DEGREES:
        if d in summary:
            e = summary[d]
            print(f"  degree={d}: rel_l2={e['rel_l2_V_mean']:.4f} ell_c={e['ell_c_mean']:.3f} cert_pass_rate={e['certificate_pass_mean']:.2f} n_diverged={e['n_diverged']}/{e['n_seeds']}")


if __name__ == "__main__":
    main()
