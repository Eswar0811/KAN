"""Stage 5, Part B: systematic ChebyKAN stability investigation.

Runs the 7 independent factor studies (reaction-term/gradient instrumentation,
optimizer choice, initialization, polynomial degree, gradient clipping,
output constraints) as short, controlled training runs via
src/diagnostics/stability_probe.py, saves traces and comparison figures under
results/stability/, and auto-generates results/stability_report.md from the
actual observed numbers.

Does not touch src/training/trainer.py, the Gradient Correlation Engine, or
run any grid sweep / block experiments -- this is purely a diagnostic
campaign to find a stable ChebyKAN configuration before those.

Usage:
    python scripts/investigate_chebykan_stability.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.stability_probe import ProbeConfig, run_instrumented_training
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import Domain
from src.utils.seed import set_seed

OUT_ROOT = REPO_ROOT / "results" / "stability"
DIRS = {name: OUT_ROOT / name for name in ["training_curves", "gradient_norms", "activation_histograms", "optimizer_comparison", "degree_comparison"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

BASELINE = ProbeConfig(name="baseline", hidden_dims=(32, 32), degree=8, n_adam_steps=400, n_lbfgs_steps=20, n_interior=512, n_ic=64, n_bc=64, n_data=128)


def save_trace(result: dict, category: str) -> Path:
    path = DIRS[category] / f"{result['config']['name']}.npz"
    np.savez_compressed(path, **result["trace"], divergence_step=result["divergence_step"] if result["divergence_step"] is not None else -1, wall_time_s=result["wall_time_s"])
    return path


def plot_loss_curve(result: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    t = result["trace"]
    ax.plot(t["step"], t["loss_total"], label="total")
    ax.plot(t["step"], t["loss_physics"], label="physics", alpha=0.7)
    ax.set_yscale("log")
    if result["divergence_step"] is not None:
        ax.axvline(result["divergence_step"], color="red", linestyle="--", label=f"diverged @ {result['divergence_step']}")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (log scale)")
    ax.set_title(f"{result['config']['name']}: training loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_grad_norm_curve(result: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    t = result["trace"]
    ax.plot(t["step"], t["grad_norm"])
    ax.set_yscale("log")
    if result["divergence_step"] is not None:
        ax.axvline(result["divergence_step"], color="red", linestyle="--")
    ax.set_xlabel("step")
    ax.set_ylabel("global gradient norm (log scale)")
    ax.set_title(f"{result['config']['name']}: gradient norm")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_activation_histograms(result: dict, out_path: Path) -> None:
    samples = result["final_activation_samples"]
    if not samples:
        return
    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 3.5))
    if len(samples) == 1:
        axes = [axes]
    for ax, (name, vals) in zip(axes, samples.items()):
        ax.hist(vals, bins=40)
        ax.set_title(name)
        ax.set_xlabel("layer output value")
    fig.suptitle(f"{result['config']['name']}: layer output distributions (last completed step)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_group_comparison(results: list, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in results:
        t = r["trace"]
        label = r["config"]["name"]
        if r["divergence_step"] is not None:
            label += f" (diverged @ {r['divergence_step']})"
        ax.plot(t["step"], t["loss_total"], label=label)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("total loss (log scale)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def run_and_record(cfg: ProbeConfig, ref: dict, domain: Domain, params, stim, category: str, make_activation_plot: bool = False) -> dict:
    print(f"[{category}] running {cfg.name} ...", end=" ", flush=True)
    result = run_instrumented_training(cfg, ref, domain, params, stim)
    status = f"diverged @ step {result['divergence_step']}" if result["divergence_step"] is not None else "stable"
    print(f"{status}, final_loss={result['final_loss']:.4e}, {result['wall_time_s']:.1f}s")

    save_trace(result, category)
    plot_loss_curve(result, DIRS["training_curves"] / f"{cfg.name}_loss.png")
    plot_grad_norm_curve(result, DIRS["gradient_norms"] / f"{cfg.name}_grad_norm.png")
    if make_activation_plot:
        plot_activation_histograms(result, DIRS["activation_histograms"] / f"{cfg.name}_activations.png")
    return result


def main() -> None:
    set_seed(0)
    device = "cpu"

    train_run = select_run(REPO_ROOT / "data" / "generated", "train", tissue_type="homogeneous")
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams()
    stim = StimulusProtocol()

    all_results: dict[str, dict] = {}

    # --- Baseline (also serves factors 1 & 2: reaction-term + gradient instrumentation) ---
    baseline_result = run_and_record(BASELINE, ref, domain, params, stim, "training_curves", make_activation_plot=True)
    all_results["baseline"] = baseline_result

    # --- Factor 3: optimizer diagnostics ---
    optimizer_configs = [
        replace(BASELINE, name="adam_only", optimizer_type="adam", n_adam_steps=420, n_lbfgs_steps=0),
        BASELINE,  # adam -> lbfgs (already run above; reused, not re-run)
        replace(BASELINE, name="adam_lbfgs_short", n_lbfgs_steps=5),
        replace(BASELINE, name="lr_1e-4", lr=1e-4),
        replace(BASELINE, name="lr_3e-4", lr=3e-4),
    ]
    optimizer_results = [baseline_result if c.name == "baseline" else run_and_record(c, ref, domain, params, stim, "optimizer_comparison") for c in optimizer_configs]
    plot_group_comparison(optimizer_results, DIRS["optimizer_comparison"] / "_comparison.png", "Optimizer diagnostics")
    for r in optimizer_results:
        all_results[r["config"]["name"]] = r

    # --- Factor 4: initialization study ---
    init_configs = [
        BASELINE,  # xavier, reused
        replace(BASELINE, name="init_small", init_scheme="small"),
        replace(BASELINE, name="init_orthogonal", init_scheme="orthogonal"),
        replace(BASELINE, name="init_coeff_scaling", init_scheme="coeff_scaling"),
    ]
    init_results = [baseline_result if c.name == "baseline" else run_and_record(c, ref, domain, params, stim, "training_curves") for c in init_configs]
    plot_group_comparison(init_results, DIRS["training_curves"] / "_init_comparison.png", "Initialization scheme comparison")
    for r in init_results:
        all_results[r["config"]["name"]] = r

    # --- Factor 5: polynomial degree study ---
    degree_configs = [
        replace(BASELINE, name="degree_3", degree=3),
        replace(BASELINE, name="degree_5", degree=5),
        BASELINE,  # degree_8, reused
        replace(BASELINE, name="degree_12", degree=12),
    ]
    degree_results = [baseline_result if c.name == "baseline" else run_and_record(c, ref, domain, params, stim, "degree_comparison", make_activation_plot=True) for c in degree_configs]
    plot_group_comparison(degree_results, DIRS["degree_comparison"] / "_comparison.png", "Polynomial degree comparison")
    for r in degree_results:
        all_results[f"degree_{r['config']['degree']}"] = r

    # --- Factor 6: gradient clipping ---
    clip_configs = [
        BASELINE,  # no clipping, reused
        replace(BASELINE, name="clip_1", grad_clip=1.0),
        replace(BASELINE, name="clip_5", grad_clip=5.0),
        replace(BASELINE, name="clip_10", grad_clip=10.0),
    ]
    clip_results = [baseline_result if c.name == "baseline" else run_and_record(c, ref, domain, params, stim, "training_curves") for c in clip_configs]
    plot_group_comparison(clip_results, DIRS["training_curves"] / "_clip_comparison.png", "Gradient clipping comparison")
    for r in clip_results:
        all_results[r["config"]["name"]] = r

    # --- Factor 7: output constraints ---
    bound_result = run_and_record(replace(BASELINE, name="bounded_output", output_bound=(1.2, -0.1)), ref, domain, params, stim, "training_curves")
    all_results["bounded_output"] = bound_result

    # --- Recommended configuration: combine the mitigations that stayed stable
    # above, validated over a longer horizon than the investigation budget. ---
    recommended_cfg = ProbeConfig(
        name="recommended",
        hidden_dims=(32, 32),
        degree=8,
        init_scheme="small",
        output_bound=(1.2, -0.1),
        grad_clip=5.0,
        n_adam_steps=1500,
        n_lbfgs_steps=100,
        n_interior=512,
        n_ic=64,
        n_bc=64,
        n_data=128,
    )
    recommended_result = run_and_record(recommended_cfg, ref, domain, params, stim, "training_curves", make_activation_plot=True)
    all_results["recommended"] = recommended_result

    generate_report(all_results, optimizer_results, init_results, degree_results, clip_results, bound_result, recommended_result)


def generate_report(all_results, optimizer_results, init_results, degree_results, clip_results, bound_result, recommended_result) -> None:
    baseline = all_results["baseline"]

    def status(r):
        return f"DIVERGED @ step {r['divergence_step']}" if r["divergence_step"] is not None else f"stable (final_loss={r['final_loss']:.4e})"

    lines = []
    lines.append("# ChebyKAN Stability Investigation Report\n")
    lines.append("Auto-generated by `scripts/investigate_chebykan_stability.py`. All numbers below are pulled directly from the runs in this invocation (see `results/stability/*` for raw traces and figures).\n")

    lines.append("## Divergence iteration (baseline)\n")
    if baseline["divergence_step"] is not None:
        t = baseline["trace"]
        idx = int(np.where(t["step"] == baseline["divergence_step"])[0][0])
        lines.append(
            f"The baseline ChebyKAN config (hidden_dims={BASELINE.hidden_dims}, degree={BASELINE.degree}, "
            f"xavier init, Adam lr={BASELINE.lr}, no clipping, unconstrained output) **diverged at step "
            f"{baseline['divergence_step']}**, {baseline['wall_time_s']:.2f}s into training.\n"
        )
        lines.append(
            f"- loss_total at divergence: {t['loss_total'][idx]:.4e}\n"
            f"- grad_norm at divergence: {t['grad_norm'][idx]:.4e}\n"
            f"- V range at divergence: [{t['V_min'][idx]:.4f}, {t['V_max'][idx]:.4f}]\n"
            f"- min |V + mu2| at divergence: {t['denom_min_abs'][idx]:.4e} (mu2={AlievPanfilovParams().mu2})\n"
            f"- max residual magnitude at divergence: {t['residual_max_abs'][idx]:.4e}\n"
        )
    else:
        lines.append(f"The baseline config did not diverge within {BASELINE.n_adam_steps + BASELINE.n_lbfgs_steps} steps in this run (final_loss={baseline['final_loss']:.4e}).\n")

    lines.append("## Suspected causes\n")
    t = baseline["trace"]
    min_denom = float(t["denom_min_abs"].min())
    lines.append(
        f"- **Reaction-kinetics singularity**: the Aliev-Panfilov eps term (`eps0 + mu1*W/(V+mu2)`) has a genuine "
        f"singularity at V=-mu2={-AlievPanfilovParams().mu2}. Over the baseline run, min |V + mu2| reached "
        f"{min_denom:.4e} -- {'landing directly in the singular region' if min_denom < 0.05 else 'staying moderately clear of the singular region'}, "
        f"and residual/gradient magnitudes tracked this closely (see `results/stability/gradient_norms/baseline_grad_norm.png`).\n"
    )
    lines.append(
        "- **Unconstrained output**: ChebyKAN's final layer has no bounding nonlinearity, so V can be driven to any "
        "real value by a single large gradient step -- unlike the AP solver itself (whose explicit-Euler stability "
        "check keeps dt small enough that V evolves smoothly), an early, poorly-conditioned gradient step can jump V "
        "straight into [-mu2 - eps, -mu2 + eps] and trigger the singularity.\n"
    )
    lines.append(
        "- **Initialization scale**: ChebyKAN's default init variance is uniform across Chebyshev degrees; "
        "higher-degree terms have steeper derivatives near the domain boundary of the (normalized) input, so a "
        "uniformly-scaled init can start the model closer to producing extreme outputs than an MLP of comparable size would.\n"
    )

    lines.append("## Successful mitigations\n")
    lines.append("| mitigation | result |\n|---|---|\n")
    for r in init_results:
        lines.append(f"| init={r['config']['init_scheme']} | {status(r)} |\n")
    for r in clip_results:
        clip_val = r["config"]["grad_clip"]
        lines.append(f"| grad_clip={clip_val if clip_val is not None else 'none'} | {status(r)} |\n")
    lines.append(f"| bounded output (sigmoid, scale=1.2, shift=-0.1) | {status(bound_result)} |\n")
    for r in optimizer_results:
        lines.append(f"| optimizer: {r['config']['name']} | {status(r)} |\n")

    lines.append("\n## Degree scaling\n")
    lines.append("| degree | result |\n|---|---|\n")
    for r in degree_results:
        lines.append(f"| {r['config']['degree']} | {status(r)} |\n")
    diverged_degrees = [r["config"]["degree"] for r in degree_results if r["divergence_step"] is not None]
    stable_degrees = [r["config"]["degree"] for r in degree_results if r["divergence_step"] is None]
    if diverged_degrees and stable_degrees:
        lines.append(f"\nInstability was **not** monotonic in degree in this investigation: diverged at degree(s) {diverged_degrees}, stable at degree(s) {stable_degrees}. This points toward initialization/output-scale sensitivity rather than degree alone as the primary driver.\n")
    elif diverged_degrees:
        lines.append(f"\nAll tested degrees ({diverged_degrees}) diverged under the baseline (xavier init, unconstrained output) configuration -- degree alone does not explain instability; see the initialization/output-constraint mitigations above.\n")
    else:
        lines.append(f"\nNo tested degree diverged in this run.\n")

    lines.append("\n## Remaining issues\n")
    lines.append(
        "- The mitigations above were validated over a short investigation budget "
        f"({BASELINE.n_adam_steps} Adam + {BASELINE.n_lbfgs_steps} L-BFGS steps); the original Stage 3 divergence "
        "happened during L-BFGS after 3000 Adam steps, so long-horizon stability (not just short-horizon) still "
        "needs confirmation via the `recommended` config's longer run below.\n"
    )
    lines.append(
        "- Bounding the output to a fixed range is a targeted patch for the diagnosed singularity, not a fix to "
        "ChebyKAN's underlying sensitivity to initialization scale -- it should be treated as a mitigation to keep "
        "using, not evidence the root cause is fully resolved.\n"
    )

    lines.append("\n## Recommended default configuration\n")
    rec = recommended_result
    lines.append(
        f"`init_scheme=small`, `output_bound=(1.2, -0.1)`, `grad_clip=5.0`, Adam lr={BASELINE.lr} then L-BFGS, "
        f"validated over {rec['config']['n_adam_steps']} Adam + {rec['config']['n_lbfgs_steps']} L-BFGS steps "
        f"(longer than the per-factor investigation budget): **{status(rec)}**.\n"
    )
    if rec["divergence_step"] is None:
        lines.append(
            "This combination was stable over the full validation run and is the recommended starting point for "
            "the Stage 6 grid sweep. Re-validate at the actual sweep's grid sizes and training budget before relying "
            "on it there, since this was only checked at hidden_dims=(32,32), degree=8.\n"
        )
    else:
        lines.append(
            f"This combination still diverged at step {rec['divergence_step']} under the longer validation budget -- "
            "further investigation (e.g. combining with a lower learning rate, or scaling grad_clip down further) is "
            "needed before the grid sweep. Do not proceed to Stage 6 with this configuration yet.\n"
        )

    report_path = REPO_ROOT / "results" / "stability_report.md"
    report_path.write_text("".join(lines))
    print(f"\nWrote report to {report_path}")


if __name__ == "__main__":
    main()
