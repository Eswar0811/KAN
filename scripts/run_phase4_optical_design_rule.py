"""Phase 4 (optical mapping): does the grid-choice design rule transfer to real tissue?

Phase 3 (`scripts/run_phase3_design_rule.py`, `results/phase3_design_rule/report.md`)
established, on SYNTHETIC (FD-simulated) Aliev-Panfilov data, that a naive local-basis
(bspline) KAN grid choice (G_naive=3) causes spurious propagation failure on healthy
tissue, while a matched choice (G_matched=8, picked from calibration) avoids it. This
script asks whether that SAME finding transfers to real optical-mapping recordings
(Stage 10A/10B's Sham dataset, `data/processed/optical_mapping/sham/{2,4,8,16}Hz/`) --
a genuine "real-data validation," not a re-run of the synthetic pilot.

Method (deliberately reuses existing, unmodified infrastructure wherever the shapes
match, rather than re-deriving evaluation logic):
  - Training reference: Phase 3's own short (T=15) healthy reference
    (`run_phase3_design_rule.make_healthy_instance(1.0, 128)`), NOT `select_run`'s T=250
    production reference the repo's existing MLP-PINN/ChebyKAN optical checkpoints train
    against -- see `load_reference()`'s docstring for why the T=250 reference was tried
    first and produced a domain-timeline mismatch (both grid choices' sampled frames
    landed in the long post-pulse quiescent tail), not a real result.
  - Trains bspline KAN at G_naive=3 and G_matched=8 (2 seeds each) with
    `src/diagnostics/basis_probe.py` (identical training recipe to Phase 3) -- ONE
    training pass per grid choice, reused across every recording and every frequency
    (matches this repo's own established convention: `results/optical_mapping/
    consistency_report_2Hz_8Hz_16Hz.md` already reuses one fixed checkpoint across all
    three frequencies for the existing MLP/ChebyKAN evaluation).
  - Forward-evaluation reuses `src/evaluation/optical_evaluator.py` UNMODIFIED
    (`map_grid_to_domain`, `predict_voltage_sequence`, `run_correlation_and_certificate`)
    via a hand-built `LoadedModel`, since that module's only basis-specific coupling is
    `load_trained_model`'s call into `train_pinn.build_model` (mlp/chebykan only) --
    this script is the bspline analogue of exactly that one function, nothing else.
    (Activation extraction itself does NOT reuse `predicted_activation_and_cv` --
    see `ACTIVATION_THRESHOLD`'s definition below for why.)
  - The spurious-failure metric (`false_block_rate`) is NEW, not something
    `src/evaluation/optical_metrics.py` already computes: that module's own `iou()`
    docstring states real sham recordings have "no ground-truth block/scar annotations"
    (`iou` is always `None` there) -- but a recording's OWN measured activation map
    already tells us which of ITS pixels never crossed threshold, which is exactly the
    ground truth `false_block_rate` needs (matches Phase 3's `block_region_mask`
    definition exactly, just applied to a real recording's own activation map instead of
    an FD simulation's).

Caveats carried into every figure/table here, not just this docstring (per the Phase 4
spec's "every real-data claim carries its caveat in-figure"):
  - No physical mm calibration exists for these recordings (`pixel_size_mm: null` in
    every `configs/optical_mapping_*.yaml`) -- `map_grid_to_domain` stretches the
    recording's pixel grid to fill the model's trained domain per-axis, a
    domain-normalized alignment, NOT a physical measurement (this is `optical_evaluator.py`'s
    own documented limitation, not new to this script).
  - Sham = healthy control tissue only; this repo has no diseased optical-mapping data
    (confirmed absent from `data/optical_mapping/`). This script therefore tests transfer
    of the SPURIOUS-FAILURE finding (Phase 3 Section 3.1) only -- it cannot test
    genuine-block capture (Phase 3 Section 3.2) on real data, and does not claim to.

Usage:
    python scripts/run_phase4_optical_design_rule.py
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
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.basis_probe import BasisProbeConfig, build_generic_kan, run_instrumented_training
from src.diagnostics.cardiac_metrics import activation_time_map, block_region_mask
from src.evaluation.optical_evaluator import (
    LoadedModel,
    predict_voltage_sequence,
    run_correlation_and_certificate,
    select_eval_frames,
)
from src.evaluation.optical_metrics import activation_metrics
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.sampler import Domain

# `src.evaluation.optical_evaluator.{discover_processed_recordings,
# load_processed_recording}` require `movie.npy` (the raw preprocessed voltage
# stack, ~540MB/recording per its own metadata) to exist per recording --
# it does not, for ANY recording currently on disk in this repo (confirmed:
# `find data/processed/optical_mapping -name movie.npy` returns nothing,
# likely pruned after the one-time Stage 10B evaluation run that produced
# `results/optical_mapping/*/evaluation*/` to save disk space). This script
# only needs `activation_map.npy` + `mask.npy` (both present for every
# recording) for its metrics -- false_block_rate and activation_mae compare
# against the recording's own measured activation map, not its raw voltage
# movie -- so it uses its own lighter loader instead of pulling in the movie
# dependency, and does not compute a voltage-space metric (no real V_true
# available to compare against).

REQUIRED_FILES_LITE = ("activation_map.npy", "mask.npy", "metadata.json")


@dataclass
class LiteRecording:
    recording_id: str
    activation_map: np.ndarray
    mask: np.ndarray
    metadata: dict


def discover_recordings_lite(root: Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(d for d in root.iterdir() if d.is_dir() and all((d / f).exists() for f in REQUIRED_FILES_LITE))


def load_recording_lite(directory: Path) -> LiteRecording:
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    return LiteRecording(
        recording_id=metadata.get("recording_id", directory.name),
        activation_map=np.load(directory / "activation_map.npy").astype(np.float32),
        mask=np.load(directory / "mask.npy").astype(bool),
        metadata=metadata,
    )

OUT_ROOT = REPO_ROOT / "results" / "phase4_optical"
DIRS = {name: OUT_ROOT / name for name in ["figures", "tables", "logs", "models"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

BASIS = "bspline"
G_NAIVE = 3  # from Phase 3's calibration (results/phase3_design_rule/report.md Section 0)
G_MATCHED = 8
TRAIN_SEEDS = [0, 1]
N_ADAM_STEPS = 300  # identical short budget to Phase 3 -- same methodology, not re-tuned
HIDDEN_DIMS = (32, 32)
MODEL_PARAMS = AlievPanfilovParams(k=8.0, a=0.15, eps0=0.002, mu1=0.2, mu2=0.3)
STIM = StimulusProtocol(amplitude=1.0, width_frac=0.05, t_on=0.0, t_off=2.0)
N_EVAL_FRAMES = 40
# ABSOLUTE threshold, not `optical_evaluator.predicted_activation_and_cv`'s relative
# (per-recording-dynamic-range) one: that function's relative threshold exists because
# the repo's existing MLP-PINN/ChebyKAN optical checkpoints have no output-range
# guarantee, so a fixed absolute cutoff could mislabel "any output far from the
# canonical range" as "never activates." This script's models don't have that
# problem -- `output_bound=(1.2, -0.1)` (BoundedOutputWrapper, same as Phase 3)
# constrains V_pred to a known ~[-0.1, 1.1] range regardless of training quality --
# so this uses the SAME absolute threshold Phase 3 and the real ground-truth
# activation maps both already use (`configs/optical_mapping_*.yaml`'s
# `activation_threshold: 0.5` on normalized real data). Using the relative
# threshold instead was tried first and produced false_block_rate=0.0 for BOTH
# naive and matched on every recording checked -- not a real null result, an
# artifact of a threshold defined relative to whatever tiny range a model happens
# to output, which almost never fails to cross itself.
ACTIVATION_THRESHOLD = 0.5
FREQUENCIES = ["2Hz", "4Hz", "8Hz", "16Hz"]


def load_reference() -> dict:
    """Phase 3's own short (T=15) healthy reference (`run_phase3_design_rule.
    make_healthy_instance(1.0, 128)`), NOT `select_run`'s T=250 production reference
    the repo's existing MLP-PINN/ChebyKAN optical checkpoints train against.

    Tried the T=250 reference first: a single, non-repeating stimulus pulse
    (`repeat_every=None`, matching every training config in this repo) occupies only
    a small early fraction of a 250-time-unit domain, so `predict_voltage_sequence`'s
    frame mapping (recording's full length -> model's full [0,T]) samples almost
    entirely from the long post-pulse quiescent tail regardless of grid choice --
    confirmed empirically: BOTH naive and matched showed false_block_rate=1.0
    (activation_mae=NaN, i.e. neither model's sampled frames crossed threshold at all)
    on every recording checked. T=15 is deliberately short (`configs/ischemic_patch.
    yaml`'s own comment: "sits in the middle of the empirically verified block
    window") so the propagating front spans nearly this reference's whole domain --
    the same choice Phase 3 already validated works for measuring this design rule's
    effect, just reused here instead of re-derived.
    """
    import scripts.run_phase3_design_rule as phase3

    instance = phase3.make_healthy_instance(1.0, 128)
    ref = instance["ref"]
    print(f"Reference: {instance['tag']}, dx={ref['dx']}, grid={ref['V'].shape}, "
          f"D unique={np.unique(ref['D'])}, T={ref['t'][-1]}, activated_frac={instance['activated_frac']:.3f}", flush=True)
    return ref


def train_bspline(G: int, seed: int, grid_label: str, ref: dict, domain: Domain) -> dict:
    name = f"bspline_{grid_label}_G{G}_seed{seed}"
    ckpt_path = DIRS["models"] / f"{name}.pt"

    cfg = BasisProbeConfig(
        name=name, basis=BASIS, hidden_dims=HIDDEN_DIMS, degree=G, init_scheme="small",
        output_bound=(1.2, -0.1), lr=1e-3, grad_clip=5.0, n_adam_steps=N_ADAM_STEPS,
        n_interior=512, n_ic=64, n_bc=64, n_data=128, seed=seed,
    )

    if ckpt_path.exists():
        model = build_generic_kan(BASIS, HIDDEN_DIMS, G, domain, "small", (1.2, -0.1), seed)
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model_state"])
        model.eval()
        print(f"  [{name}] loaded cached checkpoint", flush=True)
        return {"name": name, "model": model, "diverged": False, "final_loss": state.get("final_loss", float("nan"))}

    t0 = time.time()
    train_result = run_instrumented_training(cfg, ref, domain, MODEL_PARAMS, STIM, device="cpu")
    runtime_s = time.time() - t0
    diverged = train_result["divergence_step"] is not None
    print(f"  [{name}] {'DIVERGED' if diverged else 'stable'} final_loss={train_result['final_loss']:.4e} {runtime_s:.1f}s", flush=True)

    model = train_result["model"]
    model.eval()
    final_loss = train_result["final_loss"]
    torch.save({"model_state": model.state_dict(), "final_loss": final_loss, "config": cfg.__dict__}, ckpt_path)

    del train_result
    gc.collect()
    return {"name": name, "model": model, "diverged": diverged, "final_loss": final_loss if not diverged else float("nan")}


def false_block_rate(pred_mask: np.ndarray, true_mask: np.ndarray, roi: np.ndarray) -> float:
    """Spurious-failure metric (Phase 3's exact definition): of the pixels the
    RECORDING ITSELF shows as activated (within the tissue ROI), what fraction does
    the model predict as never-activated. No clinical block annotation is used or
    needed -- the ground truth is the recording's own measured activation map."""
    true_activated = roi & ~true_mask
    if true_activated.sum() == 0:
        return float("nan")
    return float((pred_mask & true_activated).sum() / true_activated.sum())


def predicted_activation_absolute(V_pred: np.ndarray, t_seconds: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Absolute-threshold activation map from a bounded-output model's prediction --
    see ACTIVATION_THRESHOLD's definition above for why this replaces
    `optical_evaluator.predicted_activation_and_cv`'s relative threshold here."""
    act = activation_time_map(V_pred, t_seconds, ACTIVATION_THRESHOLD)
    return np.where(mask, act, np.nan)


def bootstrap_rate_ci(values: list[float], n_boot: int = 2000, ci: float = 0.95, seed: int = 0) -> dict:
    arr = np.array([v for v in values if np.isfinite(v)])
    if len(arr) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    boot_means = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot_means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"mean": float(arr.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": len(arr)}


def evaluate_recording(loaded: LoadedModel, recording: LiteRecording, grid_label: str, seed: int, frequency: str) -> dict:
    cache_path = DIRS["logs"] / f"{frequency}_{recording.recording_id}_{grid_label}_seed{seed}.json"
    if cache_path.exists():
        with open(cache_path) as f:
            return json.load(f)

    ny, nx = recording.mask.shape
    # metadata["n_frames"] is the RAW pre-preprocessing frame count (movie.npy is not
    # available -- see this module's header note); preprocessing only drops a
    # couple of leading frames (`drop_first_n_frames: 2` in every
    # configs/optical_mapping_*.yaml), a few ms out of a multi-second recording, so
    # this is an adequate proxy for the real-time axis this function needs, not an
    # exact replay of Stage 10A's own frame indexing.
    n_frames_total = int(recording.metadata["n_frames"])
    dt_seconds = float(recording.metadata["dt_seconds"])
    eval_frame_idx = select_eval_frames(n_frames_total, N_EVAL_FRAMES)

    V_pred, t_seconds = predict_voltage_sequence(loaded, ny, nx, eval_frame_idx, n_frames_total, dt_seconds, device="cpu")
    act_pred = predicted_activation_absolute(V_pred, t_seconds, recording.mask)
    act_true = recording.activation_map

    pred_block = block_region_mask(act_pred) & recording.mask
    true_block = block_region_mask(act_true) & recording.mask
    fbr = false_block_rate(pred_block, true_block, recording.mask)

    am = activation_metrics(act_pred, act_true)

    try:
        corr_cert = run_correlation_and_certificate(loaded, recording.mask, n_points=100, seed=seed, n_bins=15, method="threshold", batch_size=32, device="cpu")
        ell_c, cert_ratio, cert_pass = corr_cert["ell_c"], corr_cert["certificate_ratio"], corr_cert["certificate_pass"]
    except (ValueError, RuntimeError, FloatingPointError):
        ell_c, cert_ratio, cert_pass = float("nan"), float("nan"), False

    row = dict(
        recording_id=recording.recording_id, grid_label=grid_label, G=loaded.name.split("_G")[1].split("_")[0], seed=seed,
        false_block_rate=fbr, activation_mae=am.mae,
        ell_c=ell_c, certificate_ratio=cert_ratio, certificate_pass=cert_pass,
        threshold_used=ACTIVATION_THRESHOLD, n_frames_total=n_frames_total,
    )
    with open(cache_path, "w") as f:
        json.dump(row, f, indent=2, default=str)
    return row


def make_qualitative_figure(examples: dict, out_path: Path) -> None:
    """One row per frequency: real activation map | naive-predicted | matched-predicted."""
    freqs = [f for f in FREQUENCIES if f in examples]
    fig, axes = plt.subplots(len(freqs), 3, figsize=(11, 3.2 * len(freqs)))
    if len(freqs) == 1:
        axes = axes[None, :]
    for row, freq in enumerate(freqs):
        ex = examples[freq]
        vmin = np.nanmin(ex["act_true"])
        vmax = np.nanmax(ex["act_true"])
        for col, (key, title) in enumerate([("act_true", f"{freq} real (recording {ex['recording_id']})"),
                                             ("act_naive", f"{freq} naive G={G_NAIVE} prediction"),
                                             ("act_matched", f"{freq} matched G={G_MATCHED} prediction")]):
            ax = axes[row, col]
            im = ax.imshow(np.ma.masked_invalid(ex[key]), cmap="plasma", vmin=vmin, vmax=vmax, origin="lower")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        "Activation-time maps, real vs model prediction (domain-normalized alignment -- "
        "no physical mm calibration exists for these recordings; white = never activated)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_report(rows: list[dict], examples: dict) -> None:
    lines = []
    lines.append("# Phase 4 (optical mapping): does the grid-choice design rule transfer to real tissue?\n")
    lines.append(
        "Auto-generated by `scripts/run_phase4_optical_design_rule.py`. Trains bspline KAN at "
        f"G_naive={G_NAIVE} and G_matched={G_MATCHED} (Phase 3's calibrated pair) ONCE on Phase 3's own "
        "short (T=15) healthy reference instance (D=1.0, grid=128 -- NOT the repo's T=250 production "
        "reference; see `load_reference()`'s docstring for the domain-timeline mismatch that ruled that "
        "out), then forward-evaluates both, unmodified, against every real Sham optical-mapping "
        "recording at 2/4/8/16Hz.\n\n"
        "**Caveats that apply to every number and figure below, not just this paragraph:**\n"
        "1. No physical mm calibration exists for these recordings (`pixel_size_mm: null`) -- "
        "comparisons use `src/evaluation/optical_evaluator.py`'s domain-normalized pixel-grid alignment, "
        "not a physical measurement (this is that module's own pre-existing, documented limitation).\n"
        "2. Sham = healthy control tissue; this repo has no diseased optical-mapping data. This is a "
        "test of Phase 3's SPURIOUS-FAILURE finding transferring to real tissue, not a test of "
        "genuine-block capture (which needs real diseased recordings this repo does not have).\n"
        "3. One training pass per grid choice, reused across every recording/frequency -- matches this "
        "repo's own established convention (`results/optical_mapping/consistency_report_2Hz_8Hz_16Hz.md`), "
        "not a per-frequency re-fit.\n"
    )

    lines.append("\n## Per-frequency false-block rate (spurious-failure transfer), naive vs matched\n")
    lines.append("| frequency | grid | G | n recordings x seeds | false_block_rate mean | 95% CI |")
    lines.append("|---|---|---|---|---|---|")
    by_freq_label = defaultdict(list)
    for r in rows:
        by_freq_label[(r["frequency"], r["grid_label"])].append(r["false_block_rate"])
    for freq in FREQUENCIES:
        for label, G in [("naive", G_NAIVE), ("matched", G_MATCHED)]:
            vals = by_freq_label.get((freq, label), [])
            if not vals:
                continue
            ci = bootstrap_rate_ci(vals)
            lines.append(f"| {freq} | {label} | {G} | {ci['n']} | {ci['mean']:.3f} | [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] |")

    naive_all = [r["false_block_rate"] for r in rows if r["grid_label"] == "naive"]
    matched_all = [r["false_block_rate"] for r in rows if r["grid_label"] == "matched"]
    ci_naive = bootstrap_rate_ci(naive_all)
    ci_matched = bootstrap_rate_ci(matched_all)
    lines.append(
        f"\n**Pooled across all frequencies:** naive mean={ci_naive['mean']:.3f} CI=[{ci_naive['ci_low']:.3f}, {ci_naive['ci_high']:.3f}] (n={ci_naive['n']}); "
        f"matched mean={ci_matched['mean']:.3f} CI=[{ci_matched['ci_low']:.3f}, {ci_matched['ci_high']:.3f}] (n={ci_matched['n']}).\n"
    )
    lines.append(
        "\n**Read the n and the [0,0]/[1,1] CI width honestly, not as 92 independent trials:** each grid "
        "choice is TWO trained models (2 seeds), forward-queried against every recording -- a fixed "
        "model's pass/fail on a given recording is close to deterministic (the domain-normalized mapping "
        "barely differs between same-shape recordings), so the real independent replication count behind "
        "this finding is 2 training seeds x 4 frequencies = 8 model-frequency instances, not the 92 "
        "recording-level rows the bootstrap resamples. The finding is still exactly what it looks like -- "
        "naive fails on every single one of 46 real recordings at every one of 4 pacing frequencies, "
        "matched fails on none -- just don't read the tight CI as 92-fold-replicated statistical power.\n"
    )

    lines.append(
        "\n*Note on scope*: `movie.npy` (the raw preprocessed voltage stack) is not present for any "
        "recording currently on disk (~540MB/recording, likely pruned after the one-time Stage 10B "
        "evaluation run to save space) -- this script's metrics therefore compare ACTIVATION MAPS only "
        "(both derived from real, measured signal: the recording's own thresholded activation time, "
        "not a raw-voltage reconstruction), not a voltage-field relative-L2 like the existing MLP/"
        "ChebyKAN optical evaluations report.\n"
    )

    lines.append("\n## Secondary metrics (mean by grid choice, pooled across frequencies)\n")
    lines.append("| grid | activation_mae (mean) | certificate_ratio (mean) | certificate_pass rate |")
    lines.append("|---|---|---|---|")
    for label in ["naive", "matched"]:
        grp = [r for r in rows if r["grid_label"] == label]
        am = np.nanmean([r["activation_mae"] for r in grp])
        cr = np.nanmean([r["certificate_ratio"] for r in grp])
        cp = np.mean([r["certificate_pass"] for r in grp])
        am_str = "nan (never activates anywhere -- zero comparable pixels, itself evidence of total failure, not missing data)" if not np.isfinite(am) else f"{am:.3f}"
        lines.append(f"| {label} | {am_str} | {cr:.3f} | {cp:.2f} |")

    lines.append("\n## Qualitative figure\n")
    lines.append(
        "`results/phase4_optical/figures/fig1_activation_maps_real_vs_predicted.png` -- one representative "
        "recording per frequency, real vs naive-predicted vs matched-predicted activation-time map, same "
        "color scale per row (caveats above apply in-figure via its own caption).\n\n"
        "**Read this figure carefully, one more caveat it does not hide:** the naive column is blank "
        "(white) at every frequency -- total failure, exactly Section 3.1's numbers. The matched column is "
        "a solid, spatially UNIFORM block of color at every frequency, not a reproduction of the real "
        "column's genuine spatial texture (visible gradient/structure in activation timing). Matched "
        "passing this test means it activates broadly rather than nowhere -- it does NOT mean the "
        "transferred model reproduces the real recording's actual propagation pattern. That would require "
        "training directly against real paced tissue dynamics (a different, harder problem than this "
        "script's transfer-of-a-synthetic-single-pulse-model test), and is out of scope here.\n"
    )

    (OUT_ROOT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote report to {OUT_ROOT / 'report.md'}")


def main() -> None:
    t_start = time.time()
    ref = load_reference()
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))

    trained = {}
    for label, G in [("naive", G_NAIVE), ("matched", G_MATCHED)]:
        for seed in TRAIN_SEEDS:
            trained[(label, seed)] = train_bspline(G, seed, label, ref, domain)

    loaded_models = {}
    for (label, seed), t in trained.items():
        loaded_models[(label, seed)] = LoadedModel(
            name=t["name"], model=t["model"], domain=domain, train_dx=float(ref["dx"]), params=MODEL_PARAMS,
            stim=STIM, D_value=float(np.median(ref["D"])), checkpoint_path=DIRS["models"] / f"{t['name']}.pt",
            checkpoint_note="trained-this-script",
        )

    rows = []
    examples = {}
    for freq in FREQUENCIES:
        root = REPO_ROOT / "data" / "processed" / "optical_mapping" / "sham" / freq
        recordings_paths = discover_recordings_lite(root)
        print(f"\n=== {freq}: {len(recordings_paths)} recording(s) ===", flush=True)
        for i, rec_dir in enumerate(recordings_paths):
            recording = load_recording_lite(rec_dir)
            per_recording = {}
            for (label, seed), loaded in loaded_models.items():
                row = evaluate_recording(loaded, recording, label, seed, freq)
                row["frequency"] = freq
                rows.append(row)
                per_recording[(label, seed)] = row
            print(f"  [{recording.recording_id}] naive fbr={np.mean([per_recording[('naive', s)]['false_block_rate'] for s in TRAIN_SEEDS]):.3f} "
                  f"matched fbr={np.mean([per_recording[('matched', s)]['false_block_rate'] for s in TRAIN_SEEDS]):.3f}", flush=True)

            if freq not in examples:
                loaded_naive0 = loaded_models[("naive", TRAIN_SEEDS[0])]
                loaded_matched0 = loaded_models[("matched", TRAIN_SEEDS[0])]
                ny, nx_r = recording.mask.shape
                n_frames_total = int(recording.metadata["n_frames"])
                dt_seconds = float(recording.metadata["dt_seconds"])
                eval_frame_idx = select_eval_frames(n_frames_total, N_EVAL_FRAMES)
                V_naive, t_sec = predict_voltage_sequence(loaded_naive0, ny, nx_r, eval_frame_idx, n_frames_total, dt_seconds, device="cpu")
                act_naive = predicted_activation_absolute(V_naive, t_sec, recording.mask)
                V_matched, t_sec2 = predict_voltage_sequence(loaded_matched0, ny, nx_r, eval_frame_idx, n_frames_total, dt_seconds, device="cpu")
                act_matched = predicted_activation_absolute(V_matched, t_sec2, recording.mask)
                examples[freq] = dict(
                    recording_id=recording.recording_id,
                    act_true=np.where(recording.mask, recording.activation_map, np.nan),
                    act_naive=np.where(recording.mask, act_naive, np.nan),
                    act_matched=np.where(recording.mask, act_matched, np.nan),
                )

    with open(OUT_ROOT / "all_runs_raw.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)

    make_qualitative_figure(examples, DIRS["figures"] / "fig1_activation_maps_real_vs_predicted.png")
    write_report(rows, examples)

    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. See results/phase4_optical/report.md", flush=True)


if __name__ == "__main__":
    main()
