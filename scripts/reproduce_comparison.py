"""Stage 10C, Part 6: reproduce the benchmark comparisons using the new
stable ChebyKAN checkpoint, and report old-vs-stable deltas.

Covers:
    - Stage 3 (synthetic homogeneous instance): reuses
      compare_mlp_chebykan.predict_full_field and
      src/diagnostics/cardiac_metrics.py (activation_time_map,
      conduction_velocity, conduction_velocity_map) and the gradient
      correlation engine / certificate (src/diagnostics/correlation_length.py,
      certificate.py) -- all unmodified, and none of them retrained; this
      script only *loads* the existing MLP checkpoint and the old/new
      ChebyKAN checkpoints and evaluates them.
    - Stage 10B (real optical-mapping recordings): reuses
      scripts/run_optical_evaluation.py's `evaluate_one` directly against all
      10 processed recordings, for the old (NaN-fallback) and new (stable)
      ChebyKAN checkpoints.

Stage 9 (Fenton-Karma comparative analysis, scripts/run_comparative_analysis_fk.py)
is *not* rerun here: it reads pre-computed grid-sweep JSON logs for degree-12/48
ChebyKAN instances trained fresh within that sweep, never touching the
degree-8 `chebykan_pinn_ap_homogeneous_g8` checkpoint this stage fixes --
verified by inspecting results/grid_sweep/summary.json (only a "12" entry
present) and run_comparative_analysis_fk.py's data sources. Documented as
such in comparison_before_after.md rather than fabricating an unrelated rerun.

Writes results/stability/comparison_before_after.md.

Usage:
    python scripts/reproduce_comparison.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from compare_mlp_chebykan import predict_full_field
from src.diagnostics.cardiac_metrics import activation_time_map, conduction_velocity
from src.diagnostics.certificate import certificate
from src.diagnostics.correlation_length import compute_correlation_length, sample_spatial_points
from src.evaluation.optical_evaluator import LoadedModel, discover_processed_recordings, load_processed_recording, load_trained_model
from src.utils.dataset import select_run

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_optical_evaluation import evaluate_one  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "stability"
CHECKPOINT_DIR = REPO_ROOT / "results" / "checkpoints"
OPTICAL_EVAL_CFG = yaml.safe_load((REPO_ROOT / "configs" / "optical_evaluation.yaml").read_text())["evaluation"]


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024


# ---------------------------------------------------------------------------
# Stage 3 reproduction (synthetic homogeneous instance)
# ---------------------------------------------------------------------------

def evaluate_on_synthetic_instance(loaded: LoadedModel, ref: dict) -> dict:
    t0 = time.time()
    n_params = sum(p.numel() for p in loaded.model.parameters())

    V_pred = predict_full_field(loaded.model, ref, device="cpu")
    rel_l2_V = float(np.linalg.norm(V_pred - ref["V"]) / (np.linalg.norm(ref["V"]) + 1e-8))

    act_pred = activation_time_map(V_pred, ref["t"], threshold=0.5)
    act_true = activation_time_map(ref["V"], ref["t"], threshold=0.5)
    both_finite = np.isfinite(act_pred) & np.isfinite(act_true)
    activation_mae = float(np.abs(act_pred[both_finite] - act_true[both_finite]).mean()) if both_finite.any() else float("nan")

    cv_pred = conduction_velocity(act_pred, ref["dx"], ref["dx"])
    cv_true = conduction_velocity(act_true, ref["dx"], ref["dx"])
    cv_error = abs(cv_pred - cv_true) if np.isfinite(cv_pred) and np.isfinite(cv_true) else float("nan")

    points = sample_spatial_points(loaded.domain, ref["D"], ref["dx"], n_points=100, t_fixed=0.5 * loaded.domain.T, seed=0)
    corr = compute_correlation_length(loaded.model, points, loaded.params, loaded.stim, loaded.domain.Lx, n_bins=15, method="threshold", batch_size=32, device="cpu")
    cert = certificate(corr["ell_c"], loaded.D_value, loaded.params.k)

    runtime_s = time.time() - t0
    return {
        "n_parameters": n_params, "runtime_s": runtime_s, "peak_rss_mb": _peak_rss_mb(),
        "voltage_relative_l2": rel_l2_V, "activation_mae": activation_mae,
        "cv_pred": cv_pred, "cv_true": cv_true, "cv_error": cv_error,
        "ell_c": corr["ell_c"], "certificate_ratio": cert["ratio"], "certificate_pass": cert["pass"],
        "checkpoint_note": loaded.checkpoint_note,
    }


def run_stage3(models: dict[str, LoadedModel]) -> dict:
    train_run = select_run(REPO_ROOT / "data" / "generated", split="train", tissue_type="homogeneous")
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    return {name: evaluate_on_synthetic_instance(loaded, ref) for name, loaded in models.items()}


# ---------------------------------------------------------------------------
# Stage 10B reproduction (real optical-mapping recordings)
# ---------------------------------------------------------------------------

def run_stage10b(chebykan_old: LoadedModel, chebykan_stable: LoadedModel) -> dict:
    recordings = discover_processed_recordings(REPO_ROOT / "data" / "processed" / "optical_mapping" / "sham" / "2Hz")
    rows: dict[str, list[dict]] = {"ChebyKAN (old)": [], "ChebyKAN (stable)": []}
    for rec_dir in recordings:
        recording = load_processed_recording(rec_dir)
        from src.evaluation.optical_evaluator import select_eval_frames
        eval_frame_idx = select_eval_frames(recording.movie.shape[0], OPTICAL_EVAL_CFG["n_eval_frames"])
        for label, loaded in [("ChebyKAN (old)", chebykan_old), ("ChebyKAN (stable)", chebykan_stable)]:
            row, _ = evaluate_one(loaded, recording, eval_frame_idx, OPTICAL_EVAL_CFG)
            rows[label].append(row)
        del recording

    def agg(key: str, records: list[dict]) -> float:
        vals = np.array([r[key] for r in records], dtype=float)
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if vals.size else float("nan")

    summary = {}
    for label, records in rows.items():
        summary[label] = {
            "n_recordings": len(records),
            "voltage_relative_l2": agg("voltage_relative_l2", records),
            "activation_mae": agg("activation_mae", records),
            "cv_mean_error": agg("cv_mean_error", records),
            "ell_c": agg("ell_c", records),
            "certificate_ratio": agg("certificate_ratio", records),
            "certificate_pass_rate": float(np.mean([r["certificate_pass"] for r in records])) if records else float("nan"),
            "runtime_s_mean": agg("processing_time_s", records),
            "checkpoint_note": records[0]["checkpoint_note"] if records else None,
        }
    return summary


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(v, nd=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    return f"{v:.{nd}f}"


def write_report(stage3: dict, stage10b: dict, mlp_stage3: dict, path: Path) -> None:
    old, stable = stage3["ChebyKAN (old)"], stage3["ChebyKAN (stable)"]
    old_b, stable_b = stage10b["ChebyKAN (old)"], stage10b["ChebyKAN (stable)"]

    lines = [
        "# Stage 10C, Part 6 -- Benchmark Reproduction: Old vs Stable ChebyKAN Checkpoint", "",
        "Both checkpoints are evaluated only (never retrained here); MLP-PINN is shown as an unaffected reference "
        "(its checkpoint was already finite -- see results/stability/nan_report.md).", "",
        "## Stage 3 (synthetic Aliev-Panfilov homogeneous instance)", "",
        "| metric | MLP-PINN (reference) | ChebyKAN -- old (`" + old["checkpoint_note"] + "`) | ChebyKAN -- stable | delta (stable - old) |",
        "|---|---|---|---|---|",
        f"| Parameters | {mlp_stage3['n_parameters']} | {old['n_parameters']} | {stable['n_parameters']} | {stable['n_parameters'] - old['n_parameters']} |",
        f"| Relative L2 (voltage) | {_fmt(mlp_stage3['voltage_relative_l2'])} | {_fmt(old['voltage_relative_l2'])} | {_fmt(stable['voltage_relative_l2'])} | {_fmt(stable['voltage_relative_l2'] - old['voltage_relative_l2'])} |",
        f"| Activation error (MAE, s) | {_fmt(mlp_stage3['activation_mae'])} | {_fmt(old['activation_mae'])} | {_fmt(stable['activation_mae'])} | {_fmt(stable['activation_mae'] - old['activation_mae'])} |",
        f"| CV error | {_fmt(mlp_stage3['cv_error'])} | {_fmt(old['cv_error'])} | {_fmt(stable['cv_error'])} | {_fmt(stable['cv_error'] - old['cv_error'])} |",
        f"| Correlation length (ell_c) | {_fmt(mlp_stage3['ell_c'])} | {_fmt(old['ell_c'])} | {_fmt(stable['ell_c'])} | {_fmt(stable['ell_c'] - old['ell_c']) if np.isfinite(old['ell_c']) and np.isfinite(stable['ell_c']) else 'n/a'} |",
        f"| Certificate ratio (pass >= 1) | {_fmt(mlp_stage3['certificate_ratio'])} ({mlp_stage3['certificate_pass']}) | {_fmt(old['certificate_ratio'])} ({old['certificate_pass']}) | {_fmt(stable['certificate_ratio'])} ({stable['certificate_pass']}) | -- |",
        f"| Runtime (s, forward eval only) | {_fmt(mlp_stage3['runtime_s'], 2)} | {_fmt(old['runtime_s'], 2)} | {_fmt(stable['runtime_s'], 2)} | {_fmt(stable['runtime_s'] - old['runtime_s'], 2)} |",
        f"| Peak RSS (MB, cumulative high-water mark) | {_fmt(mlp_stage3['peak_rss_mb'], 1)} | {_fmt(old['peak_rss_mb'], 1)} | {_fmt(stable['peak_rss_mb'], 1)} | -- |",
        "",
        "## Stage 10B (10 real Sham 2Hz optical-mapping recordings, aggregated)", "",
        "| metric | ChebyKAN -- old (`" + (old_b["checkpoint_note"] or "") + "`) | ChebyKAN -- stable | delta (stable - old) |",
        "|---|---|---|---|",
        f"| Relative L2 (voltage) | {_fmt(old_b['voltage_relative_l2'])} | {_fmt(stable_b['voltage_relative_l2'])} | {_fmt(stable_b['voltage_relative_l2'] - old_b['voltage_relative_l2'])} |",
        f"| Activation error (MAE, s) | {_fmt(old_b['activation_mae'])} | {_fmt(stable_b['activation_mae'])} | {_fmt(stable_b['activation_mae'] - old_b['activation_mae'])} |",
        f"| CV mean error (px/s) | {_fmt(old_b['cv_mean_error'], 2)} | {_fmt(stable_b['cv_mean_error'], 2)} | {_fmt(stable_b['cv_mean_error'] - old_b['cv_mean_error'], 2)} |",
        f"| Correlation length (ell_c) | {_fmt(old_b['ell_c'])} | {_fmt(stable_b['ell_c'])} | {_fmt(stable_b['ell_c'] - old_b['ell_c']) if np.isfinite(old_b['ell_c']) and np.isfinite(stable_b['ell_c']) else 'n/a'} |",
        f"| Certificate pass rate (of 10 recordings) | {_fmt(old_b['certificate_pass_rate'])} | {_fmt(stable_b['certificate_pass_rate'])} | -- |",
        f"| Runtime (s/recording, mean) | {_fmt(old_b['runtime_s_mean'], 2)} | {_fmt(stable_b['runtime_s_mean'], 2)} | {_fmt(stable_b['runtime_s_mean'] - old_b['runtime_s_mean'], 2)} |",
        "",
        "**No more fallback needed**: the stable checkpoint's `checkpoint_note` above reads plainly "
        f"`{stable_b['checkpoint_note']}` -- Stage 10B's evaluator no longer has to substitute `_latest.pt` for a "
        "NaN `_final.pt`.", "",
        "## Stage 9 (Fenton-Karma comparative analysis) -- not rerun", "",
        "Verified (not assumed) that `scripts/run_comparative_analysis_fk.py` reads pre-computed grid-sweep JSON "
        "logs for degree-12 and degree-48 ChebyKAN instances (`results/grid_sweep/logs/`, "
        "`results/fenton_karma/grid_sweep/logs/`), each trained fresh within the grid-sweep pipeline -- "
        "`results/grid_sweep/summary.json` contains only a `\"12\"` entry, and none of Stage 9's inputs reference "
        "`chebykan_pinn_ap_homogeneous_g8*` at all. Stage 9 is therefore unaffected by this checkpoint's NaN issue "
        "and was not rerun for this fix. (If the grid sweep's own per-degree training has similar instability at "
        "other degrees, that is a separate investigation from this stage's degree-8 checkpoint fix.)", "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    print(f"Wrote {path}")


def main() -> None:
    mlp = load_trained_model("MLP-PINN", REPO_ROOT / "configs" / "train_mlp_pinn.yaml", CHECKPOINT_DIR, device="cpu")
    chebykan_old = load_trained_model("ChebyKAN (old)", REPO_ROOT / "configs" / "train_chebykan_pinn.yaml", CHECKPOINT_DIR, device="cpu")
    chebykan_stable = load_trained_model("ChebyKAN (stable)", REPO_ROOT / "configs" / "train_chebykan_pinn_stable.yaml", CHECKPOINT_DIR, device="cpu")

    if "NaN" not in chebykan_old.checkpoint_note and "fallback" not in chebykan_old.checkpoint_note:
        print("WARNING: expected the old ChebyKAN checkpoint to require a NaN fallback, but it didn't -- "
              "was it already replaced? Comparison will proceed but the 'old vs stable' framing may be stale.", file=sys.stderr)
    if chebykan_stable.checkpoint_note != "final":
        print(f"WARNING: stable checkpoint's checkpoint_note is {chebykan_stable.checkpoint_note!r}, not the plain "
              f"'final' expected of a fully finite checkpoint.", file=sys.stderr)

    print("Running Stage 3 (synthetic instance) evaluation for MLP-PINN, ChebyKAN (old), ChebyKAN (stable)...")
    stage3 = run_stage3({"MLP-PINN": mlp, "ChebyKAN (old)": chebykan_old, "ChebyKAN (stable)": chebykan_stable})

    print("Running Stage 10B (real optical mapping) evaluation for ChebyKAN (old) and ChebyKAN (stable)...")
    stage10b = run_stage10b(chebykan_old, chebykan_stable)

    (OUT_DIR / "comparison_stage3.json").write_text(json.dumps(stage3, indent=2, default=str))
    (OUT_DIR / "comparison_stage10b.json").write_text(json.dumps(stage10b, indent=2, default=str))
    write_report(stage3, stage10b, stage3["MLP-PINN"], OUT_DIR / "comparison_before_after.md")


if __name__ == "__main__":
    main()
