"""Stage 10A, Tasks 7-14: preprocess every Sham 2Hz optical-mapping recording,
extract activation time / conduction velocity, export in a CLM-KAN-pipeline
compatible format, validate the results, and write a summary report.

For each TIFF in data/optical_mapping/sham/2Hz/ (see
scripts/inspect_optical_dataset.py for the ingestion/inspection step this
depends on):

    1. Load via OpticalMappingLoader -> canonical (T, H, W[, C]) movie.
    2. Preprocess via src/data/optical_preprocessing.py (config-driven).
    3. Activation time map: reuses
       src.diagnostics.cardiac_metrics.activation_time_map unmodified.
    4. Conduction velocity: reuses cardiac_metrics.conduction_velocity /
       conduction_velocity_map (the latter added alongside the former,
       sharing its internal gradient computation -- see Task 2 in this
       stage's plan).
    5. Validates outputs (no NaN/Inf, valid ranges, metadata consistency).
    6. Exports movie.npy / activation_map.npy / mask.npy / cv_map.npy /
       metadata.json to data/processed/optical_mapping/<condition>/<freq>/<recording>/.

Does not touch the synthetic-data pipeline, MLP-PINN, ChebyKAN, the gradient
correlation engine, or the physical certificate, and does not evaluate
CLM-KAN against this data -- that is a later stage.

Usage:
    python scripts/run_optical_mapping_pipeline.py
    python scripts/run_optical_mapping_pipeline.py --config configs/optical_mapping.yaml
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import resource
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.optical_mapping_loader import OpticalMappingLoader, discover_tiff_files, recording_id
from src.data.optical_preprocessing import PreprocessingConfig, preprocess_movie
from src.diagnostics.cardiac_metrics import activation_time_map, conduction_velocity, conduction_velocity_map

CONFIG_PATH = REPO_ROOT / "configs" / "optical_mapping.yaml"
# Defaults preserve Stage 10A's exact original Sham 2Hz paths -- overridable
# via an optional `output.processing_dir` / `output.report_path` config key
# (see configs/optical_mapping_4hz.yaml for Stage 10D's Sham 4Hz override),
# so `python scripts/run_optical_mapping_pipeline.py` with the default config
# behaves exactly as before.
DEFAULT_PROCESSING_DIR = REPO_ROOT / "results" / "optical_mapping" / "processing"
DEFAULT_REPORT_PATH = REPO_ROOT / "results" / "optical_mapping" / "report.md"
PROCESSED_ROOT = REPO_ROOT / "data" / "processed" / "optical_mapping"


def _peak_rss_mb() -> float:
    """Process high-water-mark RSS in MB. ru_maxrss is bytes on macOS/BSD but
    kilobytes on Linux -- normalize so the report is correct on either.
    """
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024


# ---------------------------------------------------------------------------
# Task 12: validation
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    recording_id: str
    ok: bool
    issues: list[str] = field(default_factory=list)


def validate_recording(
    rid: str, processed: np.ndarray, activation_map: np.ndarray, cv_map: np.ndarray,
    mask: np.ndarray, meta_dict: dict, expected_n_frames: int,
) -> ValidationReport:
    issues: list[str] = []

    if np.isnan(processed).any():
        issues.append(f"processed movie contains {int(np.isnan(processed).sum())} NaN value(s)")
    if np.isinf(processed).any():
        issues.append(f"processed movie contains {int(np.isinf(processed).sum())} Inf value(s)")
    if np.isinf(activation_map).any():
        issues.append("activation_map contains Inf values (expected: finite or NaN only)")
    if np.isinf(cv_map).any():
        issues.append("cv_map contains Inf values (expected: finite or NaN only)")

    finite_movie = processed[np.isfinite(processed)]
    if finite_movie.size and (finite_movie.min() < -1e-3 or finite_movie.max() > 1 + 1e-3):
        issues.append(
            f"processed movie intensity outside expected [0,1] range: "
            f"min={finite_movie.min():.4f} max={finite_movie.max():.4f}"
        )

    activated_fraction = float(np.isfinite(activation_map[mask]).mean()) if mask.any() else 0.0
    if activated_fraction < 0.01:
        issues.append(f"activation map has almost no activated pixels within the ROI ({activated_fraction:.2%})")

    valid_cv = np.isfinite(cv_map)
    if valid_cv.any() and (cv_map[valid_cv] <= 0).any():
        issues.append("cv_map contains non-positive finite values")

    expected_shape = (expected_n_frames, meta_dict["height"], meta_dict["width"])
    if processed.shape[:3] != expected_shape:
        issues.append(f"expected movie shape {expected_shape} (after drop_first_n_frames) != actual {processed.shape}")
    if mask.shape != (meta_dict["height"], meta_dict["width"]):
        issues.append(f"mask shape {mask.shape} != metadata (height, width) {(meta_dict['height'], meta_dict['width'])}")

    ok = len(issues) == 0
    if not ok:
        print(f"  [VALIDATION FAILED] {rid}:")
        for issue in issues:
            print(f"      - {issue}")
    return ValidationReport(recording_id=rid, ok=ok, issues=issues)


# ---------------------------------------------------------------------------
# Task 9/10: figures
# ---------------------------------------------------------------------------

def _save_map_png(data: np.ndarray, title: str, cbar_label: str, cmap: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 3))
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap)
    fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-recording pipeline
# ---------------------------------------------------------------------------

def process_recording(path: Path, pipeline_cfg: dict, preproc_cfg: PreprocessingConfig, processing_dir: Path = DEFAULT_PROCESSING_DIR) -> dict:
    rid = recording_id(path)
    t_start = time.time()

    loader = OpticalMappingLoader(path)
    movie, meta = loader.load()

    result = preprocess_movie(movie, preproc_cfg)
    processed, mask = result.movie, result.mask
    del movie
    gc.collect()

    if processed.ndim == 4 and processed.shape[-1] == 1:
        processed_2d = processed[..., 0]
    elif processed.ndim == 3:
        processed_2d = processed
    else:
        raise ValueError(f"{rid}: multi-channel ({processed.shape[-1]} channels) not supported by activation/CV extraction")

    t = np.arange(meta.n_frames, dtype=np.float64) * meta.dt_seconds
    dx = dy = float(pipeline_cfg.get("pixel_size_mm") or 1.0)
    cv_unit = "mm/second" if pipeline_cfg.get("pixel_size_mm") else "pixels/second"
    threshold = float(pipeline_cfg["activation_threshold"])

    activation_map = activation_time_map(processed_2d, t, threshold)
    activation_map = np.where(mask, activation_map, np.nan)

    cv_map = conduction_velocity_map(activation_map, dx, dy)
    mean_cv = conduction_velocity(activation_map, dx, dy)

    processing_time_s = time.time() - t_start
    peak_rss_mb = _peak_rss_mb()

    meta_dict = meta.to_json_dict()
    expected_n_frames = meta.n_frames - preproc_cfg.drop_first_n_frames
    validation = validate_recording(rid, processed, activation_map, cv_map, mask, meta_dict, expected_n_frames)

    # Task 9/10 PNGs -> <processing_dir>/<rid>/
    fig_dir = processing_dir / rid
    fig_dir.mkdir(parents=True, exist_ok=True)
    if pipeline_cfg.get("save_png", True):
        _save_map_png(activation_map, f"{rid} -- activation time", "activation time (s)", "viridis", fig_dir / "activation_map.png")
        _save_map_png(cv_map, f"{rid} -- conduction velocity", f"CV ({cv_unit})", "plasma", fig_dir / "cv_map.png")

    activated_fraction = float(np.isfinite(activation_map[mask]).mean()) if mask.any() else 0.0
    cv_stats = {
        "mean_cv": mean_cv,
        "median_cv": float(np.nanmedian(cv_map)) if np.isfinite(cv_map).any() else float("nan"),
        "std_cv": float(np.nanstd(cv_map)) if np.isfinite(cv_map).any() else float("nan"),
        "valid_fraction": float(np.isfinite(cv_map).mean()),
        "unit": cv_unit,
    }
    (fig_dir / "mean_cv.json").write_text(json.dumps(cv_stats, indent=2))

    # Task 11: export processed/ artifacts.
    export_dir = PROCESSED_ROOT / pipeline_cfg["dataset"]["condition"] / f"{pipeline_cfg['dataset']['pacing_hz']}Hz" / rid
    export_dir.mkdir(parents=True, exist_ok=True)
    if pipeline_cfg.get("export_numpy", True):
        np.save(export_dir / "movie.npy", processed.astype(np.float32))
        np.save(export_dir / "activation_map.npy", activation_map.astype(np.float32))
        np.save(export_dir / "mask.npy", mask.astype(bool))
        np.save(export_dir / "cv_map.npy", cv_map.astype(np.float32))

    export_metadata = {
        **meta_dict,
        "recording_id": rid,
        "preprocessing": preproc_cfg.to_dict(),
        "activation_threshold": threshold,
        "frames_raw": meta.n_frames,
        "frames_used": processed.shape[0],
        "pixel_size_mm": pipeline_cfg.get("pixel_size_mm"),
        "conduction_velocity": cv_stats,
        "activated_fraction": activated_fraction,
        "processing_time_s": processing_time_s,
        "peak_rss_mb": peak_rss_mb,
        "validation_ok": validation.ok,
        "validation_issues": validation.issues,
    }
    (export_dir / "metadata.json").write_text(json.dumps(export_metadata, indent=2, default=str))

    print(
        f"  {rid}: {meta.n_frames} frames, activated={activated_fraction:.1%}, "
        f"mean_cv={mean_cv:.4g} {cv_unit}, {processing_time_s:.1f}s, "
        f"peak_rss={peak_rss_mb:.0f}MB, validation={'OK' if validation.ok else 'FAILED'}"
    )

    return {
        "recording_id": rid,
        "meta": meta_dict,
        "activated_fraction": activated_fraction,
        "cv_stats": cv_stats,
        "processing_time_s": processing_time_s,
        "peak_rss_mb": peak_rss_mb,
        "validation_ok": validation.ok,
        "validation_issues": validation.issues,
    }


# ---------------------------------------------------------------------------
# Task 14: report
# ---------------------------------------------------------------------------

def write_report(rows: list[dict], pipeline_cfg: dict, preproc_cfg: PreprocessingConfig, total_time_s: float, report_path: Path = DEFAULT_REPORT_PATH) -> None:
    n = len(rows)
    total_frames = sum(r["meta"]["n_frames"] for r in rows)
    mean_cvs = [r["cv_stats"]["mean_cv"] for r in rows if np.isfinite(r["cv_stats"]["mean_cv"])]
    activated_fracs = [r["activated_fraction"] for r in rows]
    peak_rss = max((r["peak_rss_mb"] for r in rows), default=0.0)
    n_failed = sum(1 for r in rows if not r["validation_ok"])

    lines = [
        "# Stage 10A -- Optical Mapping Dataset Integration (Sham 2Hz)",
        "",
        f"- Recordings processed: {n}",
        f"- Condition / pacing: {pipeline_cfg['dataset']['condition']}, {pipeline_cfg['dataset']['pacing_hz']} Hz",
        f"- Total frames across recordings: {total_frames}",
        f"- Image dimensions: {rows[0]['meta']['height']}x{rows[0]['meta']['width']} "
        f"(channels={rows[0]['meta']['channels']})" if rows else "- Image dimensions: n/a",
        f"- Total processing time: {total_time_s:.1f} s",
        f"- Peak RSS across recordings: {peak_rss:.0f} MB",
        f"- Validation: {n - n_failed}/{n} recordings passed all checks",
        "",
        "## Preprocessing settings",
        "```yaml",
        yaml.safe_dump(preproc_cfg.to_dict(), sort_keys=False).strip(),
        "```",
        "",
        "## Activation map statistics",
        f"- Mean activated fraction of ROI: {np.mean(activated_fracs):.1%}"
        if activated_fracs else "- n/a",
        f"- Min / max activated fraction: {np.min(activated_fracs):.1%} / {np.max(activated_fracs):.1%}"
        if activated_fracs else "",
        "",
        "## Conduction velocity statistics",
        f"- Mean CV across recordings: {np.mean(mean_cvs):.4g} {rows[0]['cv_stats']['unit']}" if mean_cvs else "- n/a (no recording produced a valid CV)",
        f"- Std CV across recordings: {np.std(mean_cvs):.4g}" if mean_cvs else "",
        f"- Min / max mean CV: {np.min(mean_cvs):.4g} / {np.max(mean_cvs):.4g}" if mean_cvs else "",
        "",
        "## Per-recording detail",
        "",
        "| recording | frames | dt (ms) | activated % | mean CV | proc. time (s) | validation |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['recording_id']} | {r['meta']['n_frames']} | {r['meta']['dt_seconds'] * 1000:.3f} | "
            f"{r['activated_fraction']:.1%} | {r['cv_stats']['mean_cv']:.4g} | "
            f"{r['processing_time_s']:.1f} | {'OK' if r['validation_ok'] else 'FAILED: ' + '; '.join(r['validation_issues'])} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(str(l) for l in lines if l != "") + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    pipeline_cfg = yaml.safe_load(args.config.read_text())
    preproc_cfg = PreprocessingConfig.from_yaml(args.config)
    output_cfg = pipeline_cfg.get("output", {})
    processing_dir = REPO_ROOT / output_cfg["processing_dir"] if output_cfg.get("processing_dir") else DEFAULT_PROCESSING_DIR
    report_path = REPO_ROOT / output_cfg["report_path"] if output_cfg.get("report_path") else DEFAULT_REPORT_PATH

    source_dir = REPO_ROOT / pipeline_cfg["dataset"]["source_dir"]
    pattern = pipeline_cfg["dataset"]["pattern"]
    paths = discover_tiff_files(source_dir, pattern)
    if not paths:
        print(f"ERROR: no TIFF files matching '{pattern}' found in {source_dir}. "
              f"Run scripts/inspect_optical_dataset.py first.", file=sys.stderr)
        return 1

    print(f"Processing {len(paths)} recording(s) from {source_dir}")
    t_start = time.time()
    rows = [process_recording(p, pipeline_cfg, preproc_cfg, processing_dir) for p in paths]
    total_time_s = time.time() - t_start

    write_report(rows, pipeline_cfg, preproc_cfg, total_time_s, report_path)
    print(f"Report written to {report_path}")

    n_failed = sum(1 for r in rows if not r["validation_ok"])
    if n_failed:
        print(f"WARNING: {n_failed}/{len(rows)} recording(s) failed validation -- see report.md for details.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
