"""Stage 11A, Tasks 5-6: geometry and signal validation for the real EDGAR
case.

Task 5 (geometry): loads heart + torso meshes, computes node/element counts,
mesh quality (ecgi_geometry.triangle_quality), adjacency, bounding box, and
coordinate ranges; saves publication-quality figures.

Task 6 (signal): inspects every BSPM recording (.mat run file) across all
interventions -- electrode count, recording length, sampling interval
(EDGAR carries no explicit sample-rate field in the `.potvals` struct
itself; the donor's ReadMe.txt states 2000 Hz for this case, used here with
that provenance noted rather than invented), missing values, amplitude
range.

Usage:
    python scripts/validate_edgar_geometry_and_signal.py --case-dir data/edgar/Charles_PSTOV-12-07-29
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ecgi_geometry import build_adjacency, mesh_statistics, plot_mesh_surface
from src.data.ecgi_preprocessing import load_edgar_time_series
from src.data.edgar_loader import load_edgar_case

GEOMETRY_DIR = REPO_ROOT / "results" / "edgar" / "geometry"
SIGNAL_DIR = REPO_ROOT / "results" / "edgar" / "signal"

# Provenance: not present in any .mat field for this case -- stated in
# Docs/ReadMe.txt ("These recordings are done at a sampling rate of 2000Hz").
DOCUMENTED_SAMPLING_RATE_HZ = 2000.0


def validate_geometry(case) -> dict:
    GEOMETRY_DIR.mkdir(parents=True, exist_ok=True)
    result: dict = {}

    if case.heart_mesh is not None:
        stats = mesh_statistics(case.heart_mesh)
        adjacency = build_adjacency(case.heart_mesh)
        stats["adjacency_nnz"] = int(adjacency.nnz)
        stats["mean_vertex_degree"] = float(adjacency.nnz / max(case.heart_mesh.n_points, 1))
        result["heart_mesh"] = stats
        plot_mesh_surface(case.heart_mesh, GEOMETRY_DIR / "heart_mesh.png", title="Heart (myocardium) mesh")
        print(f"Heart mesh: {stats['n_points']} nodes, {stats['n_faces']} elements, "
              f"mesh_quality_mean={stats['mesh_quality_mean']:.3f}, adjacency_nnz={stats['adjacency_nnz']}")

    if case.torso_mesh is not None:
        stats = mesh_statistics(case.torso_mesh)
        adjacency = build_adjacency(case.torso_mesh)
        stats["adjacency_nnz"] = int(adjacency.nnz)
        stats["mean_vertex_degree"] = float(adjacency.nnz / max(case.torso_mesh.n_points, 1))
        result["torso_mesh"] = stats
        plot_mesh_surface(case.torso_mesh, GEOMETRY_DIR / "torso_mesh.png", title="Torso mesh")
        print(f"Torso mesh: {stats['n_points']} nodes, {stats['n_faces']} elements, "
              f"mesh_quality_mean={stats['mesh_quality_mean']:.3f}, adjacency_nnz={stats['adjacency_nnz']}")

    (GEOMETRY_DIR / "mesh_statistics.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"Wrote {GEOMETRY_DIR / 'mesh_statistics.json'}")
    return result


def validate_signal(case_dir: Path) -> dict:
    SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    run_files = sorted(case_dir.glob("Interventions/*/*.mat"))
    print(f"Inspecting {len(run_files)} BSPM run files ...")

    n_channels_seen, n_samples_seen, amp_min, amp_max = set(), [], [], []
    n_nan_total, n_files_with_nan = 0, 0
    units_seen, labels_sample = set(), []
    per_intervention: dict[str, int] = {}
    failures: list[str] = []

    for path in run_files:
        try:
            rec = load_edgar_time_series(path)
        except Exception as e:
            failures.append(f"{path.relative_to(case_dir)}: {e}")
            continue
        n_channels_seen.add(rec.n_channels)
        n_samples_seen.append(rec.n_samples)
        amp_min.append(float(np.nanmin(rec.values)))
        amp_max.append(float(np.nanmax(rec.values)))
        n_nan = int(np.isnan(rec.values).sum())
        n_nan_total += n_nan
        n_files_with_nan += int(n_nan > 0)
        if rec.units:
            units_seen.add(rec.units)
        if len(labels_sample) < 3 and rec.label:
            labels_sample.append(rec.label)
        intervention = path.parent.name
        per_intervention[intervention] = per_intervention.get(intervention, 0) + 1

    summary = {
        "n_run_files_found": len(run_files),
        "n_run_files_parsed": len(run_files) - len(failures),
        "n_parse_failures": len(failures),
        "parse_failures": failures[:20],
        "n_electrodes_distinct_values": sorted(n_channels_seen),
        "n_electrodes_consistent": len(n_channels_seen) <= 1,
        "recording_length_samples_min": min(n_samples_seen) if n_samples_seen else None,
        "recording_length_samples_max": max(n_samples_seen) if n_samples_seen else None,
        "recording_length_samples_mean": float(np.mean(n_samples_seen)) if n_samples_seen else None,
        "sampling_rate_hz_documented": DOCUMENTED_SAMPLING_RATE_HZ,
        "sampling_rate_hz_source": "Docs/ReadMe.txt (not present as a field in any .mat file)",
        "sample_interval_s": 1.0 / DOCUMENTED_SAMPLING_RATE_HZ,
        "n_missing_values_total": n_nan_total,
        "n_files_with_missing_values": n_files_with_nan,
        "amplitude_min": min(amp_min) if amp_min else None,
        "amplitude_max": max(amp_max) if amp_max else None,
        "units_seen": sorted(units_seen),
        "n_interventions": len(per_intervention),
        "runs_per_intervention": per_intervention,
        "example_labels": labels_sample,
    }
    (SIGNAL_DIR / "signal_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"Signal summary: {summary['n_run_files_parsed']}/{summary['n_run_files_found']} parsed, "
          f"electrodes={summary['n_electrodes_distinct_values']}, "
          f"length={summary['recording_length_samples_min']}-{summary['recording_length_samples_max']} samples, "
          f"amplitude=[{summary['amplitude_min']:.4g}, {summary['amplitude_max']:.4g}] {summary['units_seen']}, "
          f"missing_values={summary['n_missing_values_total']}")
    print(f"Wrote {SIGNAL_DIR / 'signal_summary.json'}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    args = parser.parse_args()

    print("Loading case for geometry validation ...")
    case = load_edgar_case(args.case_dir)
    validate_geometry(case)

    print()
    validate_signal(args.case_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
