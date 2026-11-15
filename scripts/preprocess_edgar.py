"""Stage 11: preprocess one EDGAR/ECGI case into the representation
scripts/run_edgar_validation.py evaluates CLM-KAN against.

For the assembled EdgarCase (src/data/edgar_loader.py):
    1. Project the heart mesh onto 2D (src/data/ecgi_geometry.project_to_2d)
       -- CLM-KAN's models take (x, y, t) only; see that function's
       docstring for why this is a lossy bridging assumption, not a
       measurement.
    2. Normalize the projected 2D coordinates (center + unit-sphere scale).
    3. Reconstruct a reference activation map at the heart mesh's nodes from
       the recorded potentials (src/data/ecgi_preprocessing.
       activation_time_from_potentials), when the signal's channel count
       matches the heart mesh's point count (the EDGAR-documented case of a
       sock/epicardial recording -- see the guide's ".pts order must match
       the time series order one-to-one"). If the counts don't match, this
       is logged clearly rather than guessed at.
    4. Preprocess (normalize) the raw signal for model-input use while the
       *raw* signal and *raw* mesh are preserved unmodified in the export
       (the "preserve the original reference solutions" requirement).

Writes data/processed/edgar/<case_name>/{heart_mesh.npz, heart_points_2d.npy,
activation_reference.npy, signal_raw.npy, signal_processed.npy,
metadata.json}, plus, only when no direct heart-node ground truth is
available but a forward transform is (see find_forward_matrix below):
{forward_matrix.npy, torso_mesh.npz}.

Usage:
    python scripts/preprocess_edgar.py --case-dir data/edgar/<case_name>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.ecgi_geometry import normalize_coordinates, project_to_2d
from src.data.ecgi_preprocessing import (
    SignalPreprocessingConfig,
    activation_time_from_potentials,
    preprocess_signal,
)
from src.data.edgar_loader import load_edgar_case

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "edgar_preprocessing.yaml"
PROCESSED_ROOT = REPO_ROOT / "data" / "processed" / "edgar"


def find_forward_matrix(case_dir: Path, n_electrodes: int, n_heart_points: int):
    """Looks for the EDGAR forward transform (User's Guide Sec. 4.6:
    Phi_B = Z_BH * Phi_H, an n_electrodes x n_heart_points matrix), by
    filename hint plus a shape check -- not part of edgar_loader.py's
    classification since it's needed only for the body-surface forward-
    projection evaluation fallback (see run_edgar_validation.py), not for
    general case discovery.
    """
    import scipy.io as sio

    candidates = list(case_dir.rglob("*forward*.mat")) + list(case_dir.rglob("*fwd*.mat")) + list(case_dir.rglob("*Fwd*.mat"))
    for path in dict.fromkeys(candidates):  # de-dupe, preserve order
        try:
            raw = sio.loadmat(path, squeeze_me=True)
        except Exception:
            continue
        for k, v in raw.items():
            if k.startswith("__"):
                continue
            if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape == (n_electrodes, n_heart_points):
                return v, path
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text()) if Path(args.config).exists() else {}
    preproc_cfg = SignalPreprocessingConfig(**cfg.get("signal_preprocessing", {}))
    coord_method = cfg.get("coordinate_normalization", "center_unit_sphere")

    case = load_edgar_case(args.case_dir)
    assumptions = list(case.assumptions)

    if case.heart_mesh is None:
        print(f"ERROR: no heart mesh found in {args.case_dir} -- cannot preprocess.", file=sys.stderr)
        return 1

    case_name = args.case_dir.name
    out_dir = PROCESSED_ROOT / case_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1-2: project + normalize geometry.
    points_2d_raw, projection = project_to_2d(case.heart_mesh.points)
    points_2d, coord_transform = normalize_coordinates(points_2d_raw, method=coord_method)
    assumptions.append(
        f"3D->2D projection discarded {projection.discarded_variance_ratio:.1%} of the heart mesh's "
        f"spatial variance (explained by kept axes: {projection.explained_variance_ratio.tolist()})."
    )

    # 3: reference activation map, if a compatible signal was found.
    activation_reference = None
    if case.activation_map is not None:
        activation_reference = case.activation_map.values
        assumptions.append("Activation reference: used the directly-provided activation map (no derivation needed).")
    elif case.signal is not None:
        if case.signal.n_channels == case.heart_mesh.n_points:
            activation_reference = activation_time_from_potentials(case.signal)
            assumptions.append(
                f"Activation reference: derived from the {case.signal.n_channels}-channel signal via steepest-"
                f"downslope detection, assuming channel i corresponds to heart mesh point i (EDGAR's documented "
                f"1:1 node/time-series ordering convention -- channel count matches heart mesh point count)."
            )
        else:
            assumptions.append(
                f"Activation reference: SKIPPED -- signal has {case.signal.n_channels} channels but the heart "
                f"mesh has {case.heart_mesh.n_points} points (no 1:1 correspondence assumption applies). "
                f"This looks like a body-surface (torso) recording, not a heart/sock recording; deriving a "
                f"heart-referenced ground truth from it would require solving the ECGI inverse problem, which "
                f"is out of scope for this validation stage."
            )
    else:
        assumptions.append("Activation reference: SKIPPED -- no signal or activation-map file was found.")

    # Body-surface forward-projection fallback: when there's no direct heart-node
    # ground truth (this case: 120-channel BSPM vs. 350-node heart mesh -- a
    # genuine body-surface recording, not a sock recording), but the case does
    # provide a forward transform (EDGAR User's Guide Sec. 4.6:
    # Phi_B = Z_BH * Phi_H), CLM-KAN's predicted heart-surface voltage can be
    # forward-projected onto the body surface and compared against the *real*
    # measured BSPM there instead -- genuine data, no inverse problem solved.
    forward_matrix, forward_matrix_path = None, None
    if activation_reference is None and case.signal is not None and case.electrode_positions is not None:
        forward_matrix, forward_matrix_path = find_forward_matrix(args.case_dir, case.signal.n_channels, case.heart_mesh.n_points)
        if forward_matrix is not None:
            assumptions.append(
                f"Forward-projection evaluation fallback: found a forward transform "
                f"({forward_matrix_path.relative_to(args.case_dir)}, shape {forward_matrix.shape}) matching "
                f"(n_electrodes={case.signal.n_channels}, n_heart_points={case.heart_mesh.n_points}) -- "
                f"run_edgar_validation.py will project CLM-KAN's predicted heart voltage through it and "
                f"compare against the real measured BSPM, since no direct heart-referenced ground truth exists "
                f"for this case."
            )
        else:
            assumptions.append(
                "Forward-projection evaluation fallback: no matching forward transform found either -- "
                "no ground truth of any kind is available for this recording."
            )

    # 4: preprocess signal for model-input use (raw signal preserved separately).
    signal_processed, signal_params = (None, {})
    if case.signal is not None:
        signal_processed, signal_params = preprocess_signal(case.signal.values, preproc_cfg)

    np.savez_compressed(
        out_dir / "heart_mesh.npz",
        points=case.heart_mesh.points, faces=case.heart_mesh.faces,
        points_2d=points_2d_raw, points_2d_normalized=points_2d,
    )
    np.save(out_dir / "heart_points_2d.npy", points_2d)
    if activation_reference is not None:
        np.save(out_dir / "activation_reference.npy", activation_reference)
    if case.signal is not None:
        np.save(out_dir / "signal_raw.npy", case.signal.values)
        np.save(out_dir / "signal_processed.npy", signal_processed)
    if case.electrode_positions is not None:
        np.save(out_dir / "electrode_positions.npy", case.electrode_positions)
    if forward_matrix is not None:
        np.save(out_dir / "forward_matrix.npy", forward_matrix)
    if case.torso_mesh is not None:
        np.savez_compressed(out_dir / "torso_mesh.npz", points=case.torso_mesh.points, faces=case.torso_mesh.faces)

    metadata = {
        "case_dir": str(args.case_dir),
        "case_name": case_name,
        "heart_mesh": {"n_points": case.heart_mesh.n_points, "n_faces": case.heart_mesh.n_faces},
        "torso_mesh": {"n_points": case.torso_mesh.n_points, "n_faces": case.torso_mesh.n_faces} if case.torso_mesh else None,
        "projection_explained_variance_ratio": projection.explained_variance_ratio.tolist(),
        "projection_discarded_variance_ratio": projection.discarded_variance_ratio,
        "coordinate_normalization_method": coord_method,
        "signal_shape": list(case.signal.values.shape) if case.signal is not None else None,
        "signal_units": case.signal.units if case.signal is not None else None,
        "signal_preprocessing": signal_params,
        "has_activation_reference": activation_reference is not None,
        "has_forward_matrix": forward_matrix is not None,
        "forward_matrix_shape": list(forward_matrix.shape) if forward_matrix is not None else None,
        "n_electrodes": int(case.electrode_positions.shape[0]) if case.electrode_positions is not None else None,
        "assumptions": assumptions,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))

    print(f"Preprocessed case written to {out_dir}")
    for a in assumptions:
        print(f"  - {a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
