"""Stage 11: EDGAR/ECGI signal loading and preprocessing.

Loads body-surface potentials, activation maps, and electrode time-series.
Two loading paths, per the EDGAR User's Guide (v1.0, SCI Institute, Univ. of
Utah -- Sec. 4.7 "Time Series Data"; provided for this stage as
~/Downloads/edgar-report.pdf):

1. `load_edgar_time_series` -- EDGAR's *native* format: a MATLAB struct with
   field `.potvals` (or `.data`/`.field`/`.scalarfield`), an N x M array
   (N=channels, M=time instants), plus optional `.unit` ("uv"/"mv"/"V") and
   `.label`. This is the format EDGAR body-surface-potential and electrode-
   sock recordings actually ship in, and needs `scipy.io.loadmat(struct_as_
   record=False)` (turns the struct into an object with `.potvals` etc. as
   attributes) -- a flat "biggest array in the file" heuristic would miss it
   entirely, since the top-level MATLAB variable is a struct, not an array.
2. `load_signal_array` / `load_mat_or_h5` -- generic fallback for files with
   no struct wrapper (e.g. a bare forward/inverse transform matrix, Sec.
   4.6) or non-EDGAR-native `.mat` (v4-v7, via `scipy.io.loadmat`) / `.mat`
   v7.3 (an HDF5 container under the hood -- `scipy.io.loadmat` can't read
   it, so `load_mat_or_h5` sniffs the file's magic bytes rather than
   trusting the extension and dispatches to `h5py` when needed).

EDGAR has no documented native format for a *precomputed* activation-time
map (Sec. 4 lists images/segmentation/geometry/registration/transforms/time-
series only) -- `load_activation_map` covers the case where a specific case
does provide one as a plain array; the primary path (see
`ecgi_preprocessing`'s sibling `edgar_loader.py`) is deriving activation
times from `.potvals` electrode time-series via a standard steepest-
downslope detector, mirroring how activation is defined for the synthetic
Aliev-Panfilov pipeline conceptually but on genuinely different underlying
data (measured extracellular potential, not a PDE state variable).

Every `load_*` function returns the array exactly as stored in the file --
"the original reference solution" -- and preprocessing functions
(`normalize_array`, `preprocess_signal`) always return a *new* array rather
than mutating their input, so a caller holding onto a loaded record for
metrics comparison is never silently affected by a normalization step taken
for model-input preparation or plotting elsewhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import scipy.io as sio


# ---------------------------------------------------------------------------
# Format-agnostic array loading
# ---------------------------------------------------------------------------

def _looks_like_hdf5(path: Path) -> bool:
    with open(path, "rb") as f:
        header = f.read(8)
    return header[:4] == b"\x89HDF" or header[:8] == b"\x89HDF\r\n\x1a\n"


def load_mat_or_h5(path: Path, variable: Optional[str] = None) -> dict[str, np.ndarray]:
    """{name: array} for every numeric array in a `.mat` (any version) or
    `.h5`/`.hdf5` file. `.mat` v7.3 is itself an HDF5 container, so this
    dispatches on the file's actual magic bytes, not its extension/version
    claim, to avoid `scipy.io.loadmat` failing on a v7.3 file with a
    `.mat` name.
    """
    path = Path(path)
    arrays: dict[str, np.ndarray] = {}

    if path.suffix.lower() in (".h5", ".hdf5") or _looks_like_hdf5(path):
        with h5py.File(path, "r") as f:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and np.issubdtype(obj.dtype, np.number):
                    arrays[name] = obj[()]
            f.visititems(visit)
    else:
        raw = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        for k, v in raw.items():
            if k.startswith("__"):
                continue
            if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
                arrays[k] = v

    if variable is not None:
        if variable not in arrays:
            raise KeyError(f"{variable!r} not found in {path} -- available: {sorted(arrays)}")
        return {variable: arrays[variable]}
    return arrays


def load_csv_array(path: Path) -> np.ndarray:
    """Plain numeric CSV (electrode positions, or a signal exported as CSV)
    -- header row auto-detected (skipped if the first row isn't parseable as
    floats).
    """
    path = Path(path)
    with open(path) as f:
        first_line = f.readline()
    try:
        [float(v) for v in first_line.strip().split(",")]
        skiprows = 0
    except ValueError:
        skiprows = 1
    return np.loadtxt(path, delimiter=",", skiprows=skiprows)


def _pick_array(arrays: dict[str, np.ndarray], variable: Optional[str]) -> tuple[str, np.ndarray]:
    if not arrays:
        raise ValueError("no numeric arrays found in file")
    if variable is not None:
        return variable, arrays[variable]
    # No variable specified: prefer the single largest array by element count
    # (the signal/activation payload is virtually always bigger than any
    # accompanying scalar metadata also stored in the same file).
    name = max(arrays, key=lambda k: arrays[k].size)
    return name, arrays[name]


# ---------------------------------------------------------------------------
# Typed records
# ---------------------------------------------------------------------------

@dataclass
class ActivationMapRecord:
    values: np.ndarray  # (n_points,) -- raw, unmodified reference activation times
    source_path: Path
    variable_name: str
    units: Optional[str] = None


@dataclass
class SignalRecord:
    values: np.ndarray  # 2D, raw/unmodified
    time_axis: int  # axis index of `values` that indexes time/samples
    source_path: Path
    variable_name: str
    sample_times: Optional[np.ndarray] = None
    units: Optional[str] = None  # EDGAR ".unit": "uv" | "mv" | "V"
    label: Optional[str] = None  # EDGAR ".label"

    @property
    def n_channels(self) -> int:
        return int(self.values.shape[1 - self.time_axis])

    @property
    def n_samples(self) -> int:
        return int(self.values.shape[self.time_axis])

    def channels_by_time(self) -> np.ndarray:
        """(n_channels, n_samples), regardless of how the file stored it."""
        return self.values if self.time_axis == 1 else self.values.T


def load_activation_map(path: Path, variable: Optional[str] = None) -> ActivationMapRecord:
    arrays = load_mat_or_h5(path, variable)
    name, values = _pick_array(arrays, variable)
    return ActivationMapRecord(values=np.asarray(values, dtype=np.float64).squeeze(), source_path=Path(path), variable_name=name)


def load_signal_array(path: Path, variable: Optional[str] = None) -> SignalRecord:
    """Loads a bare 2D (channels x time, or time x channels) signal array --
    for files with no struct wrapper at all (e.g. a plain forward/inverse
    transform matrix, EDGAR User's Guide Sec. 4.6). Time axis is guessed as
    whichever axis is longer; pass `variable` plus post-hoc `.time_axis`
    reassignment if a specific file violates that. For EDGAR's native
    `.potvals`-struct time-series format, use `load_edgar_time_series`
    instead -- it also recovers `.unit`/`.label`.
    """
    arrays = load_mat_or_h5(path, variable)
    name, values = _pick_array(arrays, variable)
    values = np.atleast_2d(np.asarray(values, dtype=np.float64))
    time_axis = int(np.argmax(values.shape))
    return SignalRecord(values=values, time_axis=time_axis, source_path=Path(path), variable_name=name)


# EDGAR User's Guide Sec. 4.7: accepted field-name synonyms for the payload.
_EDGAR_SIGNAL_FIELDS = ("potvals", "data", "field", "scalarfield")


def load_edgar_time_series(path: Path, struct_index: int = 0) -> SignalRecord:
    """EDGAR's native time-series format (User's Guide Sec. 4.7): a MATLAB
    struct with one of `.potvals`/`.data`/`.field`/`.scalarfield` (required,
    N x M with N=channels, M=time instants), plus optional `.unit`
    ("uv"/"mv"/"V") and `.label`. The guide also permits the simplest case
    of a bare N x M array with no struct wrapper at all -- handled here too
    (falls back to `load_signal_array`'s behavior, just without a
    unit/label to recover).

    `struct_index`: which entry to use if the file holds a cell/struct
    array of multiple time-series structs (the guide explicitly allows
    this -- "a MATLAB array may be one instance of these fields, a cell, or
    struct array of them").
    """
    path = Path(path)
    raw = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    candidates = [v for k, v in raw.items() if not k.startswith("__")]
    if not candidates:
        raise ValueError(f"{path}: no variables found")

    target = candidates[0]
    if isinstance(target, np.ndarray) and target.dtype == object:
        target = target[struct_index]

    if isinstance(target, np.ndarray):
        values = np.asarray(target, dtype=np.float64)
        units, label = None, None
    else:
        values = None
        for field_name in _EDGAR_SIGNAL_FIELDS:
            if hasattr(target, field_name):
                values = np.asarray(getattr(target, field_name), dtype=np.float64)
                break
        if values is None:
            raise ValueError(f"{path}: struct has none of {_EDGAR_SIGNAL_FIELDS}")
        units = str(getattr(target, "unit")) if hasattr(target, "unit") else None
        label = str(getattr(target, "label")) if hasattr(target, "label") else None

    values = np.atleast_2d(values)
    time_axis = int(np.argmax(values.shape))
    return SignalRecord(
        values=values, time_axis=time_axis, source_path=path, variable_name="potvals",
        units=units, label=label,
    )


# ---------------------------------------------------------------------------
# Preprocessing (never mutates the input array)
# ---------------------------------------------------------------------------

@dataclass
class SignalPreprocessingConfig:
    normalize: bool = True
    normalize_method: str = "zscore"  # zscore | minmax | none
    clip_percentile: Optional[tuple] = None  # e.g. (1.0, 99.0), applied before normalization


def normalize_array(data: np.ndarray, method: str = "zscore") -> tuple[np.ndarray, dict]:
    finite = np.isfinite(data)
    if not finite.any():
        return data.copy(), {"method": method, "note": "no finite values -- returned unchanged"}

    if method == "zscore":
        mu, sigma = float(data[finite].mean()), float(data[finite].std())
        sigma = sigma if sigma > 1e-12 else 1.0
        return (data - mu) / sigma, {"method": "zscore", "mean": mu, "std": sigma}
    if method == "minmax":
        lo, hi = float(data[finite].min()), float(data[finite].max())
        span = (hi - lo) if hi > lo else 1.0
        return (data - lo) / span, {"method": "minmax", "min": lo, "max": hi}
    if method == "none":
        return data.copy(), {"method": "none"}
    raise ValueError(f"Unknown normalize_method: {method!r}")


def preprocess_signal(data: np.ndarray, config: SignalPreprocessingConfig) -> tuple[np.ndarray, dict]:
    """Returns (processed_copy, params) -- `data` itself is never modified,
    so a reference array loaded once can be preprocessed for model input /
    plotting while metrics code keeps using the original.
    """
    out = data.astype(np.float64, copy=True)
    params: dict = {}

    if config.clip_percentile is not None:
        lo_p, hi_p = config.clip_percentile
        finite = np.isfinite(out)
        lo, hi = np.percentile(out[finite], [lo_p, hi_p]) if finite.any() else (out.min(), out.max())
        out = np.clip(out, lo, hi)
        params["clip_percentile"] = {"low": float(lo), "high": float(hi)}

    if config.normalize:
        out, norm_params = normalize_array(out, config.normalize_method)
        params["normalize"] = norm_params

    return out, params


# ---------------------------------------------------------------------------
# Activation-time reconstruction from raw potentials
# ---------------------------------------------------------------------------

def activation_time_from_potentials(signal: SignalRecord, dt: Optional[float] = None) -> np.ndarray:
    """Per-channel local activation time via steepest negative downslope
    (argmin dV/dt) -- the standard electrophysiology convention for
    extracting activation from a measured unipolar/extracellular potential
    recording. Deliberately a *different* method from
    `src.diagnostics.cardiac_metrics.activation_time_map`'s fixed-threshold
    crossing: that function assumes a bounded [0, 1] transmembrane state
    variable (correct for the synthetic Aliev-Panfilov `V`), which a raw
    EDGAR potential recording is not -- reusing the threshold convention
    here would silently misdefine "activation" for this data.

    `dt`: seconds/sample; defaults to `signal.sample_times`' spacing if
    present, else 1.0 (arbitrary sample-index units -- callers should treat
    the result as relative timing, same caveat as Stage 10B's activation
    timing on real recordings).

    Returns (n_channels,) activation times, one per row of
    `signal.channels_by_time()`.
    """
    channels_by_time = signal.channels_by_time()
    if dt is None:
        if signal.sample_times is not None and len(signal.sample_times) > 1:
            dt = float(np.mean(np.diff(signal.sample_times)))
        else:
            dt = 1.0
    dV = np.diff(channels_by_time, axis=1)
    act_idx = np.argmin(dV, axis=1)
    return act_idx.astype(np.float64) * dt
