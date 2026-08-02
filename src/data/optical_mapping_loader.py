"""Stage 10A: discovery/ingestion and loading of raw optical-mapping TIFF
recordings (MetaMorph/MetaSeries multi-page stacks from the photometrics
camera) into a consistent in-memory representation.

This module owns two concerns that the rest of the optical-mapping pipeline
builds on:

1. Getting files from wherever they were downloaded into the repo's
   `data/optical_mapping/<condition>/<freq>/` layout without ever overwriting
   or deleting anything (`discover_tiff_files`, `move_tiff_files`).
2. Turning one TIFF file into a numpy array with a predictable
   `(T, H, W)` / `(T, H, W, C)` shape plus parsed acquisition metadata
   (`OpticalMappingLoader`), so downstream code (preprocessing, activation
   time, conduction velocity) never has to know about TIFF axis ordering or
   MetaSeries XML.
"""
from __future__ import annotations

import hashlib
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile

DEFAULT_PATTERN = "*2Hz*.tif"


# ---------------------------------------------------------------------------
# Discovery + move (Tasks 1-3)
# ---------------------------------------------------------------------------

@dataclass
class TransferRecord:
    source: Path
    destination: Path
    status: str  # "moved" | "copied" | "skipped_already_present" | "renamed_duplicate"
    size_bytes: int
    timestamp: str
    checksum_sha256: Optional[str] = None


def recording_id(path: Path) -> str:
    """Filesystem/JSON-safe identifier for a recording, derived from its
    filename (e.g. "slice3 2Hz inte3.0 15V.tif" -> "slice3_2Hz_inte3.0_15V"),
    used consistently across inspection/, processing/, and processed/ output
    directories so a given TIFF's outputs are easy to find by name.
    """
    return re.sub(r"\s+", "_", Path(path).stem)


def discover_tiff_files(source_dir: Path, pattern: str = DEFAULT_PATTERN) -> list[Path]:
    """Find every TIFF matching `pattern` directly inside `source_dir` (non-recursive:
    Downloads is flat). Sorted for deterministic ordering across runs.
    """
    source_dir = Path(source_dir)
    return sorted(p for p in source_dir.glob(pattern) if p.is_file())


def _unique_destination(dest_dir: Path, filename: str) -> tuple[Path, str]:
    """Returns (path, status). If `filename` doesn't exist at dest_dir, uses it
    as-is ("moved"). Otherwise appends _copy1, _copy2, ... until a free name is
    found ("renamed_duplicate") -- never overwrites, never deletes.
    """
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate, "moved"

    stem, suffix = candidate.stem, candidate.suffix
    n = 1
    while True:
        candidate = dest_dir / f"{stem}_copy{n}{suffix}"
        if not candidate.exists():
            return candidate, "renamed_duplicate"
        n += 1


def move_tiff_files(
    source_dir: Path,
    dest_dir: Path,
    pattern: str = DEFAULT_PATTERN,
    log_path: Optional[Path] = None,
) -> list[TransferRecord]:
    """Moves every file matching `pattern` in `source_dir` into `dest_dir`.

    Idempotent and non-destructive: if a same-named file already sits in
    `dest_dir` (e.g. this was already run), the source is left untouched and
    logged as "skipped_already_present" rather than moved on top of it or
    silently dropped -- only genuine duplicates-by-content-position get a
    `_copyN` suffix, and nothing is ever deleted.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    found = discover_tiff_files(source_dir, pattern)
    records: list[TransferRecord] = []

    for src in found:
        already_at_dest = dest_dir / src.name
        if already_at_dest.exists() and already_at_dest.stat().st_size == src.stat().st_size:
            records.append(TransferRecord(
                source=src, destination=already_at_dest, status="skipped_already_present",
                size_bytes=src.stat().st_size, timestamp=datetime.now(timezone.utc).isoformat(),
            ))
            continue

        dest, status = _unique_destination(dest_dir, src.name)
        size = src.stat().st_size
        shutil.move(str(src), str(dest))
        records.append(TransferRecord(
            source=src, destination=dest, status=status,
            size_bytes=size, timestamp=datetime.now(timezone.utc).isoformat(),
        ))

    if log_path is not None:
        write_transfer_log(records, log_path, source_dir, dest_dir, pattern)

    return records


def _sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_tiff_files(
    source_dir: Path,
    dest_dir: Path,
    pattern: str = DEFAULT_PATTERN,
    log_path: Optional[Path] = None,
) -> list[TransferRecord]:
    """Copies (never moves/deletes) every file matching `pattern` in
    `source_dir` into `dest_dir`, recording a SHA-256 checksum of the
    destination copy alongside the usual transfer metadata.

    Same idempotent/non-destructive semantics as `move_tiff_files`
    (skip-if-already-present-with-matching-size, `_copyN` suffix for genuine
    duplicates) -- the only difference is that the source file is left in
    place via `shutil.copy2` instead of `shutil.move`.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    found = discover_tiff_files(source_dir, pattern)
    records: list[TransferRecord] = []

    for src in found:
        already_at_dest = dest_dir / src.name
        if already_at_dest.exists() and already_at_dest.stat().st_size == src.stat().st_size:
            records.append(TransferRecord(
                source=src, destination=already_at_dest, status="skipped_already_present",
                size_bytes=src.stat().st_size, timestamp=datetime.now(timezone.utc).isoformat(),
                checksum_sha256=_sha256(already_at_dest),
            ))
            continue

        dest, status = _unique_destination(dest_dir, src.name)
        if status == "moved":
            status = "copied"
        size = src.stat().st_size
        shutil.copy2(str(src), str(dest))
        records.append(TransferRecord(
            source=src, destination=dest, status=status,
            size_bytes=size, timestamp=datetime.now(timezone.utc).isoformat(),
            checksum_sha256=_sha256(dest),
        ))

    if log_path is not None:
        write_transfer_log(records, log_path, source_dir, dest_dir, pattern)

    return records


def write_transfer_log(
    records: list[TransferRecord], log_path: Path, source_dir: Path, dest_dir: Path, pattern: str,
) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Optical mapping file transfer log",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Source: {source_dir}",
        f"Destination: {dest_dir}",
        f"Pattern: {pattern}",
        f"Files matched: {len(records)}",
        "-" * 70,
    ]
    for r in records:
        checksum_part = f"  sha256={r.checksum_sha256}" if r.checksum_sha256 else ""
        lines.append(
            f"[{r.timestamp}] {r.status:24s} "
            f"{r.source.name} -> {r.destination}  ({r.size_bytes:,} bytes){checksum_part}"
        )
    if not records:
        lines.append("(no files matched -- nothing moved)")
    log_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------

_PROP_RE = re.compile(r'<(?:prop|custom-prop) id="([^"]+)" type="([^"]+)" value="([^"]*)"\s*/>')
_EXPOSURE_RE = re.compile(r"Exposure:\s*([0-9.]+)\s*msec", re.IGNORECASE)


def _parse_metaseries_description(description: str) -> dict:
    """Flat dict of every <prop>/<custom-prop> id->value found in a MetaMorph
    MetaSeries ImageDescription XML blob. Regex-based rather than a strict XML
    parser: the format nests the same prop structure at multiple levels and
    values may contain HTML-escaped whitespace, so a flat key->value scrape is
    both simpler and more robust than reconstructing the tree.
    """
    return {m.group(1): m.group(3) for m in _PROP_RE.finditer(description)}


@dataclass
class OpticalMovieMetadata:
    source_path: Path
    n_frames: int
    height: int
    width: int
    channels: int
    axes: str
    dtype: str
    bit_depth: int
    compression: str
    photometric: str
    software: Optional[str]
    acquisition_datetime: Optional[str]
    exposure_ms: Optional[float]
    dt_seconds: float
    dt_source: str  # "exposure_metadata" | "default_1s"
    props: dict = field(default_factory=dict)
    raw_size_bytes: int = 0

    def estimated_memory_bytes(self, itemsize: int = 4) -> int:
        """Footprint of the full movie held as a single array at `itemsize`
        bytes/pixel (default float32, the dtype used downstream).
        """
        return self.n_frames * self.height * self.width * self.channels * itemsize

    def to_json_dict(self) -> dict:
        d = {
            "source_path": str(self.source_path),
            "n_frames": self.n_frames,
            "height": self.height,
            "width": self.width,
            "channels": self.channels,
            "storage_order": self.axes,
            "dtype": self.dtype,
            "bit_depth": self.bit_depth,
            "compression": self.compression,
            "photometric": self.photometric,
            "software": self.software,
            "acquisition_datetime": self.acquisition_datetime,
            "exposure_ms": self.exposure_ms,
            "dt_seconds": self.dt_seconds,
            "dt_source": self.dt_source,
            "raw_size_bytes": self.raw_size_bytes,
            "estimated_memory_bytes_float32": self.estimated_memory_bytes(4),
            "metaseries_props": self.props,
        }
        return d


def _extract_metadata(tf: tifffile.TiffFile, path: Path) -> OpticalMovieMetadata:
    series = tf.series[0]
    first_page = tf.pages[0]

    description = ""
    if "ImageDescription" in first_page.tags:
        description = str(first_page.tags["ImageDescription"].value)
    props = _parse_metaseries_description(description)

    exposure_ms: Optional[float] = None
    m = _EXPOSURE_RE.search(description)
    if m:
        exposure_ms = float(m.group(1))

    if exposure_ms is not None and exposure_ms > 0:
        dt_seconds = exposure_ms / 1000.0
        dt_source = "exposure_metadata"
    else:
        dt_seconds = 1.0
        dt_source = "default_1s"

    axes = series.axes.upper()
    channels = 1
    for c in ("S", "C"):
        if c in axes:
            channels = series.shape[axes.index(c)]

    software = None
    if "Software" in first_page.tags:
        software = str(first_page.tags["Software"].value)
    acquisition_datetime = props.get("acquisition-time-local")
    if acquisition_datetime is None and "DateTime" in first_page.tags:
        acquisition_datetime = str(first_page.tags["DateTime"].value)

    n_frames = series.shape[axes.index("I")] if "I" in axes else (
        series.shape[axes.index("T")] if "T" in axes else series.shape[0]
    )

    return OpticalMovieMetadata(
        source_path=path,
        n_frames=int(n_frames),
        height=int(first_page.shape[0]),
        width=int(first_page.shape[1]),
        channels=int(channels),
        axes=axes,
        dtype=str(series.dtype),
        bit_depth=int(first_page.tags["BitsPerSample"].value) if "BitsPerSample" in first_page.tags else series.dtype.itemsize * 8,
        compression=str(first_page.compression),
        photometric=str(first_page.photometric),
        software=software,
        acquisition_datetime=acquisition_datetime,
        exposure_ms=exposure_ms,
        dt_seconds=dt_seconds,
        dt_source=dt_source,
        props=props,
        raw_size_bytes=path.stat().st_size,
    )


def probe_metadata(path: Path) -> OpticalMovieMetadata:
    """Reads only headers/tags -- no pixel data -- so it's cheap to call for
    every file in the dataset during inspection.
    """
    path = Path(path)
    with tifffile.TiffFile(path) as tf:
        return _extract_metadata(tf, path)


# ---------------------------------------------------------------------------
# Canonical-shape loading (Task 7)
# ---------------------------------------------------------------------------

def _to_canonical_shape(arr: np.ndarray, axes: str) -> np.ndarray:
    """Reorders an arbitrary tifffile array to (T, H, W) or (T, H, W, C).

    Handles the common tifffile axes codes: Y/X are the spatial axes; S or C
    (mutually exclusive) is a channel axis if present; everything else
    (I, T, Z, Q, ...) is treated as a time-like leading axis and flattened
    into a single T dimension if there happens to be more than one.
    """
    axes = axes.upper()
    if "Y" not in axes or "X" not in axes:
        raise ValueError(f"Cannot locate spatial Y/X axes in axes string {axes!r}")
    y_idx, x_idx = axes.index("Y"), axes.index("X")

    channel_chars = [c for c in axes if c in ("S", "C")]
    if len(channel_chars) > 1:
        raise ValueError(f"Multiple channel-like axes not supported: {axes!r}")
    c_idx = axes.index(channel_chars[0]) if channel_chars else None

    time_idx = [i for i in range(len(axes)) if i not in (y_idx, x_idx, c_idx)]
    if not time_idx:
        # single 2D image, no time axis at all -- treat as a 1-frame movie
        arr = arr[np.newaxis, ...]
        time_idx = [0]
        y_idx, x_idx = y_idx + 1, x_idx + 1
        c_idx = c_idx + 1 if c_idx is not None else None

    order = time_idx + [y_idx, x_idx] + ([c_idx] if c_idx is not None else [])
    arr = np.transpose(arr, order)
    if len(time_idx) != 1:
        arr = arr.reshape((-1,) + arr.shape[len(time_idx):])
    return arr


class OpticalMappingLoader:
    """Loads one optical-mapping TIFF recording into a consistent
    `(T, H, W)` or `(T, H, W, C)` float array plus its parsed metadata.
    """

    def __init__(self, path: Path):
        self.path = Path(path)

    def probe(self) -> OpticalMovieMetadata:
        """Header-only metadata, without reading pixel data."""
        return probe_metadata(self.path)

    def load(self, dtype: np.dtype = np.float32) -> tuple[np.ndarray, OpticalMovieMetadata]:
        """Full load into memory as `dtype` (default float32 -- large enough
        headroom for uint16 source data plus downstream preprocessing without
        overflow, while halving the memory of float64).
        """
        with tifffile.TiffFile(self.path) as tf:
            series = tf.series[0]
            arr = series.asarray()
            meta = _extract_metadata(tf, self.path)
        movie = _to_canonical_shape(arr, series.axes.upper()).astype(dtype)
        return movie, meta
