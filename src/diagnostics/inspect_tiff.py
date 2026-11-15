"""Stage 10A: per-file TIFF inspection and visual verification.

Two responsibilities, both read-only against the raw TIFFs:

- `inspect_tiff_file` / `inspect_dataset`: header-only inspection (frame
  count, dimensions, dtype, compression, metadata, ...) written to
  `inspection.json` / `dataset_summary.txt`. Cheap -- never reads pixel data.
- `save_frame_previews` / `save_movie_preview_gif`: reads a handful of frames
  (first/middle/last, plus a subsampled preview stack) to confirm the
  recording actually shows a propagating wave before it goes into the
  processing pipeline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from PIL import Image

from src.data.optical_mapping_loader import OpticalMovieMetadata, probe_metadata


# ---------------------------------------------------------------------------
# Task 5: header-only inspection
# ---------------------------------------------------------------------------

@dataclass
class TiffInspectionResult:
    metadata: OpticalMovieMetadata
    consistency_ok: bool
    consistency_notes: list[str] = field(default_factory=list)


def inspect_tiff_file(path: Path) -> TiffInspectionResult:
    meta = probe_metadata(path)
    notes: list[str] = []
    ok = True

    declared_planes = meta.props.get("number-of-planes")
    if declared_planes is not None and int(declared_planes) != meta.n_frames:
        ok = False
        notes.append(f"SetInfo number-of-planes={declared_planes} != page count {meta.n_frames}")

    if meta.dt_source != "exposure_metadata":
        notes.append("no exposure time found in metadata -- dt_seconds defaulted to 1.0s")

    return TiffInspectionResult(metadata=meta, consistency_ok=ok, consistency_notes=notes)


def inspect_dataset(paths: list[Path], out_dir: Path) -> list[TiffInspectionResult]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [inspect_tiff_file(p) for p in paths]

    inspection_json = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "n_files": len(results),
        "recordings": [
            {
                **r.metadata.to_json_dict(),
                "consistency_ok": r.consistency_ok,
                "consistency_notes": r.consistency_notes,
            }
            for r in results
        ],
    }
    (out_dir / "inspection.json").write_text(json.dumps(inspection_json, indent=2, default=str))
    _write_dataset_summary(results, out_dir / "dataset_summary.txt")
    return results


def _write_dataset_summary(results: list[TiffInspectionResult], path: Path) -> None:
    total_frames = sum(r.metadata.n_frames for r in results)
    total_raw_bytes = sum(r.metadata.raw_size_bytes for r in results)
    total_float32_bytes = sum(r.metadata.estimated_memory_bytes(4) for r in results)

    lines = [
        "Optical Mapping Dataset -- Inspection Summary",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Recordings: {len(results)}",
        f"Total frames (all recordings): {total_frames}",
        f"Total raw size on disk: {total_raw_bytes / 1e9:.2f} GB",
        f"Total estimated in-memory size (float32): {total_float32_bytes / 1e9:.2f} GB",
        "-" * 78,
    ]
    for r in results:
        m = r.metadata
        status = "OK" if r.consistency_ok else "WARNING"
        lines.append(
            f"[{status}] {m.source_path.name}\n"
            f"    frames={m.n_frames}  height={m.height}  width={m.width}  channels={m.channels}\n"
            f"    dtype={m.dtype}  bit_depth={m.bit_depth}  compression={m.compression}"
            f"  storage_order={m.axes}\n"
            f"    dt={m.dt_seconds * 1000:.4f} ms/frame ({m.dt_source})  "
            f"software={m.software}  acquired={m.acquisition_datetime}\n"
            f"    size_on_disk={m.raw_size_bytes / 1e6:.1f} MB  "
            f"estimated_float32_mem={m.estimated_memory_bytes(4) / 1e6:.1f} MB"
        )
        for note in r.consistency_notes:
            lines.append(f"    NOTE: {note}")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Task 6: visual verification
# ---------------------------------------------------------------------------

def _save_frame_png(frame: np.ndarray, title: str, out_path: Path) -> None:
    lo, hi = np.percentile(frame, [1, 99])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.imshow(frame, cmap="gray", vmin=lo, vmax=hi)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_frame_previews(path: Path, out_dir: Path) -> dict:
    """Saves first_frame.png / middle_frame.png / last_frame.png by reading
    only those three pages -- no full-movie load required.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tifffile.TiffFile(path) as tf:
        n = len(tf.pages)
        first_idx, middle_idx, last_idx = 0, n // 2, n - 1
        first = tf.pages[first_idx].asarray()
        middle = tf.pages[middle_idx].asarray()
        last = tf.pages[last_idx].asarray()

    _save_frame_png(first, f"{path.name} -- frame {first_idx}", out_dir / "first_frame.png")
    _save_frame_png(middle, f"{path.name} -- frame {middle_idx}", out_dir / "middle_frame.png")
    _save_frame_png(last, f"{path.name} -- frame {last_idx}", out_dir / "last_frame.png")

    return {"first_frame_index": first_idx, "middle_frame_index": middle_idx, "last_frame_index": last_idx}


def save_movie_preview_gif(
    path: Path, out_dir: Path, max_frames: int = 150, fps: int = 20,
) -> Path:
    """Subsamples up to `max_frames` frames spread evenly across the
    recording (reading only those pages, not the whole stack) and writes a
    contrast-stretched grayscale GIF -- enough to confirm wave propagation by
    eye without materializing the full multi-GB movie.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tifffile.TiffFile(path) as tf:
        n = len(tf.pages)
        idx = np.unique(np.linspace(0, n - 1, min(max_frames, n)).round().astype(int))
        frames = np.stack([tf.pages[i].asarray() for i in idx]).astype(np.float32)

    lo, hi = np.percentile(frames, [1, 99])
    scaled = np.clip((frames - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    frames_u8 = (scaled * 255).astype(np.uint8)

    imgs = [Image.fromarray(f, mode="L") for f in frames_u8]
    gif_path = out_dir / "movie.gif"
    imgs[0].save(
        gif_path, save_all=True, append_images=imgs[1:],
        duration=int(1000 / fps), loop=0, optimize=False,
    )
    return gif_path


def save_visual_verification(path: Path, out_dir: Path) -> dict:
    frame_info = save_frame_previews(path, out_dir)
    gif_path = save_movie_preview_gif(path, out_dir)
    return {**frame_info, "movie_gif": str(gif_path)}
