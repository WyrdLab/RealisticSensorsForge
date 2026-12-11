"""Pipeline orchestration for depth analysis."""
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from rsforge.common.parallel import resolve_workers, run_parallel
from rsforge.common.manifest import (
    build_frame_rows, write_frame_manifest_rows)
from rsforge.common import load_sensor_config
from rsforge.common.discovery import discover_frames, filter_frame_range
from rsforge.common.frame_drops import DropLedger, STAGE_READ, STAGE_RENDER
from .core import stats_worker, render_worker

try:
    import matplotlib  # noqa: F401 (availability probe; renderers imports it)
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def run_pipeline(sensor_dir: Path, out_dir: Path,
                 start_frame: int = None, end_frame: int = None,
                 dpi: int = 150, light: bool = False,
                 workers: Optional[int] = None, quiet: bool = False):
    """Process all frames: stats -> render -> sequence plots -> summary.

    Two passes (ADR 0004): the stats pass finds the colorization range, which
    the render pass needs before any frame is drawn. The range is
    ``depth_config.min_depth``/``max_depth`` from ``sensor_config.json`` where
    set, else the observed global min / max (cm) over the non-empty frames.
    Writes, under ``out_dir``: ``frames/colorized``, ``frames/edges`` and
    ``frames/coverage`` (PNGs and their frame manifests),
    ``frame_statistics.csv``, ``sequence/`` plots and ``_summary.png``
    (unless ``light``), and ``_summary.json``. Reports drops on stdout.

    An EMPTY frame (no valid pixel: all sky) is listed and counted but left
    out of every depth reduction: its CSV depths read ``nan``, it counts in
    ``frames_analyzed`` and ``frames_empty``, and it takes no part in the
    colour range or ``depth_stats``. Its coverage (0) is a measurement and
    stays in ``coverage``.

    Parameters
    ----------
    sensor_dir : Path
        The depth sensor directory (it holds ``raw/``).
    out_dir : Path
        The output directory; created if missing.
    start_frame : int
        First frame number kept (inclusive). Default None, no lower bound.
    end_frame : int
        Last frame number kept (inclusive). Default None, no upper bound.
    dpi : int
        Plot resolution. Default 150.
    light : bool
        Skip the matplotlib plots. Default False.
    workers : Optional[int]
        Worker count, through ``resolve_workers``. Default None, auto.
    quiet : bool
        Suppress progress and the completion summary (never the drop report).
        Default False.

    Returns
    -------
    DropLedger or None
        The run's drop ledger. None when nothing ran: matplotlib missing
        without ``light``, no ``raw/``, or no frames in range.
    """
    if not HAS_MATPLOTLIB and not light:
        print("matplotlib required for pipeline mode. "
              "Install: pip install matplotlib")
        print("  (or use --light for rendered frames + stats only)")
        return

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = sensor_dir / "raw"
    if not raw_dir.is_dir():
        print("No source data found. Expected raw/ with .exr files.")
        return
    source_dir = raw_dir

    sensor_config = (load_sensor_config(str(sensor_dir))
                     if (sensor_dir / "sensor_config.json").exists() else None)

    frame_nums = filter_frame_range(
        discover_frames(sensor_dir, "raw", ("exr",)), start_frame, end_frame)
    if not frame_nums:
        print("No frames to process.")
        return
    frames = [(raw_dir / f"{n:06d}.exr", n) for n in frame_nums]
    n_frames = len(frames)

    n_workers = resolve_workers(n_frames, workers)
    t0 = time.perf_counter()

    def log(msg: str):
        if not quiet:
            print(msg)

    # -- Pass 1: Statistics ------------------------------------------------
    log(f"Collecting stats for {n_frames} frames ({n_workers} workers)...")
    stats_work = [(str(fp), n) for fp, n in frames]
    results = run_parallel(stats_worker, stats_work,
                           workers=n_workers, label="stats", quiet=quiet)
    dropped = DropLedger()
    dropped.record_none_results(stats_work, results, STAGE_READ)
    all_stats = sorted([r for r in results if r is not None],
                       key=lambda s: s.frame_number)

    if not all_stats:
        print("No frames processed successfully.")
        return dropped

    # Every depth reduction below runs over `measured`; an empty frame (no
    # valid pixel: all sky) has no depths and is only listed and counted.
    measured = [s for s in all_stats if not s.empty]
    n_empty = len(all_stats) - len(measured)

    # Determine global depth range for consistent colorization
    # Prefer sensor_config range, fall back to observed data.
    # NOTE: when EVERY frame is empty and sensor_config does not set both
    # ends, there is no range, and none is invented: min_d / max_d stay None,
    # _summary.json writes null, and the frames are drawn all black (an
    # invalid pixel is black at any range).
    min_d = min((s.min_depth for s in measured), default=None)
    max_d = max((s.max_depth for s in measured), default=None)
    if sensor_config:
        dc = sensor_config.get("depth_config", {})
        if dc.get("min_depth") is not None:
            min_d = dc["min_depth"]
        if dc.get("max_depth") is not None:
            max_d = dc["max_depth"]
    if min_d is None or max_d is None:
        min_d = max_d = None
    if not measured:
        # Not gated on --quiet: it says what the run's numbers are.
        if min_d is None:
            print(f"No depth range: every frame has no valid pixel "
                  f"({n_empty} all sky / no hit).")
        else:
            print(f"Every frame has no valid pixel ({n_empty} all sky / no "
                  f"hit); the colour range is the one sensor_config's "
                  f"depth_config sets.")

    # -- Pass 2: Frame rendering -------------------------------------------
    colorized_dir = out_dir / "frames" / "colorized"
    edge_dir = out_dir / "frames" / "edges"
    coverage_dir = out_dir / "frames" / "coverage"
    for d in [colorized_dir, edge_dir, coverage_dir]:
        d.mkdir(parents=True, exist_ok=True)

    if min_d is None:
        log(f"Rendering {len(all_stats)} frames (range: none, every frame "
            f"is empty)...")
    else:
        log(f"Rendering {len(all_stats)} frames "
            f"(range: [{min_d:.0f}, {max_d:.0f}] cm)...")
    # With no range every pixel is invalid, which colorize_depth paints
    # black whatever the range: 0..0 only fills the worker's arguments.
    draw_min, draw_max = (min_d, max_d) if min_d is not None else (0.0, 0.0)
    render_work = [
        (str(fp), n, str(colorized_dir), str(edge_dir),
         str(coverage_dir), draw_min, draw_max)
        for fp, n in frames
    ]
    render_results = run_parallel(render_worker, render_work, workers=n_workers,
                                  label="render", quiet=quiet)
    # A render failure leaves a hole in three output streams; only a frame that
    # ALSO read cleanly is a new drop (a frame already logged as unreadable
    # cannot render, and would otherwise be counted twice).
    already_dropped = set(dropped.frames)
    for (fp, n), rendered in zip(frames, render_results):
        if not rendered and n not in already_dropped:
            dropped.record(n, fp, STAGE_RENDER)

    # -- Frame manifests ---------------------------------------------------
    for d, label in [(colorized_dir, "depth_colorized"),
                     (edge_dir, "depth_edges"),
                     (coverage_dir, "depth_coverage")]:
        write_frame_manifest_rows(
            d, label,
            build_frame_rows(d, sensor_dir, ("png",), dropped=dropped))

    # -- Per-frame statistics CSV ------------------------------------------
    # An empty frame keeps its row, its depths written ``nan`` (float(),
    # numpy and pandas read it back as NaN; an empty cell breaks np.loadtxt)
    # and its pixel counts and coverage as measured.
    def _c(d):
        return "nan" if d is None else f"{d:.2f}"

    csv_path = out_dir / "frame_statistics.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("frame,min_depth,max_depth,mean_depth,std_depth,"
                "median_depth,valid_pixels,total_pixels,coverage\n")
        for s in all_stats:
            f.write(f"{s.frame_number},{_c(s.min_depth)},{_c(s.max_depth)},"
                    f"{_c(s.mean_depth)},{_c(s.std_depth)},"
                    f"{_c(s.median_depth)},{s.valid_pixels},"
                    f"{s.total_pixels},{s.coverage:.6f}\n")

    # -- Sequence plots ----------------------------------------------------
    if not light and HAS_MATPLOTLIB:
        from .renderers import render_sequence_plots, render_summary_composite
        sequence_dir = out_dir / "sequence"
        sequence_dir.mkdir(parents=True, exist_ok=True)
        render_sequence_plots(all_stats, sequence_dir, dpi)
        render_summary_composite(all_stats, out_dir / "_summary.png", dpi)

    # -- _summary.json -----------------------------------------------------
    # JSON has no NaN, so "no value" is null: the range when there is none,
    # and every depth_stats field when every frame is empty.
    elapsed = time.perf_counter() - t0
    means = [s.mean_depth for s in measured]
    covs = [s.coverage for s in all_stats]

    def _r(v):
        return None if v is None else round(v, 2)

    summary = {
        "source_dir": str(source_dir),
        "frames_analyzed": len(all_stats),
        "frames_empty": n_empty,
        "workers": n_workers,
        "elapsed_seconds": round(elapsed, 2),
        "depth_range_used": {"min": _r(min_d), "max": _r(max_d)},
        "depth_stats": {
            "global_min": _r(min((s.min_depth for s in measured),
                                 default=None)),
            "global_max": _r(max((s.max_depth for s in measured),
                                 default=None)),
            "mean_of_means": _r(float(np.mean(means))) if means else None,
            "std_of_means": _r(float(np.std(means))) if means else None,
        },
        "coverage": {
            "min": round(min(covs), 6),
            "max": round(max(covs), 6),
            "mean": round(float(np.mean(covs)), 6),
        },
        **dropped.as_summary(),
    }
    with open(out_dir / "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not quiet:
        from .console import print_pipeline_summary
        print_pipeline_summary(len(all_stats), elapsed, str(out_dir))

    dropped.report(
        n_frames,
        consequence="Absent from frame_statistics.csv and from the colorized/"
                    "edges/coverage streams and their manifests.")
    return dropped
