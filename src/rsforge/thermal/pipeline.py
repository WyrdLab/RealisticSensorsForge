"""Pipeline orchestration for thermal analysis."""
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from rsforge.common.parallel import resolve_workers, run_parallel
from rsforge.common.discovery import discover_frames, filter_frame_range
from rsforge.common.frame_drops import DropLedger, STAGE_READ, STAGE_RENDER
from rsforge.thermal.core import (
    ThermalConfig, stats_worker, colorize_worker, should_use_log,
    HAS_OPENEXR,
)


def run_pipeline(sensor_dir: Path, out_dir: Path,
                 start_frame: int = None, end_frame: int = None,
                 dpi: int = 150, light: bool = False, legend: bool = True,
                 temp_range: tuple = None, log_temp: bool = None,
                 workers: Optional[int] = None, quiet: bool = False):
    """Run the thermal image pipeline: stats -> colorize -> legend -> plots.

    Writes ``frames/colorized/`` (one PNG per frame) and its frame manifest,
    ``frame_statistics.csv`` (°C), ``frames/colorized_legend/`` and its
    manifest (unless ``light`` or not ``legend``, or there is no colour
    range), the sequence plots and ``_summary.png`` (unless ``light``), and
    ``_summary.json``; then prints the summary (unless ``quiet``) and the
    drop report.

    An EMPTY frame (every pixel NaN, no hit) is listed and counted but left
    out of every reduction: its CSV row reads ``nan``, it counts in
    ``frames_analyzed`` and ``frames_empty``, and it takes no part in the
    colour range or ``temperature_stats``.

    Parameters
    ----------
    sensor_dir : Path
        The thermal sensor folder (its ``raw/`` EXRs are read).
    out_dir : Path
        Where the outputs go; created if absent.
    start_frame : int
        First frame number to include. Default None, the first.
    end_frame : int
        Last frame number to include. Default None, the last.
    dpi : int
        Plot resolution. Default 150.
    light : bool
        Skip the legend frames and the matplotlib plots. Default False.
    legend : bool
        Write the legend frames. Default True.
    temp_range : tuple
        ``(min_c, max_c)``, the colour range in °C. Default None: the
        global min / max over the non-empty frames' statistics, and no
        range at all when every frame is empty (see the NOTE at the
        colour range).
    log_temp : bool
        True forces log colour scaling, False linear; None (the default)
        decides with :func:`~rsforge.thermal.core.should_use_log`.
    workers : Optional[int]
        Worker count. Default None, auto.
    quiet : bool
        Suppress progress output. Default False.

    Returns
    -------
    DropLedger or None
        The frames dropped at read or render (empty when none); None, after
        a message, when OpenEXR is missing, matplotlib is missing without
        ``light``, there is no ``raw/`` folder, or no frame is in range.
    """
    if not HAS_OPENEXR:
        print("OpenEXR required for thermal analysis (raw/ contains EXR files).")
        print("  Install: pip install openexr")
        return

    # matplotlib only needed for summary plots, not for legend overlay
    try:
        from rsforge.thermal.renderers import HAS_MATPLOTLIB
    except ImportError:
        HAS_MATPLOTLIB = False

    if not HAS_MATPLOTLIB and not light:
        print("matplotlib required for summary plots. "
              "Install: pip install matplotlib")
        print("  (or use --light for stats + colorized + legend only)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = sensor_dir / "raw"
    if not raw_dir.is_dir():
        print("No thermal data found. Expected raw/ subfolder with EXR files.")
        return
    source_dir = raw_dir

    config = ThermalConfig()
    if (sensor_dir / "sensor_config.json").exists():
        config = ThermalConfig.from_json(sensor_dir)

    frame_nums = filter_frame_range(
        discover_frames(sensor_dir, "raw", ("exr",)), start_frame, end_frame)
    if not frame_nums:
        print("No frames to process.")
        return
    frames = [(raw_dir / f"{n:06d}.exr", n) for n in frame_nums]
    n_frames = len(frames)

    n_workers = resolve_workers(n_frames, workers)
    t0 = time.perf_counter()

    # ── Pass 1: Statistics ──────────────────────────────────────────────
    if not quiet:
        print(f"Collecting stats for {n_frames} frames ({n_workers} workers)...")

    stats_work = [(str(fp), n) for fp, n in frames]
    results = run_parallel(stats_worker, stats_work, workers=n_workers,
                           label="stats", quiet=quiet)
    dropped = DropLedger()
    dropped.record_none_results(stats_work, results, STAGE_READ)
    all_stats = [r for r in results if r is not None]
    all_stats.sort(key=lambda s: s.frame_number)

    if not all_stats:
        print("No frames processed successfully.")
        dropped.report(n_frames)
        return dropped

    # Every reduction below runs over `measured`; an empty frame (all NaN)
    # has no temperatures and is only listed and counted.
    measured = [s for s in all_stats if not s.empty]
    n_empty = len(all_stats) - len(measured)
    if not measured:
        # Not gated on --quiet: it says what the run's numbers are, not how
        # far it has got.
        if temp_range is None:
            print(f"No temperature range: every frame is empty "
                  f"({n_empty} all-NaN, no hit).")
        else:
            print(f"Every frame is empty ({n_empty} all-NaN, no hit); the "
                  f"colour range is the one given by --temp-range.")

    # ── Determine color range ───────────────────────────────────────────
    # NOTE: when EVERY frame is empty and no --temp-range was given there is
    # no range, and none is invented: min_t / max_t stay None, _summary.json
    # writes null, the colorized frames are drawn (all black: NaN is black at
    # any range) and the legend frames are not, since a legend would label a
    # scale that nothing in the run has.
    if temp_range is not None:
        min_t, max_t = temp_range
    elif measured:
        min_t = min(s.min_temp for s in measured)
        max_t = max(s.max_temp for s in measured)
    else:
        min_t = max_t = None

    # Determine log scale. With no range there is no scale to make log, so
    # _summary.json says linear (false) even under --log-temp.
    if min_t is None:
        use_log = False
    elif log_temp is True:
        use_log = True
    elif log_temp is False:
        use_log = False
    else:
        use_log = should_use_log(min_t, max_t)

    if not quiet:
        scale_str = "log" if use_log else "linear"
        if min_t is None:
            print("  Color range: none (every frame is empty)")
        else:
            print(f"  Color range: [{min_t:.1f}, {max_t:.1f}] deg C "
                  f"({scale_str})")

    # ── Pass 2: Colorization ────────────────────────────────────────────
    colorized_dir = out_dir / "frames" / "colorized"
    colorized_dir.mkdir(parents=True, exist_ok=True)

    if not quiet:
        print(f"Colorizing {len(all_stats)} frames...")

    # With no range every pixel is NaN, which colorize_temperature paints
    # black whatever the range: 0..0 only fills the worker's arguments.
    draw_min, draw_max = (min_t, max_t) if min_t is not None else (0.0, 0.0)
    color_work = [
        (str(fp), n, draw_min, draw_max, use_log, str(colorized_dir))
        for fp, n in frames
    ]
    color_results = run_parallel(colorize_worker, color_work, workers=n_workers,
                                 label="colorize", quiet=quiet)
    # Only a frame that read cleanly can fail *here* for a new reason; one
    # already logged as unreadable would otherwise be counted twice.
    already_dropped = set(dropped.frames)
    for (fp, n), colorized in zip(frames, color_results):
        if not colorized and n not in already_dropped:
            dropped.record(n, fp, STAGE_RENDER)

    # ── Frame manifests (for grid video sync) ───────────────────────────
    from rsforge.common.manifest import (
        build_frame_rows, write_frame_manifest_rows)
    write_frame_manifest_rows(
        colorized_dir, "thermal_colorized",
        build_frame_rows(colorized_dir, sensor_dir, ("png",), dropped=dropped))

    # ── Per-frame statistics CSV ────────────────────────────────────────
    # An empty frame keeps its row, every temperature written ``nan``: the
    # frame stays visible, the row keeps its column count, and float(),
    # numpy and pandas all read ``nan`` back as NaN (an empty cell breaks
    # np.loadtxt).
    def _c(t):
        return "nan" if t is None else f"{t:.4f}"

    csv_path = out_dir / "frame_statistics.csv"
    with open(csv_path, "w") as f:
        f.write("frame,min_temp_c,max_temp_c,mean_temp_c,"
                "std_temp_c,median_temp_c\n")
        for s in all_stats:
            f.write(f"{s.frame_number},{_c(s.min_temp)},{_c(s.max_temp)},"
                    f"{_c(s.mean_temp)},{_c(s.std_temp)},"
                    f"{_c(s.median_temp)}\n")

    # ── Legend frames (colorized + temperature overlay) ─────────────────
    if legend and not light and min_t is None:
        # Not gated on --quiet, as the no-range line above.
        print("  legend frames not written: there is no colour range for "
              "them to label (every frame is empty).")
    if legend and not light and min_t is not None:
        from rsforge.thermal.renderers import render_frame_with_legend
        legend_dir = out_dir / "frames" / "colorized_legend"
        legend_dir.mkdir(parents=True, exist_ok=True)
        if not quiet:
            print("Rendering legend frames...")
        legend_work = [
            (str(colorized_dir / f"{s.frame_number:06d}.png"),
             str(legend_dir / f"{s.frame_number:06d}.png"),
             min_t, max_t, use_log)
            for s in all_stats
        ]
        legend_results = run_parallel(render_frame_with_legend, legend_work,
                                      workers=n_workers, label="legend",
                                      quiet=quiet)
        already_dropped = set(dropped.frames)
        for s, rendered in zip(all_stats, legend_results):
            if not rendered and s.frame_number not in already_dropped:
                dropped.record(s.frame_number,
                               legend_dir / f"{s.frame_number:06d}.png",
                               STAGE_RENDER)
        write_frame_manifest_rows(
            legend_dir, "thermal_colorized_legend",
            build_frame_rows(legend_dir, sensor_dir, ("png",), dropped=dropped))

    # ── Summary plots -> sequence/ ──────────────────────────────────────
    if not light and HAS_MATPLOTLIB:
        from rsforge.thermal.renderers import (
            render_summary_plots, render_summary_composite,
        )
        sequence_dir = out_dir / "sequence"
        sequence_dir.mkdir(parents=True, exist_ok=True)
        render_summary_plots(all_stats, config, sequence_dir, dpi,
                              [fp for fp, _ in frames])
        render_summary_composite(all_stats, config,
                                 out_dir / "_summary.png", dpi)

    # ── _summary.json ───────────────────────────────────────────────────
    # JSON has no NaN, so "no value" is null: the color range when there is
    # none, and every temperature_stats field when every frame is empty.
    elapsed = time.perf_counter() - t0
    means = [s.mean_temp for s in measured]

    def _r(v):
        return None if v is None else round(float(v), 4)

    summary = {
        "source_dir": str(source_dir),
        "frames_analyzed": len(all_stats),
        "frames_empty": n_empty,
        "workers": n_workers,
        "elapsed_seconds": round(elapsed, 2),
        "color_range": {
            "min_c": _r(min_t),
            "max_c": _r(max_t),
            "log_scale": use_log,
        },
        "temperature_stats": {
            "global_min_c": _r(min((s.min_temp for s in measured),
                                   default=None)),
            "global_max_c": _r(max((s.max_temp for s in measured),
                                   default=None)),
            "mean_of_means_c": _r(np.mean(means)) if means else None,
            "std_of_means_c": _r(np.std(means)) if means else None,
        },
        "sensor_config": {
            "ambient_temperature_c": config.ambient_temperature_c,
            "sky_temperature_c": config.sky_temperature_c,
            "sky_view_factor": config.sky_view_factor,
            "display_range": [config.min_display_temp_c,
                              config.max_display_temp_c],
            "netd_c": config.netd_c,
        },
        **dropped.as_summary(),
    }
    with open(out_dir / "_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if not quiet:
        from rsforge.thermal.console import print_pipeline_summary
        print_pipeline_summary(len(all_stats), elapsed, str(out_dir))

    dropped.report(
        n_frames,
        consequence="Absent from frame_statistics.csv and from the colorized "
                    "(and legend) streams and their manifests.")
    return dropped
