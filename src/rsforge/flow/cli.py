"""CLI entry point and pipeline for optical flow analysis."""
import argparse
import json
import numpy as np
import sys
import time
from pathlib import Path

from rsforge.common import filter_frame_range
from rsforge.common.frame_drops import (
    DropLedger, EXIT_DROPPED_FRAMES, STAGE_READ, STAGE_RENDER)
from rsforge.common.parallel import resolve_workers


def run_pipeline(sensor_dir: str, output_dir: str, args: argparse.Namespace):
    """Run the flow image pipeline.

    Writes three sequence plots and the magnitude histogram and direction
    rose (from up to ``--sample-frames`` frames, 16 by default, spread
    evenly) under ``sequence/``; one colorized PNG per frame under
    ``frames/colorized/`` with its frame manifest; ``_summary.png`` and
    ``_summary.json``; then prints the summary and the drop report.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    output_dir : str
        Where the outputs go; created if absent.
    args : argparse.Namespace
        The parsed CLI arguments; ``light``, ``dpi``, ``flow_dir``,
        ``quiet``, ``start_frame``, ``end_frame``, ``max_frames``,
        ``sample_frames`` and ``workers`` are read.

    Returns
    -------
    DropLedger or None
        The frames dropped at read or render (empty when none); None when no
        flow frame was found.
    """
    import matplotlib
    matplotlib.use('Agg')

    from rsforge.flow.core import (
        discover_frames, collect_sequence_data, detect_flow_format,
    )
    from rsforge.flow.parallel import (
        collect_sequence_parallel, render_frame_item, render_frames_parallel,
    )
    from rsforge.flow.renderers import (
        render_magnitude_timeseries, render_direction_timeseries,
        render_temporal_consistency, render_magnitude_histogram,
        render_direction_rose, render_summary_composite,
    )
    from rsforge.flow.console import print_pipeline_summary

    dark = not args.light
    dpi = args.dpi
    flow_dir = args.flow_dir
    quiet = getattr(args, 'quiet', False)

    def log(msg: str):
        if not quiet:
            print(msg)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    frames = discover_frames(sensor_dir, flow_dir)
    if not frames:
        print("No flow frames found.")
        return

    frames = filter_frame_range(frames, args.start_frame, args.end_frame, args.max_frames)

    fmt = detect_flow_format(sensor_dir, flow_dir)
    workers = resolve_workers(len(frames), args.workers)
    log(f"Processing {len(frames)} frames ({fmt or '?'} format, {workers} workers)...")

    # === Collect per-frame stats (parallel) ===
    t0 = time.perf_counter()

    if workers > 1 and len(frames) > 1:
        data = collect_sequence_parallel(sensor_dir, frames, flow_dir, fmt,
                                         workers=workers)
    else:
        data = collect_sequence_data(sensor_dir, frames, flow_dir)

    elapsed_collect = time.perf_counter() - t0
    log(f"  Data collection: {elapsed_collect:.1f}s ({len(data['frame_stats'])} frames)")

    # === Sequence plots ===
    seq_dir = output / "sequence"
    seq_dir.mkdir(parents=True, exist_ok=True)
    log("Generating sequence plots...")

    render_magnitude_timeseries(data, seq_dir / "magnitude_timeseries.png", dark, dpi)
    render_direction_timeseries(data, seq_dir / "direction_timeseries.png", dark, dpi)
    render_temporal_consistency(data, seq_dir / "temporal_consistency.png", dark, dpi)

    # Sampled plots (histogram, rose need raw pixel data — use subset)
    n_hist = min(args.sample_frames or 16, len(frames))
    indices = np.linspace(0, len(frames) - 1, n_hist, dtype=int)
    hist_frames = [frames[i] for i in indices]

    render_magnitude_histogram(sensor_dir, hist_frames, flow_dir,
                               seq_dir / "magnitude_histogram.png", dark, dpi)
    render_direction_rose(sensor_dir, hist_frames, flow_dir,
                          seq_dir / "direction_rose.png", dark, dpi)

    # === Per-frame colorized (every frame, parallel) ===
    color_dir = output / "frames" / "colorized"
    color_dir.mkdir(parents=True, exist_ok=True)

    frame_workers = resolve_workers(len(frames), args.workers)
    log(f"Rendering colorized frames ({len(frames)} frames, {frame_workers} workers)...")

    work_items = [
        (sensor_dir, f, flow_dir, fmt, str(color_dir / f"{f:06d}.png"))
        for f in frames
    ]

    if frame_workers > 1 and len(frames) > 1:
        render_results = render_frames_parallel(work_items, frame_workers,
                                                quiet=quiet)
    else:
        render_results = []
        for i, item in enumerate(work_items):
            render_results.append(render_frame_item(*item))
            if not quiet and (i + 1) % max(1, len(frames) // 10) == 0:
                print(f"  frames: {i + 1}/{len(frames)}")

    # === Drop ledger =====================================================
    # Built HERE, before the manifest, not just before the summary: the
    # manifest join reads each frame's metadata JSON and a file that will not
    # decode is a drop this ledger has to carry (commit 2b).
    #
    # Read-stage drops go in FIRST: `record_item_failures` uses `record_unique`,
    # so a frame whose flow file would not decode -- and which therefore also
    # failed to render -- is named once, at read, where the fault is.
    dropped = DropLedger()
    for frame, path, message in data.get("frame_errors", ()):
        dropped.record(frame, path or message, STAGE_READ)
    dropped.record_item_failures(render_results)

    # === Frame manifest (for grid video sync) ===
    from rsforge.common.manifest import (
        build_frame_rows, write_frame_manifest_rows)
    write_frame_manifest_rows(
        color_dir, "flow",
        build_frame_rows(color_dir, sensor_dir, ("png",), dropped=dropped))

    # === Top-level summary ===
    log("Generating summary...")
    render_summary_composite(data, output / "_summary.png", dark, dpi)

    stats_out = {
        "recording_info": {
            "num_frames": len(data["frame_stats"]),
            "image_size": data["image_size"],
            "flow_format": data["flow_format"],
        },
        "frame_stats": data["frame_stats"],
    }
    if data["timestamps"]:
        t_vals = list(data["timestamps"].values())
        stats_out["recording_info"]["time_range_s"] = [min(t_vals), max(t_vals)]
    if data["temporal_diffs"]:
        changes = [d["magnitude_change"] for d in data["temporal_diffs"]]
        stats_out["temporal_consistency"] = {
            "mean_change": round(float(np.mean(changes)), 6),
            "max_change": round(float(np.max(changes)), 6),
        }
    stats_out.update(dropped.as_summary())

    with open(output / "_summary.json", 'w') as f:
        json.dump(stats_out, f, indent=2)

    total_time = time.perf_counter() - t0
    print_pipeline_summary(data, output_dir, total_time)

    # Per stage, for the reason segmentation's is: a render drop's frame IS in
    # frame_stats and the plots, so the read sentence is false for it.
    consequence = []
    if dropped.count_at(STAGE_READ):
        consequence.append(
            "Frames dropped at READ are absent from frame_stats, the sequence "
            "plots, and the colorized stream's manifest.")
    if dropped.count_at(STAGE_RENDER):
        consequence.append(
            "Frames dropped at RENDER are present in frame_stats and the "
            "sequence plots; what is missing is the named colorized frame and "
            "its manifest row.")
    dropped.report(len(frames), consequence=" ".join(consequence))
    return dropped


def main():
    """Run the flow lane from the command line.

    With ``-o`` it runs :func:`run_pipeline` and exits
    ``EXIT_DROPPED_FRAMES`` when any frame was dropped; with ``--frame`` it
    prints that frame's statistics; otherwise the sequence's.

    Returns
    -------
    None
        Nothing; the outcome is the output and the exit status.
    """
    parser = argparse.ArgumentParser(
        description="Optical flow analysis — console stats and image pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # Console analysis (all frames)
  uv run flow-analysis sensor_output/
  uv run flow-analysis sensor_output/ --frame 42

  # Image pipeline (every frame colorized + sequence plots)
  uv run flow-analysis sensor_output/ -o analysis/
  uv run flow-analysis sensor_output/ -o analysis/ -w 8
""")
    parser.add_argument("sensor_dir", help="Path to sensor output directory")
    parser.add_argument("--output", "-o", default=None,
                        help="Output directory (triggers image generation)")
    parser.add_argument("--frame", type=int, default=None,
                        help="Analyze single frame (console mode)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Limit analysis to N frames (0=all)")
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--sample-frames", type=int, default=None,
                        help="Frames to sample for histogram/rose (default: 16)")
    parser.add_argument("--workers", "-w", type=int, default=None,
                        help="Parallel workers (default: half the CPUs this "
                             "process may use, capped by the number of frames)")
    parser.add_argument("--flow-dir", default="raw",
                        help="Flow subfolder name (default: raw)")
    parser.add_argument("--light", action="store_true", help="Light theme")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--quiet", "-q", action="store_true")
    args = parser.parse_args()

    if args.output:
        dropped = run_pipeline(args.sensor_dir, args.output, args)
        if dropped:
            sys.exit(EXIT_DROPPED_FRAMES)
    elif args.frame is not None:
        from rsforge.flow.core import analyze_frame
        from rsforge.flow.console import print_frame_summary
        result = analyze_frame(args.sensor_dir, args.frame, args.flow_dir)
        print_frame_summary(result)
    else:
        from rsforge.flow.core import discover_frames, collect_sequence_data
        from rsforge.flow.console import print_sequence_summary

        frames = discover_frames(args.sensor_dir, args.flow_dir)
        if not frames:
            print("No flow frames found.")
            return

        frames = filter_frame_range(frames, args.start_frame, args.end_frame,
                                    args.max_frames)

        print(f"Sensor dir: {args.sensor_dir}")
        data = collect_sequence_data(args.sensor_dir, frames, args.flow_dir)
        print_sequence_summary(data)
