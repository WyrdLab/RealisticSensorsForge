"""CLI entry point for scenecapture analysis."""
import argparse
import sys
from pathlib import Path


def main():
    """Run the scenecapture lane from the command line.

    With ``-o`` it runs :func:`~rsforge.scenecapture.pipeline.run_pipeline`;
    without, it prints the config and a statistics table of the ``rgb/``
    frames (console mode). Exits 1 when ``sensor_dir`` is not a directory and
    ``EXIT_DROPPED_FRAMES`` when any frame was dropped.

    Returns
    -------
    None
        Nothing; the outcome is the exit status.
    """
    parser = argparse.ArgumentParser(
        description="Analyze RealisticSensors scene capture output data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  uv run scenecapture-analysis /path/to/SceneCaptureSensor
  uv run scenecapture-analysis /path/to/SceneCaptureSensor -o results/
""")
    parser.add_argument("sensor_dir", type=Path,
                        help="Path to scene capture sensor export directory")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output directory (default: console mode)")
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("-w", "--workers", type=int, default=None)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--light", action="store_true",
                        help="Skip matplotlib plots")
    parser.add_argument("--quiet", "-q", action="store_true")
    args = parser.parse_args()

    if not args.sensor_dir.is_dir():
        print(f"Error: {args.sensor_dir} is not a directory")
        sys.exit(1)

    if not args.quiet:
        print(f"SceneCapture Analysis -- {args.sensor_dir.name}")
        print("=" * 60)

    if args.output:
        from .pipeline import run_pipeline
        from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES
        dropped = run_pipeline(args.sensor_dir, args.output,
                               start_frame=args.start_frame,
                               end_frame=args.end_frame,
                               dpi=args.dpi, light=args.light,
                               workers=args.workers, quiet=args.quiet)
        if dropped:
            sys.exit(EXIT_DROPPED_FRAMES)
    else:
        from rsforge.common import load_sensor_config
        from rsforge.common.discovery import discover_frames, filter_frame_range
        from .core import read_frame_item, compute_frame_stats
        from .console import print_config, print_stats_table

        cfg_path = args.sensor_dir / "sensor_config.json"
        config = load_sensor_config(str(args.sensor_dir)) if cfg_path.exists() else None
        if config:
            print_config(config)

        rgb_dir = args.sensor_dir / "rgb"
        if not rgb_dir.is_dir():
            print("No data found. Expected rgb/ with image files.")
            return

        frame_nums = filter_frame_range(
            discover_frames(args.sensor_dir, "rgb", ("png",)),
            args.start_frame, args.end_frame)
        print("Source: rgb/")
        print(f"Frames: {len(frame_nums)}")
        print()

        from rsforge.common.frame_drops import (
            DropLedger, EXIT_DROPPED_FRAMES, STAGE_READ)

        all_stats = []
        failures = []
        # The same per-item guard the pipeline's worker runs (ADR 0007), so the
        # console path and the parallel path cannot disagree about what a frame
        # that will not decode does.
        for n in frame_nums:
            item = read_frame_item(rgb_dir / f"{n:06d}.png", n)
            if item.get("success", True):
                all_stats.append(compute_frame_stats(item["image"], n))
            else:
                failures.append(item)

        dropped = DropLedger()
        dropped.record_item_failures(failures, STAGE_READ)

        if not all_stats:
            print("No frames processed.")
            dropped.report(len(frame_nums))
            if dropped:
                sys.exit(EXIT_DROPPED_FRAMES)
            return
        print_stats_table(all_stats)
        dropped.report(len(frame_nums),
                       consequence="Absent from the table above.")
        if dropped:
            sys.exit(EXIT_DROPPED_FRAMES)
