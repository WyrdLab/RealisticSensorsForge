"""CLI entry point for depth analysis."""
import argparse
import sys
from pathlib import Path


def main():
    """Run the depth lane from the command line.

    With ``-o`` it runs :func:`~rsforge.depth.pipeline.run_pipeline`; without,
    it prints the config and a statistics table of the ``raw/`` EXR frames
    (console mode). Exits 1 when ``sensor_dir`` is not a directory and
    ``EXIT_DROPPED_FRAMES`` when any frame was dropped.

    Returns
    -------
    None
        Nothing; the outcome is the exit status.
    """
    parser = argparse.ArgumentParser(
        description="Analyze RealisticSensors depth output data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  uv run depth-analysis /path/to/DepthSensor
  uv run depth-analysis /path/to/DepthSensor -o results/ -w 4
""")
    parser.add_argument("sensor_dir", type=Path,
                        help="Path to depth sensor export directory")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output directory (default: console mode)")
    parser.add_argument("--start-frame", type=int, default=None,
                        help="First frame number to include")
    parser.add_argument("--end-frame", type=int, default=None,
                        help="Last frame number to include")
    parser.add_argument("-w", "--workers", type=int, default=None,
                        help="Parallel workers (default: auto)")
    parser.add_argument("--dpi", type=int, default=150,
                        help="DPI for saved figures (default: 150)")
    parser.add_argument("--light", action="store_true",
                        help="Skip matplotlib plots; output frames + stats only")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Suppress progress output")
    args = parser.parse_args()

    if not args.sensor_dir.is_dir():
        print(f"Error: {args.sensor_dir} is not a directory")
        sys.exit(1)

    if not args.quiet:
        print(f"Depth Analysis -- {args.sensor_dir.name}")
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
        from .core import load_frame, compute_frame_stats
        from .console import print_config, print_stats_table

        cfg_path = args.sensor_dir / "sensor_config.json"
        config = load_sensor_config(str(args.sensor_dir)) if cfg_path.exists() else None
        if config:
            print_config(config)

        raw_dir = args.sensor_dir / "raw"
        if not raw_dir.is_dir():
            print("No data found. Expected raw/ with .exr files.")
            return

        frame_nums = filter_frame_range(
            discover_frames(args.sensor_dir, "raw", ("exr",)),
            args.start_frame, args.end_frame)
        print("Source: raw/ (.exr)")
        print(f"Frames: {len(frame_nums)}")
        print()

        from rsforge.common.frame_drops import (
            DropLedger, EXIT_DROPPED_FRAMES, STAGE_READ)

        all_stats = []
        dropped = DropLedger()
        for n in frame_nums:
            path = raw_dir / f"{n:06d}.exr"
            raw = load_frame(path)
            if raw is None:
                dropped.record(n, path, STAGE_READ)
                continue
            all_stats.append(compute_frame_stats(raw, n))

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
