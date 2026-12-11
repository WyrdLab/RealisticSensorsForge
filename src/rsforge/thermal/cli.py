"""CLI entry point for thermal analysis."""
import argparse
import sys
from pathlib import Path


def main():
    """Run the thermal lane from the command line.

    With ``-o`` it runs :func:`~rsforge.thermal.pipeline.run_pipeline`;
    without, it prints the config and a statistics table of the ``raw/`` EXR
    frames (console mode). Exits 1 when ``sensor_dir`` is not a directory
    and ``EXIT_DROPPED_FRAMES`` when any frame was dropped.

    Returns
    -------
    None
        Nothing; the outcome is the output and the exit status.
    """
    parser = argparse.ArgumentParser(
        description="Analyze RealisticSensors ThermalSensor output data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # Console analysis
  uv run thermal-analysis /path/to/ThermalSensor

  # Pipeline mode
  uv run thermal-analysis /path/to/ThermalSensor -o results/ -w 4 --dpi 200

  # Light mode (colorized frames + stats only, skip matplotlib)
  uv run thermal-analysis /path/to/ThermalSensor -o results/ --light
""")
    parser.add_argument("sensor_dir", type=Path,
                        help="Path to sensor export directory")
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
    parser.add_argument("--temp-range", type=float, nargs=2, default=None,
                        metavar=("MIN", "MAX"),
                        help="Explicit color range in deg C (default: global min/max)")
    parser.add_argument("--log-temp", action="store_true",
                        help="Force log scale for colorization")
    parser.add_argument("--linear-temp", action="store_true",
                        help="Force linear scale (disable auto log)")
    parser.add_argument("--light", action="store_true",
                        help="Skip matplotlib plots; output colorized + stats")
    parser.add_argument("--no-legend", action="store_true",
                        help="Skip colorized_legend frames (colorbar overlay)")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Suppress progress output")
    args = parser.parse_args()

    if not args.sensor_dir.is_dir():
        print(f"Error: {args.sensor_dir} is not a directory")
        sys.exit(1)

    if not args.quiet:
        print(f"Thermal Analysis -- {args.sensor_dir.name}")
        print("=" * 60)

    if args.output:
        from rsforge.thermal.pipeline import run_pipeline

        # Resolve log scale: explicit flags or auto
        if args.log_temp:
            log_temp = True
        elif args.linear_temp:
            log_temp = False
        else:
            log_temp = None  # auto-detect

        temp_range = tuple(args.temp_range) if args.temp_range else None

        from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES
        dropped = run_pipeline(args.sensor_dir, args.output,
                               start_frame=args.start_frame,
                               end_frame=args.end_frame,
                               dpi=args.dpi, light=args.light,
                               legend=not args.no_legend,
                               temp_range=temp_range, log_temp=log_temp,
                               workers=args.workers, quiet=args.quiet)
        if dropped:
            sys.exit(EXIT_DROPPED_FRAMES)
    else:
        from rsforge.common.discovery import (
            discover_frames, filter_frame_range,
        )
        from rsforge.thermal.core import (
            HAS_OPENEXR, ThermalConfig, load_exr_temperature,
            compute_frame_stats,
        )
        from rsforge.thermal.console import (
            print_config, print_stats_table,
        )

        if not HAS_OPENEXR:
            print("OpenEXR required for thermal analysis "
                  "(raw/ contains EXR files).")
            print("  Install: pip install openexr")
            return

        if (args.sensor_dir / "sensor_config.json").exists():
            config = ThermalConfig.from_json(args.sensor_dir)
            print_config(config)

        raw_dir = args.sensor_dir / "raw"
        if not raw_dir.is_dir():
            print("No thermal data found. "
                  "Expected raw/ subfolder with EXR files.")
            return

        frame_nums = filter_frame_range(
            discover_frames(args.sensor_dir, "raw", ("exr",)),
            args.start_frame, args.end_frame)

        print("Source: raw/ (EXR)")
        print(f"Frames: {len(frame_nums)}")
        print()

        from rsforge.common.frame_drops import (
            DropLedger, EXIT_DROPPED_FRAMES, STAGE_READ)

        all_stats = []
        dropped = DropLedger()
        for n in frame_nums:
            path = raw_dir / f"{n:06d}.exr"
            temp = load_exr_temperature(path)
            if temp is None:
                dropped.record(n, path, STAGE_READ)
                continue
            all_stats.append(compute_frame_stats(temp, n))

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
