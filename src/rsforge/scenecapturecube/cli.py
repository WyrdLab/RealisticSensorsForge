"""CLI entry point for scenecapturecube analysis."""
import argparse
import sys
from pathlib import Path


def main():
    """Run the cube lane from the command line.

    With ``-o`` it runs :func:`~rsforge.scenecapturecube.pipeline.run_pipeline`;
    without, it prints the config and a statistics table of the frames all
    six faces have (console mode). Exits 1 when ``sensor_dir`` is not a
    directory and ``EXIT_DROPPED_FRAMES`` when any frame was dropped.

    Returns
    -------
    None
        Nothing; the outcome is the output and the exit status.
    """
    parser = argparse.ArgumentParser(
        description="Analyze RealisticSensors cubemap capture output data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  uv run scenecapturecube-analysis /path/to/SceneCaptureCubeSensor
  uv run scenecapturecube-analysis /path/to/Sensor -o results/ --equirect-width 2048
""")
    parser.add_argument("sensor_dir", type=Path,
                        help="Path to cubemap sensor export directory")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output directory (default: console mode)")
    parser.add_argument("--equirect-width", type=int, default=None,
                        help="Equirectangular output width (default: 4x face size)")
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
        print(f"SceneCaptureCube Analysis -- {args.sensor_dir.name}")
        print("=" * 60)

    if args.output:
        from .pipeline import run_pipeline
        from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES
        dropped = run_pipeline(args.sensor_dir, args.output,
                               start_frame=args.start_frame,
                               end_frame=args.end_frame,
                               equirect_width=args.equirect_width,
                               dpi=args.dpi, light=args.light,
                               workers=args.workers, quiet=args.quiet)
        if dropped:
            sys.exit(EXIT_DROPPED_FRAMES)
    else:
        from rsforge.common import load_sensor_config
        from rsforge.common.discovery import filter_frame_range
        from .core import (
            discover_face_dirs, list_frames_from_face, stats_item, FACE_NAMES,
        )
        from .console import print_config, print_stats_table

        # Console mode keeps the config printout (pipeline mode reads only the
        # faces' rotations from it, for the panorama).
        cfg_path = args.sensor_dir / "sensor_config.json"
        config = (load_sensor_config(str(args.sensor_dir))
                  if cfg_path.exists() else None)
        if config:
            print_config(config)

        face_dirs = discover_face_dirs(args.sensor_dir)
        missing = [f for f in FACE_NAMES if f not in face_dirs]
        if missing:
            print(f"Missing face directories: {', '.join(missing)}")
            return

        # Cross-face intersection (intentional VP, see pipeline.py).
        face_frames = {}
        for name in FACE_NAMES:
            face_frames[name] = set(list_frames_from_face(face_dirs[name]))
        common = sorted(set.intersection(*face_frames.values()))
        common = filter_frame_range(common, args.start_frame, args.end_frame)

        print(f"Faces: {len(face_dirs)}")
        print(f"Frames: {len(common)}")
        print()

        from rsforge.common.frame_drops import (
            DropLedger, EXIT_DROPPED_FRAMES, STAGE_READ)

        all_stats = []
        failures = []
        # The same per-item guard the pipeline's worker runs (ADR 0007), so the
        # console path and the parallel path cannot disagree about what a face
        # that will not decode does.
        for fn in common:
            item = stats_item(face_dirs, fn)
            if item.get("success", True):
                all_stats.append(item["stats"])
            else:
                failures.append(item)

        dropped = DropLedger()
        dropped.record_item_failures(failures, STAGE_READ)

        if not all_stats:
            print("No frames processed.")
            dropped.report(len(common))
            if dropped:
                sys.exit(EXIT_DROPPED_FRAMES)
            return
        print_stats_table(all_stats)
        dropped.report(len(common),
                       consequence="Absent from the table above.")
        if dropped:
            sys.exit(EXIT_DROPPED_FRAMES)
