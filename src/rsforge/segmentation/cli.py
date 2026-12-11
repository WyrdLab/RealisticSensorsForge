"""CLI entry point for segmentation analysis."""
import argparse
import sys

from rsforge.common import load_sensor_config, filter_frame_range
from rsforge.segmentation.core.data import load_instance_map, discover_frames
from rsforge.segmentation.core.colors import resolve_class_names
from rsforge.segmentation.core.analysis import (
    analyze_frame_semantic, analyze_frame_instance, collect_sequence_data,
)
from rsforge.segmentation.console import (
    print_semantic_summary, print_instance_summary,
    pixel_probe, print_sequence_summary,
)
from rsforge.segmentation.pipeline import SELECTABLE_OUTPUTS, run_pipeline


def parse_pixels(pixel_strs: list[str]) -> list[tuple[int, int]]:
    """Parse ``--pixels`` values of the form ``row,col``.

    Parameters
    ----------
    pixel_strs : list[str]
        The values.

    Returns
    -------
    list[tuple[int, int]]
        ``(row, col)`` per value with exactly one comma; others are skipped.

    Raises
    ------
    ValueError
        If a part of a two-part value is not an integer.
    """  # noqa: DOC502 -- raised by int()
    pixels = []
    for s in pixel_strs:
        parts = s.split(",")
        if len(parts) == 2:
            pixels.append((int(parts[0]), int(parts[1])))
    return pixels


def parse_only(value: str) -> tuple[str, ...]:
    """Parse ``--only``: a comma-separated subset of the selectable outputs.

    Parameters
    ----------
    value : str
        The flag's value, e.g. ``frames/class,frames/instance``.

    Returns
    -------
    tuple[str, ...]
        The named outputs, in :data:`~rsforge.segmentation.pipeline.SELECTABLE_OUTPUTS`
        order, each once.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value names no output or names one that is not selectable; the
        message lists the valid names. A selection is explicit intent, so a
        typo fails rather than rendering a different set.
    """
    names = [n.strip() for n in value.split(",") if n.strip()]
    if not names:
        raise argparse.ArgumentTypeError(
            f"names no output; choose from {', '.join(SELECTABLE_OUTPUTS)}")
    unknown = [n for n in names if n not in SELECTABLE_OUTPUTS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown output(s) {', '.join(unknown)}; choose from "
            f"{', '.join(SELECTABLE_OUTPUTS)}")
    return tuple(n for n in SELECTABLE_OUTPUTS if n in names)


def main():
    """Run the segmentation lane from the command line.

    With ``-o`` it runs :func:`~rsforge.segmentation.pipeline.run_pipeline`
    and exits ``EXIT_DROPPED_FRAMES`` when any frame was dropped; with
    ``--frame`` it prints that frame's class and instance tables (and probes
    ``--pixels``); otherwise it prints the sequence summary.

    Returns
    -------
    None
        Nothing; the outcome is the output and the exit status.
    """
    parser = argparse.ArgumentParser(
        description="Segmentation analysis — console stats and image pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # Console analysis
  uv run segmentation-analysis sensor_output/
  uv run segmentation-analysis sensor_output/ --frame 83
  uv run segmentation-analysis sensor_output/ --frame 83 --pixels 304,105

  # Full image pipeline
  uv run segmentation-analysis sensor_output/ -o analysis/
  uv run segmentation-analysis sensor_output/ -o analysis/ --sample-frames 8
  uv run segmentation-analysis sensor_output/ -o analysis/ --only frames/class,frames/instance
""")
    parser.add_argument("sensor_dir", help="Path to sensor output directory")
    parser.add_argument("--output", "-o", default=None,
                        help="Output directory (triggers image generation)")
    parser.add_argument("--frame", type=int, default=None,
                        help="Analyze single frame (console mode)")
    parser.add_argument("--pixels", nargs="*", default=None,
                        help="Pixel coords to probe: row,col row,col ...")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Limit sequence analysis to N frames (0=all)")
    parser.add_argument("--start-frame", type=int, default=None,
                        help="First frame number to process")
    parser.add_argument("--end-frame", type=int, default=None,
                        help="Last frame number to process")
    parser.add_argument("--sample-frames", type=int, default=None,
                        help="Limit per-frame overlays to N evenly-spaced samples (default: all)")
    parser.add_argument("--workers", "-w", type=int, default=None,
                        help="Number of parallel workers (default: half the CPUs "
                             "this process may use, capped by the number of frames)")
    parser.add_argument("--light", action="store_true",
                        help="Light theme (default: dark)")
    parser.add_argument("--dpi", type=int, default=150,
                        help="Output DPI (default: 150)")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Suppress progress output (results summary still printed)")
    parser.add_argument("--semantic-dir", default="raw",
                        help="Semantic subfolder name (default: raw)")
    parser.add_argument("--instance-dir", default="raw_instance",
                        help="Instance subfolder name (default: raw_instance)")
    parser.add_argument("--color-dir", default="raw_colorized",
                        help="Colorized subfolder name (default: raw_colorized)")
    parser.add_argument("--instance-outputs", action="store_true",
                        help="Render the per-instance mask and crop stage (two "
                             "PNGs per instance x visible frame — the lane's "
                             "dominant cost in time and memory; nothing else in "
                             "the lane reads its output). Off by default; "
                             "`run-all --outputs full` passes it.")
    parser.add_argument("--only", type=parse_only, default=None,
                        metavar="NAMES",
                        help="Render only these outputs (comma-separated), "
                             "each named by its path under -o: "
                             f"{', '.join(SELECTABLE_OUTPUTS)}. Default: all "
                             "of them. _summary.json is always written (it "
                             "carries the counts and the dropped frames), and "
                             "the per-instance stage stays under "
                             "--instance-outputs alone.")
    args = parser.parse_args()

    if args.output:
        # Image pipeline mode
        from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES
        dropped = run_pipeline(args.sensor_dir, args.output, args)
        if dropped:
            sys.exit(EXIT_DROPPED_FRAMES)
    elif args.frame is not None:
        # Single frame console mode
        instance_map = load_instance_map(args.sensor_dir)
        sensor_config = load_sensor_config(args.sensor_dir)
        class_names = resolve_class_names(instance_map, sensor_config)

        if instance_map:
            print(f"Loaded instance_map.json: {len(instance_map)} instances")
        if sensor_config:
            print("Loaded sensor_config.json")

        sem = analyze_frame_semantic(args.sensor_dir, args.frame, class_names,
                                     args.semantic_dir)
        ins = analyze_frame_instance(args.sensor_dir, args.frame, instance_map,
                                     args.instance_dir)
        print_semantic_summary(sem)
        print_instance_summary(ins)

        if args.pixels:
            pixel_probe(args.sensor_dir, args.frame, parse_pixels(args.pixels),
                        instance_map, args.semantic_dir, args.instance_dir)
    else:
        # Sequence console mode
        instance_map = load_instance_map(args.sensor_dir)
        sensor_config = load_sensor_config(args.sensor_dir)
        class_names = resolve_class_names(instance_map, sensor_config)

        if instance_map:
            print(f"Loaded instance_map.json: {len(instance_map)} instances")
        if sensor_config:
            print("Loaded sensor_config.json")

        frames = discover_frames(args.sensor_dir, args.semantic_dir, args.instance_dir)
        if not frames:
            print("No frames found.")
            return

        frames = filter_frame_range(frames, args.start_frame, args.end_frame,
                                    args.max_frames)

        print(f"\nSensor dir: {args.sensor_dir}")

        data = collect_sequence_data(args.sensor_dir, instance_map, class_names,
                                     frames, args.semantic_dir, args.instance_dir)
        print_sequence_summary(data, instance_map)
