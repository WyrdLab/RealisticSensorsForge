"""CLI entry point and pipeline for IMU analysis.

imu is a VP4 time-series lane (doctrine §3): one `imu_data.csv` stream, no
per-frame images and no `_frame_manifest.json`. Its timestamp index IS the
capture-input `imu_data.csv` (`capture_start_ns,capture_end_ns` columns, RS
ADR-0034), which fusion reads directly (doctrine §6.1 clarification 2026-06-15
+ §6.3 category 2). No manifest
is fabricated for this lane; `_summary.json` additionally carries the timestamp
range so the output is self-describing.
"""
import argparse
import json
import sys
import time
from pathlib import Path


def run_pipeline(sensor_dir: str, output_dir: str, args: argparse.Namespace):
    """Run the IMU image pipeline.

    Writes six plots under ``sequence/`` (the frequency spectrum is skipped,
    and the skip logged, with fewer than 16 samples or no positive sample
    rate), ``_summary.png`` and ``_summary.json``, then prints the completion
    summary. When no IMU data is found, prints a message and writes no
    files; ``output_dir`` has already been created by then.

    Parameters
    ----------
    sensor_dir : str
        The IMU sensor folder.
    output_dir : str
        Where the outputs go; created if absent.
    args : argparse.Namespace
        The parsed CLI arguments; ``light``, ``dpi`` and ``quiet`` are read.

    Returns
    -------
    None
        Nothing; the outputs are files.

    Raises
    ------
    CaptureTimeError
        If ``imu_data.csv`` exists but its time columns cannot be read.
    """  # noqa: DOC502 -- CaptureTimeError propagates from load_imu_data
    import matplotlib
    matplotlib.use('Agg')

    from rsforge.imu.core import (
        load_imu_data, compute_derived, compute_stats,
    )
    from rsforge.imu.renderers import (
        render_accel_timeseries, render_gyro_timeseries,
        render_magnitude_timeseries, render_frequency_spectrum,
        render_jerk, render_trajectory_2d,
        render_summary_composite,
    )
    from rsforge.imu.console import print_pipeline_summary

    dark = not args.light
    dpi = args.dpi
    quiet = getattr(args, 'quiet', False)

    def log(msg: str):
        if not quiet:
            print(msg)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # imu#5: sensor_config.json was loaded here and only logged — nothing in the
    # lane consumed it. Dropped. (Whether imu *should* consume config, e.g.
    # expected gravity magnitude, is a parked owner question, not conformance.)

    t0 = time.perf_counter()

    data, source = load_imu_data(sensor_dir)
    if data is None:
        print("No IMU data found (tried imu_data.csv and metadata/*.json).")
        return

    log(f"Loaded {len(data['capture_end_ns'])} samples from {source}")

    derived = compute_derived(data)
    stats = compute_stats(data, derived)

    # Time-series plots in sequence/ subfolder
    seq_dir = output / "sequence"
    seq_dir.mkdir(parents=True, exist_ok=True)

    log("Generating plots...")
    render_accel_timeseries(derived, seq_dir / "accel_timeseries.png", dark, dpi)
    render_gyro_timeseries(derived, seq_dir / "gyro_timeseries.png", dark, dpi)
    render_magnitude_timeseries(derived, seq_dir / "magnitude.png", dark, dpi)
    if not render_frequency_spectrum(derived, seq_dir / "frequency_spectrum.png", dark, dpi):
        # imu#8: previously skipped silently. n<16 or sample_rate<=0 → no FFT.
        log(f"Skipped frequency spectrum: need >=16 samples and a positive "
            f"sample rate (have {derived['n_samples']} samples, "
            f"{derived['sample_rate']:.1f} Hz).")
    render_jerk(derived, seq_dir / "jerk.png", dark, dpi)
    render_trajectory_2d(derived, seq_dir / "trajectory_2d.png", dark, dpi)

    # Top-level summary
    log("Generating summary...")
    render_summary_composite(derived, stats, output / "_summary.png", dark, dpi)

    with open(output / "_summary.json", 'w') as f:
        json.dump(stats, f, indent=2)

    total_time = time.perf_counter() - t0
    print_pipeline_summary(stats, output_dir, total_time)


def main():
    """Run the IMU lane from the command line.

    With ``-o`` it runs :func:`run_pipeline`; without, it prints the console
    summary. ``-w`` above 1 and ``--start-frame`` / ``--end-frame`` are usage
    errors (the lane is sequential and has no frame index). Exits 1 when
    ``imu_data.csv``'s time columns cannot be read.

    Returns
    -------
    None
        Nothing; the outcome is the output and the exit status.
    """
    parser = argparse.ArgumentParser(
        description="IMU analysis — console stats and image pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # Console analysis
  uv run imu-analysis sensor_output/

  # Image pipeline
  uv run imu-analysis sensor_output/ -o analysis/
  uv run imu-analysis sensor_output/ -o analysis/ --light --dpi 200
""")
    parser.add_argument("sensor_dir", help="Path to sensor output directory")
    parser.add_argument("--output", "-o", default=None,
                        help="Output directory (triggers image generation)")
    parser.add_argument("--start-frame", type=int, default=None,
                        help="(rejected) imu has no frame index — see --help")
    parser.add_argument("--end-frame", type=int, default=None,
                        help="(rejected) imu has no frame index — see --help")
    parser.add_argument("--workers", "-w", type=int, default=None,
                        help="Worker count (imu is sequential; -w>1 is rejected)")
    parser.add_argument("--light", action="store_true", help="Light theme")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--quiet", "-q", action="store_true")
    args = parser.parse_args()

    # imu#4: the lane is sequential. Per doctrine §2, a sequential lane must
    # reject -w>1 loudly rather than accept-and-ignore. -w 0/1/unset are fine
    # (run-all passes the global -w; those values are honored as "sequential").
    if args.workers is not None and args.workers > 1:
        parser.error(
            f"--workers {args.workers}: imu analysis is sequential and cannot "
            f"use multiple workers. Use -w 1 (or omit it).")

    # imu#3: --start-frame/--end-frame previously filtered on a `frame` key that
    # no loader ever set, so they were silent no-ops on every input. imu reads a
    # single timestamped CSV (no per-frame index — VP4), so a frame-number range
    # has no clean meaning here. Per doctrine §2 (no accept-and-ignore), reject
    # loudly rather than pretend to filter. (Time-window filtering by
    # capture time is a possible future feature, not conformance — owner Q1.)
    if args.start_frame is not None or args.end_frame is not None:
        parser.error(
            "--start-frame/--end-frame are not supported for imu: it is a "
            "time-series sensor with no per-frame index (one imu_data.csv "
            "keyed by capture time, not frame number).")

    from rsforge.common.capture_reader import CaptureTimeError
    try:
        if args.output:
            run_pipeline(args.sensor_dir, args.output, args)
        else:
            from rsforge.imu.core import load_imu_data, compute_derived, compute_stats
            from rsforge.imu.console import print_summary

            data, source = load_imu_data(args.sensor_dir)
            if data is None:
                print("No IMU data found (tried imu_data.csv and metadata/*.json).")
                return

            derived = compute_derived(data)
            stats = compute_stats(data, derived)
            print_summary(stats, derived, source)
    except CaptureTimeError as err:
        # imu_data.csv IS the lane's one input: unusable time columns are a
        # named failure, not a quiet fall-through to per-frame metadata.
        print(f"error: {err}", file=sys.stderr)
        sys.exit(1)
