"""Console display for depth analysis."""
import numpy as np


def print_config(config: dict):
    """Print depth sensor configuration.

    Prints the ``depth_config`` range (cm) and scale mode, and the
    ``resolution`` block (``{width, height}``, capture-input contract §4a),
    when present; then a blank line.

    Parameters
    ----------
    config : dict
        The parsed ``sensor_config.json``.
    """
    dc = config.get("depth_config", {})
    if dc:
        print(f"Depth range: [{dc.get('min_depth', '?')}, "
              f"{dc.get('max_depth', '?')}] cm")
        print(f"Scale mode: {dc.get('scale_mode', '?')}")
    res = config.get("resolution") or {}
    if res.get("width") and res.get("height"):
        print(f"Resolution: {res['width']}x{res['height']}")
    print()


def print_stats_table(all_stats: list):
    """Print the depth summary table.

    Min / mean / max over the non-empty frames of each frame's min, max and
    mean depth (cm); coverage over every frame; and the first frame's pixel
    count. Empty frames (no valid pixel: all sky) are counted on a line of
    their own; when every frame is empty that line is all.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.depth.core.FrameStats`, at least one.

    Returns
    -------
    None
        Nothing; the table is printed.
    """
    measured = [s for s in all_stats if not s.empty]
    n_empty = len(all_stats) - len(measured)
    if not measured:
        print(f"No depths: every frame has no valid pixel "
              f"({n_empty} all sky / no hit).")
        return

    mins = [s.min_depth for s in measured]
    maxs = [s.max_depth for s in measured]
    means = [s.mean_depth for s in measured]
    covs = [s.coverage for s in all_stats]

    print(f"{'Metric':<25} {'Min':>12} {'Mean':>12} {'Max':>12}")
    print("-" * 63)
    print(f"{'Min depth (cm)':<25} {min(mins):>12.1f} "
          f"{np.mean(mins):>12.1f} {max(mins):>12.1f}")
    print(f"{'Max depth (cm)':<25} {min(maxs):>12.1f} "
          f"{np.mean(maxs):>12.1f} {max(maxs):>12.1f}")
    print(f"{'Mean depth (cm)':<25} {min(means):>12.1f} "
          f"{np.mean(means):>12.1f} {max(means):>12.1f}")
    print(f"{'Coverage':<25} {min(covs):>12.1%} "
          f"{np.mean(covs):>12.1%} {max(covs):>12.1%}")
    print(f"{'Resolution':<25} {all_stats[0].total_pixels:>12} pixels")
    if n_empty:
        print(f"{n_empty} of {len(all_stats)} frames empty (no valid pixel: "
              f"all sky); not in the depth rows.")


def print_pipeline_summary(n_frames: int, elapsed: float, out_dir: str):
    """Print the pipeline completion summary.

    Parameters
    ----------
    n_frames : int
        Frames analyzed.
    elapsed : float
        Wall time, seconds.
    out_dir : str
        The output directory; its files are counted.
    """
    import os
    fps = n_frames / max(elapsed, 0.001)
    file_count = sum(len(files) for _, _, files in os.walk(out_dir))
    print(f"\n{'='*60}")
    print("  DEPTH ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"  Frames:        {n_frames}")
    print(f"  Speed:         {fps:.1f} fps")
    print(f"\n  Output:        {out_dir}")
    print(f"  Files:         {file_count}")
    print(f"  Time:          {elapsed:.1f}s")
    print(f"{'='*60}")
