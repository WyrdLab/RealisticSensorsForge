"""Console display for scenecapture analysis."""
import numpy as np


def print_config(config: dict):
    """Print scene capture sensor configuration.

    Prints the ``resolution`` block (``{width, height}``, capture-input
    contract §4a) and the ``capture_source`` when present; then a blank line.

    Parameters
    ----------
    config : dict
        The parsed ``sensor_config.json``.
    """
    res = config.get("resolution") or {}
    if res.get("width") and res.get("height"):
        print(f"Resolution: {res['width']}x{res['height']}")
    cap_src = config.get("capture_source")
    if cap_src:
        print(f"Capture source: {cap_src}")
    print()


def print_stats_table(all_stats: list):
    """Print the RGB image quality summary table.

    Min / mean / max of brightness, sharpness and the channel means, and the
    first frame's pixel count.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.scenecapture.core.FrameStats`, at least one.
    """
    brights = [s.mean_brightness for s in all_stats]
    sharps = [s.sharpness for s in all_stats]
    mr = [s.mean_r for s in all_stats]
    mg = [s.mean_g for s in all_stats]
    mb = [s.mean_b for s in all_stats]

    print(f"{'Metric':<25} {'Min':>12} {'Mean':>12} {'Max':>12}")
    print("-" * 63)
    print(f"{'Brightness':<25} {min(brights):>12.1f} "
          f"{np.mean(brights):>12.1f} {max(brights):>12.1f}")
    print(f"{'Sharpness (Lap var)':<25} {min(sharps):>12.1f} "
          f"{np.mean(sharps):>12.1f} {max(sharps):>12.1f}")
    print(f"{'Mean R':<25} {min(mr):>12.1f} "
          f"{np.mean(mr):>12.1f} {max(mr):>12.1f}")
    print(f"{'Mean G':<25} {min(mg):>12.1f} "
          f"{np.mean(mg):>12.1f} {max(mg):>12.1f}")
    print(f"{'Mean B':<25} {min(mb):>12.1f} "
          f"{np.mean(mb):>12.1f} {max(mb):>12.1f}")
    print(f"{'Resolution':<25} {all_stats[0].pixel_count:>12} pixels")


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
    print("  SCENECAPTURE ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"  Frames:        {n_frames}")
    print(f"  Speed:         {fps:.1f} fps")
    print(f"\n  Output:        {out_dir}")
    print(f"  Files:         {file_count}")
    print(f"  Time:          {elapsed:.1f}s")
    print(f"{'='*60}")
