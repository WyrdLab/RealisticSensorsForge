"""Console display for thermal analysis."""
import numpy as np

from rsforge.thermal.core import ThermalConfig


def print_config(config: ThermalConfig):
    """Print the thermal configuration.

    Ambient, sky, sky view factor, solar gain and NETD; the display range;
    the class count; and each per-actor stencil allocation. Then a blank
    line.

    Parameters
    ----------
    config : ThermalConfig
        The sensor configuration.
    """
    print(f"Config: ambient={config.ambient_temperature_c}\u00b0C, "
          f"sky={config.sky_temperature_c}\u00b0C, "
          f"sky_view={config.sky_view_factor}, "
          f"solar_gain={config.solar_gain_c}\u00b0C, "
          f"NETD={config.netd_c}\u00b0C")
    print(f"Display range: [{config.min_display_temp_c}, "
          f"{config.max_display_temp_c}]\u00b0C")
    if config.class_list:
        print(f"Classes: {len(config.class_list)}")
    if config.stencil_allocations:
        print(f"Per-actor stencil allocations: "
              f"{len(config.stencil_allocations)}")
        for alloc in config.stencil_allocations:
            print(f"  ID {alloc['allocated_stencil_id']} <- "
                  f"{alloc.get('original_class', '?')} "
                  f"(actor: {alloc.get('actor_name', '?')})")
    print()


def print_stats_table(all_stats: list):
    """Print the thermal summary table.

    Min / mean / max over the non-empty frames of each frame's min, max and
    mean temperature (°C), and the first non-empty frame's non-NaN pixel
    count, labelled Resolution. Empty frames (every pixel NaN) are counted
    on a line of their own; when every frame is empty that line is all.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.thermal.core.FrameStats`, at least one.

    Returns
    -------
    None
        Nothing; the table is printed.
    """
    measured = [s for s in all_stats if not s.empty]
    n_empty = len(all_stats) - len(measured)
    if not measured:
        print(f"No temperatures: every frame is empty "
              f"({n_empty} all-NaN, no hit).")
        return

    mins = [s.min_temp for s in measured]
    maxs = [s.max_temp for s in measured]
    means = [s.mean_temp for s in measured]

    print(f"{'Metric':<25} {'Min':>10} {'Mean':>10} {'Max':>10}")
    print("-" * 57)
    print(f"{'Min temp (°C)':<25} {min(mins):>10.2f} "
          f"{np.mean(mins):>10.2f} {max(mins):>10.2f}")
    print(f"{'Max temp (°C)':<25} {min(maxs):>10.2f} "
          f"{np.mean(maxs):>10.2f} {max(maxs):>10.2f}")
    print(f"{'Mean temp (°C)':<25} {min(means):>10.2f} "
          f"{np.mean(means):>10.2f} {max(means):>10.2f}")
    print(f"{'Resolution':<25} {measured[0].pixel_count:>10} pixels")
    if n_empty:
        print(f"{n_empty} of {len(all_stats)} frames empty (all NaN, no hit); "
              f"not in the table.")


def print_pipeline_summary(n_frames: int, elapsed: float, out_dir: str):
    """Print the pipeline completion summary.

    Parameters
    ----------
    n_frames : int
        Frames analysed.
    elapsed : float
        Wall time, in seconds.
    out_dir : str
        The output directory; its files are counted.
    """
    import os
    fps = n_frames / max(elapsed, 0.001)

    file_count = sum(len(files) for _, _, files in os.walk(out_dir))
    print(f"\n{'='*60}")
    print("  THERMAL ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"  Frames:        {n_frames}")
    print(f"  Speed:         {fps:.1f} fps")
    print(f"\n  Output:        {out_dir}")
    print(f"  Files:         {file_count}")
    print(f"  Time:          {elapsed:.1f}s")
    print(f"{'='*60}")
