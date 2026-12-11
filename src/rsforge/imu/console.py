# imu/console.py
"""Console display for IMU analysis."""


def print_summary(stats: dict, derived: dict, source: str):
    """Print the console-mode IMU summary.

    Sample rate, duration and gravity estimate; per-axis accelerometer
    (m/s²) and gyroscope (rad/s) statistics; dynamic acceleration, jerk,
    dead-reckoning displacement; and up to 10 motion events.

    Parameters
    ----------
    stats : dict
        As returned by :func:`~rsforge.imu.core.compute_stats`.
    derived : dict
        As returned by :func:`~rsforge.imu.core.compute_derived` (unused).
    source : str
        Where the data came from, as :func:`~rsforge.imu.core.load_imu_data`
        names it.
    """
    print(f"\n{'='*60}")
    print(f"IMU Analysis: {stats['n_samples']} samples from {source}")
    print(f"{'='*60}")

    print(f"  Sample rate:    {stats['sample_rate_hz']:.1f} Hz")
    print(f"  Duration:       {stats['duration_s']:.3f} s")
    grav = stats['gravity_estimate']
    print(f"  Gravity est:    ({grav[0]:.3f}, {grav[1]:.3f}, {grav[2]:.3f}) "
          f"= {stats['gravity_magnitude']:.4f} m/s²")

    print("\n--- Accelerometer (m/s²) ---")
    print(f"  {'Axis':>4}  {'Mean':>10}  {'Std':>10}  {'Min':>10}  {'Max':>10}")
    print(f"  {'-'*46}")
    for axis in ["x", "y", "z"]:
        print(f"  {axis:>4}  {stats[f'accel_{axis}_mean']:>10.4f}  "
              f"{stats[f'accel_{axis}_std']:>10.4f}  "
              f"{stats[f'accel_{axis}_min']:>10.4f}  "
              f"{stats[f'accel_{axis}_max']:>10.4f}")
    print(f"  {'|a|':>4}  {stats['accel_mag_mean']:>10.4f}")

    print("\n--- Gyroscope (rad/s) ---")
    print(f"  {'Axis':>4}  {'Mean':>10}  {'Std':>10}  {'Min':>10}  {'Max':>10}")
    print(f"  {'-'*46}")
    for axis in ["x", "y", "z"]:
        print(f"  {axis:>4}  {stats[f'gyro_{axis}_mean']:>10.6f}  "
              f"{stats[f'gyro_{axis}_std']:>10.6f}  "
              f"{stats[f'gyro_{axis}_min']:>10.6f}  "
              f"{stats[f'gyro_{axis}_max']:>10.6f}")
    print(f"  {'|ω|':>4}  {stats['gyro_mag_mean']:>10.6f}")

    print("\n--- Dynamic Acceleration (gravity removed) ---")
    print(f"  Mean magnitude: {stats['dynamic_mag_mean']:.4f} m/s²")
    print(f"  Max magnitude:  {stats['dynamic_mag_max']:.4f} m/s²")

    print("\n--- Jerk (smoothness) ---")
    print(f"  Mean magnitude: {stats['jerk_mag_mean']:.4f} m/s³")
    print(f"  Max magnitude:  {stats['jerk_mag_max']:.4f} m/s³")

    print("\n--- Dead Reckoning ---")
    print(f"  Total displacement: {stats['dead_reckoning_displacement_m']:.4f} m")
    print("  (drift expected — useful for motion pattern, not navigation)")

    # Motion events (computed in core.compute_stats and persisted to
    # _summary.json — imu#7; console just prints what stats carries).
    events = stats.get("motion_events", [])
    if events:
        threshold = stats["motion_event_threshold"]
        print(f"\n--- Motion Events (dynamic > {threshold:.3f} m/s²) ---")
        for ev in events[:10]:
            print(f"  t={ev['t_start_s']:.3f}-{ev['t_end_s']:.3f}s  "
                  f"peak={ev['peak_mag']:.3f} m/s² at t={ev['t_peak_s']:.3f}s")
        if len(events) > 10:
            print(f"  ... +{len(events) - 10} more events")

    print(f"\n{'='*60}")


def print_pipeline_summary(stats: dict, output_dir: str, elapsed_s: float):
    """Print the pipeline completion summary.

    Parameters
    ----------
    stats : dict
        As returned by :func:`~rsforge.imu.core.compute_stats`.
    output_dir : str
        The pipeline's output directory; its files are counted.
    elapsed_s : float
        Wall time of the run, in seconds.
    """
    import os

    print(f"\n{'='*60}")
    print("  IMU ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"  Samples:       {stats['n_samples']}")
    print(f"  Sample rate:   {stats['sample_rate_hz']:.1f} Hz")
    print(f"  Duration:      {stats['duration_s']:.3f} s")
    print(f"  Gravity mag:   {stats['gravity_magnitude']:.4f} m/s²")
    print(f"  Dyn accel avg: {stats['dynamic_mag_mean']:.4f} m/s²")
    print(f"  Jerk avg:      {stats['jerk_mag_mean']:.4f} m/s³")
    print(f"  DR displace:   {stats['dead_reckoning_displacement_m']:.4f} m")

    file_count = sum(len(files) for _, _, files in os.walk(output_dir))
    print(f"\n  Output:        {output_dir}")
    print(f"  Files:         {file_count}")
    print(f"  Time:          {elapsed_s:.1f}s")
    print(f"{'='*60}")
