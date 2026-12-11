# flow/console.py
"""Console display for flow analysis."""
import numpy as np


def print_frame_summary(result: dict):
    """Print one frame's flow statistics (px).

    Parameters
    ----------
    result : dict
        As returned by :func:`~rsforge.flow.core.analyze_frame`; a falsy one
        prints "(no flow data)".

    Returns
    -------
    None
        Nothing; the output is printed.
    """
    if not result:
        print("  (no flow data)")
        return
    f = result
    print(f"\n=== Optical Flow: Frame {f['frame']} ({f['image_size'][0]}x{f['image_size'][1]}) ===")
    print(f"  Mean magnitude:   {f['mean_magnitude']:>8.3f} px")
    print(f"  Max magnitude:    {f['max_magnitude']:>8.3f} px")
    print(f"  Median magnitude: {f['median_magnitude']:>8.3f} px")
    print(f"  Std magnitude:    {f['std_magnitude']:>8.3f} px")
    print(f"  P95 magnitude:    {f['p95_magnitude']:>8.3f} px")
    print(f"  P99 magnitude:    {f['p99_magnitude']:>8.3f} px")
    print(f"  Mean flow (dx):   {f['mean_dx']:>+8.3f} px")
    print(f"  Mean flow (dy):   {f['mean_dy']:>+8.3f} px")
    print(f"  Zero-flow pixels: {f['zero_fraction']:>8.1%}")


def print_sequence_summary(data: dict):
    """Print the sequence's flow statistics.

    Resolution, format and time range; mean / min / max / std over frames of
    the per-frame mean, max and P95 magnitude (px) and the zero fraction;
    the average mean dx / dy; the frame-to-frame change; and up to 10
    high-motion frames (max magnitude above mean + 2 std of the per-frame
    MEAN magnitudes).

    Parameters
    ----------
    data : dict
        The sequence result of
        :func:`~rsforge.flow.core.collect_sequence_data`.

    Returns
    -------
    None
        Nothing; the output is printed.
    """
    stats = data["frame_stats"]
    if not stats:
        print("  (no flow data)")
        return

    timestamps = data["timestamps"]
    image_size = data["image_size"]

    print(f"\n{'='*60}")
    print(f"Optical Flow Sequence: {len(stats)} frames analyzed")
    print(f"{'='*60}")

    if image_size:
        print(f"  Resolution:    {image_size[0]} x {image_size[1]}")
    print(f"  Format:        {data['flow_format'] or 'unknown'}")
    if timestamps:
        t_vals = list(timestamps.values())
        print(f"  Time range:    {min(t_vals):.3f} - {max(t_vals):.3f} s")

    mean_mags = [s["mean_magnitude"] for s in stats]
    max_mags = [s["max_magnitude"] for s in stats]
    p95_mags = [s["p95_magnitude"] for s in stats]
    zero_fracs = [s["zero_fraction"] for s in stats]
    mean_dxs = [s["mean_dx"] for s in stats]
    mean_dys = [s["mean_dy"] for s in stats]

    print("\n--- Magnitude Statistics ---")
    print(f"  {'Metric':>20}  {'Mean':>8}  {'Min':>8}  {'Max':>8}  {'Std':>8}")
    print(f"  {'-'*52}")
    print(f"  {'Mean mag (px)':>20}  {np.mean(mean_mags):>8.3f}  "
          f"{np.min(mean_mags):>8.3f}  {np.max(mean_mags):>8.3f}  {np.std(mean_mags):>8.3f}")
    print(f"  {'Max mag (px)':>20}  {np.mean(max_mags):>8.3f}  "
          f"{np.min(max_mags):>8.3f}  {np.max(max_mags):>8.3f}  {np.std(max_mags):>8.3f}")
    print(f"  {'P95 mag (px)':>20}  {np.mean(p95_mags):>8.3f}  "
          f"{np.min(p95_mags):>8.3f}  {np.max(p95_mags):>8.3f}  {np.std(p95_mags):>8.3f}")
    print(f"  {'Zero fraction':>20}  {np.mean(zero_fracs):>8.3f}  "
          f"{np.min(zero_fracs):>8.3f}  {np.max(zero_fracs):>8.3f}  {np.std(zero_fracs):>8.3f}")

    print("\n--- Mean Flow Direction ---")
    print(f"  Avg dx: {np.mean(mean_dxs):>+.3f} px  (>0 = rightward)")
    print(f"  Avg dy: {np.mean(mean_dys):>+.3f} px  (>0 = downward)")

    # Temporal consistency
    diffs = data.get("temporal_diffs", [])
    if diffs:
        changes = [d["magnitude_change"] for d in diffs]
        print("\n--- Temporal Consistency ---")
        print(f"  Mean Δ/frame:  {np.mean(changes):.4f} px")
        print(f"  Max Δ/frame:   {np.max(changes):.4f} px")

    # High-motion frames
    mag_threshold = np.mean(mean_mags) + 2 * np.std(mean_mags)
    high_motion = [(s["frame"], s["max_magnitude"]) for s in stats
                   if s["max_magnitude"] > mag_threshold]
    if high_motion:
        print(f"\n--- High-Motion Frames (max > {mag_threshold:.1f} px) ---")
        for frame, mag in sorted(high_motion, key=lambda x: -x[1])[:10]:
            print(f"  Frame {frame:>6}: {mag:.1f} px")

    print(f"\n{'='*60}")


def print_pipeline_summary(data: dict, output_dir: str, elapsed_s: float):
    """Print the pipeline completion summary.

    Parameters
    ----------
    data : dict
        The sequence result of
        :func:`~rsforge.flow.core.collect_sequence_data`.
    output_dir : str
        The pipeline's output directory; its files are counted.
    elapsed_s : float
        Wall time of the run, in seconds.
    """
    import os

    stats = data["frame_stats"]
    image_size = data["image_size"]
    timestamps = data["timestamps"]

    print(f"\n{'='*60}")
    print("  OPTICAL FLOW ANALYSIS RESULTS")
    print(f"{'='*60}")

    if image_size:
        print(f"  Resolution:    {image_size[0]} x {image_size[1]}")
    print(f"  Frames:        {len(stats)}")
    print(f"  Format:        {data['flow_format'] or '?'}")

    if timestamps:
        t_vals = list(timestamps.values())
        print(f"  Time range:    {min(t_vals):.3f} - {max(t_vals):.3f} s")

    if stats:
        mean_mags = [s["mean_magnitude"] for s in stats]
        max_mags = [s["max_magnitude"] for s in stats]
        print(f"  Avg magnitude: {np.mean(mean_mags):.3f} px")
        print(f"  Peak magnitude: {np.max(max_mags):.1f} px")

    file_count = sum(len(files) for _, _, files in os.walk(output_dir))
    print(f"\n  Output:        {output_dir}")
    print(f"  Files:         {file_count}")
    print(f"  Time:          {elapsed_s:.1f}s")
    print(f"{'='*60}")
