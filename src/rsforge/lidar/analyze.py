# lidar/analyze.py
"""Data validation, statistical reports, and diagnostic visualizations.

Reads from output/processed/ when available, otherwise raw BIN/CSV.

Terminology:
  - "frame" = single capture tick (raw .bin/.csv, or per-frame .npz)
  - "sweep" = merged 360° rotation (per-sweep .npz from process --per-sweep)
  - "unit"  = generic term when code handles both
"""
import argparse
import os
import sys
import types
import numpy as np

from rsforge.common.discovery import filter_frame_range
from rsforge.common.manifest import (
    frame_time_and_pose, make_frame_row, write_frame_manifest_rows,
)
from rsforge.common.frame_drops import (
    DropLedger, FrameDecodeError, STAGE_READ, guarded_item,
)
from rsforge.lidar.core.data import (
    OUTPUT_DIR,
    discover_frames, discover_processed_frames, scoped_csv_frames,
    load_frame, load_processed_frame, load_sensor_config,
    resolve_data_source, group_frames_by_sweep,
)
from rsforge.lidar.drops import record_frame_failures
from rsforge.common.parallel import resolve_workers, run_parallel

# Optional matplotlib
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ============================================================================
# Data Source Helpers
# ============================================================================

def _detect_unit_label(source_type, proc_info):
    """Determine whether we're working with 'frame' or 'sweep' data."""
    if source_type == 'processed' and proc_info and proc_info.get('per_sweep'):
        return 'sweep'
    return 'frame'


# ============================================================================
# Console Statistics
# ============================================================================

def print_config(base_path: str):
    """Print the sensor's configuration from ``sensor_config.json``.

    Prints the name, preset and, when present, the scan settings (channels,
    FOV, points per second, rotation rate, range); a note when the file is
    absent.

    Parameters
    ----------
    base_path : str
        The LiDAR sensor folder.

    Returns
    -------
    None
        Nothing; the configuration is printed.
    """
    config = load_sensor_config(base_path)
    if not config:
        print("  (no sensor_config.json found)")
        return

    print(f"  Sensor: {config.get('sensor_name', '?')}")
    print(f"  Preset: {config.get('preset', '?')}")

    scan = config.get('scan_config', {})
    if scan:
        print(f"  Channels: {scan.get('channels', '?')}")
        print(f"  FOV: {scan.get('lower_fov_deg', '?')} to {scan.get('upper_fov_deg', '?')} deg")
        print(f"  Points/sec: {scan.get('points_per_second', '?')}")
        print(f"  Rotation: {scan.get('rotation_frequency_hz', '?')} Hz")
        print(f"  Range: {scan.get('min_range_m', '?')} - {scan.get('max_range_m', '?')} m")


def print_unit_stats(data: dict, unit_label: str):
    """Print one frame's or sweep's statistics line.

    With ``points``: the count, the range (distance from the origin of the
    points' frame: the sensor for local data, the world origin after
    ``--world``), intensity and x/y/z extents; with ``labels`` too, how many
    have a semantic id above 0 and which ids occur. With only ``csv``: the
    point count. Otherwise nothing.

    Parameters
    ----------
    data : dict
        One item, as :func:`~rsforge.lidar.core.data.load_frame` or
        :func:`~rsforge.lidar.core.data.load_processed_frame` gives it.
    unit_label : str
        ``frame`` or ``sweep``, for the line's label.
    """
    uid = data['frame']  # 'frame' key holds the numeric ID for both

    if 'points' in data:
        pts = data['points']
        n = pts.shape[0]
        xyz = pts[:, :3]
        intensity = pts[:, 3]
        ranges = np.linalg.norm(xyz, axis=1)

        extra = ""
        if 'colors' in data:
            extra = " | colorized"

        print(f"  {unit_label.capitalize()} {uid:6d}: {n:6d} points | "
              f"range [{ranges.min():.2f}, {ranges.max():.2f}] m | "
              f"intensity [{intensity.min():.3f}, {intensity.max():.3f}] | "
              f"x [{xyz[:,0].min():.1f}, {xyz[:,0].max():.1f}] "
              f"y [{xyz[:,1].min():.1f}, {xyz[:,1].max():.1f}] "
              f"z [{xyz[:,2].min():.1f}, {xyz[:,2].max():.1f}]{extra}")

        if 'labels' in data:
            labels = data['labels'] & 0xFFFF
            unique = np.unique(labels)
            labeled = np.sum(labels > 0)
            pad = ' ' * (len(unit_label) + 1)
            print(f"  {pad}{uid:6d}  Labels: {labeled}/{n} labeled, "
                  f"classes: {unique.tolist()}")

    elif 'csv' in data:
        print(f"  {unit_label.capitalize()} {uid:6d}: {len(data['csv']):6d} points (CSV)")


def print_summary(items_data: list[dict], unit_label: str):
    """Print the summary across all frames or sweeps.

    The statistics cover the items with ``points``: points per item, the
    total, range (m, as in :func:`print_unit_stats`) and intensity, with a
    warning for an empty item, all ranges under 1 cm, all intensities under
    0.001, or all intensities equal. The header counts every item. Prints
    nothing when no item has points.

    Parameters
    ----------
    items_data : list[dict]
        The items, as :func:`print_unit_stats` takes them.
    unit_label : str
        ``frame`` or ``sweep``.

    Returns
    -------
    None
        Nothing; the summary is printed.
    """
    all_counts = []
    all_ranges = []
    all_intensities = []

    for data in items_data:
        if 'points' in data:
            pts = data['points']
            all_counts.append(pts.shape[0])
            ranges = np.linalg.norm(pts[:, :3], axis=1)
            all_ranges.extend(ranges.tolist())
            all_intensities.extend(pts[:, 3].tolist())

    if not all_counts:
        return

    n = len(items_data)
    counts = np.array(all_counts)
    ranges = np.array(all_ranges)
    intensities = np.array(all_intensities)

    print(f"\n{'='*60}")
    print(f"SUMMARY ({n} {unit_label}s)")
    print(f"{'='*60}")
    print(f"  Points/{unit_label}: min={counts.min()}, max={counts.max()}, "
          f"mean={counts.mean():.0f}, std={counts.std():.0f}")
    print(f"  Total points: {counts.sum():,}")
    print(f"  Range (m):    min={ranges.min():.3f}, max={ranges.max():.3f}, "
          f"mean={ranges.mean():.2f}")
    print(f"  Intensity:    min={intensities.min():.4f}, max={intensities.max():.4f}, "
          f"mean={intensities.mean():.4f}")

    if counts.min() == 0:
        print(f"  WARNING: {np.sum(counts == 0)} {unit_label}s have 0 points")
    if ranges.max() < 0.01:
        print("  WARNING: All ranges near zero - possible coordinate issue")
    if intensities.max() < 0.001:
        print("  WARNING: All intensities near zero")
    if np.all(intensities == intensities[0]):
        print(f"  WARNING: All intensities identical ({intensities[0]:.4f})")


# ============================================================================
# Cross-format Verification (raw frames only)
# ============================================================================

def verify_bin_vs_csv(data: dict, tolerance: float = 1e-4):
    """Print whether a raw frame's BIN and CSV agree.

    Compares the point counts, then the largest absolute difference in x, y,
    z and intensity against ``tolerance``. Prints nothing unless the frame has
    both.

    Parameters
    ----------
    data : dict
        One raw frame (:func:`~rsforge.lidar.core.data.load_frame`).
    tolerance : float
        The largest difference that still matches. Default 1e-4.

    Returns
    -------
    None
        Nothing; the verdict is printed.
    """
    if 'points' not in data or 'csv' not in data:
        return

    bin_pts = data['points']
    csv_data = data['csv']
    frame = data['frame']

    n_bin = bin_pts.shape[0]
    n_csv = len(csv_data)

    if n_bin != n_csv:
        print(f"  Frame {frame}: BIN has {n_bin} points, CSV has {n_csv}")
        return

    x_diff = np.max(np.abs(bin_pts[:, 0] - csv_data['x']))
    y_diff = np.max(np.abs(bin_pts[:, 1] - csv_data['y']))
    z_diff = np.max(np.abs(bin_pts[:, 2] - csv_data['z']))
    i_diff = np.max(np.abs(bin_pts[:, 3] - csv_data['intensity']))

    if max(x_diff, y_diff, z_diff, i_diff) > tolerance:
        print(f"  Frame {frame}: BIN/CSV mismatch! "
              f"max diff: x={x_diff:.6f} y={y_diff:.6f} z={z_diff:.6f} i={i_diff:.6f}")
    else:
        print(f"  Frame {frame}: BIN/CSV match "
              f"(max diff {max(x_diff,y_diff,z_diff,i_diff):.2e})")


def verify_label_count(data: dict):
    """Print whether a raw frame has one label per point.

    Prints nothing unless the frame has both points and labels.

    Parameters
    ----------
    data : dict
        One raw frame (:func:`~rsforge.lidar.core.data.load_frame`).

    Returns
    -------
    None
        Nothing; the verdict is printed.
    """
    if 'points' not in data or 'labels' not in data:
        return

    n_pts = data['points'].shape[0]
    n_labels = data['labels'].shape[0]
    frame = data['frame']

    if n_pts != n_labels:
        print(f"  Frame {frame}: {n_pts} points but {n_labels} labels!")
    else:
        print(f"  Frame {frame}: Point/label count match ({n_pts})")


# ============================================================================
# Visualizations
# ============================================================================

def plot_unit_report(data: dict, output_path: str, unit_label: str = 'frame',
                     dpi: int = 150):
    """Plot a nine-panel diagnostic report of one frame or sweep.

    Bird's-eye views coloured by intensity, height and semantic class; a side
    view; range and intensity histograms; azimuth against elevation; the class
    counts; and an info panel. The intensity colour scale is fixed to 0-1 and
    the class is the lower 16 bits of ``labels``. Without matplotlib, or
    without ``points``, it prints a line and writes nothing.

    Parameters
    ----------
    data : dict
        One item, as :func:`print_unit_stats` takes it.
    output_path : str
        The PNG to write.
    unit_label : str
        ``frame`` or ``sweep``, for the titles. Default ``frame``.
    dpi : int
        Default 150.

    Returns
    -------
    None
        Nothing; the report is written to ``output_path``.
    """
    if not HAS_MPL:
        print("ERROR: matplotlib required. pip install matplotlib")
        return

    pts = data.get('points')
    if pts is None:
        print(f"  No point data for {unit_label} {data['frame']}")
        return

    uid = data['frame']
    xyz = pts[:, :3]
    intensity = pts[:, 3]
    ranges = np.linalg.norm(xyz, axis=1)
    n = pts.shape[0]

    has_labels = 'labels' in data
    if has_labels:
        semantic_ids = data['labels'] & 0xFFFF

    fig = plt.figure(figsize=(20, 16))
    title = f'LiDAR {unit_label.capitalize()} {uid:06d} \u2014 {n:,} points'
    fig.suptitle(title, fontsize=16, fontweight='bold')
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    # BEV intensity
    ax1 = fig.add_subplot(gs[0, 0])
    sc = ax1.scatter(xyz[:, 0], xyz[:, 1], c=intensity, s=0.5, cmap='viridis', vmin=0, vmax=1)
    ax1.set_xlabel('X (forward, m)')
    ax1.set_ylabel('Y (left, m)')
    ax1.set_title('BEV \u2014 Intensity')
    ax1.set_aspect('equal')
    ax1.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax1.axvline(0, color='gray', linewidth=0.5, alpha=0.5)
    plt.colorbar(sc, ax=ax1, label='Intensity', shrink=0.8)

    # BEV height
    ax2 = fig.add_subplot(gs[0, 1])
    sc2 = ax2.scatter(xyz[:, 0], xyz[:, 1], c=xyz[:, 2], s=0.5, cmap='coolwarm')
    ax2.set_xlabel('X (forward, m)')
    ax2.set_ylabel('Y (left, m)')
    ax2.set_title('BEV \u2014 Height (Z)')
    ax2.set_aspect('equal')
    ax2.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax2.axvline(0, color='gray', linewidth=0.5, alpha=0.5)
    plt.colorbar(sc2, ax=ax2, label='Z (m)', shrink=0.8)

    # Side view
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.scatter(xyz[:, 0], xyz[:, 2], c=intensity, s=0.5, cmap='viridis', vmin=0, vmax=1)
    ax3.set_xlabel('X (forward, m)')
    ax3.set_ylabel('Z (up, m)')
    ax3.set_title('Side View (XZ)')
    ax3.axhline(0, color='gray', linewidth=0.5, alpha=0.5)

    # Range histogram
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(ranges, bins=100, color='steelblue', edgecolor='none', alpha=0.8)
    ax4.set_xlabel('Range (m)')
    ax4.set_ylabel('Count')
    ax4.set_title(f'Range Distribution (mean={ranges.mean():.2f}m)')
    ax4.axvline(ranges.mean(), color='red', linestyle='--', linewidth=1,
                label=f'mean={ranges.mean():.1f}')
    ax4.legend(fontsize=8)

    # Intensity histogram
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.hist(intensity, bins=100, color='orange', edgecolor='none', alpha=0.8)
    ax5.set_xlabel('Intensity')
    ax5.set_ylabel('Count')
    ax5.set_title(f'Intensity Distribution (mean={intensity.mean():.4f})')

    # Azimuth vs elevation
    azimuth = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    elevation = np.degrees(np.arctan2(xyz[:, 2], np.sqrt(xyz[:, 0]**2 + xyz[:, 1]**2)))
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.scatter(azimuth, elevation, c=intensity, s=0.3, cmap='viridis', vmin=0, vmax=1)
    ax6.set_xlabel('Azimuth (deg)')
    ax6.set_ylabel('Elevation (deg)')
    ax6.set_title('Scan Pattern (Azimuth vs Elevation)')

    # Class distribution
    ax7 = fig.add_subplot(gs[2, 0])
    if has_labels:
        unique, counts = np.unique(semantic_ids, return_counts=True)
        ax7.bar([str(u) for u in unique], counts, color='teal')
        ax7.set_xlabel('Class ID')
        ax7.set_ylabel('Count')
        ax7.set_title(f'Semantic Classes ({len(unique)} unique)')
        ax7.tick_params(axis='x', rotation=45)
    else:
        ax7.text(0.5, 0.5, 'No label data', ha='center', va='center', transform=ax7.transAxes)
        ax7.set_title('Semantic Classes')

    # BEV by class
    ax8 = fig.add_subplot(gs[2, 1])
    if has_labels:
        cmap = plt.cm.get_cmap('tab20', max(semantic_ids.max() + 1, 2))
        sc8 = ax8.scatter(xyz[:, 0], xyz[:, 1], c=semantic_ids, s=0.5, cmap=cmap)
        ax8.set_xlabel('X (forward, m)')
        ax8.set_ylabel('Y (left, m)')
        ax8.set_title('BEV \u2014 Semantic Class')
        ax8.set_aspect('equal')
        plt.colorbar(sc8, ax=ax8, label='Class ID', shrink=0.8)
    else:
        ax8.text(0.5, 0.5, 'No label data', ha='center', va='center', transform=ax8.transAxes)
        ax8.set_title('BEV \u2014 Semantic Class')

    # Info panel
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('off')
    info_lines = [
        f"{unit_label.capitalize()}: {uid}", f"Points: {n:,}",
        f"Range: {ranges.min():.2f} - {ranges.max():.2f} m",
        f"Intensity: {intensity.min():.4f} - {intensity.max():.4f}",
        f"X: {xyz[:,0].min():.1f} to {xyz[:,0].max():.1f} m",
        f"Y: {xyz[:,1].min():.1f} to {xyz[:,1].max():.1f} m",
        f"Z: {xyz[:,2].min():.1f} to {xyz[:,2].max():.1f} m",
    ]
    if 'colors' in data:
        info_lines.append("Colorized: yes")
    if has_labels:
        labeled = np.sum(semantic_ids > 0)
        info_lines.append(f"Labeled: {labeled}/{n} ({100*labeled/max(n,1):.1f}%)")

    ax9.set_title(f'{unit_label.capitalize()} Info')
    for i, line in enumerate(info_lines):
        ax9.text(0.05, 0.92 - i * 0.09, line, fontsize=10, fontfamily='monospace',
                 transform=ax9.transAxes, verticalalignment='top')

    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()


def _plot_report_worker(args):
    """Load one item from disk and plot its report (parallel worker).

    Loading in the worker avoids serializing large arrays across processes.
    """
    import matplotlib
    matplotlib.use('Agg')

    load_args, output_path, unit_label, dpi = args
    if load_args[0] == 'processed':
        # An item here is a processed .npz -- a SWEEP in per-sweep mode, so its
        # id is not a source frame number and cannot be written into a
        # source-frame ledger. It also reads no metadata. Unguarded, as before.
        data = load_processed_frame(load_args[1])
        plot_unit_report(data, output_path, unit_label, dpi=dpi)
        return {"frame": data['frame']}
    # 'raw': the item IS a source frame, so a failure can be attributed to the
    # frame it belongs to. ADR 0007: the worker reports the item, the parent
    # records it -- the worker cannot see the ledger.
    return guarded_item(_plot_raw_report, load_args[1], load_args[2],
                        output_path, unit_label, dpi,
                        identity={"frame": load_args[2],
                                  "output_path": output_path})


def _plot_raw_report(base_path, frame_num, output_path, unit_label, dpi):
    data = load_frame(base_path, frame_num)
    plot_unit_report(data, output_path, unit_label, dpi=dpi)
    return {"frame": data['frame']}


def plot_summary(base_path: str, frames: list[int], output_path: str,
                 unit_label: str = 'frame', dpi: int = 150, *, dropped: DropLedger):
    """Plot point count, rotation angles and angular span per source frame.

    Reads SOURCE frames through ``load_frame``, which raises on a metadata file
    that will not decode, so ``dropped`` is required: such a frame is recorded
    at ``STAGE_READ`` and left out of the plot. ``record_unique`` is what keeps
    it one drop when the collection pass already met it.

    Three panels over the kept frames: the point count, the metadata's
    ``lidar.rotation_angle_start_deg`` and ``rotation_angle_end_deg`` (0 when
    absent), and their difference. Without matplotlib it prints an error and
    returns before reading anything.

    Parameters
    ----------
    base_path : str
        The LiDAR sensor folder.
    frames : list[int]
        The source frame numbers.
    output_path : str
        The PNG to write.
    unit_label : str
        ``frame`` or ``sweep``; used only in the titles and the x label.
        Default ``frame``.
    dpi : int
        Default 150.
    dropped : DropLedger
        Where an undecodable frame is recorded.

    Returns
    -------
    None
        Nothing; the plot is written to ``output_path``.
    """
    if not HAS_MPL:
        print("ERROR: matplotlib required. pip install matplotlib")
        return

    point_counts = []
    rotation_starts = []
    rotation_ends = []
    kept = []

    for frame_num in frames:
        try:
            data = load_frame(base_path, frame_num)
        except FrameDecodeError as err:
            dropped.record_unique(frame_num, err.path, STAGE_READ)
            continue
        kept.append(frame_num)
        point_counts.append(data['points'].shape[0] if 'points' in data else 0)

        if 'metadata' in data:
            lidar = data['metadata'].get('lidar', {})
            rotation_starts.append(lidar.get('rotation_angle_start_deg', 0))
            rotation_ends.append(lidar.get('rotation_angle_end_deg', 0))
        else:
            rotation_starts.append(0)
            rotation_ends.append(0)

    frames = kept  # the x axis must match the series, one point per KEPT frame
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f'LiDAR Summary \u2014 {len(frames)} {unit_label}s', fontsize=14)

    axes[0].plot(frames, point_counts, 'b-', linewidth=0.8)
    axes[0].fill_between(frames, point_counts, alpha=0.2)
    axes[0].set_ylabel('Point Count')
    axes[0].set_title(f'Points per {unit_label.capitalize()}')
    if point_counts:
        axes[0].axhline(np.mean(point_counts), color='red', linestyle='--', linewidth=0.8,
                         label=f'mean={np.mean(point_counts):.0f}')
        axes[0].legend()

    axes[1].plot(frames, rotation_starts, 'g-', linewidth=0.8, label='Start angle')
    axes[1].plot(frames, rotation_ends, 'r-', linewidth=0.8, label='End angle')
    axes[1].set_ylabel('Rotation (deg)')
    axes[1].set_title(f'Rotation Angles per {unit_label.capitalize()}')
    axes[1].legend()

    spans = [e - s for s, e in zip(rotation_starts, rotation_ends)]
    axes[2].bar(frames, spans, width=0.8, color='teal', alpha=0.7)
    axes[2].set_ylabel('Angular Span (deg)')
    axes[2].set_xlabel(f'{unit_label.capitalize()} Number')
    axes[2].set_title(f'Angular Coverage per {unit_label.capitalize()}')
    if spans:
        axes[2].axhline(np.mean(spans), color='red', linestyle='--', linewidth=0.8,
                         label=f'mean={np.mean(spans):.1f}\u00b0')
        axes[2].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def create_bev_animation(frames_data: list[dict], output_path: str,
                         unit_label: str = 'frame', max_items: int = 60):
    """Write an animated bird's-eye-view GIF of the items.

    10 frames per second; each item's x, y scatter coloured by intensity
    (0-1), on square axes of plus or minus the largest |x| or |y| over all
    items plus 5% of the larger extent. With more than ``max_items`` items
    every ``len // max_items``-th is kept, so up to ``2 * max_items - 1``
    remain. Without matplotlib or Pillow it prints an error and writes
    nothing.

    Parameters
    ----------
    frames_data : list[dict]
        The items, as :func:`print_unit_stats` takes them.
    output_path : str
        The GIF to write.
    unit_label : str
        ``frame`` or ``sweep``, for the titles. Default ``frame``.
    max_items : int
        The item count above which items are thinned. Default 60.

    Returns
    -------
    None
        Nothing; the GIF is written to ``output_path``.
    """
    if not HAS_MPL:
        print("ERROR: matplotlib required. pip install matplotlib")
        return

    try:
        from matplotlib.animation import FuncAnimation, PillowWriter
    except ImportError:
        print("ERROR: Pillow required for GIF. pip install Pillow")
        return

    if len(frames_data) > max_items:
        step = max(1, len(frames_data) // max_items)
        frames_data = frames_data[::step]

    x_min, x_max, y_min, y_max = 1e9, -1e9, 1e9, -1e9
    for data in frames_data:
        if 'points' in data:
            xyz = data['points'][:, :3]
            x_min = min(x_min, xyz[:, 0].min())
            x_max = max(x_max, xyz[:, 0].max())
            y_min = min(y_min, xyz[:, 1].min())
            y_max = max(y_max, xyz[:, 1].max())

    margin = max(abs(x_max - x_min), abs(y_max - y_min)) * 0.05
    lim = max(abs(x_min), abs(x_max), abs(y_min), abs(y_max)) + margin

    fig, ax = plt.subplots(figsize=(8, 8))

    def update(i):
        ax.clear()
        data = frames_data[i]
        if 'points' in data:
            xyz = data['points'][:, :3]
            intensity = data['points'][:, 3]
            ax.scatter(xyz[:, 0], xyz[:, 1], c=intensity, s=0.5, cmap='viridis', vmin=0, vmax=1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        ax.set_xlabel('X (forward, m)')
        ax.set_ylabel('Y (left, m)')
        n = data['points'].shape[0] if 'points' in data else 0
        uid = data['frame']
        ax.set_title(f'LiDAR BEV \u2014 {unit_label.capitalize()} {uid:06d} ({n:,} pts)')
        ax.axhline(0, color='gray', linewidth=0.3, alpha=0.5)
        ax.axvline(0, color='gray', linewidth=0.3, alpha=0.5)

    anim = FuncAnimation(fig, update, frames=len(frames_data), interval=100)
    anim.save(output_path, writer=PillowWriter(fps=10))
    plt.close()
    print(f"  Saved: {output_path}")


# ============================================================================
# Frame Manifest (sweep→source expansion preserved)
# ============================================================================

def _build_lidar_frame_map(base_path, items_subdir, unit_label,
                           source_type, item_list, *, source_frames, dropped):
    """Build {source_frame_number: png_filename} for the report stream.

    In sweep mode many SOURCE frames map to one sweep PNG (expansion via
    ``group_frames_by_sweep``); in frame mode it is 1:1. Only frames whose
    target PNG actually exists are included, so under ``--light`` (no per-frame
    images) the map is empty.

    ``dropped`` is required because the sweep expansion re-reads every source
    frame's metadata. Until 2026-08-25 it did so UNGUARDED and above the try in
    ``_write_lidar_manifest``, so a persistently corrupt file tracebacked here --
    after every sweep PNG was on disk and before the manifest describing them.

    ``source_frames`` is required for the other half of that: the expansion used
    to re-discover ALL of ``raw/`` for itself, ignoring the run's frame range, so
    a run scoped away from a corrupt frame still read it and still reported a
    drop -- a complete run announcing that it was incomplete.
    """
    # A frame ALREADY dropped by this invocation gets no row and no frame_map
    # entry, whatever the reason it was dropped. The metadata cases exclude
    # themselves (the grouping never places them), but a frame the PROCESS step
    # dropped -- an unreadable CSV -- still has perfectly good metadata, and a
    # row pointing it at a sweep image it contributed no points to is a lie a
    # downstream join would act on. The ledger is the one authority.
    already_dropped = set(dropped.frames)

    frame_map = {}
    if unit_label == 'sweep':
        sweeps = group_frames_by_sweep(base_path, source_frames,
                                       dropped=dropped)
        for sweep_id, sweep_frames in sweeps.items():
            filename = f'{sweep_id:06d}.png'
            if os.path.isfile(os.path.join(items_subdir, filename)):
                for fn, _ in sweep_frames:
                    if fn not in already_dropped:
                        frame_map[fn] = filename
    else:
        items = ([uid for uid, _ in item_list] if source_type == 'processed'
                 else list(item_list))
        for fn in items:
            filename = f'{fn:06d}.png'
            if fn in already_dropped:
                continue
            if os.path.isfile(os.path.join(items_subdir, filename)):
                frame_map[fn] = filename
    return frame_map


def _write_lidar_manifest(base_path, items_subdir, unit_label,
                          source_type, item_list, *, source_frames, dropped):
    """Write a doctrine §5.3 manifest with capture time + pose per SOURCE frame.

    Preserves the sweep→source expansion: one row per source frame number,
    multiple rows may share the same sweep PNG. Capture window/pose come from
    each source frame's ``metadata/NNNNNN.json`` (a LiDAR frame is an instant,
    RS ADR-0034: end == start; the slice angles stay descriptive). Skips
    silently when there is nothing to manifest (e.g. under ``--light``).

    ``dropped`` is required, exactly as in ``common.manifest.build_frame_rows``
    (this is that function's sweep-expanding twin): a metadata file that is
    PRESENT and will not decode is recorded at ``STAGE_READ`` and gets no row,
    rather than aborting a finished render before its manifest is written.
    """
    frame_map = _build_lidar_frame_map(base_path, items_subdir, unit_label,
                                       source_type, item_list,
                                       source_frames=source_frames,
                                       dropped=dropped)
    if not frame_map:
        return
    rows = []
    for source_frame, filename in sorted(frame_map.items()):
        got = frame_time_and_pose(base_path, source_frame, dropped=dropped)
        if got is None:                  # recorded drop: no row (doctrine §5.3)
            continue
        win, pose = got
        rows.append(make_frame_row(source_frame, [filename],
                                   capture_window=win, pose=pose))
    write_frame_manifest_rows(items_subdir, "lidar", rows)


# ============================================================================
# Main Entry Point
# ============================================================================

def run_analyze(args: argparse.Namespace | types.SimpleNamespace, *, dropped: DropLedger):
    """Run the analyze step: statistics, verification, report and animation.

    ``dropped`` is REQUIRED and never exited on here: the exit belongs to
    whoever owns the whole invocation (``cli.main`` standalone,
    ``run.run_pipeline`` in the pipeline). ``EXIT_DROPPED_FRAMES`` means "ran to
    completion but dropped frames" (``frame_drops.py:39``), and until 2026-08-25
    this function raised it itself -- which made ``lidar run`` skip its export
    step and its ``pipeline_config.json`` on any drop, i.e. NOT run to
    completion. The ``sys.exit(1)`` calls below are usage errors, not drops.

    Reads processed data whenever the process step's manifest exists (unless
    ``--raw``), else raw frames. With the manifest but no ``.npz`` files (a
    process step that dropped every frame still writes it) it says so and
    reads raw frames instead. With ``--frame`` it prints, and
    with ``--report`` / ``--verify`` plots and checks, that one item, then
    returns. Otherwise it prints a sample of per-item statistics (every
    ``len // 20``-th and the last) and the summary; ``--verify`` checks every
    ``len // 10``-th scoped source frame's BIN against its CSV and labels;
    ``--report``
    writes ``_summary.png``, a report per item under ``frames/`` or
    ``sweeps/`` and their frame manifest (neither with ``--light``);
    ``--animate`` (not with ``--light``) writes ``bev_animation.gif``.

    Parameters
    ----------
    args : argparse.Namespace | types.SimpleNamespace
        The step's arguments: ``path``, ``output`` (default
        ``<path>/analysis``), ``raw``, ``frame``, ``report``, ``verify``,
        ``animate``, ``light``, ``quiet``, ``dpi``, ``workers`` and the range
        flags.
    dropped : DropLedger
        The invocation's ledger.

    Returns
    -------
    None
        Nothing; the outcome is the output files, the console and
        ``dropped``.
    """
    base_path = args.path
    quiet = getattr(args, 'quiet', False)
    light = getattr(args, 'light', False)
    dpi = getattr(args, 'dpi', 150)

    if not os.path.isdir(base_path):
        print(f"ERROR: {base_path} is not a directory")
        sys.exit(1)

    # Resolve output root (same dir process writes to)
    output_dir = args.output or os.path.join(base_path, OUTPUT_DIR)

    # Resolve data source
    source_type, proc_info = resolve_data_source(
        base_path, output_dir=output_dir, prefer_raw=args.raw)
    raw_frames = discover_frames(base_path)
    proc_frames = discover_processed_frames(output_dir) if source_type == 'processed' else []
    if source_type == 'processed' and not proc_frames:
        # A process step that dropped every frame still writes its manifest;
        # the raw frames are all there is to analyse.
        print("NOTE: the processed set is empty (manifest, no .npz); "
              "analysing raw frames")
        source_type, proc_info = 'raw', None

    # Determine unit label
    unit_label = _detect_unit_label(source_type, proc_info)

    if source_type == 'processed':
        item_list = proc_frames  # list of (id, filepath)
        n_items = len(proc_frames)
        steps = [k for k, v in proc_info.items() if v is True]
        source_desc = f"processed ({', '.join(steps)})"
    elif raw_frames:
        item_list = raw_frames
        n_items = len(raw_frames)
        source_desc = "raw"
    else:
        print(f"ERROR: No data found in {base_path}")
        sys.exit(1)

    # Optional frame-range filter (additive; no flags -> unchanged).
    # --max-frames retains its prior cap semantics via filter_frame_range.
    start_frame = getattr(args, 'start_frame', None)
    end_frame = getattr(args, 'end_frame', None)
    if start_frame is not None or end_frame is not None or args.max_frames:
        if source_type == 'processed':
            ids = filter_frame_range(
                sorted(fid for fid, _ in item_list),
                start_frame, end_frame, args.max_frames or 0)
            keep = set(ids)
            item_list = [(fid, fp) for fid, fp in item_list if fid in keep]
        else:
            item_list = filter_frame_range(
                item_list, start_frame, end_frame, args.max_frames or 0)
        n_items = len(item_list)

    # The SOURCE frames this run owns, scoped by the same rule the process step
    # uses. Distinct from item_list, whose members are UNITS (sweeps, in
    # per-sweep mode) -- the two are not interchangeable and conflating them is
    # what made a drop report count sweeps.
    source_frames = scoped_csv_frames(base_path, args)

    # Output directories — analysis writes directly into output root
    analysis_dir = output_dir
    items_subdir = os.path.join(analysis_dir, f'{unit_label}s')  # frames/ or sweeps/

    if not quiet:
        print(f"{'='*60}")
        print(f"LiDAR Analysis ({source_desc})")
        print(f"{'='*60}")
        print(f"  Path: {base_path}")
        print(f"  {unit_label.capitalize()}s: {n_items}")
        print()

        print("Configuration:")
        print_config(base_path)
        print()

        if args.verify and source_type == 'processed':
            print("NOTE: --verify cross-checks raw BIN vs CSV (using raw data)")

    # ── Single item mode ─────────────────────────────────────────────────
    if args.frame is not None:
        # A NAMED target is a contract: load_frame raises here and the lane dies
        # loud. Recording one requested frame as a drop and exiting 1 with no
        # output would say "incomplete" about a run that produced nothing.
        uid = args.frame

        if source_type == 'processed':
            matches = [(fid, fp) for fid, fp in proc_frames if fid == uid]
            if matches:
                data = load_processed_frame(matches[0][1])
            else:
                if not quiet:
                    print(f"  {unit_label.capitalize()} {uid} not found in processed data, "
                          f"falling back to raw")
                data = load_frame(base_path, uid)
                unit_label = 'frame'
        else:
            data = load_frame(base_path, uid)

        if not quiet:
            print(f"{unit_label.capitalize()} Statistics:")
            print_unit_stats(data, unit_label)

        if args.report and HAS_MPL:
            os.makedirs(items_subdir, exist_ok=True)
            out_path = os.path.join(items_subdir, f'{uid:06d}.png')
            plot_unit_report(data, out_path, unit_label, dpi=dpi)
            if not quiet:
                print(f"  Saved: {out_path}")

        if args.verify:
            raw_data = load_frame(base_path, uid)
            if not quiet:
                print("\nCross-format verification:")
            verify_bin_vs_csv(raw_data)
            verify_label_count(raw_data)
        return

    # ── Multi-item mode ──────────────────────────────────────────────────

    # Load all items. On the raw path this is where each SOURCE frame's metadata
    # is read: a frame that will not decode is recorded and dropped from the run
    # (no stats, no per-frame report, no manifest row) rather than aborting it.
    # lidar's metadata is not ancillary -- it carries the pose and the sweep id,
    # so a frame without it cannot be placed at all.
    if source_type == 'processed':
        items_data = [load_processed_frame(fp) for _, fp in item_list]
    else:
        items_data = []
        kept = []
        for fn in item_list:
            try:
                items_data.append(load_frame(base_path, fn))
            except FrameDecodeError as err:
                dropped.record_unique(fn, err.path, STAGE_READ)
                continue
            kept.append(fn)
        item_list = kept

    # Console stats (sample up to 20 for readability)
    if not quiet:
        print(f"Per-{unit_label} Statistics:")
        sample_interval = max(1, len(items_data) // 20)
        for i, data in enumerate(items_data):
            if i % sample_interval == 0 or i == len(items_data) - 1:
                print_unit_stats(data, unit_label)

        print_summary(items_data, unit_label)

    # Cross-format verification (always raw frames)
    if args.verify:
        if not quiet:
            print(f"\n{'='*60}")
            print("Cross-format Verification (raw frames)")
            print(f"{'='*60}")
        # Scoped like every other pass: --verify must not read, or drop, a frame
        # the run was told to skip.
        verify_frames = [fn for fn, _ in source_frames]
        check_interval = max(1, len(verify_frames) // 10)
        for i, fn in enumerate(verify_frames):
            if i % check_interval == 0:
                try:
                    data = load_frame(base_path, fn)
                except FrameDecodeError as err:
                    dropped.record_unique(fn, err.path, STAGE_READ)
                    continue
                verify_bin_vs_csv(data)
                verify_label_count(data)

    # ── Report: summary + per-item ──────────────────────────────────────
    if args.report:
        if not HAS_MPL:
            print("\nERROR: matplotlib required for report. pip install matplotlib")
            sys.exit(1)

        os.makedirs(analysis_dir, exist_ok=True)

        # Summary plot (always, even in light mode). Over the run's own SOURCE
        # frames: this used to slice the unfiltered raw list by n_items, which
        # is a count of UNITS -- so with --per-sweep it summarised an arbitrary
        # prefix of the capture, and it ignored --start-frame entirely.
        if source_frames:
            summary_path = os.path.join(analysis_dir, '_summary.png')
            # FIXME: unit_label is passed on, so on per-sweep processed data
            # (unit_label 'sweep') the plot is titled "N sweeps" and labelled
            # per sweep while every point on it is a source frame.
            plot_summary(base_path, [fn for fn, _ in source_frames], summary_path,
                         unit_label, dpi=dpi, dropped=dropped)

        # Per-item reports (skip in light mode — this is the expensive step)
        if not light:
            os.makedirs(items_subdir, exist_ok=True)

            if not quiet:
                print(f"\n{'='*60}")
                print(f"Generating Reports -> {analysis_dir}")
                print(f"{'='*60}")

            work_items = []
            if source_type == 'processed':
                for uid, fpath in item_list:
                    out_path = os.path.join(items_subdir, f'{uid:06d}.png')
                    work_items.append((('processed', fpath), out_path,
                                       unit_label, dpi))
            else:
                for fn in item_list:
                    out_path = os.path.join(items_subdir, f'{fn:06d}.png')
                    work_items.append((('raw', base_path, fn), out_path,
                                       unit_label, dpi))

            workers = resolve_workers(len(work_items), getattr(args, 'workers', None))
            if not quiet:
                print(f"  Generating {len(work_items)} {unit_label} reports"
                      f"{f' ({workers} workers)' if workers > 1 else ''}...")
            results = run_parallel(_plot_report_worker, work_items,
                                   workers=workers,
                                   label=f"{unit_label}s", quiet=quiet)
            # Raw items come back in guarded_item's shape; processed ones carry
            # no "success" key and are ignored here.
            record_frame_failures(dropped, results)

            if not quiet:
                print(f"  Summary: {os.path.join(analysis_dir, '_summary.png')}")
                print(f"  Per-{unit_label}: {items_subdir}/ ({len(work_items)} files)")

        # === Frame manifest (for grid video sync) ===
        # Written for every emitted image stream, incl. under --light
        # (doctrine §1 rule 3). Under --light no per-frame images are written,
        # so frame_map is empty and we skip gracefully.
        _write_lidar_manifest(base_path, items_subdir, unit_label,
                              source_type, item_list,
                              source_frames=source_frames, dropped=dropped)

    # ── Animation (skip in light mode) ──────────────────────────────────
    if args.animate and not light:
        if not HAS_MPL:
            print("\nERROR: matplotlib required. pip install matplotlib")
            sys.exit(1)
        os.makedirs(analysis_dir, exist_ok=True)
        if not quiet:
            print("\nGenerating BEV animation...")
        create_bev_animation(items_data,
                             os.path.join(analysis_dir, 'bev_animation.gif'),
                             unit_label)
