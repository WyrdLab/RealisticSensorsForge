#!/usr/bin/env python3
"""Analyze timestamp synchronization across RealisticSensors.

Compares capture_end_ns — the frame's render instant, THE join key (RS
ADR-0034) — across all sensors and against TrackedActors, which must all carry
the SAME integer for one frame, to verify synchronization quality. (Comparing
capture_start_ns would report a window sensor — DVS, IMU, whose start is the
previous render — as one frame of false drift.) Captures written before ADR-0034 are converted
by the one shared reader, rsforge.common.capture_reader.capture_window.
Produces visualizations and statistics for debugging timing issues.

Usage:
    uv run rsforge timestamps /path/to/SensorSystem [options]
    uv run rsforge timestamps ./Actor/SensorA ./Actor/SensorB
    uv run rsforge timestamps ./ActorFolder

Examples
--------
    # Analyze all sensors under a SensorSystem directory
    uv run rsforge timestamps ./Saved/RealisticSensors/SensorSystem

    # Compare two specific sensors
    uv run rsforge timestamps ./BP_TestSensor/DVSSensor ./BP_TestSensor/DepthSensor

    # Analyze all sensors under an actor folder
    uv run rsforge timestamps ./BP_TestSensor

    # Specify reference sensor
    uv run rsforge timestamps ./SensorSystem --reference "BP_TestSensor/DVSSensor"

    # Output to specific directory
    uv run rsforge timestamps ./SensorSystem -o ./analysis_results/

Outputs:
    - capture_end_alignment.png: All sensors' capture end vs frame overlaid
    - timestamp_drift.png: Drift from reference sensor
    - frame_intervals.png: Delta time between consecutive frames
    - statistics.json: Numerical summary
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not installed. Plots will not be generated.")


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class SensorTimestamps:
    """Timestamp data for a single sensor.

    Attributes
    ----------
    actor_name : str
        The actor folder's name; ``TrackedActors`` for the tracked-actor log.
    sensor_name : str
        The sensor folder's name; empty for the tracked-actor log.
    frame_numbers : np.ndarray
        int64 frame numbers, in metadata file-name order.
    capture_start_ns : np.ndarray
        int64 ``capture_start_ns`` per frame.
    capture_end_ns : np.ndarray
        int64 ``capture_end_ns`` per frame, the join key.
    """

    actor_name: str
    sensor_name: str
    frame_numbers: np.ndarray = field(default_factory=lambda: np.array([]))
    capture_start_ns: np.ndarray = field(default_factory=lambda: np.array([]))
    capture_end_ns: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def end_s(self) -> np.ndarray:
        """capture_end_ns in seconds (for plots; drift is taken in ns)."""
        return self.capture_end_ns * 1e-9

    @property
    def full_name(self) -> str:
        """``actor/sensor``; ``TrackedActors/`` for the tracked-actor log."""
        # FIXME: the tracked-actor entry has sensor_name '', so this is
        # 'TrackedActors/': never the '/' that compute_statistics and the plots
        # test for, nor the 'TrackedActors' select_reference returns. Its stats
        # key and plot labels read 'TrackedActors/', and as the reference the
        # alignment plot does not mark it.
        return f"{self.actor_name}/{self.sensor_name}"

    @property
    def num_frames(self) -> int:
        """The number of frames."""
        return len(self.frame_numbers)

    def is_valid(self) -> bool:
        """Say whether the sensor has any frame.

        Returns
        -------
        bool
            True when ``num_frames > 0``.
        """
        return self.num_frames > 0


@dataclass
class TimestampAnalysis:
    """Analysis results for timestamp synchronization.

    Attributes
    ----------
    sensors : list
        The :class:`SensorTimestamps` of every sensor found.
    reference_sensor : Optional[str]
        The reference's ``full_name``, or ``TrackedActors``.
    tracked_actors : Optional['SensorTimestamps']
        The tracked-actor log's timestamps, when a system root has one.
    max_drift_seconds : float
        The largest absolute drift from the reference over all sensors, s.
    mean_drift_seconds : float
        The mean signed drift, s.
    std_drift_seconds : float
        The drift's standard deviation, s.
    sensor_stats : dict
        Per-sensor statistics, from :func:`compute_statistics`.
    """

    sensors: list  # List of SensorTimestamps
    reference_sensor: Optional[str] = None
    tracked_actors: Optional['SensorTimestamps'] = None

    # Computed statistics
    max_drift_seconds: float = 0.0
    mean_drift_seconds: float = 0.0
    std_drift_seconds: float = 0.0

    # Per-sensor stats
    sensor_stats: dict = field(default_factory=dict)


# =============================================================================
# Data Loading
# =============================================================================

def load_metadata_timestamps(metadata_dir: Path, *,
                             tracked_actors: bool = False) -> tuple:
    """Load capture windows from per-frame JSON files, through the one shared reader.

    The files are a sensor's ``metadata/`` or the ``TrackedActors/`` log;
    :func:`~rsforge.common.capture_reader.capture_window` also converts
    captures from before RS ADR-0034. A file with no capture time, or that
    fails to load, is skipped with a warning. The frame number is the file's
    ``frame`` key, else its stem; the stem must be an integer either way, or
    the file is skipped.

    Parameters
    ----------
    metadata_dir : Path
        The folder of ``NNNNNN.json`` files.
    tracked_actors : bool
        The folder is ``TrackedActors/`` rather than a sensor's ``metadata/``.
        Default False.

    Returns
    -------
    tuple
        ``(frame_numbers, capture_start_ns, capture_end_ns)``: three int64
        arrays, in file-name order.
    """
    from rsforge.common.capture_reader import capture_window

    source = metadata_dir if tracked_actors else metadata_dir.parent
    frame_numbers = []
    starts = []
    ends = []

    json_files = sorted(metadata_dir.glob('*.json'))

    for json_file in json_files:
        try:
            with open(json_file) as f:
                data = json.load(f)
            win = capture_window(data, tracked_actors=tracked_actors,
                                 source=source)
            if win is None:
                print(f"  [WARN] {json_file.name}: no capture time")
                continue
            frame_numbers.append(data.get('frame', int(json_file.stem)))
            starts.append(win[0])
            ends.append(win[1])

        except Exception as e:
            print(f"  [WARN] Failed to load {json_file.name}: {e}")

    return (
        np.array(frame_numbers, dtype=np.int64),
        np.array(starts, dtype=np.int64),
        np.array(ends, dtype=np.int64),
    )


def _load_sensor_folder(sensor_path: Path, actor_name: str) -> Optional[SensorTimestamps]:
    """Load timestamps from a single sensor folder (must contain metadata/)."""
    metadata_dir = sensor_path / 'metadata'
    if not metadata_dir.is_dir():
        return None

    sensor_name = sensor_path.name
    print(f"Loading {actor_name}/{sensor_name}...")
    frames, starts, ends = load_metadata_timestamps(metadata_dir)

    if len(frames) == 0:
        return None

    sensor_data = SensorTimestamps(
        actor_name=actor_name,
        sensor_name=sensor_name,
        frame_numbers=frames,
        capture_start_ns=starts,
        capture_end_ns=ends,
    )
    print(f"  Found {len(frames)} frames")
    return sensor_data


def _classify_path(path: Path) -> str:
    """
    Classify a path as 'sensor', 'actor', or 'system'.

    - sensor: has metadata/ directly
    - actor: children have metadata/
    - system: grandchildren have metadata/ (actor/sensor/metadata layout)
    """
    if (path / 'metadata').is_dir():
        return 'sensor'

    # Check if children have metadata/
    for child in path.iterdir():
        if child.is_dir() and (child / 'metadata').is_dir():
            return 'actor'

    # Check if grandchildren have metadata/ (system layout)
    for child in path.iterdir():
        if not child.is_dir():
            continue
        for grandchild in child.iterdir():
            if grandchild.is_dir() and (grandchild / 'metadata').is_dir():
                return 'system'

    return 'unknown'


def discover_and_load(input_paths: list[Path]) -> TimestampAnalysis:
    """Find every sensor under the input paths and load its timestamps.

    Each path is a sensor folder (it has ``metadata/``; its actor is the
    parent's name), an actor folder (its children are sensors) or a system
    root (actor/sensor below it, and ``TrackedActors/`` when present).
    Anything else, or a path that is not a folder, is warned about and
    skipped; a sensor with no readable frame is left out.

    Parameters
    ----------
    input_paths : list[Path]
        Sensor, actor or system-root folders.

    Returns
    -------
    TimestampAnalysis
        With ``sensors`` and, from a system root, ``tracked_actors``; nothing
        computed yet.
    """
    analysis = TimestampAnalysis(sensors=[])

    for path in input_paths:
        if not path.is_dir():
            print(f"Warning: {path} is not a directory, skipping")
            continue

        path_type = _classify_path(path)

        if path_type == 'sensor':
            # Single sensor folder: infer actor name from parent
            actor_name = path.parent.name
            sensor = _load_sensor_folder(path, actor_name)
            if sensor:
                analysis.sensors.append(sensor)

        elif path_type == 'actor':
            # Actor folder: iterate sensor children
            actor_name = path.name
            for sensor_path in sorted(path.iterdir()):
                if not sensor_path.is_dir():
                    continue
                sensor = _load_sensor_folder(sensor_path, actor_name)
                if sensor:
                    analysis.sensors.append(sensor)

        elif path_type == 'system':
            # System root: check for TrackedActors, then walk actor/sensor
            tracked_path = path / 'TrackedActors'
            if tracked_path.exists():
                print("Loading TrackedActors timestamps...")
                frames, starts, ends = load_metadata_timestamps(
                    tracked_path, tracked_actors=True)
                if len(frames) > 0:
                    analysis.tracked_actors = SensorTimestamps(
                        actor_name='TrackedActors',
                        sensor_name='',
                        frame_numbers=frames,
                        capture_start_ns=starts,
                        capture_end_ns=ends,
                    )
                    print(f"  Found {len(frames)} TrackedActors frames")

            for actor_path in sorted(path.iterdir()):
                if not actor_path.is_dir() or actor_path.name == 'TrackedActors':
                    continue
                actor_name = actor_path.name
                for sensor_path in sorted(actor_path.iterdir()):
                    if not sensor_path.is_dir():
                        continue
                    sensor = _load_sensor_folder(sensor_path, actor_name)
                    if sensor:
                        analysis.sensors.append(sensor)

        else:
            print(f"Warning: {path} does not contain sensor metadata, skipping")

    return analysis


# =============================================================================
# Analysis
# =============================================================================

def select_reference(analysis: TimestampAnalysis, user_reference: Optional[str]) -> str:
    """Select the reference sensor for drift analysis.

    Priority: the user's choice when it names a loaded sensor, or
    ``TrackedActors`` when that is loaded (otherwise a warning); then
    ``TrackedActors`` when it has frames; then the first sensor found
    (input-path order, sorted within each path).

    Parameters
    ----------
    analysis : TimestampAnalysis
        The loaded sensors.
    user_reference : Optional[str]
        ``--reference``: an ``actor/sensor`` name or ``TrackedActors``; None
        for the automatic choice.

    Returns
    -------
    str or None
        The reference's name; None when nothing is loaded, despite the
        ``-> str`` annotation.
    """
    if user_reference:
        # Validate user reference exists
        for sensor in analysis.sensors:
            if sensor.full_name == user_reference:
                return user_reference
        if analysis.tracked_actors and user_reference == 'TrackedActors':
            return 'TrackedActors'
        print(f"Warning: Reference '{user_reference}' not found, using auto-selection")

    # TrackedActors takes priority
    if analysis.tracked_actors and analysis.tracked_actors.is_valid():
        return 'TrackedActors'

    # First sensor alphabetically
    if analysis.sensors:
        return analysis.sensors[0].full_name

    return None


def get_reference_data(analysis: TimestampAnalysis) -> Optional[SensorTimestamps]:
    """Look up the reference sensor's data.

    Parameters
    ----------
    analysis : TimestampAnalysis
        With ``reference_sensor`` set.

    Returns
    -------
    SensorTimestamps or None
        The reference's data; None when no loaded sensor has that name.
    """
    ref_name = analysis.reference_sensor

    if ref_name == 'TrackedActors':
        return analysis.tracked_actors

    for sensor in analysis.sensors:
        if sensor.full_name == ref_name:
            return sensor

    return None


def compute_statistics(analysis: TimestampAnalysis):
    """Compute drift and interval statistics into ``analysis``.

    Drift is a sensor's ``capture_end_ns`` minus the reference's on the same
    frame number, taken in integer ns, then in s; frames the reference lacks
    are skipped, and a sensor that shares no frame with it gets no entry. Per
    sensor: the frame count; the drift's max-abs, mean and std; the
    inter-frame interval's mean, std, min and max (s); whether
    ``capture_end_ns`` never decreases; and the missing frames (the gaps
    between the first and the last frame number). The reference gets the same
    without drift, flagged ``is_reference``. With no valid reference it prints
    a warning and changes nothing.

    Parameters
    ----------
    analysis : TimestampAnalysis
        Loaded, with ``reference_sensor`` set; ``sensor_stats`` and the global
        drift fields are filled in place.

    Returns
    -------
    None
        Nothing; ``analysis`` is updated.
    """
    ref_data = get_reference_data(analysis)

    if ref_data is None or not ref_data.is_valid():
        print("Warning: No valid reference sensor for drift analysis")
        return

    # Build reference lookup: frame_number -> capture_end_ns (the join key;
    # exact ints — drift is taken in ns and only then scaled to seconds)
    ref_lookup = dict(zip(ref_data.frame_numbers, ref_data.capture_end_ns))

    all_drifts = []

    for sensor in analysis.sensors:
        if sensor.full_name == analysis.reference_sensor:
            continue

        # Compute drift for matching frames
        drifts = []
        for frame, end in zip(sensor.frame_numbers, sensor.capture_end_ns):
            if frame in ref_lookup:
                drift = int(end - ref_lookup[frame]) * 1e-9
                drifts.append(drift)

        drifts = np.array(drifts)
        all_drifts.extend(drifts)

        # Per-sensor statistics
        if len(drifts) > 0:
            # Inter-frame intervals
            intervals = np.diff(sensor.capture_end_ns) * 1e-9

            analysis.sensor_stats[sensor.full_name] = {
                'num_frames': sensor.num_frames,
                'drift_max_abs': float(np.max(np.abs(drifts))),
                'drift_mean': float(np.mean(drifts)),
                'drift_std': float(np.std(drifts)),
                'interval_mean': float(np.mean(intervals)) if len(intervals) > 0 else 0.0,
                'interval_std': float(np.std(intervals)) if len(intervals) > 0 else 0.0,
                'interval_min': float(np.min(intervals)) if len(intervals) > 0 else 0.0,
                'interval_max': float(np.max(intervals)) if len(intervals) > 0 else 0.0,
                'monotonic': bool(np.all(np.diff(sensor.capture_end_ns) * 1e-9 >= 0)),
                'missing_frames': int(sensor.frame_numbers[-1] - sensor.frame_numbers[0] + 1 - sensor.num_frames) if sensor.num_frames > 1 else 0
            }

    # Global statistics
    if all_drifts:
        all_drifts = np.array(all_drifts)
        analysis.max_drift_seconds = float(np.max(np.abs(all_drifts)))
        analysis.mean_drift_seconds = float(np.mean(all_drifts))
        analysis.std_drift_seconds = float(np.std(all_drifts))

    # Reference sensor stats
    if ref_data:
        intervals = np.diff(ref_data.capture_end_ns) * 1e-9
        analysis.sensor_stats[ref_data.full_name if ref_data.full_name != '/' else 'TrackedActors'] = {
            'num_frames': ref_data.num_frames,
            'is_reference': True,
            'interval_mean': float(np.mean(intervals)) if len(intervals) > 0 else 0.0,
            'interval_std': float(np.std(intervals)) if len(intervals) > 0 else 0.0,
            'interval_min': float(np.min(intervals)) if len(intervals) > 0 else 0.0,
            'interval_max': float(np.max(intervals)) if len(intervals) > 0 else 0.0,
            'monotonic': bool(np.all(np.diff(ref_data.capture_end_ns) * 1e-9 >= 0)),
            'missing_frames': int(ref_data.frame_numbers[-1] - ref_data.frame_numbers[0] + 1 - ref_data.num_frames) if ref_data.num_frames > 1 else 0
        }


# =============================================================================
# Visualization
# =============================================================================

def get_colors(n: int):
    """Pick n distinct plot colours.

    Parameters
    ----------
    n : int
        How many.

    Returns
    -------
    np.ndarray
        (n, 4) RGBA: tab10 for up to 10, else viridis spread evenly.
    """
    if n <= 10:
        return plt.cm.tab10(np.linspace(0, 1, 10))[:n]
    else:
        return plt.cm.viridis(np.linspace(0, 1, n))


def plot_capture_end_alignment(analysis: TimestampAnalysis, output_path: Path):
    """Plot every sensor's capture end (s) against frame number.

    TrackedActors comes first. The reference is drawn with larger markers,
    except TrackedActors (the FIXME at :attr:`SensorTimestamps.full_name`).
    Writes nothing without matplotlib.

    Parameters
    ----------
    analysis : TimestampAnalysis
        The analysis.
    output_path : Path
        The image to write; its suffix picks the format.

    Returns
    -------
    None
        Nothing; the plot is written to ``output_path``.
    """
    if not HAS_MATPLOTLIB:
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    all_sensors = analysis.sensors.copy()
    if analysis.tracked_actors:
        all_sensors.insert(0, analysis.tracked_actors)

    colors = get_colors(len(all_sensors))

    for sensor, color in zip(all_sensors, colors):
        label = sensor.full_name if sensor.full_name != '/' else 'TrackedActors'
        marker = 'o' if sensor.full_name == analysis.reference_sensor else '.'
        ms = 8 if sensor.full_name == analysis.reference_sensor else 3

        ax.plot(sensor.frame_numbers, sensor.end_s,
                marker=marker, markersize=ms, linestyle='-', linewidth=0.5,
                color=color, label=label, alpha=0.8)

    ax.set_xlabel('Frame Number')
    ax.set_ylabel('capture_end (seconds, world time)')
    ax.set_title('Sensor Capture-End Alignment')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def plot_timestamp_drift(analysis: TimestampAnalysis, output_path: Path):
    """Plot each sensor's drift from the reference, signed and absolute, in ms.

    Writes nothing without matplotlib, or (with a warning) without reference
    data.

    Parameters
    ----------
    analysis : TimestampAnalysis
        The analysis.
    output_path : Path
        The image to write; its suffix picks the format.

    Returns
    -------
    None
        Nothing; the plot is written to ``output_path``.
    """
    if not HAS_MATPLOTLIB:
        return

    ref_data = get_reference_data(analysis)
    if ref_data is None:
        print("Warning: No reference data for drift plot")
        return

    ref_lookup = dict(zip(ref_data.frame_numbers, ref_data.capture_end_ns))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    sensors_to_plot = [s for s in analysis.sensors if s.full_name != analysis.reference_sensor]
    colors = get_colors(len(sensors_to_plot))

    for sensor, color in zip(sensors_to_plot, colors):
        frames = []
        drifts = []
        for frame, end in zip(sensor.frame_numbers, sensor.capture_end_ns):
            if frame in ref_lookup:
                frames.append(frame)
                drifts.append(int(end - ref_lookup[frame]) * 1e-9)

        if frames:
            # Raw drift
            ax1.plot(frames, np.array(drifts) * 1000,  # Convert to ms
                     marker='.', markersize=2, linestyle='-', linewidth=0.5,
                     color=color, label=sensor.full_name, alpha=0.8)

            # Absolute drift
            ax2.plot(frames, np.abs(drifts) * 1000,
                     marker='.', markersize=2, linestyle='-', linewidth=0.5,
                     color=color, label=sensor.full_name, alpha=0.8)

    ax1.set_ylabel('Drift (ms)')
    ax1.set_title(f'Timestamp Drift from Reference: {analysis.reference_sensor}')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='k', linestyle='--', linewidth=0.5)

    ax2.set_xlabel('Frame Number')
    ax2.set_ylabel('Absolute Drift (ms)')
    ax2.set_title('Absolute Timestamp Drift')
    ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def plot_frame_intervals(analysis: TimestampAnalysis, output_path: Path):
    """Plot inter-frame intervals in ms, over frame number and as box plots.

    A sensor with fewer than two frames is left out. Writes nothing without
    matplotlib.

    Parameters
    ----------
    analysis : TimestampAnalysis
        The analysis.
    output_path : Path
        The image to write; its suffix picks the format.

    Returns
    -------
    None
        Nothing; the plot is written to ``output_path``.
    """
    if not HAS_MATPLOTLIB:
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    all_sensors = analysis.sensors.copy()
    if analysis.tracked_actors:
        all_sensors.insert(0, analysis.tracked_actors)

    colors = get_colors(len(all_sensors))

    all_intervals = []
    labels = []

    for sensor, color in zip(all_sensors, colors):
        if sensor.num_frames < 2:
            continue

        intervals = np.diff(sensor.capture_end_ns) * 1e-9 * 1000  # Convert to ms
        label = sensor.full_name if sensor.full_name != '/' else 'TrackedActors'

        # Time series
        ax1.plot(sensor.frame_numbers[1:], intervals,
                 marker='.', markersize=2, linestyle='-', linewidth=0.5,
                 color=color, label=label, alpha=0.8)

        all_intervals.append(intervals)
        labels.append(label)

    ax1.set_xlabel('Frame Number')
    ax1.set_ylabel('Inter-frame Interval (ms)')
    ax1.set_title('Frame Time Intervals')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Box plot
    if all_intervals:
        bp = ax2.boxplot(all_intervals, tick_labels=labels, patch_artist=True)
        # FIXME: `colors` has one entry per sensor, skipped ones included, so
        # after a sensor with fewer than 2 frames each box takes the colour of
        # the sensor before it, not its own line's colour.
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax2.set_ylabel('Inter-frame Interval (ms)')
        ax2.set_title('Interval Distribution by Sensor')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def save_statistics(analysis: TimestampAnalysis, output_path: Path):
    """Save the statistics as JSON.

    ``reference_sensor``; the global drift in s and ms; ``sensor_stats``; and
    a summary: the sensor count, whether TrackedActors was loaded, whether
    every entry is monotonic, and the total missing frames.

    Parameters
    ----------
    analysis : TimestampAnalysis
        After :func:`compute_statistics`.
    output_path : Path
        The JSON file to write.
    """
    stats = {
        'reference_sensor': analysis.reference_sensor,
        'global_statistics': {
            'max_drift_seconds': analysis.max_drift_seconds,
            'max_drift_ms': analysis.max_drift_seconds * 1000,
            'mean_drift_seconds': analysis.mean_drift_seconds,
            'mean_drift_ms': analysis.mean_drift_seconds * 1000,
            'std_drift_seconds': analysis.std_drift_seconds,
            'std_drift_ms': analysis.std_drift_seconds * 1000,
        },
        'per_sensor_statistics': analysis.sensor_stats,
        'summary': {
            'total_sensors': len(analysis.sensors),
            'has_tracked_actors': analysis.tracked_actors is not None,
            'all_monotonic': all(s.get('monotonic', True) for s in analysis.sensor_stats.values()),
            'total_missing_frames': sum(s.get('missing_frames', 0) for s in analysis.sensor_stats.values())
        }
    }

    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"Saved: {output_path}")


def print_summary(analysis: TimestampAnalysis):
    """Print the drift and interval summary to the console.

    Parameters
    ----------
    analysis : TimestampAnalysis
        After :func:`compute_statistics`.
    """
    print("\n" + "="*60)
    print("TIMESTAMP ANALYSIS SUMMARY")
    print("="*60)

    print(f"\nReference sensor: {analysis.reference_sensor}")
    print(f"Total sensors analyzed: {len(analysis.sensors)}")

    if analysis.tracked_actors:
        print(f"TrackedActors frames: {analysis.tracked_actors.num_frames}")

    print("\nGlobal Drift Statistics:")
    print(f"  Max absolute drift: {analysis.max_drift_seconds*1000:.4f} ms")
    print(f"  Mean drift: {analysis.mean_drift_seconds*1000:.4f} ms")
    print(f"  Std drift: {analysis.std_drift_seconds*1000:.4f} ms")

    print("\nPer-Sensor Summary:")
    print("-"*60)

    for name, stats in sorted(analysis.sensor_stats.items()):
        is_ref = stats.get('is_reference', False)
        ref_marker = " [REF]" if is_ref else ""

        print(f"\n  {name}{ref_marker}")
        print(f"    Frames: {stats['num_frames']}")
        print(f"    Interval mean: {stats['interval_mean']*1000:.2f} ms (std: {stats['interval_std']*1000:.2f} ms)")
        print(f"    Interval range: [{stats['interval_min']*1000:.2f}, {stats['interval_max']*1000:.2f}] ms")

        if not is_ref and 'drift_max_abs' in stats:
            print(f"    Drift max: {stats['drift_max_abs']*1000:.4f} ms")
            print(f"    Drift mean: {stats['drift_mean']*1000:.4f} ms (std: {stats['drift_std']*1000:.4f} ms)")

        if stats.get('missing_frames', 0) > 0:
            print(f"    [WARN] Missing frames: {stats['missing_frames']}")
        if not stats.get('monotonic', True):
            print("    [WARN] Non-monotonic timestamps detected!")

    print("\n" + "="*60)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    """Parse the ``rsforge timestamps`` command line.

    Returns
    -------
    argparse.Namespace
        ``input_paths``, ``output``, ``reference``, ``format`` and
        ``no_plots``.
    """
    parser = argparse.ArgumentParser(
        description='Analyze timestamp synchronization across RealisticSensors',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Each input path is auto-detected as one of:
  - Sensor folder  (contains metadata/ directly)
  - Actor folder   (children contain metadata/)
  - System root    (grandchildren contain metadata/)

Examples:
  uv run rsforge timestamps ./SensorSystem
  uv run rsforge timestamps ./BP_TestSensor/DVSSensor ./BP_TestSensor/DepthSensor
  uv run rsforge timestamps ./BP_TestSensor
  uv run rsforge timestamps ./SensorSystem --reference "BP_TestSensor/DVSSensor" -o results/
"""
    )

    parser.add_argument('input_paths', type=Path, nargs='+',
                        help='Sensor, actor, or SensorSystem directories')
    parser.add_argument('-o', '--output', type=Path, default=None,
                        help='Output directory for plots/stats (default: ./timestamp_analysis/)')
    parser.add_argument('--reference', type=str, default=None,
                        help='Reference sensor path (e.g., "BP_TestSensor/DVSSensor" or "TrackedActors")')
    parser.add_argument('--format', type=str, default='png', choices=['png', 'pdf', 'svg'],
                        help='Plot output format (default: png)')
    parser.add_argument('--no-plots', action='store_true',
                        help='Skip plot generation, only compute statistics')

    return parser.parse_args()


def main():
    """Run ``rsforge timestamps``: load, compare, print and save.

    Writes ``statistics.json`` and, unless ``--no-plots`` or matplotlib is
    missing, the three plots, to ``-o`` (default ``./timestamp_analysis/``).
    Exits 1 when an input path is missing or no sensor has metadata.
    """
    args = parse_args()

    # Validate inputs
    for p in args.input_paths:
        if not p.exists():
            print(f"Error: Directory not found: {p}")
            sys.exit(1)

    # Determine output directory
    output_dir = args.output
    if output_dir is None:
        output_dir = Path('./timestamp_analysis')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover and load data
    paths_str = ', '.join(str(p) for p in args.input_paths)
    print(f"Analyzing timestamps in: {paths_str}\n")
    analysis = discover_and_load(args.input_paths)

    if not analysis.sensors and not analysis.tracked_actors:
        print("Error: No sensors with metadata found")
        sys.exit(1)

    # Select reference
    analysis.reference_sensor = select_reference(analysis, args.reference)
    print(f"\nUsing reference: {analysis.reference_sensor}")

    # Compute statistics
    compute_statistics(analysis)

    # Print summary
    print_summary(analysis)

    # Save statistics
    stats_path = output_dir / 'statistics.json'
    save_statistics(analysis, stats_path)

    # Generate plots
    if not args.no_plots and HAS_MATPLOTLIB:
        print("\nGenerating plots...")

        plot_capture_end_alignment(
            analysis,
            output_dir / f'capture_end_alignment.{args.format}'
        )

        plot_timestamp_drift(
            analysis,
            output_dir / f'timestamp_drift.{args.format}'
        )

        plot_frame_intervals(
            analysis,
            output_dir / f'frame_intervals.{args.format}'
        )

    print(f"\nAnalysis complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()
