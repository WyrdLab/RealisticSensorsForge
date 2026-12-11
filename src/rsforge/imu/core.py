"""Data loading and computation for IMU analysis."""
import json
import numpy as np
import os
import sys
from glob import glob

from rsforge.common import load_sensor_config  # noqa: F401 (re-export for callers)
from rsforge.common.capture_reader import (CaptureTimeError, capture_window,
                                           imu_csv_windows)

# THE IMU TIME AXIS IS capture_end_ns — the render instant, THE join key (RS
# ADR-0034, plan §1 3b). An IMU sample is a WINDOW, previous capture -> this
# capture (its velocity/acceleration are backward differences over it), so it
# is complete at its END; a start-keyed axis would sit one sample early. (Old
# captures read as instants, start == end, so there it makes no difference.)


def load_imu_csv(sensor_dir: str, filename: str = "imu_data.csv") -> dict | None:
    """Load ``imu_data.csv`` into per-column numpy arrays.

    ``None`` only when the file is absent or is not an IMU CSV (unparseable,
    empty, no accel/gyro columns) — the caller then tries the metadata
    fallback. An IMU CSV whose TIME columns are unusable raises
    :class:`~rsforge.common.capture_reader.CaptureTimeError` with the reader's
    own message: falling back would hide it behind a different data source.

    Parameters
    ----------
    sensor_dir : str
        The IMU sensor folder.
    filename : str
        The CSV's name inside ``sensor_dir``. Default ``imu_data.csv``.

    Returns
    -------
    dict or None
        ``capture_start_ns`` / ``capture_end_ns`` (int64 arrays, ns; each
        sample is the window previous capture -> this capture, RS ADR-0034),
        ``accel_x`` / ``accel_y`` / ``accel_z`` (float64, m/s², body frame,
        gravity included by default) and ``gyro_x`` / ``gyro_y`` / ``gyro_z``
        (float64, rad/s), one entry per row; or None.

    Raises
    ------
    CaptureTimeError
        If the time columns cannot be read (from
        :func:`~rsforge.common.capture_reader.imu_csv_windows`).
    """  # noqa: DOC502 -- CaptureTimeError propagates from imu_csv_windows
    path = os.path.join(sensor_dir, filename)
    if not os.path.exists(path):
        return None
    try:
        data = np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')
    except Exception:
        return None
    names = data.dtype.names or ()
    if data.size == 0 or not {"accel_x", "accel_y", "accel_z",
                              "gyro_x", "gyro_y", "gyro_z"} <= set(names):
        return None
    start, end = imu_csv_windows(data, sensor_dir)   # CaptureTimeError surfaces
    try:
        return {
            "capture_start_ns": start,
            "capture_end_ns": end,
            "accel_x": data["accel_x"].astype(np.float64),
            "accel_y": data["accel_y"].astype(np.float64),
            "accel_z": data["accel_z"].astype(np.float64),
            "gyro_x": data["gyro_x"].astype(np.float64),
            "gyro_y": data["gyro_y"].astype(np.float64),
            "gyro_z": data["gyro_z"].astype(np.float64),
        }
    except Exception:
        return None


def load_imu_from_metadata(sensor_dir: str) -> dict | None:
    """Rebuild IMU data from the per-frame ``metadata/*.json`` files.

    The fallback when ``imu_data.csv`` is absent or unreadable. A file whose
    capture time is unusable is skipped with a warning on stderr; one that is
    not valid JSON or cannot be opened is skipped silently; one with no
    capture time at all, or without both ``accelerometer`` and
    ``gyroscope``, is skipped silently.

    Parameters
    ----------
    sensor_dir : str
        The IMU sensor folder.

    Returns
    -------
    dict or None
        The same keys as :func:`load_imu_csv`, in file-name order; None when
        there is no ``metadata/`` folder or no usable file.
    """
    meta_dir = os.path.join(sensor_dir, "metadata")
    if not os.path.isdir(meta_dir):
        return None
    files = sorted(glob(os.path.join(meta_dir, "*.json")))
    if not files:
        return None

    windows, accel, gyro = [], [], []
    for f in files:
        try:
            with open(f) as fh:
                meta = json.load(fh)
            win = capture_window(meta, source=sensor_dir)
            a = meta.get("accelerometer")
            g = meta.get("gyroscope")
            if win is not None and a is not None and g is not None:
                windows.append(win)
                accel.append(a)
                gyro.append(g)
        except CaptureTimeError as err:
            # imu keeps no drop ledger (no per-frame outputs); the frame is
            # left out and NAMED, never allowed to abort the lane.
            print(f"  WARNING: {os.path.basename(f)}: unusable capture time — "
                  f"{err} (sample skipped)", file=sys.stderr)
            continue
        # FIXME: open() uses the locale encoding and UnicodeDecodeError is not
        # caught here, so ONE undecodable metadata file aborts the whole
        # fallback with a traceback (reproduced 2026-10-27), while an invalid
        # JSON file is skipped. Read as UTF-8 and skip (and name) it instead.
        except (json.JSONDecodeError, IOError):
            continue

    if not windows:
        return None
    accel = np.array(accel)
    gyro = np.array(gyro)
    windows = np.array(windows, dtype=np.int64)
    return {
        "capture_start_ns": windows[:, 0],
        "capture_end_ns": windows[:, 1],
        "accel_x": accel[:, 0], "accel_y": accel[:, 1], "accel_z": accel[:, 2],
        "gyro_x": gyro[:, 0], "gyro_y": gyro[:, 1], "gyro_z": gyro[:, 2],
    }


def load_imu_data(sensor_dir: str) -> tuple[dict | None, str]:
    """Load IMU data from ``imu_data.csv``, else from ``metadata/*.json``.

    Parameters
    ----------
    sensor_dir : str
        The IMU sensor folder.

    Returns
    -------
    tuple of (dict or None, str)
        The data (see :func:`load_imu_csv`) and the source it came from,
        ``"imu_data.csv"`` or ``"metadata/*.json"``; ``(None, "")`` when
        neither yields data.

    Raises
    ------
    CaptureTimeError
        If ``imu_data.csv`` exists but its time columns cannot be read.
    """  # noqa: DOC502 -- CaptureTimeError propagates from load_imu_csv
    data = load_imu_csv(sensor_dir)
    if data is not None:
        return data, "imu_data.csv"
    data = load_imu_from_metadata(sensor_dir)
    if data is not None:
        return data, "metadata/*.json"
    return None, ""


def compute_derived(data: dict) -> dict:
    """Compute the derived IMU series from raw IMU data.

    The time axis is ``capture_end_ns`` (see the module note). Gravity is
    estimated as the MEAN acceleration over the whole recording, so it is
    exact only when the mean motion is zero. Velocity, position and
    orientation are plain Euler integrals in the BODY frame — the
    accelerations are never rotated into a world frame — so they drift and
    mean little once the body rotates.

    Parameters
    ----------
    data : dict
        The data dict (the first element) of :func:`load_imu_data`'s
        result, at least one sample.

    Returns
    -------
    dict
        ``timestamp_s`` (s since the first sample), ``dt`` (s; the first entry
        copies the first step, or is 0.033 for one sample), ``accel`` (N, 3) m/s²,
        ``gyro`` (N, 3) rad/s, ``accel_mag`` and ``gyro_mag`` (norms),
        ``gravity_estimate`` (3,) and ``gravity_mag`` (m/s²),
        ``dynamic_accel`` (accel minus the gravity estimate, m/s²) and
        ``dynamic_mag``, ``sample_rate`` (Hz, from the median step; 0.0 for
        one sample), ``n_samples``, ``jerk`` (N, 3) m/s³ (first row 0) and
        ``jerk_mag``, ``velocity`` (m/s) and ``position`` (m) dead-reckoned
        from ``dynamic_accel``, and ``orientation`` (rad, gyro integrated per
        axis).
    """
    ts_ns = data["capture_end_ns"]            # the time axis — see top of module
    ts_s = (ts_ns - ts_ns[0]) * 1e-9

    accel = np.column_stack([data["accel_x"], data["accel_y"], data["accel_z"]])
    gyro = np.column_stack([data["gyro_x"], data["gyro_y"], data["gyro_z"]])

    accel_mag = np.linalg.norm(accel, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    dt = np.diff(ts_s)
    dt = np.concatenate([[dt[0] if len(dt) > 0 else 0.033], dt])

    # Sample rate
    if len(ts_s) > 1:
        median_dt = np.median(dt[1:])
        sample_rate = 1.0 / median_dt if median_dt > 0 else 0.0
    else:
        sample_rate = 0.0

    # Gravity estimate (mean acceleration — assumes mostly stationary or uniform motion)
    gravity_estimate = np.mean(accel, axis=0)
    gravity_mag = np.linalg.norm(gravity_estimate)

    # Dynamic acceleration (gravity removed)
    dynamic_accel = accel - gravity_estimate
    dynamic_mag = np.linalg.norm(dynamic_accel, axis=1)

    # Jerk: derivative of acceleration (m/s³)
    jerk = np.zeros_like(accel)
    if len(accel) > 1:
        jerk[1:] = np.diff(accel, axis=0) / dt[1:, np.newaxis]
    jerk_mag = np.linalg.norm(jerk, axis=1)

    # Dead reckoning: double-integrate dynamic acceleration → position estimate
    # This drifts heavily but is useful for sanity-checking motion patterns
    velocity = np.zeros_like(dynamic_accel)
    position = np.zeros_like(dynamic_accel)
    for i in range(1, len(dynamic_accel)):
        velocity[i] = velocity[i - 1] + dynamic_accel[i] * dt[i]
        position[i] = position[i - 1] + velocity[i] * dt[i]

    # Integrated orientation from gyroscope (simple Euler integration, rad)
    orientation = np.zeros_like(gyro)
    for i in range(1, len(gyro)):
        orientation[i] = orientation[i - 1] + gyro[i] * dt[i]

    return {
        "timestamp_s": ts_s,
        "dt": dt,
        "accel": accel,
        "gyro": gyro,
        "accel_mag": accel_mag,
        "gyro_mag": gyro_mag,
        "dynamic_accel": dynamic_accel,
        "dynamic_mag": dynamic_mag,
        "gravity_estimate": gravity_estimate,
        "gravity_mag": gravity_mag,
        "sample_rate": sample_rate,
        "n_samples": len(ts_s),
        "jerk": jerk,
        "jerk_mag": jerk_mag,
        "velocity": velocity,
        "position": position,
        "orientation": orientation,
    }


def compute_motion_events(derived: dict) -> dict:
    """Detect motion events on the dynamic-acceleration series.

    A sample is in motion when its dynamic magnitude exceeds mean + 2 std of
    the series (at least 0.1 m/s²); such samples at most 3 indices apart
    belong to one event. Same detection the console summary prints
    (console.py:print_summary). Returned as a plain dict so it can be
    persisted into _summary.json (pipeline mode) as well as printed (console
    mode) — see imu#7.

    Parameters
    ----------
    derived : dict
        As returned by :func:`compute_derived`.

    Returns
    -------
    dict
        ``motion_event_threshold`` (m/s²), ``motion_event_count`` and
        ``motion_events``: one dict per event with ``t_start_s``,
        ``t_end_s``, ``t_peak_s`` (s) and ``peak_mag`` (m/s²), rounded to 4
        decimals.
    """
    dyn = derived["dynamic_mag"]
    ts = derived["timestamp_s"]
    threshold = float(max(np.mean(dyn) + 2 * np.std(dyn), 0.1))
    idx = np.where(dyn > threshold)[0]

    events = []
    if len(idx) > 0:
        gaps = np.where(np.diff(idx) > 3)[0]
        starts = [idx[0]] + [idx[g + 1] for g in gaps]
        ends = [idx[g] for g in gaps] + [idx[-1]]
        for s, e in zip(starts, ends):
            peak_idx = s + int(np.argmax(dyn[s:e + 1]))
            events.append({
                "t_start_s": round(float(ts[s]), 4),
                "t_end_s": round(float(ts[e]), 4),
                "peak_mag": round(float(dyn[peak_idx]), 4),
                "t_peak_s": round(float(ts[peak_idx]), 4),
            })

    return {
        "motion_event_threshold": round(threshold, 4),
        "motion_event_count": len(events),
        "motion_events": events,
    }


def compute_stats(data: dict, derived: dict) -> dict:
    """Compute the summary statistics written to ``_summary.json``.

    Parameters
    ----------
    data : dict
        The data dict (the first element) of :func:`load_imu_data`'s
        result.
    derived : dict
        As returned by :func:`compute_derived` for the same data.

    Returns
    -------
    dict
        Sample count, ``sample_rate_hz``, ``duration_s`` (0 for one sample),
        the covered capture interval ``capture_start_ns_min`` ..
        ``capture_end_ns_max`` (ns), the gravity estimate and its magnitude
        (m/s²), per-axis mean / std / min / max of accel (m/s²) and gyro
        (rad/s), mean magnitudes, dynamic-acceleration (m/s²) and jerk
        (m/s³) mean and max, ``dead_reckoning_displacement_m`` (m) and the
        motion events of :func:`compute_motion_events`.
    """
    ts_s = derived["timestamp_s"]
    accel = derived["accel"]
    gyro = derived["gyro"]
    # §6.1 timestamp index: imu is a VP4 time-series lane (no per-frame images,
    # no _frame_manifest.json). Its timestamp index is the capture-input
    # imu_data.csv `capture_start_ns,capture_end_ns` columns, which fusion reads
    # directly (doctrine §6.1 clarification 2026-06-15 + §6.3 category 2). We
    # surface the covered ns interval (first start .. last end) so
    # _summary.json is self-describing about which slice of that index this run
    # covers — no manifest is fabricated.

    stats = {
        "n_samples": derived["n_samples"],
        "sample_rate_hz": round(derived["sample_rate"], 1),
        "duration_s": round(float(ts_s[-1] - ts_s[0]), 4) if len(ts_s) > 1 else 0,
        "capture_start_ns_min": int(data["capture_start_ns"].min()),
        "capture_end_ns_max": int(data["capture_end_ns"].max()),
        "gravity_estimate": [round(float(v), 4) for v in derived["gravity_estimate"]],
        "gravity_magnitude": round(float(derived["gravity_mag"]), 4),
    }

    for name, arr in [("accel", accel), ("gyro", gyro)]:
        for i, axis in enumerate(["x", "y", "z"]):
            col = arr[:, i]
            stats[f"{name}_{axis}_mean"] = round(float(np.mean(col)), 6)
            stats[f"{name}_{axis}_std"] = round(float(np.std(col)), 6)
            stats[f"{name}_{axis}_min"] = round(float(np.min(col)), 6)
            stats[f"{name}_{axis}_max"] = round(float(np.max(col)), 6)

    stats["accel_mag_mean"] = round(float(np.mean(derived["accel_mag"])), 4)
    stats["gyro_mag_mean"] = round(float(np.mean(derived["gyro_mag"])), 4)
    stats["dynamic_mag_mean"] = round(float(np.mean(derived["dynamic_mag"])), 4)
    stats["dynamic_mag_max"] = round(float(np.max(derived["dynamic_mag"])), 4)
    stats["jerk_mag_mean"] = round(float(np.mean(derived["jerk_mag"])), 4)
    stats["jerk_mag_max"] = round(float(np.max(derived["jerk_mag"])), 4)

    # Dead reckoning total displacement
    pos = derived["position"]
    total_displacement = float(np.linalg.norm(pos[-1] - pos[0]))
    stats["dead_reckoning_displacement_m"] = round(total_displacement, 4)

    # Motion-event stats (imu#7): previously console-only; now part of the
    # persisted summary so pipeline (-o) runs capture them too.
    stats.update(compute_motion_events(derived))

    return stats
