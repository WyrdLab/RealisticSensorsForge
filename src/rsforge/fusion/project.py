"""Orchestrate the LiDAR -> RGB projection proof (doctrine §6.4).

Walks a session, timestamp-joins the LiDAR and RGB lanes, projects the LiDAR
points into one RGB frame, and writes the overlay PNG + a ``projection.json``
join record. Reads only published lane output (LiDAR CSV) and capture-input
geometry (per-frame ``metadata`` poses, RGB ``sensor_config`` intrinsics) — no
lane internals (§6.3).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

import numpy as np

from rsforge.common.config import load_frame_metadata
from rsforge.common.discovery import discover_frames
from rsforge.common.capture_reader import (
    camera_model as _camera_model,
    capture_end_ns as _capture_end,
    pose_matrix as _pose_matrix,
)
from rsforge.common import geometry
from rsforge.fusion import discovery


def _sweep_complete(sensor_dir: Path, frame: int) -> bool:
    meta = load_frame_metadata(sensor_dir, frame) or {}
    return bool(meta.get("lidar", {}).get("sweep_complete", False))


def _lidar_sweep_info(sensor_dir: Path, frame: int) -> dict:
    """Sweep id / completeness / azimuth span for a LiDAR frame (interpretive).

    A single LiDAR frame is a *partial* sweep (e.g. 180° of azimuth), so it
    projects onto only part of the camera FOV — this records which part.
    """
    lid = (load_frame_metadata(sensor_dir, frame) or {}).get("lidar", {})
    return {
        "sweep_id": lid.get("sweep_id"),
        "sweep_complete": bool(lid.get("sweep_complete", False)),
        "azimuth_deg": [lid.get("rotation_angle_start_deg"),
                        lid.get("rotation_angle_end_deg")],
    }


def _default_tolerance_ns(lidar_ts: dict[int, int]) -> int:
    """One LiDAR frame interval (min positive consecutive timestamp gap)."""
    ts = sorted(lidar_ts.values())
    gaps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    if not gaps:
        raise ValueError(
            "cannot derive a join tolerance from a single LiDAR frame; "
            "pass --tolerance-ns explicitly"
        )
    return min(gaps)


def _load_lidar_points(lidar_dir: Path, frame: int) -> np.ndarray:
    """First three CSV columns (x,y,z, KITTI metres) of a LiDAR frame."""
    path = lidar_dir / "raw" / f"{frame:06d}.csv"
    if not path.is_file():
        raise ValueError(f"no LiDAR point file: {path}")
    pts = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2))
    return pts.reshape(-1, 3)


def _load_lidar_labels(lidar_dir: Path, frame: int, n_points: int) -> np.ndarray:
    """Per-point semantic class ids from ``raw_labeled/NNNNNN.label`` (low 16 bits)."""
    path = lidar_dir / "raw_labeled" / f"{frame:06d}.label"
    if not path.is_file():
        raise ValueError(f"no label file for --color-by label: {path}")
    raw = np.fromfile(path, dtype=np.uint32)
    if raw.shape[0] != n_points:
        raise ValueError(
            f"label count {raw.shape[0]} != point count {n_points} for frame {frame}"
        )
    return (raw & 0xFFFF).astype(int)


def _sweep_id(lidar_dir: Path, frame: int):
    return (load_frame_metadata(lidar_dir, frame) or {}).get("lidar", {}).get("sweep_id")


def _sweep_frames(lidar_dir: Path, frames: list[int], sweep_id) -> list[int]:
    """All LiDAR frames belonging to ``sweep_id`` (a full rotation, sorted)."""
    return [f for f in frames if _sweep_id(lidar_dir, f) == sweep_id]


def select_frames(lidar_ts: dict[int, int], rgb_ts: dict[int, int],
                  lidar_dir: Path, tolerance_ns: int,
                  rgb_frame: Optional[int] = None,
                  lidar_frame: Optional[int] = None) -> tuple[int, int, int]:
    """Pick the (rgb_frame, lidar_frame, |dt|) pair to project.

    Default RGB frame: the earliest RGB frame whose nearest LiDAR match (within
    tolerance) is a ``sweep_complete`` frame, else the earliest RGB frame with
    any in-tolerance match. Overridable via ``rgb_frame`` / ``lidar_frame``.
    Fails loud if no LiDAR frame is within tolerance (§6.3 — no silent match).

    ``lidar_frame`` is read only with ``rgb_frame``: with ``rgb_frame`` None
    the default pick above is returned and ``lidar_frame`` is ignored. A tie
    on the nearest LiDAR timestamp goes to the first in ``lidar_ts``'s order.

    Parameters
    ----------
    lidar_ts : dict[int, int]
        LiDAR frame -> ``capture_end_ns``.
    rgb_ts : dict[int, int]
        RGB frame -> ``capture_end_ns``.
    lidar_dir : Path
        The LiDAR sensor, read for ``lidar.sweep_complete`` in its frame
        metadata.
    tolerance_ns : int
        The largest accepted ``|dt|``, ns.
    rgb_frame : Optional[int]
        The RGB frame to use; None picks one as above. Default None.
    lidar_frame : Optional[int]
        The LiDAR frame to use with ``rgb_frame``; None takes the nearest.
        Default None.

    Returns
    -------
    tuple[int, int, int]
        ``(rgb_frame, lidar_frame, dt)``, ``dt`` the absolute timestamp gap,
        ns.

    Raises
    ------
    ValueError
        If no RGB frame has a LiDAR match in tolerance, a requested frame is
        not present, or the requested pair is out of tolerance.
    """
    def nearest_lidar(rgb_f: int) -> tuple[int, int]:
        t = rgb_ts[rgb_f]
        lf = min(lidar_ts, key=lambda f: abs(lidar_ts[f] - t))
        return lf, abs(lidar_ts[lf] - t)

    if rgb_frame is None:
        candidates = []
        for rf in sorted(rgb_ts):
            lf, dt = nearest_lidar(rf)
            if dt <= tolerance_ns:
                candidates.append((rf, lf, dt))
        if not candidates:
            raise ValueError(
                f"no RGB frame has a LiDAR match within {tolerance_ns} ns"
            )
        complete = [c for c in candidates if _sweep_complete(lidar_dir, c[1])]
        # FIXME: this overwrites a lidar_frame passed without rgb_frame, so
        # `fuse-lidar-rgb --lidar-frame N` alone projects the default pair and
        # never says N was ignored.
        rgb_frame, lidar_frame, dt = (complete or candidates)[0]
        return rgb_frame, lidar_frame, dt

    if rgb_frame not in rgb_ts:
        raise ValueError(f"requested RGB frame {rgb_frame} not present")
    if lidar_frame is None:
        lidar_frame, dt = nearest_lidar(rgb_frame)
    else:
        if lidar_frame not in lidar_ts:
            raise ValueError(f"requested LiDAR frame {lidar_frame} not present")
        dt = abs(lidar_ts[lidar_frame] - rgb_ts[rgb_frame])
    if dt > tolerance_ns:
        raise ValueError(
            f"RGB frame {rgb_frame} / LiDAR frame {lidar_frame} differ by {dt} ns "
            f"> tolerance {tolerance_ns} ns"
        )
    return rgb_frame, lidar_frame, dt


def run_projection(session_dir: Union[str, Path], out_dir: Union[str, Path], *,
                   rgb_frame: Optional[int] = None,
                   lidar_frame: Optional[int] = None,
                   tolerance_ns: Optional[int] = None,
                   color_by: str = "depth",
                   full_sweep: bool = False,
                   write_image: bool = True) -> dict:
    """Run the proof end-to-end, writing the join record and the overlay.

    With ``full_sweep`` the whole sweep containing the timestamp-matched LiDAR
    frame is projected (each frame placed in world by its **own** pose before
    combining — G3), filling more of the camera FOV than a single half-sweep.

    The session must hold exactly one LiDAR and one planar RGB sensor. Both
    join on ``capture_end_ns``; frames come from :func:`select_frames`. Points
    are the first three columns of ``raw/NNNNNN.csv`` (KITTI metres), placed
    in world by :func:`~rsforge.common.geometry.lidar_to_world`. Writes
    ``<out_dir>/projection.json`` and, with ``write_image``,
    ``<out_dir>/lidar_rgb_projection/NNNNNN.png`` (the RGB frame, 6 digits).

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session.
    out_dir : Union[str, Path]
        Output directory, created if absent.
    rgb_frame : Optional[int]
        The RGB frame; None picks one. Default None.
    lidar_frame : Optional[int]
        The LiDAR frame, read only with ``rgb_frame``. Default None.
    tolerance_ns : Optional[int]
        Largest accepted timestamp gap, ns; None uses one LiDAR frame
        interval (the smallest positive gap). Default None.
    color_by : str
        ``depth`` or ``label`` (``raw_labeled/NNNNNN.label``, lower 16 bits).
        Default ``depth``.
    full_sweep : bool
        Project every frame of the matched frame's sweep. Default False.
    write_image : bool
        Render the overlay PNG. Default True.

    Returns
    -------
    dict
        The join record written to ``projection.json``, plus
        ``overlay_image`` (the PNG's path, or None).

    Raises
    ------
    ValueError
        If either sensor has no frames, there is a single LiDAR frame and no
        ``tolerance_ns``, no frame pair is in tolerance, a point or label file
        is missing, or a label count differs from the point count (and from
        discovery when the sensors are not exactly one each).
    """
    lidar_dir = discovery.find_lidar_dir(session_dir)
    rgb_dir = discovery.find_rgb_dir(session_dir)

    lidar_frames = discover_frames(lidar_dir, "raw", ("csv",))
    rgb_frames = discover_frames(rgb_dir, "rgb", ("png",))
    if not lidar_frames:
        raise ValueError(f"no LiDAR frames under {lidar_dir}/raw")
    if not rgb_frames:
        raise ValueError(f"no RGB frames under {rgb_dir}/rgb")

    # capture_end_ns: the render instant, THE join key (RS ADR-0034, plan
    # §1 3b) — a window sensor's start is the previous render.
    lidar_ts = {f: _capture_end(lidar_dir, f) for f in lidar_frames}
    rgb_ts = {f: _capture_end(rgb_dir, f) for f in rgb_frames}

    tol = tolerance_ns if tolerance_ns is not None else _default_tolerance_ns(lidar_ts)
    rf, lf, dt = select_frames(lidar_ts, rgb_ts, lidar_dir, tol,
                               rgb_frame, lidar_frame)

    intr = _camera_model(rgb_dir)
    width, height = intr["width"], intr["height"]

    m_rgb = _pose_matrix(rgb_dir, rf)

    if full_sweep:
        # FIXME: a LiDAR frame whose metadata has no lidar.sweep_id gives
        # sweep_id None, and _sweep_frames(None) then matches EVERY frame that
        # also lacks one, so --full-sweep projects the whole session, not one
        # sweep.
        used_frames = _sweep_frames(lidar_dir, lidar_frames, _sweep_id(lidar_dir, lf)) or [lf]
    else:
        used_frames = [lf]

    world_parts, label_parts = [], []
    for f in used_frames:
        pts = _load_lidar_points(lidar_dir, f)
        world_parts.append(geometry.lidar_to_world(pts, _pose_matrix(lidar_dir, f)))
        if color_by == "label":
            label_parts.append(_load_lidar_labels(lidar_dir, f, pts.shape[0]))
    world = np.concatenate(world_parts)

    proj = geometry.project_world_to_rgb(world, m_rgb, intr, width, height)
    if label_parts:
        proj["labels"] = np.concatenate(label_parts)

    # Azimuth span across all contributing frames (full sweep = full rotation).
    sweep = _lidar_sweep_info(lidar_dir, lf)
    if full_sweep and len(used_frames) > 1:
        spans = [_lidar_sweep_info(lidar_dir, f)["azimuth_deg"] for f in used_frames]
        starts = [s[0] for s in spans if s[0] is not None]
        ends = [s[1] for s in spans if s[1] is not None]
        if starts and ends:
            sweep["azimuth_deg"] = [min(starts), max(ends)]

    record = {
        "session_dir": str(session_dir),
        "lidar_dir": str(lidar_dir),
        "rgb_dir": str(rgb_dir),
        "mode": "full_sweep" if full_sweep else "single_frame",
        "rgb_frame": rf,
        "lidar_frame": lf,
        "lidar_frames": used_frames,
        "rgb_capture_end_ns": rgb_ts[rf],
        "lidar_capture_end_ns": lidar_ts[lf],
        "lidar_sweep": sweep,
        "timestamp_delta_ns": int(dt),
        "tolerance_ns": int(tol),
        "intrinsics": {k: intr[k] for k in ("fx", "fy", "cx", "cy")},
        "resolution": {"width": width, "height": height},
        "counts": {
            "total": int(world.shape[0]),
            "in_front": int(proj["in_front"].sum()),
            "in_frame": int(proj["in_frame"].sum()),
        },
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "projection.json").write_text(json.dumps(record, indent=2, sort_keys=True))

    if write_image:
        from rsforge.fusion.render import render_overlay
        img_path = out / "lidar_rgb_projection" / f"{rf:06d}.png"
        render_overlay(rgb_dir / "rgb" / f"{rf:06d}.png", proj, img_path, color_by)
        record_img = str(img_path)
    else:
        record_img = None
    record["overlay_image"] = record_img
    return record
