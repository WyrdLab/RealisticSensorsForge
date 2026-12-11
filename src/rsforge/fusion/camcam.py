"""Camera-to-camera depth reprojection (Lane Doctrine §6 fusion, parallax demo).

Back-projects a *source* depth camera's pixels into world (via its depth +
pose), then projects them into a *target* camera on a DIFFERENT actor — the
offset between where the points land and a naive overlay is the parallax. Uses
only published lane output (depth EXR, source RGB) + capture-input geometry
(per-frame poses, intrinsics); no lane internals (§6.3). Built on existing
captures with separated actors (MultiCamera), so it needs no new capture.

The depth values are treated as **planar** (optical-z) distance in centimetres
(DepthSensor scale_mode=Linear, capture-input contract §3 / depth#8). If a
source ever stored radial range, the reprojection would not align — verify on
the artifact.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

import numpy as np

from rsforge.common.capture_reader import (
    camera_model as _intrinsics, load_exr_channel, valid_depth_mask,
)
from rsforge.common.config import load_sensor_config
from rsforge.common.discovery import discover_frames
from rsforge.common import geometry
from rsforge.fusion import discovery
from rsforge.fusion.project import (
    _capture_end, _default_tolerance_ns, _pose_matrix, select_frames,
)


def _actor(sensor_dir: Path) -> str:
    return sensor_dir.parent.name


def _depth_sensor_dirs(session_dir) -> list[Path]:
    """Depth sensors (kind ``depth``) that have raw depth EXR frames."""
    return [d for d in discovery.find_kind_dirs(session_dir, "depth")
            if discover_frames(d, "raw", ("exr",))]


def _rgb_camera_dirs(session_dir) -> list[Path]:
    """Planar RGB cameras (kind ``scenecapture``) that have ``rgb/`` PNG frames."""
    return [d for d in discovery.find_kind_dirs(session_dir, "scenecapture")
            if discover_frames(d, "rgb", ("png",))]


def select_actors(session_dir: Union[str, Path], source_actor: Optional[str],
                  target_actor: Optional[str]) -> tuple[Path, Path]:
    """Pick the source depth sensor and a target RGB camera on a DIFFERENT actor.

    A "depth sensor" is a sensor of kind ``depth`` (its ``sensor_config.json``
    ``sensor_type``, classified by discovery) with ``raw/*.exr`` frames; a
    thermal or flow sensor writes raw EXR too and is never one. An "RGB
    camera" is a planar camera, kind ``scenecapture``, with ``rgb/*.png``
    frames; a depth or DVS sensor publishes ``rgb/*.png`` too and is never
    one, nor is the cube camera (kind ``scenecapturecube``). An actor is the
    sensor folder's parent's name. The first match in discovery's sorted
    order wins on each side; a sensor whose config cannot be classified is
    warned about and skipped.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session.
    source_actor : Optional[str]
        The actor whose depth sensor is back-projected; None takes the first.
    target_actor : Optional[str]
        The actor whose RGB camera is projected into; None takes the first on
        another actor.

    Returns
    -------
    tuple[Path, Path]
        ``(source, target)`` sensor directories.

    Raises
    ------
    ValueError
        If there is no depth sensor, none on ``source_actor``, or no RGB
        camera on another actor (matching ``target_actor`` when given).
    """
    depth_dirs = _depth_sensor_dirs(session_dir)
    if not depth_dirs:
        raise ValueError(f"no depth sensor (kind depth, with raw/*.exr frames) "
                         f"found under {session_dir}")
    rgb_dirs = _rgb_camera_dirs(session_dir)

    if source_actor:
        srcs = [d for d in depth_dirs if _actor(d) == source_actor]
        if not srcs:
            raise ValueError(f"no depth sensor on source actor {source_actor!r}")
        source = srcs[0]
    else:
        source = depth_dirs[0]

    candidates = [d for d in rgb_dirs if _actor(d) != _actor(source)]
    if target_actor:
        candidates = [d for d in candidates if _actor(d) == target_actor]
    if not candidates:
        where = f"on target actor {target_actor!r}, " if target_actor else ""
        raise ValueError(
            "no RGB camera (kind scenecapture, with rgb/*.png frames) "
            f"{where}on a different actor than the source "
            f"({_actor(source)}); cam-cam needs two separated actors"
        )
    return source, candidates[0]


def run_camcam(session_dir: Union[str, Path], out_dir: Union[str, Path], *,
               source_actor: Optional[str] = None,
               target_actor: Optional[str] = None,
               rgb_frame: Optional[int] = None,
               tolerance_ns: Optional[int] = None,
               color_by: str = "rgb",
               write_image: bool = True) -> dict:
    """Reproject source depth into the target camera, writing the join record.

    The sensors come from :func:`select_actors`. The target RGB frame is
    joined to the nearest source depth frame on ``capture_end_ns`` (through
    :func:`~rsforge.fusion.project.select_frames`). Valid depth pixels
    (planar optical-z, cm) are back-projected with the source intrinsics and
    pose, then projected into the target. Writes
    ``<out_dir>/reprojection.json`` and, with ``write_image``,
    ``<out_dir>/camcam_reprojection/NNNNNN.png`` (the target frame, 6 digits).

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session (two or more actors).
    out_dir : Union[str, Path]
        Output directory, created if absent.
    source_actor : Optional[str]
        The source actor; None takes the first. Default None.
    target_actor : Optional[str]
        The target actor; None takes the first other. Default None.
    rgb_frame : Optional[int]
        The target RGB frame; None picks the earliest in tolerance. Default
        None.
    tolerance_ns : Optional[int]
        Largest accepted timestamp gap, ns; None uses one source depth frame
        interval. Default None.
    color_by : str
        ``rgb`` colours each point from the source's ``rgb/`` frame of the
        same number; ``depth`` by its target-view depth. Default ``rgb``.
    write_image : bool
        Render the overlay PNG. Default True.

    Returns
    -------
    dict
        The join record written to ``reprojection.json``, plus
        ``overlay_image`` (the PNG's path, or None).

    Raises
    ------
    ValueError
        If either sensor has no frames, or no frame pair is in tolerance (and
        from :func:`select_actors`).
    """
    source, target = select_actors(session_dir, source_actor, target_actor)

    src_depth_frames = discover_frames(source, "raw", ("exr",))
    tgt_frames = discover_frames(target, "rgb", ("png",))
    if not src_depth_frames:
        raise ValueError(f"no depth frames under {source}/raw")
    if not tgt_frames:
        raise ValueError(f"no RGB frames under {target}/rgb")

    src_ts = {f: _capture_end(source, f) for f in src_depth_frames}   # join key
    tgt_ts = {f: _capture_end(target, f) for f in tgt_frames}
    tol = tolerance_ns if tolerance_ns is not None else _default_tolerance_ns(src_ts)
    # Join: choose a target RGB frame, match the nearest source depth frame.
    tf, sf, dt = select_frames(src_ts, tgt_ts, source, tol, rgb_frame, None)

    src_intr = _intrinsics(source)
    tgt_intr = _intrinsics(target)

    depth = load_exr_channel(source / "raw" / f"{sf:06d}.exr")
    h, w = depth.shape[:2]
    src_cfg = load_sensor_config(source) or {}
    vv, uu = np.nonzero(valid_depth_mask(depth, src_cfg))
    # Reported (not masking) bound: config max_depth, legacy 1e4 fallback —
    # keeps the golden-pinned ``depth_max_cm`` record field unchanged.
    max_d = float(src_cfg.get("depth_config", {}).get("max_depth", 0)) or 1.0e4
    z = depth[vv, uu].astype(float)

    optical = geometry.backproject_depth(z, uu, vv, src_intr["fx"], src_intr["fy"],
                                         src_intr["cx"], src_intr["cy"])
    cam_ue = geometry.optical_to_ue_camera(optical)
    world = geometry.transform_points(cam_ue, _pose_matrix(source, sf))

    proj = geometry.project_world_to_rgb(world, _pose_matrix(target, tf), tgt_intr,
                                         tgt_intr["width"], tgt_intr["height"])

    if color_by == "rgb":
        import matplotlib.pyplot as plt
        # FIXME: a depth source with no rgb/ frame of this number (absent
        # stream, or a hole) raises an uncaught FileNotFoundError here, after
        # the back-projection; nothing checks for the stream up front.
        src_rgb = plt.imread(str(source / "rgb" / f"{sf:06d}.png"))
        proj["rgb"] = src_rgb[vv, uu, :3]  # per-point source color, aligned to depth

    record = {
        "session_dir": str(session_dir),
        "source_dir": str(source),
        "target_dir": str(target),
        "source_actor": _actor(source),
        "target_actor": _actor(target),
        "source_frame": sf,
        "target_frame": tf,
        "source_capture_end_ns": src_ts[sf],
        "target_capture_end_ns": tgt_ts[tf],
        "timestamp_delta_ns": int(dt),
        "tolerance_ns": int(tol),
        "depth_max_cm": max_d,
        "source_intrinsics": {k: src_intr[k] for k in ("fx", "fy", "cx", "cy")},
        "target_intrinsics": {k: tgt_intr[k] for k in ("fx", "fy", "cx", "cy")},
        "resolution": {"width": tgt_intr["width"], "height": tgt_intr["height"]},
        "counts": {
            "valid_depth": int(z.shape[0]),
            "in_front": int(proj["in_front"].sum()),
            "in_frame": int(proj["in_frame"].sum()),
        },
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reprojection.json").write_text(json.dumps(record, indent=2, sort_keys=True))

    if write_image:
        from rsforge.fusion.render import render_overlay
        img_path = out / "camcam_reprojection" / f"{tf:06d}.png"
        render_overlay(target / "rgb" / f"{tf:06d}.png", proj, img_path, color_by)
        record_img = str(img_path)
    else:
        record_img = None
    record["overlay_image"] = record_img
    return record
