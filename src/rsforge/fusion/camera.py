"""Per-target camera models: planar cameras and cube faces (spec §3).

A cube face is a genuine camera whose model the PLUGIN publishes —
``face_intrinsics`` + per-face ``rotation_offset`` in ``sensor_config.json``
(capture-input, §6.3-blessed; contrast: the cube CROSS's tile layout exists
only in lane code and is NOT an annotation target, spec §11).

Face pose composes ``M_face = R_offset @ M_sensor`` — offset applied FIRST, in
the sensor's local frame (faces are USceneCaptureComponent2D children set with
SetRelativeRotation, SceneCaptureCubeSensor.cpp:92). The order was settled by
rendering (rgb_PosZ = sky, rgb_NegZ = ground) and is pinned in
tests/test_fusion_camera.py via the pitch faces.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from rsforge.common.capture_reader import camera_model, pose_matrix
from rsforge.common.config import load_sensor_config
from rsforge.common.geometry import rotation_matrix_ue_4x4

_FACE_KEYS = ("fx", "fy", "cx", "cy", "width", "height")


def target_camera_model(sensor_dir: Union[str, Path], kind: str,
                        stream: Optional[str] = None):
    """Build the camera model and pose function of one target data stream.

    ``cam`` = ``{fx, fy, cx, cy, width, height}``; ``pose_fn(frame)`` -> the 4x4
    sensor->world pose of THAT stream's camera (for a cube face: the composed
    face pose). Planar kinds ignore ``stream`` and return the sensor model
    unchanged (``common.geometry`` semantics, reused not re-derived).

    A face's ``rotation_offset`` keys default to 0 when absent.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The sensor directory (holds ``sensor_config.json`` and ``metadata/``).
    kind : str
        The sensor's kind; only ``scenecapturecube`` is treated as faces.
    stream : Optional[str]
        For a cube: the face subfolder (e.g. ``rgb_NegX``). Ignored otherwise.
        Default None.

    Returns
    -------
    tuple
        ``(cam, pose_fn)``: the intrinsics dict and a callable from frame
        number to the 4x4 pose.

    Raises
    ------
    ValueError
        For a cube: if ``stream`` is not a declared face, or
        ``face_intrinsics`` lacks a key.
    """
    if kind != "scenecapturecube":
        return camera_model(sensor_dir), (lambda f: pose_matrix(sensor_dir, f))

    cfg = load_sensor_config(sensor_dir) or {}
    faces = {f.get("subfolder"): f for f in (cfg.get("faces") or [])
             if isinstance(f, dict) and f.get("subfolder")}
    if stream not in faces:
        raise ValueError(
            f"{Path(sensor_dir).name}: stream {stream!r} is not a declared cube "
            f"face; declared faces: {sorted(faces)}")
    fi = cfg.get("face_intrinsics") or {}
    missing = [k for k in _FACE_KEYS if k not in fi]
    if missing:
        raise ValueError(
            f"{Path(sensor_dir).name}: face_intrinsics lacks {missing} — the "
            "face camera model is unpublished and cannot be inferred")
    cam = {"fx": float(fi["fx"]), "fy": float(fi["fy"]),
           "cx": float(fi["cx"]), "cy": float(fi["cy"]),
           "width": int(fi["width"]), "height": int(fi["height"])}
    off = faces[stream].get("rotation_offset") or {}
    r_off = rotation_matrix_ue_4x4([off.get("pitch", 0.0), off.get("yaw", 0.0),
                                    off.get("roll", 0.0)])
    return cam, (lambda f: r_off @ pose_matrix(sensor_dir, f))
