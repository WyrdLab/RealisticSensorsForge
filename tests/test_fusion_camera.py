"""Unit guards for fusion.camera — per-target camera models incl. cube faces.

Cube face pose = R_offset @ M_sensor: offset applied FIRST, in the sensor's
local frame (SceneCaptureCubeSensor.cpp:92). Yaw offsets commute with this
rig's yaw=180 and cannot discriminate the order — the PITCH faces can: under
the correct order PosZ's composed forward is world +Z (the rendered rgb_PosZ
is sky); under the wrong order it is world -Z.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rsforge.fusion.camera import target_camera_model

FIX = Path(__file__).parent / "fixtures" / "captures" / "SimpleSceneOBB"
SENSORS = FIX / "SensorSystem" / "BP_TestSensor"
CUBE = SENSORS / "SceneCaptureCubeSensor"
PLANAR = SENSORS / "SceneCaptureSensor"


def test_planar_camera_unchanged():
    cam, pose_fn = target_camera_model(PLANAR, "scenecapture", "rgb")
    assert (cam["width"], cam["height"]) == (640, 480)
    m = pose_fn(150)
    meta = json.loads((PLANAR / "metadata" / "000150.json").read_text())
    assert np.allclose(m, np.array(meta["extrinsics"]["transform_matrix_4x4"])
                       .reshape(4, 4))


def test_cube_face_model_from_face_intrinsics():
    cam, _ = target_camera_model(CUBE, "scenecapturecube", "rgb_NegX")
    assert cam == {"fx": 256.0, "fy": 256.0, "cx": 256.0, "cy": 256.0,
                   "width": 512, "height": 512}


def test_negx_face_pose_equals_planar():
    """spec §9: NegX (zero offset) composed pose == the planar camera's pose to
    max|diff| = 0.0 — the two sensors share the rig. THE fixture's misaligned
    target differs only in intrinsics/resolution."""
    _, cube_pose = target_camera_model(CUBE, "scenecapturecube", "rgb_NegX")
    _, planar_pose = target_camera_model(PLANAR, "scenecapture", "rgb")
    for f in (1, 150, 300):
        assert np.abs(cube_pose(f) - planar_pose(f)).max() == 0.0, f


def test_cube_face_pose_composition_order():
    """spec §9: order B (M_sensor @ R_offset) fails here. With sensor pyr
    [0,180,0], the CORRECT composition points PosZ's forward at world +Z (sky)
    and NegZ's at world -Z (ground) — settled by rendering in the 2026-07-09 box-annotation v2 review."""
    for stream, expect in (("rgb_PosZ", [0, 0, 1]), ("rgb_NegZ", [0, 0, -1])):
        _, pose_fn = target_camera_model(CUBE, "scenecapturecube", stream)
        forward = pose_fn(150)[0, :3]      # row 0 = rotated X axis = forward
        assert np.allclose(forward, expect, atol=1e-6), (stream, forward)


def test_unknown_face_stream_raises():
    with pytest.raises(ValueError, match="not a declared cube face"):
        target_camera_model(CUBE, "scenecapturecube", "rgb_Bogus")
