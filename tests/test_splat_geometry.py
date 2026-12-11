"""Unit tests for the UE -> COLMAP / Nerfstudio pose math (splat export).

The **G3 guard** for splat export: the COLMAP world->camera pose ``(R, t)`` must
reproduce, pixel-for-pixel, the *already-validated* ``common.geometry`` chain
(``project_world_to_rgb``, itself golden-guarded). A wrong handedness flip,
axis remap, or cm/m scale moves the projected pixel and fails here — so the
composition is pinned against an independent, trusted projector rather than only
hand-derived numbers.
"""
import numpy as np
import pytest

from rsforge.common import geometry as FG
from rsforge.splat import geometry as SG


def _yaw_pitch_pose(yaw_deg, pitch_deg, origin):
    """A proper-orthonormal UE row-vector extrinsic (rows = camera basis in world).

    Built directly in the row-vector convention so ``M[:3,:3]`` rows are the
    camera +X/+Y/+Z axes expressed in world and ``M[3,:3]`` is the origin.
    """
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    Rz = np.array([[np.cos(y), np.sin(y), 0], [-np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, -np.sin(p)], [0, 1, 0], [np.sin(p), 0, np.cos(p)]])
    M = np.eye(4)
    M[:3, :3] = Ry @ Rz
    M[3, :3] = origin
    return M


def _pinhole(optical, fx, fy, cx, cy):
    return np.stack([fx * optical[:, 0] / optical[:, 2] + cx,
                     fy * optical[:, 1] / optical[:, 2] + cy], axis=1)


def test_colmap_pose_reproduces_fusion_projection():
    """``(R, t)`` + pinhole == ``project_world_to_rgb`` for arbitrary world points.

    The cross-check that makes the composition trustworthy (G3). Uses a non-axis-
    aligned pose so any sign/axis error in ``S·R_ue·D`` surfaces.
    """
    intr = {"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 240.0}
    M = _yaw_pitch_pose(35.0, -12.0, origin=[120.0, -40.0, 260.0])

    # world points (UE cm), in front of the camera
    pts_ue = np.array([[ -50.0, 30.0, 280.0], [ -120.0, -40.0, 320.0],
                       [ -200.0, 10.0, 250.0], [ -80.0, 60.0, 305.0]])

    fusion = FG.project_world_to_rgb(pts_ue, M, intr, width=640, height=480)
    uv_fusion = np.stack([fusion["u"], fusion["v"]], axis=1)

    qvec, t = SG.ue_extrinsic_to_colmap_pose(M)
    R = SG.quaternion_to_rotation_matrix(qvec)
    Xw_rh = SG.ue_world_to_rh_meters(pts_ue)          # same RH metre frame
    optical = (R @ Xw_rh.T).T + t                     # X_cam = R X + t
    uv_colmap = _pinhole(optical, **intr)

    np.testing.assert_allclose(uv_colmap, uv_fusion, atol=1e-9)


def test_colmap_rotation_is_proper():
    """``R = S·R_ue·D`` is a proper rotation (det +1, orthonormal) — a valid quat."""
    M = _yaw_pitch_pose(50.0, 20.0, origin=[10.0, 20.0, 30.0])
    qvec, _ = SG.ue_extrinsic_to_colmap_pose(M)
    R = SG.quaternion_to_rotation_matrix(qvec)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_camera_centre_is_phi_of_origin():
    """COLMAP camera centre ``C = -R^T t`` equals ``Phi(origin)`` (RH metres)."""
    origin = np.array([200.0, -150.0, 80.0])
    M = _yaw_pitch_pose(-40.0, 8.0, origin=origin)
    qvec, t = SG.ue_extrinsic_to_colmap_pose(M)
    R = SG.quaternion_to_rotation_matrix(qvec)
    centre = -R.T @ t
    np.testing.assert_allclose(centre, SG.ue_world_to_rh_meters(origin[None, :])[0],
                               atol=1e-9)


def test_phi_flips_only_y_and_scales():
    """Phi: UE (100,200,300) cm -> RH (1, -2, 3) m (Y flip + cm->m)."""
    out = SG.ue_world_to_rh_meters(np.array([[100.0, 200.0, 300.0]]))
    np.testing.assert_allclose(out[0], [1.0, -2.0, 3.0])


def test_quaternion_roundtrip_and_normalisation():
    """matrix->quat->matrix is identity; quat is unit-norm with qw >= 0."""
    M = _yaw_pitch_pose(123.0, -33.0, origin=[0.0, 0.0, 0.0])
    R_ue, _ = SG._extrinsic_parts(M)
    R = SG._S @ R_ue @ SG._D
    q = SG.rotation_matrix_to_quaternion(R)
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert q[0] >= 0.0
    np.testing.assert_allclose(SG.quaternion_to_rotation_matrix(q), R, atol=1e-9)


def test_nerfstudio_c2w_inverts_colmap_pose():
    """The OpenGL c2w shares the camera centre and is OpenCV c2w with Y/Z flipped."""
    M = _yaw_pitch_pose(27.0, 15.0, origin=[60.0, -20.0, 140.0])
    qvec, t = SG.ue_extrinsic_to_colmap_pose(M)
    R = SG.quaternion_to_rotation_matrix(qvec)
    C = -R.T @ t

    c2w = SG.ue_extrinsic_to_c2w_opengl(M)
    np.testing.assert_allclose(c2w[:3, 3], C, atol=1e-9)               # shared centre
    np.testing.assert_allclose(c2w[:3, :3], R.T @ np.diag([1, -1, -1]), atol=1e-9)
    np.testing.assert_allclose(c2w[3], [0, 0, 0, 1], atol=1e-12)


def test_scale_in_extrinsic_fails_loud():
    """A scaled (non-orthonormal) rotation block raises (doctrine §5)."""
    M = np.eye(4)
    M[:3, :3] = np.diag([2.0, 1.0, 1.0])   # scale -> not a rotation
    with pytest.raises(ValueError, match="orthonormal"):
        SG.ue_extrinsic_to_colmap_pose(M)


def test_rh_meters_to_ue_world_round_trip():
    from rsforge.splat.geometry import rh_meters_to_ue_world, ue_world_to_rh_meters
    pts_cm = np.array([[123.4, -56.7, 890.1], [0.0, 0.0, 0.0], [-1.0, 2.0, -3.0]])
    assert np.allclose(rh_meters_to_ue_world(ue_world_to_rh_meters(pts_cm)), pts_cm)
    pts_m = np.array([[1.0, 2.0, 3.0]])
    assert np.allclose(ue_world_to_rh_meters(rh_meters_to_ue_world(pts_m)), pts_m)


def test_inverse_phi_reprojects_identically():
    """A UE world point pushed through Phi and back projects to the same pixel
    (the mind rule: pin new coordinate math against the validated projector)."""
    from rsforge.common.geometry import project_world_to_rgb
    from rsforge.splat.geometry import rh_meters_to_ue_world, ue_world_to_rh_meters
    M = np.eye(4)                      # camera at origin, +X forward (UE)
    intr = {"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 240.0}
    world_cm = np.array([[500.0, 30.0, -20.0]])
    a = project_world_to_rgb(world_cm, M, intr, 640, 480)
    b = project_world_to_rgb(rh_meters_to_ue_world(ue_world_to_rh_meters(world_cm)),
                             M, intr, 640, 480)
    assert np.allclose(a["u"], b["u"]) and np.allclose(a["v"], b["v"])
    assert np.allclose(a["depth"], b["depth"])
