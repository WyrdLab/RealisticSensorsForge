"""Unit tests for the LiDAR->RGB coordinate chain (fusion proof, doctrine §6.4).

This is the **G3 guard**: the SimpleScene characterization test cannot catch a
shared-pose or frame-number-equality bug (its matched frames share an identical
timestamp and the sensors are near-boresighted), so these tests use deliberately
separated LiDAR/camera poses with hand-derived expected pixels. A bug that reuses
one shared pose, drops the KITTI inversion, or transposes the matrix order yields
a wrong pixel and fails here.
"""
import numpy as np
import pytest

from rsforge.common import geometry as G


def _translation_matrix(tx, ty, tz):
    """UE row-vector 4x4 with identity rotation and translation in row 3."""
    M = np.eye(4)
    M[3, :3] = [tx, ty, tz]
    return M


def test_full_chain_hand_derived_separated_poses():
    """Hand-computed point through the full chain with distinct LiDAR/RGB poses.

    LiDAR at world (100,50,20); camera at world (200,0,0) — deliberately apart.
    kitti point (2.0, -0.5, 0.2) m
      -> ue_local (200, 50, 20) cm
      -> world    (300, 100, 40)        [+ lidar translation]
      -> cam      (100, 100, 40)        [- camera translation]
      -> optical  (100, -40, 100)       [(y, -z, x)]
      -> u = 100*(100/100)+320 = 420 ;  v = 100*(-40/100)+240 = 200
    """
    intr = {"fx": 100, "fy": 100, "cx": 320, "cy": 240}
    m_lidar = _translation_matrix(100, 50, 20)
    m_rgb = _translation_matrix(200, 0, 0)
    pts = np.array([[2.0, -0.5, 0.2]])

    out = G.project_lidar_to_rgb(pts, m_lidar, m_rgb, intr, width=640, height=480)

    assert out["depth"][0] == pytest.approx(100.0)
    assert out["u"][0] == pytest.approx(420.0)
    assert out["v"][0] == pytest.approx(200.0)
    assert bool(out["in_front"][0]) is True
    assert bool(out["in_frame"][0]) is True


def test_shared_pose_bug_would_fail():
    """Using the camera pose for the LiDAR transform must change the result.

    Guards G3: the two poses are distinct, so substituting one for the other
    moves the projected pixel. (If this assertion ever holds, the poses are not
    actually distinct and the full-chain test is not a real G3 guard.)
    """
    intr = {"fx": 100, "fy": 100, "cx": 320, "cy": 240}
    m_lidar = _translation_matrix(100, 50, 20)
    m_rgb = _translation_matrix(200, 0, 0)
    pts = np.array([[2.0, -0.5, 0.2]])

    correct = G.project_lidar_to_rgb(pts, m_lidar, m_rgb, intr, 640, 480)
    shared = G.project_lidar_to_rgb(pts, m_rgb, m_rgb, intr, 640, 480)  # bug: shared pose

    assert (correct["u"][0], correct["v"][0]) != (shared["u"][0], shared["v"][0])


def test_project_world_to_rgb_matches_decomposition():
    """``project_lidar_to_rgb`` == ``project_world_to_rgb(lidar_to_world(...))``.

    Pins the refactor that lets a sweep place each frame's points in world by its
    own pose before combining. Reuses the hand-derived case: world (300,100,40)
    -> cam (100,100,40) -> pixel (420,200).
    """
    intr = {"fx": 100, "fy": 100, "cx": 320, "cy": 240}
    m_lidar = _translation_matrix(100, 50, 20)
    m_rgb = _translation_matrix(200, 0, 0)
    pts = np.array([[2.0, -0.5, 0.2]])

    world = G.lidar_to_world(pts, m_lidar)
    np.testing.assert_allclose(world[0], [300, 100, 40])

    via_world = G.project_world_to_rgb(world, m_rgb, intr, 640, 480)
    direct = G.project_lidar_to_rgb(pts, m_lidar, m_rgb, intr, 640, 480)
    assert via_world["u"][0] == pytest.approx(420.0)
    assert via_world["v"][0] == pytest.approx(200.0)
    np.testing.assert_allclose(via_world["u"], direct["u"])
    np.testing.assert_allclose(via_world["v"], direct["v"])


def test_transform_points_row_vector_order():
    """A 90-degree yaw built for the row-vector convention maps X->Y, Y->-X.

    Pins ``p' = [p,1] @ M`` (not ``M @ p``): with M's rows as the mapped basis,
    [1,0,0] @ M = M[0]. A transposed application would give M's first column.
    """
    M = np.eye(4)
    M[0, :3] = [0, 1, 0]   # local +X -> world +Y
    M[1, :3] = [-1, 0, 0]  # local +Y -> world -X
    M[2, :3] = [0, 0, 1]
    out = G.transform_points(np.array([[1.0, 0.0, 0.0]]), M)
    np.testing.assert_allclose(out[0], [0, 1, 0], atol=1e-9)


def test_kitti_inversion_flips_only_y():
    """kitti (1,1,1) m -> UE (100,-100,100) cm: only Y flips sign."""
    out = G.kitti_to_ue_local_cm(np.array([[1.0, 1.0, 1.0]]))
    np.testing.assert_allclose(out[0], [100.0, -100.0, 100.0])


def test_point_behind_camera_culled():
    """A point behind the camera (optical z<=0) is not in_front nor in_frame."""
    intr = {"fx": 100, "fy": 100, "cx": 320, "cy": 240}
    ident = np.eye(4)
    pts = np.array([[-1.0, 0.0, 0.0]])  # kitti x<0 -> behind (forward is +x)
    out = G.project_lidar_to_rgb(pts, ident, ident, intr, 640, 480)
    assert bool(out["in_front"][0]) is False
    assert bool(out["in_frame"][0]) is False


def test_point_in_front_but_out_of_frame_culled():
    """In front of the camera but projecting outside the image bounds."""
    intr = {"fx": 100, "fy": 100, "cx": 320, "cy": 240}
    ident = np.eye(4)
    pts = np.array([[1.0, 5.0, 0.0]])  # large lateral offset -> u far negative
    out = G.project_lidar_to_rgb(pts, ident, ident, intr, 640, 480)
    assert bool(out["in_front"][0]) is True
    assert bool(out["in_frame"][0]) is False


def test_degenerate_camera_extrinsic_raises():
    """A non-invertible RGB extrinsic fails loudly (doctrine §5)."""
    with pytest.raises(ValueError, match="non-invertible"):
        G.world_to_camera_local(np.array([[1.0, 2.0, 3.0]]), np.zeros((4, 4)))


# --- camera-to-camera reprojection (depth back-projection) ---------------------

def test_optical_camera_roundtrip():
    """optical -> ue-camera -> optical is identity (the inverse swap is correct)."""
    pts = np.array([[10.0, 0.0, 10.0], [3.0, -4.0, 7.0], [-2.0, 5.0, 1.0]])
    back = G.ue_camera_to_optical(G.optical_to_ue_camera(pts))
    np.testing.assert_allclose(back, pts, atol=1e-9)


def test_backproject_is_inverse_of_projection():
    """project_to_pixels then backproject_depth recovers the optical point.

    Hand check: optical (10,0,10) with fx=fy=100,cx=320,cy=240 ->
    u = 100*(10/10)+320 = 420, v = 240; backproject (420,240,depth=10) -> (10,0,10).
    """
    fx, fy, cx, cy = 100.0, 100.0, 320.0, 240.0
    optical = np.array([[10.0, 0.0, 10.0], [3.0, -4.0, 7.0]])
    u, v, depth = G.project_to_pixels(optical, fx, fy, cx, cy)
    assert u[0] == pytest.approx(420.0)
    assert v[0] == pytest.approx(240.0)
    recovered = G.backproject_depth(depth, u, v, fx, fy, cx, cy)
    np.testing.assert_allclose(recovered, optical, atol=1e-9)


def test_camcam_full_roundtrip_same_pose():
    """Back-project a depth pixel and re-project through the SAME camera pose.

    With one shared pose the pixel must return to itself (a sanity floor); the
    real cross-camera parallax is exercised by the MultiCamera characterization.
    """
    fx, fy, cx, cy = 100.0, 100.0, 320.0, 240.0
    intr = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
    m = _translation_matrix(50, -30, 20)  # arbitrary camera pose
    u0, v0, z0 = np.array([400.0]), np.array([260.0]), np.array([12.0])

    optical = G.backproject_depth(z0, u0, v0, fx, fy, cx, cy)
    cam_ue = G.optical_to_ue_camera(optical)
    world = G.transform_points(cam_ue, m)
    proj = G.project_world_to_rgb(world, m, intr, 640, 480)

    assert proj["u"][0] == pytest.approx(u0[0])
    assert proj["v"][0] == pytest.approx(v0[0])
    assert proj["depth"][0] == pytest.approx(z0[0])


# ── pyr_from_rotation_matrix: the inverse, proved not argued ────────────────

def test_pyr_from_rotation_matrix_round_trips():
    """New coordinate math is proved by reproducing an already-validated
    reference to machine precision (the Mind's rule), never by reasoning about
    the derivation. rotation_matrix_ue is that reference — it is itself pinned
    against the plugin's own exported transform_matrix_4x4.

    Euler angles are not unique, so the round-trip is asserted on the MATRIX,
    not on the angles: R(inv(R(pyr))) == R(pyr).
    """
    from rsforge.common.geometry import pyr_from_rotation_matrix, rotation_matrix_ue

    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(2000):
        pyr = rng.uniform(-180, 180, 3)
        pyr[0] = rng.uniform(-89.9, 89.9)          # away from gimbal lock
        m = rotation_matrix_ue(pyr)
        worst = max(worst, float(np.abs(rotation_matrix_ue(
            pyr_from_rotation_matrix(m)) - m).max()))
    assert worst < 1e-12, worst


def test_pyr_from_rotation_matrix_at_gimbal_lock():
    """|sin(pitch)| == 1 makes yaw and roll inseparable. That is a real property
    of Euler angles, not a defect — the recovered angles must still rebuild the
    SAME matrix, which is the only thing downstream consumes."""
    from rsforge.common.geometry import pyr_from_rotation_matrix, rotation_matrix_ue

    for pitch in (90.0, -90.0):
        for yaw, roll in ((33.0, 0.0), (0.0, 47.0), (12.0, 25.0)):
            m = rotation_matrix_ue([pitch, yaw, roll])
            back = rotation_matrix_ue(pyr_from_rotation_matrix(m))
            assert np.allclose(back, m, atol=1e-12), (pitch, yaw, roll)


def test_pyr_from_rotation_matrix_inverts_the_composed_case():
    """The case this function exists for: a component's relative rotation
    composed with its actor's. Vehicle_run1's SM_Fork carries ~90 deg yaw."""
    from rsforge.common.geometry import pyr_from_rotation_matrix, rotation_matrix_ue

    rel = rotation_matrix_ue([0, 89.99999930282691, 0])
    for actor_yaw in (0.0, 37.5, 90.0, 180.0, -123.4):
        m = rel @ rotation_matrix_ue([0, actor_yaw, 0])
        assert np.allclose(rotation_matrix_ue(pyr_from_rotation_matrix(m)), m,
                           atol=1e-12), actor_yaw
