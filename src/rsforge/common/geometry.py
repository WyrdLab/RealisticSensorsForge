"""Pure capture-frame coordinate math (no I/O) — UE/KITTI/optical conventions.

Lived in fusion/ until ADR 0003 d.6: this is capture-contract math (door 1),
which is why a lane (splat) legitimately needed it.

The chain (Lane Doctrine §6.4 exemplar ``pixel = K · inv(E_rgb) · T_lidar→world · p_lidar``):

    p_kitti  (RH, x-forward, meters)            LiDAR raw CSV
      -> p_ue_local = (kx*100, -ky*100, kz*100) invert KITTI export -> UE sensor-local cm
      -> p_world    = [p_ue_local, 1] @ M_lidar row-vector × row-major sensor->world
      -> p_cam_ue   = [p_world, 1] @ inv(M_rgb) world -> RGB sensor-local (UE LH)
      -> p_optical  = (cam_y, -cam_z, cam_x)    UE (x-fwd,y-right,z-up) -> optical (z-fwd,x-right,y-down)
      -> u = fx·(ox/oz)+cx,  v = fy·(oy/oz)+cy

Conventions are anchored to ``docs/contracts/capture-input.md`` and
``LiDARSensor.h:48-54``:
  * LiDAR CSV points are KITTI RH/meters: ``kitti = (ue_x/100, -ue_y/100, ue_z/100)``.
  * ``transform_matrix_4x4`` is row-major, UE left-handed Z-up centimetres,
    sensor->world, applied with UE's row-vector convention (``p_world = p_local @ M``,
    translation in row 3).

These functions are the proof's G3 guard: ``tests/test_common_geometry.py``
pins them against hand-derived expectations with deliberately separated poses,
so a bug that reuses one shared pose produces a wrong pixel and fails.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

# Centimetres per metre — the KITTI export divides UE cm by 100 (LiDARSensor.h).
_CM_PER_M = 100.0


def kitti_to_ue_local_cm(points_kitti_m: np.ndarray) -> np.ndarray:
    """Invert the KITTI export: sensor-local RH/metres -> UE LH/centimetres.

    ``kitti = (ue_x/100, -ue_y/100, ue_z/100)`` (LiDARSensor.h:48-54), so the
    inverse is ``ue = (kx*100, -ky*100, kz*100)``. Only the Y axis flips
    (handedness); X (forward) and Z (up) are pure scale.

    Parameters
    ----------
    points_kitti_m : np.ndarray
        (N, 3) LiDAR points, KITTI right-handed, metres.

    Returns
    -------
    np.ndarray
        (N, 3) float, UE sensor-local left-handed, centimetres.
    """
    p = np.asarray(points_kitti_m, dtype=float)
    return np.stack(
        [p[:, 0] * _CM_PER_M, -p[:, 1] * _CM_PER_M, p[:, 2] * _CM_PER_M], axis=1
    )


def transform_points(points: np.ndarray, matrix4x4: np.ndarray) -> np.ndarray:
    """Apply a UE 4x4 transform with the row-vector convention (``p' = [p,1] @ M``).

    ``matrix4x4`` is the metadata ``transform_matrix_4x4`` reshaped to (4,4)
    (row-major; translation in row 3). De-homogenises by the resulting w (1.0
    for the affine UE transforms, but kept general).

    Parameters
    ----------
    points : np.ndarray
        (N, 3) points.
    matrix4x4 : np.ndarray
        (4, 4) transform, row-vector convention.

    Returns
    -------
    np.ndarray
        (N, 3) float, the transformed points (same length units as the
        matrix's translation, UE centimetres for capture poses).
    """
    p = np.asarray(points, dtype=float)
    M = np.asarray(matrix4x4, dtype=float)
    h = np.concatenate([p, np.ones((len(p), 1))], axis=1)
    out = h @ M
    return out[:, :3] / out[:, 3:4]


def world_to_camera_local(points_world: np.ndarray, m_rgb4x4: np.ndarray) -> np.ndarray:
    """Map world points to RGB sensor-local (UE LH) via ``inv(E_rgb)``.

    Parameters
    ----------
    points_world : np.ndarray
        (N, 3) world points, UE centimetres.
    m_rgb4x4 : np.ndarray
        (4, 4) camera ``transform_matrix_4x4`` (sensor -> world).

    Returns
    -------
    np.ndarray
        (N, 3) float, camera-local UE axes (X fwd, Y right, Z up), cm.

    Raises
    ------
    ValueError
        If the camera extrinsic is non-invertible (degenerate pose — fail loud,
        doctrine §5).
    """
    M = np.asarray(m_rgb4x4, dtype=float)
    try:
        inv = np.linalg.inv(M)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"RGB extrinsic matrix is non-invertible: {exc}") from exc
    return transform_points(points_world, inv)


def ue_camera_to_optical(points_cam_ue: np.ndarray) -> np.ndarray:
    """Map UE camera-local (X fwd, Y right, Z up) to optical (X right, Y down, Z fwd).

    Parameters
    ----------
    points_cam_ue : np.ndarray
        (N, 3) camera-local points, UE axes.

    Returns
    -------
    np.ndarray
        (N, 3) float, optical axes, same units.
    """
    p = np.asarray(points_cam_ue, dtype=float)
    return np.stack([p[:, 1], -p[:, 2], p[:, 0]], axis=1)


def optical_to_ue_camera(points_optical: np.ndarray) -> np.ndarray:
    """Map optical points to UE camera-local; the inverse of ``ue_camera_to_optical``.

    ``ue_camera_to_optical`` maps ``(x,y,z)_ue -> (y, -z, x)``; inverting,
    ``(ox,oy,oz) -> (oz, ox, -oy)``.

    Parameters
    ----------
    points_optical : np.ndarray
        (N, 3) points, optical axes.

    Returns
    -------
    np.ndarray
        (N, 3) float, UE camera-local axes, same units.
    """
    p = np.asarray(points_optical, dtype=float)
    return np.stack([p[:, 2], p[:, 0], -p[:, 1]], axis=1)


def backproject_depth(depth_values: np.ndarray, us: np.ndarray, vs: np.ndarray,
                      fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Back-project pixels + **planar** depth (optical z) to optical-frame points.

    For pixel ``(u,v)`` with planar depth ``z`` (distance along the optical
    axis), the optical-frame point is ``((u-cx)/fx·z, (v-cy)/fy·z, z)``. This is
    the inverse of ``project_to_pixels`` for the same intrinsics. Compose with
    ``optical_to_ue_camera`` + ``transform_points`` to reach world.

    NOTE: assumes planar z-depth. If the source stores radial range instead, the
    reprojection will not align — verify on the artifact and switch if needed.

    Parameters
    ----------
    depth_values : np.ndarray
        (N,) planar depth per kept pixel (the RS depth EXR is planar optical-z
        in centimetres).
    us : np.ndarray
        (N,) pixel x, parallel to ``depth_values``.
    vs : np.ndarray
        (N,) pixel y, parallel to ``depth_values``.
    fx : float
        Focal length x, pixels.
    fy : float
        Focal length y, pixels.
    cx : float
        Principal point x, pixels.
    cy : float
        Principal point y, pixels.

    Returns
    -------
    np.ndarray
        (N, 3) float optical-frame points, in the depth's units.
    """
    z = np.asarray(depth_values, dtype=float)
    x = (np.asarray(us, dtype=float) - cx) / fx * z
    y = (np.asarray(vs, dtype=float) - cy) / fy * z
    return np.stack([x, y, z], axis=1)


def project_to_pixels(points_optical: np.ndarray, fx: float, fy: float,
                      cx: float, cy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project optical-frame points through a pinhole.

    A point at ``depth == 0`` yields ``inf`` (or ``nan``) pixels, and one
    behind the camera (``depth < 0``) a mirrored pixel; the caller culls both
    via the depth sign.

    Parameters
    ----------
    points_optical : np.ndarray
        (N, 3) points, optical axes.
    fx : float
        Focal length x, pixels.
    fy : float
        Focal length y, pixels.
    cx : float
        Principal point x, pixels.
    cy : float
        Principal point y, pixels.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(u, v, depth)``, each (N,) float; ``depth`` is optical z in the units
        of the input points (UE-cm throughout rsforge's fusion chain).
    """
    p = np.asarray(points_optical, dtype=float)
    oz = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * (p[:, 0] / oz) + cx
        v = fy * (p[:, 1] / oz) + cy
    return u, v, oz


def lidar_to_world(points_kitti_m: np.ndarray, m_lidar4x4: np.ndarray) -> np.ndarray:
    """Place LiDAR CSV points (KITTI RH/m) in world (UE LH/cm) by this frame's pose.

    Separated out so a multi-frame sweep can place each half-sweep frame's points
    in world using its **own** pose before they are combined (G3 — intra-sweep
    motion is handled by per-frame poses, never one shared pose).

    Parameters
    ----------
    points_kitti_m : np.ndarray
        (N, 3) LiDAR points, KITTI right-handed, metres.
    m_lidar4x4 : np.ndarray
        (4, 4) LiDAR ``transform_matrix_4x4`` for this frame.

    Returns
    -------
    np.ndarray
        (N, 3) float world points, UE centimetres.
    """
    return transform_points(kitti_to_ue_local_cm(points_kitti_m), m_lidar4x4)


def project_world_to_rgb(points_world: np.ndarray,
                         m_rgb4x4: np.ndarray,
                         intrinsics: dict,
                         width: int,
                         height: int) -> dict:
    """Project world-space points into the RGB frame.

    Mask semantics: ``in_front`` = depth > 0; ``in_frame`` = in_front AND pixel
    within ``[0,width) x [0,height)``.

    Parameters
    ----------
    points_world : np.ndarray
        (N, 3) world points, UE centimetres.
    m_rgb4x4 : np.ndarray
        (4, 4) camera ``transform_matrix_4x4`` for the matched frame.
    intrinsics : dict
        ``fx``, ``fy``, ``cx``, ``cy`` in pixels.
    width : int
        Image width, pixels.
    height : int
        Image height, pixels.

    Returns
    -------
    dict
        ``u``, ``v`` (pixels), ``depth`` (optical z, cm), and the boolean
        ``in_front`` and ``in_frame`` masks; each (N,).

    Raises
    ------
    ValueError
        If the camera extrinsic is non-invertible (from
        :func:`world_to_camera_local`).
    """  # noqa: DOC502 -- raised by world_to_camera_local
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])

    cam = world_to_camera_local(points_world, m_rgb4x4)
    optical = ue_camera_to_optical(cam)
    u, v, depth = project_to_pixels(optical, fx, fy, cx, cy)

    in_front = depth > 0
    in_frame = in_front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return {
        "u": u, "v": v, "depth": depth,
        "in_front": in_front, "in_frame": in_frame,
    }


def project_lidar_to_rgb(points_kitti_m: np.ndarray,
                         m_lidar4x4: np.ndarray,
                         m_rgb4x4: np.ndarray,
                         intrinsics: dict,
                         width: int,
                         height: int) -> dict:
    """Run the full single-frame LiDAR -> RGB pixel chain.

    Equivalent to ``project_world_to_rgb(lidar_to_world(...), ...)``.

    Parameters
    ----------
    points_kitti_m : np.ndarray
        (N, 3) LiDAR points, KITTI right-handed, metres.
    m_lidar4x4 : np.ndarray
        The LiDAR stream's own matched-frame ``transform_matrix_4x4``.
    m_rgb4x4 : np.ndarray
        The RGB stream's own matched-frame ``transform_matrix_4x4`` (never a
        shared pose, G3).
    intrinsics : dict
        The RGB ``sensor_config.json`` ``intrinsics`` block (``fx, fy, cx,
        cy``, pixels).
    width : int
        Image width, pixels.
    height : int
        Image height, pixels.

    Returns
    -------
    dict
        As :func:`project_world_to_rgb`: per-point ``u``, ``v``, ``depth``
        and the ``in_front`` / ``in_frame`` masks.
    """
    world = lidar_to_world(points_kitti_m, m_lidar4x4)
    return project_world_to_rgb(world, m_rgb4x4, intrinsics, width, height)


def rotation_matrix_ue(pyr: ArrayLike) -> np.ndarray:
    """Build the 3x3 row-vector rotation matrix of a UE FRotator.

    Rows 0/1/2 are the rotated X (forward) / Y (right) / Z (up) axes — the same
    matrix the capture exports as ``extrinsics.transform_matrix_4x4`` (pinned
    against real metadata in tests/test_fusion_obb.py). Capture-contract math;
    moved here from fusion/obb.py by ADR 0003 d.6.

    Parameters
    ----------
    pyr : ArrayLike
        ``(pitch, yaw, roll)`` in degrees.

    Returns
    -------
    np.ndarray
        (3, 3) float rotation matrix.
    """
    p, y, r = np.radians(np.asarray(pyr, dtype=float))
    sp, cp = np.sin(p), np.cos(p)
    sy, cy = np.sin(y), np.cos(y)
    sr, cr = np.sin(r), np.cos(r)
    return np.array([
        [cp * cy,                   cp * sy,                  sp],
        [sr * sp * cy - cr * sy,    sr * sp * sy + cr * cy,   -sr * cp],
        [-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy,   cr * cp],
    ])


def rotation_matrix_ue_4x4(pyr: ArrayLike) -> np.ndarray:
    """Embed :func:`rotation_matrix_ue` in a 4x4 (row-vector convention).

    Parameters
    ----------
    pyr : ArrayLike
        ``(pitch, yaw, roll)`` in degrees.

    Returns
    -------
    np.ndarray
        (4, 4) float, rotation in the top-left 3x3, no translation.
    """
    m = np.eye(4)
    m[:3, :3] = rotation_matrix_ue(pyr)
    return m


def pyr_from_rotation_matrix(m: ArrayLike) -> np.ndarray:
    """Invert :func:`rotation_matrix_ue`: 3x3 -> (pitch, yaw, roll) degrees.

    Reads straight off the closed form in ``rotation_matrix_ue``::

        m[0,2] =  sin(p)                 -> pitch
        m[0,0], m[0,1] = cos(p)*(cy, sy) -> yaw
        m[1,2], m[2,2] = cos(p)*(-sr, cr)-> roll

    Needed because composing a component's relative rotation with its actor's
    yields a MATRIX, while the annotation schema's ``box_3d`` carries
    ``rotation_pyr``. New coordinate math, so it is proved the way this project
    requires: by reproducing an already-validated reference to machine precision
    (``rotation_matrix_ue(pyr_from_rotation_matrix(M)) == M``), not by reasoning
    about it — see tests/test_common_geometry.py.

    At gimbal lock (``|sin(p)| == 1``) yaw and roll are not separable; roll is
    pinned to 0 and yaw absorbs the combined rotation. That is a genuine
    degeneracy of Euler angles, not a defect: the resulting matrix still
    round-trips exactly.

    Parameters
    ----------
    m : ArrayLike
        (3, 3) rotation matrix, row-vector convention.

    Returns
    -------
    np.ndarray
        ``(pitch, yaw, roll)`` in degrees, float.
    """
    m = np.asarray(m, dtype=float)
    sp = float(np.clip(m[0, 2], -1.0, 1.0))
    p = np.arcsin(sp)
    if abs(sp) > 1.0 - 1e-12:          # cos(p) ~ 0 — yaw and roll degenerate
        y = np.arctan2(-m[1, 0], m[1, 1])
        r = 0.0
    else:
        y = np.arctan2(m[0, 1], m[0, 0])
        r = np.arctan2(-m[1, 2], m[2, 2])
    return np.degrees(np.array([p, y, r]))
