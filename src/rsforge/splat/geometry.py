"""Pure coordinate math: UE capture pose / cloud -> COLMAP & Nerfstudio inputs.

Composes on ``common.geometry`` (the validated UE↔optical chain). Both the camera
centres and the LiDAR cloud are placed in **one** right-handed metre world via

    Phi(p) = (p_x, -p_y, p_z) / 100        # UE LH cm -> RH m  (Y-flip + cm->m)

so cameras and points share a frame (COLMAP requires this).

Camera pose — COLMAP stores **world->camera** in the OpenCV optical convention
(X right, Y down, Z forward), as ``X_cam = R · X_world + t``:

    R = S · R_ue · D      S = UE-camera->optical linear map (det -1, the same
                              swap as ``common.geometry.ue_camera_to_optical``)
                          D = diag(1,-1,1)            (det -1)   => det(R) = +1
    C = Phi(O)            camera centre in the RH metre world
    t = -R · C

where ``R_ue = M[:3,:3]`` (rows = the camera basis vectors in world) and
``O = M[3,:3]`` (camera origin, UE cm) come from the metadata
``transform_matrix_4x4`` (row-major, UE row-vector convention; capture-input
contract §3). Verified to machine precision against ``project_world_to_rgb`` on
SimpleScene — see ``tests/test_splat_geometry.py`` (the G3-equivalent guard):
projecting any world point through ``(R, t)`` + the same pinhole reproduces the
fusion projection's pixel exactly.

Nerfstudio ``transforms.json`` wants **camera-to-world** in the OpenGL convention
(X right, Y up, Z back). That is the COLMAP pose inverted, with the camera Y/Z
axes flipped: ``c2w_gl = [R^T · diag(1,-1,-1) | C]``.
"""
from __future__ import annotations

import numpy as np

# UE-camera (X fwd, Y right, Z up) -> optical (X right, Y down, Z fwd). Column
# operator: S @ (x,y,z)^T = (y, -z, x)^T. Same swap as ue_camera_to_optical, det -1.
_S = np.array([[0.0, 1.0, 0.0],
               [0.0, 0.0, -1.0],
               [1.0, 0.0, 0.0]])

# UE world (LH) -> RH world: flip Y. Self-inverse, det -1.
_D = np.diag([1.0, -1.0, 1.0])

# OpenCV camera -> OpenGL camera: flip Y (down->up) and Z (fwd->back).
_GL = np.diag([1.0, -1.0, -1.0])

_CM_PER_M = 100.0


def ue_world_to_rh_meters(points_world_ue_cm: np.ndarray) -> np.ndarray:
    """Apply Phi: UE world points (LH, cm) to right-handed metres (Y-flip, /100).

    Parameters
    ----------
    points_world_ue_cm : np.ndarray
        (N, 3) points, UE world, cm.

    Returns
    -------
    np.ndarray
        (N, 3) float64 ``(x, -y, z) / 100``.
    """
    p = np.asarray(points_world_ue_cm, dtype=float)
    return np.stack([p[:, 0], -p[:, 1], p[:, 2]], axis=1) / _CM_PER_M


def rh_meters_to_ue_world(points_rh_m: np.ndarray) -> np.ndarray:
    """Invert Phi: RH metres (splat/COLMAP world) to UE world (LH, cm).

    Standard splat PLYs live in the RH-metre frame; all z-testing against GT
    depth happens in UE cm (arch review 2026-07-02: the silent-100x vector).

    Parameters
    ----------
    points_rh_m : np.ndarray
        (N, 3) points, RH metres.

    Returns
    -------
    np.ndarray
        (N, 3) float64 ``(x, -y, z) * 100``.
    """
    p = np.asarray(points_rh_m, dtype=float)
    return np.stack([p[:, 0], -p[:, 1], p[:, 2]], axis=1) * _CM_PER_M


def _extrinsic_parts(m4x4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the row-major UE ``transform_matrix_4x4`` into (R_ue, O).

    ``R_ue = M[:3,:3]`` has the camera basis vectors as its rows (UE row-vector
    convention); ``O = M[3,:3]`` is the camera origin in world (UE cm). Raises if
    ``R_ue`` is not a proper orthonormal rotation (scale/shear would invalidate
    the quaternion extraction — fail loud, doctrine §5).
    """
    M = np.asarray(m4x4, dtype=float).reshape(4, 4)
    R_ue, origin = M[:3, :3], M[3, :3]
    if not np.allclose(R_ue @ R_ue.T, np.eye(3), atol=1e-5):
        raise ValueError("camera extrinsic rotation is not orthonormal "
                         "(scale/shear in transform_matrix_4x4 is unsupported)")
    return R_ue, origin


def ue_extrinsic_to_colmap_pose(m4x4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a UE sensor-to-world extrinsic to a COLMAP world-to-camera pose.

    ``qvec = (qw, qx, qy, qz)`` is the rotation ``R = S·R_ue·D`` and
    ``tvec = -R·Phi(O)``. ``X_cam = R·X_world + t`` with ``X_world`` in the
    RH metre frame (``ue_world_to_rh_meters``).

    Parameters
    ----------
    m4x4 : np.ndarray
        The metadata's ``transform_matrix_4x4`` (16 values or 4x4; row-major,
        UE row-vector convention, cm).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(qvec, tvec)``: ``qvec`` a unit quaternion with ``qw >= 0``,
        ``tvec`` (3,) in metres.

    Raises
    ------
    ValueError
        If the rotation block is not orthonormal (scale or shear).
    """  # noqa: DOC502 -- raised by _extrinsic_parts
    R_ue, origin = _extrinsic_parts(m4x4)
    R = _S @ R_ue @ _D
    C = ue_world_to_rh_meters(origin[None, :])[0]   # camera centre, RH metres
    t = -R @ C
    return rotation_matrix_to_quaternion(R), t


def ue_extrinsic_to_c2w_opengl(m4x4: np.ndarray) -> np.ndarray:
    """Convert a UE extrinsic to a Nerfstudio camera-to-world matrix.

    Inverts the COLMAP world->camera pose (``R^T``, centre ``C``) and flips the
    camera Y/Z axes to OpenGL (X right, Y up, Z back).

    Parameters
    ----------
    m4x4 : np.ndarray
        As for :func:`ue_extrinsic_to_colmap_pose`.

    Returns
    -------
    np.ndarray
        (4, 4) homogeneous ``[R^T · diag(1, -1, -1) | C]``, centre in RH
        metres.

    Raises
    ------
    ValueError
        As :func:`ue_extrinsic_to_colmap_pose`.
    """  # noqa: DOC502 -- raised by _extrinsic_parts
    qvec, t = ue_extrinsic_to_colmap_pose(m4x4)
    R = quaternion_to_rotation_matrix(qvec)
    C = -R.T @ t                       # camera centre in RH world
    R_c2w_gl = R.T @ _GL               # OpenCV->OpenGL camera axes
    out = np.eye(4)
    out[:3, :3] = R_c2w_gl
    out[:3, 3] = C
    return out


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert a proper rotation matrix to a unit quaternion ``(qw, qx, qy, qz)``.

    Shepperd's method (picks the largest diagonal pivot for numerical stability).
    Sign is normalised so ``qw >= 0`` (COLMAP convention / canonical hemisphere).

    Parameters
    ----------
    R : np.ndarray
        (3, 3) proper rotation.

    Returns
    -------
    np.ndarray
        (4,) unit quaternion, ``qw >= 0``.
    """
    R = np.asarray(R, dtype=float)
    trace = np.trace(R)
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz])
    if q[0] < 0:
        q = -q
    return q / np.linalg.norm(q)


def quaternion_to_rotation_matrix(qvec: np.ndarray) -> np.ndarray:
    """Convert a quaternion ``(qw, qx, qy, qz)`` to a 3x3 rotation matrix.

    The quaternion is normalised first.

    Parameters
    ----------
    qvec : np.ndarray
        (4,) quaternion.

    Returns
    -------
    np.ndarray
        (3, 3) rotation.
    """
    qw, qx, qy, qz = np.asarray(qvec, dtype=float) / np.linalg.norm(qvec)
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])
