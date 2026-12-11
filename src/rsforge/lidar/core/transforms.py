# lidar/core/transforms.py
"""Coordinate transforms between UE, KITTI, and world space."""
import numpy as np


def get_world_transform(metadata: dict | None):
    """Build the 4x4 matrix that takes KITTI-local points to KITTI world.

    Points are sensor-local in KITTI convention::

        x_kitti =  x_ue / 100
        y_kitti = -y_ue / 100
        z_kitti =  z_ue / 100

    Metadata extrinsics contain a 4x4 UE world transform (cm, left-handed).
    UE stores matrices in ROW-VECTOR convention (v' = v * M), with translation
    in the LAST ROW. NumPy uses column-vector (v' = M @ v), so we transpose.

    Without a 16-value ``extrinsics.transform_matrix_4x4`` the result is a
    translation only, from ``extrinsics.position`` (cm to m, Y negated). It is
    the identity when the metadata is empty or None, or when that position is
    absent or exactly ``[0, 0, 0]``.

    Parameters
    ----------
    metadata : dict | None
        One frame's metadata (``metadata/NNNNNN.json``).

    Returns
    -------
    np.ndarray
        (4, 4) float64, column-vector convention (``p' = T @ p``), metres.
    """
    if not metadata:
        return np.eye(4)

    ext = metadata.get('extrinsics', {})
    mat_flat = ext.get('transform_matrix_4x4')

    if not mat_flat or len(mat_flat) != 16:
        pos = ext.get('position', [0, 0, 0])
        if pos == [0, 0, 0]:
            return np.eye(4)
        T = np.eye(4)
        T[0, 3] = pos[0] / 100.0
        T[1, 3] = -pos[1] / 100.0
        T[2, 3] = pos[2] / 100.0
        return T

    M_ue = np.array(mat_flat, dtype=np.float64).reshape(4, 4).T
    C = np.diag([0.01, -0.01, 0.01, 1.0])
    C_inv = np.diag([100.0, -100.0, 100.0, 1.0])

    return C @ M_ue @ C_inv


def transform_points(xyz: np.ndarray, T: np.ndarray):
    """Apply a 4x4 homogeneous transform to points.

    Parameters
    ----------
    xyz : np.ndarray
        (N, 3) points.
    T : np.ndarray
        (4, 4), column-vector convention.

    Returns
    -------
    np.ndarray
        (N, 3) float64.
    """
    N = xyz.shape[0]
    pts_h = np.hstack([xyz, np.ones((N, 1), dtype=np.float64)])
    return (T @ pts_h.T).T[:, :3]


def transform_normals(norms: np.ndarray, T: np.ndarray):
    """Rotate normals by a transform's upper-left 3x3 block.

    The block is applied as is, which is right for a rotation. With
    non-uniform scale or shear the normals come out wrong (no inverse
    transpose), and any scale changes their length (no renormalisation).

    Parameters
    ----------
    norms : np.ndarray
        (N, 3) normals.
    T : np.ndarray
        (4, 4), column-vector convention; the translation is ignored.

    Returns
    -------
    np.ndarray
        (N, 3).
    """
    # FIXME: normals need the inverse transpose of this block; the block itself
    # is right only for a rotation, so a non-uniformly scaled transform tilts
    # them (and any scale changes their length).
    R = T[:3, :3]
    return (R @ norms.T).T


def get_sensor_position(metadata: dict | None):
    """Read the sensor's world position from metadata, in KITTI metres.

    Parameters
    ----------
    metadata : dict | None
        One frame's metadata.

    Returns
    -------
    np.ndarray or None
        (3,) ``(x, -y, z) / 100`` from ``extrinsics.position`` (UE cm); None
        when the metadata is empty or None, or the position is absent or
        exactly ``[0, 0, 0]`` (a sensor really at the origin reads as None).
    """
    if not metadata:
        return None
    ext = metadata.get('extrinsics', {})
    pos = ext.get('position', [0, 0, 0])
    if pos == [0, 0, 0]:
        return None
    return np.array([pos[0] / 100.0, -pos[1] / 100.0, pos[2] / 100.0])
