# lidar/core/colorize.py
"""Cubemap-based point cloud colorization from SceneCaptureCubeSensor images.

Which face a point's colour comes from, and where on it, follows each face's
stored ``rotation_offset`` (``common.cube_faces``), never the face's name: in
captures from before RS ADR-0046 ``PosX`` looks along sensor -X.
"""
import glob
import os
from dataclasses import dataclass

import numpy as np

from rsforge.common.cube_faces import CubeFace, direction_to_face, load_cube_faces

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


FACE_NAMES = ['PosX', 'NegX', 'PosY', 'NegY', 'PosZ', 'NegZ']


def find_cubemap_dir(lidar_path: str):
    """Find the cube camera folder beside a LiDAR sensor folder.

    Looks in the LiDAR folder's parent for a subfolder named, ignoring case,
    ``scenecapturecubesensor``, ``scenecapturecube``, ``cubesensor``,
    ``cubecapture``, ``cubemap`` or ``cubemapsensor``, tried in that order.

    Parameters
    ----------
    lidar_path : str
        The LiDAR sensor folder; a trailing slash is allowed.

    Returns
    -------
    str or None
        The cube folder, or None when none is found or the parent is not a
        folder.
    """
    parent = os.path.dirname(os.path.abspath(lidar_path.rstrip('/\\')))
    if not os.path.isdir(parent):
        return None
    entries = {e.lower(): e for e in os.listdir(parent) if os.path.isdir(os.path.join(parent, e))}
    for name in ['scenecapturecubesensor', 'scenecapturecube', 'cubesensor',
                 'cubecapture', 'cubemap', 'cubemapsensor']:
        if name in entries:
            return os.path.join(parent, entries[name])
    return None


def detect_cubemap_subfolder(cubemap_dir: str):
    """Find the cube faces' folder prefix, e.g. ``cubemap`` from ``cubemap_PosX``.

    Parameters
    ----------
    cubemap_dir : str
        The cube camera folder.

    Returns
    -------
    str
        The prefix of the first folder, in listing order, named
        ``<prefix>_PosX``; ``cubemap`` when there is none.
    """
    for entry in os.listdir(cubemap_dir):
        if entry.endswith('_PosX') and os.path.isdir(os.path.join(cubemap_dir, entry)):
            return entry[:-len('_PosX')]
    return 'cubemap'


def find_face_images(cubemap_dir: str, frame_number: int, base_subfolder: str):
    """Find one frame's face images.

    Parameters
    ----------
    cubemap_dir : str
        The cube camera folder.
    frame_number : int
        The frame number; the files are ``<base_subfolder>_<Face>/NNNNNN.*``.
    base_subfolder : str
        The faces' folder prefix (:func:`detect_cubemap_subfolder`).

    Returns
    -------
    dict
        ``{face name: path}`` for the faces of :data:`FACE_NAMES` found; when
        several files match, the first the glob lists.
    """
    images = {}
    for face_name in FACE_NAMES:
        pattern = os.path.join(cubemap_dir, f'{base_subfolder}_{face_name}',
                               f'{frame_number:06d}.*')
        matches = glob.glob(pattern)
        if matches:
            images[face_name] = matches[0]
    return images


def load_face_images(image_paths: dict[str, str]):
    """Read face images as RGB arrays.

    Needs Pillow (``HAS_PIL`` says whether it is installed).

    Parameters
    ----------
    image_paths : dict[str, str]
        ``{face name: path}``, as :func:`find_face_images` gives.

    Returns
    -------
    dict
        ``{face name: (H, W, 3) uint8 RGB array}``.
    """
    return {name: np.array(Image.open(p).convert('RGB')) for name, p in image_paths.items()}


@dataclass(frozen=True)
class Cubemap:
    """A cube camera folder, ready to colour from.

    Attributes
    ----------
    dir : str
        The cube camera folder.
    prefix : str
        The faces' folder prefix (:func:`detect_cubemap_subfolder`).
    faces : dict
        ``{face name: CubeFace}`` from its ``sensor_config.json``.
    """

    dir: str
    prefix: str
    faces: dict


def load_cubemap(cubemap_dir: str):
    """Read a cube camera folder's face prefix and face cameras.

    Parameters
    ----------
    cubemap_dir : str
        The cube camera folder.

    Returns
    -------
    Cubemap or None
        The folder, its prefix and its faces; None when the folder has no
        readable ``sensor_config.json``, so the faces' rotations are unknown
        (the caller decides whether that is a skip or an error).

    Raises
    ------
    ValueError
        If its ``sensor_config.json`` is there but does not give every face's
        rotation (:func:`~rsforge.common.cube_faces.load_cube_faces`).
    """  # noqa: DOC502 -- raised by load_cube_faces
    faces = load_cube_faces(cubemap_dir)
    if faces is None:
        return None
    return Cubemap(dir=cubemap_dir, prefix=detect_cubemap_subfolder(cubemap_dir),
                   faces=faces)


def direction_to_face_uv(directions: np.ndarray, faces: dict[str, CubeFace]):
    """Map unit directions to a cube face and a position on it.

    The face and the position follow each face's stored rotation
    (:func:`~rsforge.common.cube_faces.direction_to_face`).

    Parameters
    ----------
    directions : np.ndarray
        (N, 3) unit vectors in UE axes: X forward, Y right, Z up.
    faces : dict[str, CubeFace]
        ``{face name: CubeFace}`` for the six faces (:class:`Cubemap`).

    Returns
    -------
    tuple
        ``(index, u, v)``: ``index`` (N,) int32, an index into
        :data:`FACE_NAMES` (PosX, NegX, PosY, NegY, PosZ, NegZ), or -1 for a
        zero or non-finite direction; ``u`` and ``v`` (N,) float64 in [0, 1]
        (NaN for -1), the column and row fractions :func:`colorize_data`
        samples at (0 at the left and top edges).
    """
    index, s, t = direction_to_face(directions, [faces[n] for n in FACE_NAMES])
    return index, (s + 1.0) * 0.5, (t + 1.0) * 0.5


def colorize_data(data: dict[str, np.ndarray], face_images: dict[str, np.ndarray],
                  faces: dict[str, CubeFace]):
    """Colour a point cloud in place from cube face images.

    CSV convention: x=fwd, y=left, z=up. UE: X=fwd, Y=right, Z=up. ue_y = -csv_y.

    Each point's direction from the sensor picks a face and the nearest pixel
    (:func:`direction_to_face_uv`); ``r``, ``g``, ``b`` take that pixel and
    ``a`` is 255. A point whose face has no image stays white, and so does a
    point with no direction: at the sensor origin, or with a non-finite
    coordinate. Every face is read at the first image's size.

    Parameters
    ----------
    data : dict[str, np.ndarray]
        The frame's columns, sensor-local: ``x``, ``y``, ``z`` are read and
        ``r``, ``g``, ``b``, ``a`` are replaced (uint8).
    face_images : dict[str, np.ndarray]
        ``{face name: (H, W, 3) uint8}``, at least one
        (:func:`load_face_images`).
    faces : dict[str, CubeFace]
        ``{face name: CubeFace}`` for the six faces (:class:`Cubemap`).
    """
    directions = np.column_stack([data['x'], -data['y'], data['z']])
    lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / np.maximum(lengths, 1e-10)

    face_idx, u, v = direction_to_face_uv(directions, faces)

    # FIXME: every face is sampled at the first image's size: a larger face is
    # read in its top-left part only (wrong colours), and a smaller one raises
    # IndexError.
    first_img = next(iter(face_images.values()))
    h, w = first_img.shape[:2]

    n = len(data['x'])
    r = np.full(n, 255, dtype=np.uint8)
    g = np.full(n, 255, dtype=np.uint8)
    b = np.full(n, 255, dtype=np.uint8)

    for fi, fname in enumerate(FACE_NAMES):
        if fname not in face_images:
            continue
        img = face_images[fname]
        mask = face_idx == fi
        if not np.any(mask):
            continue
        px = np.clip((u[mask] * w).astype(np.int32), 0, w - 1)
        py = np.clip((v[mask] * h).astype(np.int32), 0, h - 1)
        r[mask], g[mask], b[mask] = img[py, px, 0], img[py, px, 1], img[py, px, 2]

    data['r'] = r
    data['g'] = g
    data['b'] = b
    data['a'] = np.full(n, 255, dtype=np.uint8)
