"""Cube faces as the capture records them: which way each face looks, and its UV.

A cube capture's ``sensor_config.json`` lists each face with its
``rotation_offset`` (pitch / yaw / roll, degrees, relative to the cube
sensor). That rotation is the truth about where a face looks. Its NAME is not:
RS wrote the X and Y faces swapped from RS ``264a0685`` (2026-02-16) until RS
``bca30147`` (RS ADR-0046), so in those captures ``rgb_PosX`` looks along
sensor -X and ``rgb_PosY`` along -Y. LiDAR colorize and the cube lane's
panorama map directions to face pixels through :func:`load_cube_faces` and
:func:`direction_to_face`. Fusion does NOT: ``fusion/camera.py``
builds each face's pose from the same ``rotation_offset`` itself, with
``rotation_matrix_ue``, and defaults a missing key to 0 where this module
refuses it. No consumer may assume the name table.

A face is a camera: its rotation's rows (UE ``FRotationMatrix``,
:func:`~rsforge.common.geometry.rotation_matrix_ue`) are its forward (X),
the image's right (Y) and the image's up (Z), in the sensor's UE axes (X
forward, Y right, Z up). So roll and pitch set the image orientation, and
nothing about it is assumed per face.

NOTE: ABSENT is not WRONG. A cube folder with no readable
``sensor_config.json`` gives no faces (None): RS writes the file only when
``bExportConfigMetadata`` is on, so the CALLER decides -- a discovered cube is
skipped and reported, a named one fails loud. A config that IS there but whose
faces lack ``rotation_offset`` (or a key of it) is refused, not defaulted: RS
has written all three keys for every face since the cube sensor's first commit
(RS ``e9feb08b``, 2026-02-16), and the name table cannot stand in, because
names and directions disagreed for most of the sensor's life.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Union

import numpy as np

from rsforge.common.config import load_sensor_config
from rsforge.common.geometry import rotation_matrix_ue

#: The six face names RS writes (``faces[].name``).
CUBE_FACE_NAMES = ("PosX", "NegX", "PosY", "NegY", "PosZ", "NegZ")

# Tie order for direction_to_face: a direction exactly between two faces goes
# to the face looking along the earlier of these axes (X before Y before Z,
# + before -), whatever order the faces were passed in.
_AXIS_ORDER = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


@dataclass(frozen=True)
class CubeFace:
    """One cube face's camera, read from the capture.

    Attributes
    ----------
    name : str
        The face's name as written (``PosX`` ... ``NegZ``); a label only.
    rotation_pyr : tuple
        Its ``rotation_offset`` as ``(pitch, yaw, roll)``, degrees.
    forward : tuple
        The unit direction the face looks along, sensor UE axes.
    right : tuple
        The unit direction of the image's +column, sensor UE axes.
    up : tuple
        The unit direction of the image's up (-row), sensor UE axes.
    """

    name: str
    rotation_pyr: tuple
    forward: tuple
    right: tuple
    up: tuple


def _snap(m: np.ndarray) -> np.ndarray:
    """Clear the sin/cos residue of multiples of 90 degrees (cos 90 = 6e-17)."""
    m = m.copy()
    m[np.abs(m) < 1e-12] = 0.0
    near = np.abs(np.abs(m) - 1.0) < 1e-12
    m[near] = np.sign(m[near])
    return m


def cube_faces_from_config(config: dict, source: str) -> dict:
    """Read the faces of a cube capture's ``sensor_config.json``.

    Parameters
    ----------
    config : dict
        The parsed ``sensor_config.json``.
    source : str
        What to name in an error (the sensor folder).

    Returns
    -------
    dict
        ``{face name: CubeFace}`` for the six faces.

    Raises
    ------
    ValueError
        If the faces are not the six RS names once each, a face lacks a
        ``rotation_offset`` key, or the six faces do not look along the six
        axes, one each.
    """
    entries = config.get("faces")
    if not isinstance(entries, list):
        raise ValueError(f"{source}: sensor_config.json has no 'faces' list; a "
                         "cube face's direction is not inferable from its name "
                         "(RS ADR-0046)")
    faces = {}
    for e in entries:
        name = e.get("name") if isinstance(e, dict) else None
        if name not in CUBE_FACE_NAMES or name in faces:
            raise ValueError(f"{source}: unexpected or repeated cube face {name!r}; "
                             f"expected each of {list(CUBE_FACE_NAMES)} once")
        off = e.get("rotation_offset")
        missing = [k for k in ("pitch", "yaw", "roll")
                   if not isinstance(off, dict) or k not in off]
        if missing:
            raise ValueError(
                f"{source}: cube face {name} has no rotation_offset {missing}; a "
                "face's direction is not inferable from its name (RS ADR-0046: "
                "names and directions disagreed from RS 264a0685 to bca30147)")
        pyr = (float(off["pitch"]), float(off["yaw"]), float(off["roll"]))
        m = _snap(rotation_matrix_ue(pyr))
        forward, right, up = (tuple(float(x) for x in row) for row in m)
        faces[name] = CubeFace(name=name, rotation_pyr=pyr, forward=forward,
                               right=right, up=up)
    absent = [n for n in CUBE_FACE_NAMES if n not in faces]
    if absent:
        raise ValueError(f"{source}: sensor_config.json lacks cube faces {absent}")
    fwd = {tuple(np.round(f.forward, 6)) for f in faces.values()}
    if fwd != set(_AXIS_ORDER):
        raise ValueError(
            f"{source}: the cube faces' rotation_offsets do not look along the six "
            f"axes once each: {sorted((f.name, f.rotation_pyr) for f in faces.values())}")
    return faces


def load_cube_faces(sensor_dir: Union[str, Path]) -> dict:
    """Read a cube sensor folder's faces from its ``sensor_config.json``.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The cube sensor folder.

    Returns
    -------
    dict or None
        ``{face name: CubeFace}``, as :func:`cube_faces_from_config`; None
        when ``sensor_config.json`` is absent or will not parse (see the
        module NOTE: the caller decides what that means).

    Raises
    ------
    ValueError
        If the config is there but :func:`cube_faces_from_config` refuses
        its faces.
    """  # noqa: DOC502 -- raised by cube_faces_from_config
    config = load_sensor_config(sensor_dir)
    if config is None:
        return None
    return cube_faces_from_config(config, str(sensor_dir))


def direction_to_face(directions: np.ndarray, faces: Sequence[CubeFace]):
    """Map directions to the face that sees each, and the point on its image.

    The face is the one whose forward is closest to the direction (largest
    dot product); a tie goes to the face looking along +X, -X, +Y, -Y, +Z, -Z,
    in that order. On it, ``s`` and ``t`` are the image-plane coordinates of a
    90-degree face: ``s = d.right / d.forward`` grows to the image's right and
    ``t = -d.up / d.forward`` grows down; both are in [-1, 1], -1 at the left
    and top edges. A direction with no face -- zero length, or a non-finite
    component -- gets index -1 and NaN ``s``, ``t``.

    Parameters
    ----------
    directions : np.ndarray
        (..., 3) directions in the sensor's UE axes (X forward, Y right, Z up);
        need not be unit.
    faces : Sequence[CubeFace]
        The six faces, in the order the returned index refers to.

    Returns
    -------
    tuple
        ``(index, s, t)``: ``index`` (...) int32 into ``faces``, -1 for no
        face; ``s`` and ``t`` (...) float64.
    """
    d = np.asarray(directions, dtype=np.float64)
    # Decided, not left to argmax: a zero or non-finite direction looks
    # nowhere. Such rows are swapped for +X so the arithmetic below stays
    # warning-free, then masked out; every other row is computed untouched.
    valid = np.all(np.isfinite(d), axis=-1) & np.any(d != 0, axis=-1)
    d = np.where(valid[..., None], d, np.array([1.0, 0.0, 0.0]))
    fwd = np.array([f.forward for f in faces])                     # (6, 3)
    order = sorted(range(len(faces)),
                   key=lambda i: _AXIS_ORDER.index(tuple(np.round(fwd[i], 6))))
    dots = d @ fwd[order].T                                        # (..., 6)
    best = np.argmax(dots, axis=-1)                                # first max wins ties
    index = np.asarray(order, dtype=np.int32)[best]
    depth = np.maximum(np.take_along_axis(dots, best[..., None], axis=-1)[..., 0],
                       1e-10)
    right = np.array([f.right for f in faces])[index]
    up = np.array([f.up for f in faces])[index]
    s = np.sum(d * right, axis=-1) / depth
    t = -np.sum(d * up, axis=-1) / depth
    index = np.where(valid, index, np.int32(-1)).astype(np.int32)
    return index, np.where(valid, s, np.nan), np.where(valid, t, np.nan)
