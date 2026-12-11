"""Write a COLMAP manual sparse model (text format).

Format reference: https://colmap.github.io/format.html

``cameras.txt``  — one ``CAMERA_ID MODEL WIDTH HEIGHT PARAMS...`` per camera.
``images.txt``   — two lines per image: the pose line
                   ``IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME`` followed by a
                   (here empty) 2D-points line. The pose is world->camera.
``points3D.txt`` — one ``POINT3D_ID X Y Z R G B ERROR TRACK...`` per seed point
                   (track empty — these are LiDAR-seeded, not triangulated).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_CAMERAS_HEADER = (
    "# Camera list with one line of data per camera:\n"
    "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
)
_IMAGES_HEADER = (
    "# Image list with two lines of data per image:\n"
    "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
    "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
)
_POINTS_HEADER = (
    "# 3D point list with one line of data per point:\n"
    "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
)


def _fmt(x: float) -> str:
    """Compact, deterministic float formatting (no trailing-zero noise)."""
    return repr(float(x))


def write_cameras(path: Path, cameras: list[dict]) -> None:
    """Write ``cameras.txt``: one PINHOLE camera per line.

    Parameters
    ----------
    path : Path
        The file to write.
    cameras : list[dict]
        ``{id, width, height, fx, fy, cx, cy}`` per camera, pixels.
    """
    lines = [_CAMERAS_HEADER]
    for c in cameras:
        params = " ".join(_fmt(c[k]) for k in ("fx", "fy", "cx", "cy"))
        lines.append(f"{c['id']} PINHOLE {c['width']} {c['height']} {params}\n")
    path.write_text("".join(lines))


def write_images(path: Path, images: list[dict]) -> None:
    """Write ``images.txt``: a pose line and a 2D-points line per image.

    The 2D-points line is empty (no feature matches — the cloud is seeded
    directly).

    Parameters
    ----------
    path : Path
        The file to write.
    images : list[dict]
        ``{id, qvec, tvec, camera_id, name}`` per image: ``qvec`` the
        world-to-camera rotation ``(qw, qx, qy, qz)``, ``tvec`` its
        translation, RH metres.
    """
    lines = [_IMAGES_HEADER]
    for im in images:
        q = " ".join(_fmt(v) for v in im["qvec"])
        t = " ".join(_fmt(v) for v in im["tvec"])
        lines.append(f"{im['id']} {q} {t} {im['camera_id']} {im['name']}\n")
        lines.append("\n")  # empty POINTS2D line
    path.write_text("".join(lines))


def write_points3D(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Write ``points3D.txt``: one seed point per line, ids from 1.

    The error is 0 and the track empty: the points are seeded, not
    triangulated.

    Parameters
    ----------
    path : Path
        The file to write.
    xyz : np.ndarray
        (N, 3) points, RH metres.
    rgb : np.ndarray
        (N, 3) uint8 colours.
    """
    lines = [_POINTS_HEADER]
    for i, (p, c) in enumerate(zip(xyz, rgb), start=1):
        lines.append(
            f"{i} {_fmt(p[0])} {_fmt(p[1])} {_fmt(p[2])} "
            f"{int(c[0])} {int(c[1])} {int(c[2])} 0\n"
        )
    path.write_text("".join(lines))


def write_model(out_dir: Path, cameras: list[dict], images: list[dict],
                xyz: np.ndarray, rgb: np.ndarray) -> Path:
    """Write the three text files under ``out_dir/sparse/0`` (standard layout).

    Parameters
    ----------
    out_dir : Path
        The export folder.
    cameras : list[dict]
        As :func:`write_cameras` takes them.
    images : list[dict]
        As :func:`write_images` takes them.
    xyz : np.ndarray
        (N, 3) seed points, RH metres.
    rgb : np.ndarray
        (N, 3) uint8 colours.

    Returns
    -------
    Path
        ``out_dir/sparse/0``, created if absent.
    """
    model_dir = out_dir / "sparse" / "0"
    model_dir.mkdir(parents=True, exist_ok=True)
    write_cameras(model_dir / "cameras.txt", cameras)
    write_images(model_dir / "images.txt", images)
    write_points3D(model_dir / "points3D.txt", xyz, rgb)
    return model_dir
