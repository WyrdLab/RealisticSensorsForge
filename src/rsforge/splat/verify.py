"""Verify an exported splat model reprojects onto its own images (CPU, no trainer).

Reads the written COLMAP model (``sparse/0``) + ``images/`` and, for each selected
frame, projects ``points3D`` through that image's world->camera pose and PINHOLE
intrinsics, overlaying the result on the photo. If the export's coordinate
composition (:func:`rsforge.splat.geometry.ue_extrinsic_to_colmap_pose`)
or the point placement were wrong — a handedness flip, an axis swap, a cm/m scale
error — the points would land off the scene geometry, visibly and measurably. This
verifies the *written artifact* end to end, and shares the overlay + scoring with
fusion via :mod:`rsforge.common.reproject_verify`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rsforge.common.reproject_verify import render_overlay, reprojection_stats

_IMG_EXT = (".png", ".jpg", ".jpeg")


def _quat_to_rotation(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """COLMAP quaternion (world->camera) -> 3x3 rotation."""
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def read_cameras(path: str | Path) -> dict:
    """Read a PINHOLE ``cameras.txt``.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    dict
        ``{camera id: {width, height, fx, fy, cx, cy}}``.

    Raises
    ------
    ValueError
        If a camera is not PINHOLE.
    """
    cams: dict = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t = line.split()
        model = t[1]
        if model != "PINHOLE":
            raise ValueError(f"splat verify supports PINHOLE cameras only, got {model!r}")
        cams[int(t[0])] = {
            "width": int(t[2]), "height": int(t[3]),
            "fx": float(t[4]), "fy": float(t[5]), "cx": float(t[6]), "cy": float(t[7]),
        }
    return cams


def read_images(path: str | Path) -> list:
    """Read the pose lines of ``images.txt``.

    The exporter writes an empty second line per image (no 2D matches); those are
    skipped by requiring an image-extension token, so this is robust whether or not
    blank lines survive.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    list
        ``{name, cam_id, R, t}`` per image: ``R`` the (3, 3) world-to-camera
        rotation, ``t`` (3,).
    """
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t = line.split()
        if len(t) < 10 or not t[9].lower().endswith(_IMG_EXT):
            continue
        qw, qx, qy, qz = map(float, t[1:5])
        tx, ty, tz = map(float, t[5:8])
        out.append({
            "name": t[9], "cam_id": int(t[8]),
            "R": _quat_to_rotation(qw, qx, qy, qz), "t": np.array([tx, ty, tz]),
        })
    return out


def read_points3D(path: str | Path) -> np.ndarray:
    """Read the positions from ``points3D.txt``.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    np.ndarray
        (N, 3) float64; (0, 3) when there are none.
    """
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t = line.split()
        rows.append((float(t[1]), float(t[2]), float(t[3])))
    return np.array(rows, dtype=float) if rows else np.zeros((0, 3), dtype=float)


def project(points_world: np.ndarray, R: np.ndarray, t: np.ndarray, cam: dict) -> dict:
    """Project points COLMAP-style: world to camera by (R, t), then PINHOLE.

    Parameters
    ----------
    points_world : np.ndarray
        (N, 3) points in the model's world frame.
    R : np.ndarray
        (3, 3) world-to-camera rotation.
    t : np.ndarray
        (3,) world-to-camera translation.
    cam : dict
        ``fx``, ``fy``, ``cx``, ``cy``, ``width`` and ``height``.

    Returns
    -------
    dict
        ``u``, ``v`` (pixels), ``depth`` (camera z), ``in_front`` (z > 0) and
        ``in_frame`` (in front and inside the image); each (N,).
    """
    Xc = points_world @ R.T + t
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam["fx"] * Xc[:, 0] / z + cam["cx"]
        v = cam["fy"] * Xc[:, 1] / z + cam["cy"]
    in_front = z > 0
    in_frame = in_front & (u >= 0) & (u < cam["width"]) & (v >= 0) & (v < cam["height"])
    return {"u": u, "v": v, "depth": z, "in_front": in_front, "in_frame": in_frame}


def _frame_id(name: str):
    """Trailing digit run of the file stem, e.g. ``..._000180`` -> 180."""
    stem = Path(name).stem
    digits = ""
    for ch in reversed(stem):
        if ch.isdigit():
            digits = ch + digits
        elif digits:
            break
    return int(digits) if digits else None


def _select(images: list, frames, every, spread) -> list:
    if frames is not None:
        want = set(frames)
        return [im for im in images if _frame_id(im["name"]) in want]
    if every:
        return images[::every]
    if spread and len(images) > spread:
        idx = np.linspace(0, len(images) - 1, spread).round().astype(int)
        return [images[i] for i in idx]
    return images


def run_verify(export_dir: str | Path, *, frames: list[int] | None = None,
               every: int | None = None, spread: int | None = None,
               out_dir: str | Path | None = None, write_overlays: bool = True) -> list:
    """Reproject the exported model onto its images; return per-frame stats.

    Selection precedence: ``frames`` (explicit ids) > ``every`` (every Nth) >
    ``spread`` (N evenly across the orbit) > all. Overlays are written to
    ``out_dir`` (default ``<export_dir>/verify``) unless ``write_overlays`` is off.

    Parameters
    ----------
    export_dir : str | Path
        The splat-export output folder (``sparse/0/`` and ``images/``).
    frames : list[int] | None
        Frame ids to check, matched against each image name's trailing digits.
        Default None.
    every : int | None
        Check every Nth image. Default None.
    spread : int | None
        Check N images spread evenly. Default None.
    out_dir : str | Path | None
        Where the overlays go. Default None, ``<export_dir>/verify``.
    write_overlays : bool
        Write a ``reproj_<image stem>.png`` overlay per image. Default True.

    Returns
    -------
    list
        One :func:`~rsforge.common.reproject_verify.reprojection_stats` dict
        per checked image, with ``image`` and, with overlays, ``overlay``.

    Raises
    ------
    ValueError
        If a camera is not PINHOLE (:func:`read_cameras`), the model has no
        points or no image poses, or a selected image is missing.
    """
    from PIL import Image

    export = Path(export_dir)
    sparse = export / "sparse" / "0"
    cams = read_cameras(sparse / "cameras.txt")
    images = read_images(sparse / "images.txt")
    pts = read_points3D(sparse / "points3D.txt")
    if pts.shape[0] == 0:
        raise ValueError("exported model has no points3D to reproject")
    if not images:
        raise ValueError("exported model has no image poses")

    if out_dir is None:
        out_dir = export / "verify"
    out_dir = Path(out_dir)

    results = []
    for im in _select(images, frames, every, spread):
        img_path = export / "images" / im["name"]
        if not img_path.exists():
            raise ValueError(
                f"image not found: {img_path} — re-export without --no-copy-images "
                "so the frames sit next to the model")
        proj = project(pts, im["R"], im["t"], cams[im["cam_id"]])
        image = Image.open(img_path)
        stats = reprojection_stats(
            proj["u"], proj["v"], proj["depth"],
            proj["in_front"], proj["in_frame"], image=image)
        stats["image"] = im["name"]
        if write_overlays:
            op = out_dir / f"reproj_{Path(im['name']).stem}.png"
            render_overlay(image, proj["u"], proj["v"], proj["depth"],
                           proj["in_frame"], out_path=op)
            stats["overlay"] = str(op)
        results.append(stats)
    return results
