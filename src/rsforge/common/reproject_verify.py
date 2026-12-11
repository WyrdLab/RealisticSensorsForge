"""Shared reprojection-consistency check.

Given a set of 3D points already projected to pixels (``u, v, depth`` + front/frame
masks), this module (a) draws them onto the reference image coloured by depth and
(b) reports scalar consistency stats. It is deliberately lane-agnostic: the
projection math stays with each lane — ``splat.verify`` feeds COLMAP-frame
projections, ``common.geometry.project_world_to_rgb`` feeds UE-frame ones — and
both share this overlay + scoring so "does the exported geometry line up with the
images?" is one cheap, GPU-free check across the datafusion workflow.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
from numpy.typing import ArrayLike
from PIL import Image, ImageDraw


def _as_image(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    return Image.open(image).convert("RGB")


def reprojection_stats(u: ArrayLike, v: ArrayLike, depth: ArrayLike,
                       in_front: ArrayLike, in_frame: ArrayLike, *,
                       image: Union[Image.Image, np.ndarray, str, Path, None] = None,
                       fg_threshold: int = 16) -> dict:
    """Compute scalar consistency metrics for one camera's reprojected points.

    ``frac_on_foreground`` (only when ``image`` is given) is the fraction of
    in-frame points that land on a non-background pixel (max channel >
    ``fg_threshold``). For captures with a dark sky it is a cheap gross-error
    gate: a mirrored/rotated pose throws surface points onto empty sky, so this
    drops sharply. It is a heuristic — it assumes a dark background.

    Parameters
    ----------
    u : ArrayLike
        (N,) pixel x per point.
    v : ArrayLike
        (N,) pixel y per point.
    depth : ArrayLike
        (N,) depth per point, in the projection's units.
    in_front : ArrayLike
        (N,) True where the point is in front of the camera.
    in_frame : ArrayLike
        (N,) True where the point lands inside the image.
    image : Union[Image.Image, np.ndarray, str, Path, None]
        The reference image (PIL image, array, or a path to open). Default
        None: no ``frac_on_foreground``.
    fg_threshold : int
        A pixel is foreground when its largest channel exceeds this. Default
        16.

    Returns
    -------
    dict
        ``n_points``, ``frac_in_front``, ``frac_in_frame``; ``depth_min``,
        ``depth_median``, ``depth_max`` over the in-frame points when there
        are any; ``frac_on_foreground`` when ``image`` is given and a point is
        in frame.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    depth = np.asarray(depth, dtype=float)
    in_front = np.asarray(in_front, dtype=bool)
    in_frame = np.asarray(in_frame, dtype=bool)
    n = int(u.shape[0])

    out: dict = {
        "n_points": n,
        "frac_in_front": float(in_front.mean()) if n else 0.0,
        "frac_in_frame": float(in_frame.mean()) if n else 0.0,
    }
    d = depth[in_frame]
    if d.size:
        out["depth_min"] = float(d.min())
        out["depth_median"] = float(np.median(d))
        out["depth_max"] = float(d.max())
    if image is not None and in_frame.any():
        arr = np.asarray(_as_image(image))
        h, w = arr.shape[:2]
        uu = np.clip(u[in_frame].astype(int), 0, w - 1)
        vv = np.clip(v[in_frame].astype(int), 0, h - 1)
        fg = arr[vv, uu].max(axis=1) > fg_threshold
        out["frac_on_foreground"] = float(fg.mean())
    return out


def render_overlay(image: Union[Image.Image, np.ndarray, str, Path],
                   u: ArrayLike, v: ArrayLike, depth: ArrayLike, mask: ArrayLike, *,
                   out_path: Optional[Union[str, Path]] = None, max_points: int = 12000,
                   radius: int = 1) -> Image.Image:
    """Overlay in-frame points on ``image``, coloured near→far as green→blue.

    Subsamples to about ``max_points`` for legibility (every k-th point).
    Depth is normalised over the range of ALL masked points, not only the
    drawn subsample.

    Parameters
    ----------
    image : Union[Image.Image, np.ndarray, str, Path]
        The reference image (PIL image, array, or a path to open); not
        modified.
    u : ArrayLike
        (N,) pixel x per point.
    v : ArrayLike
        (N,) pixel y per point.
    depth : ArrayLike
        (N,) depth per point, in the projection's units.
    mask : ArrayLike
        (N,) True for the points to draw (normally ``in_frame``).
    out_path : Optional[Union[str, Path]]
        Where to save the overlay, creating parent dirs. Default None, not
        saved.
    max_points : int
        The rough cap on points drawn. Default 12000.
    radius : int
        Dot radius, pixels. Default 1.

    Returns
    -------
    Image.Image
        The composited RGB image.
    """
    img = _as_image(image).copy()
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    depth = np.asarray(depth, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    uu, vv, dd = u[mask], v[mask], depth[mask]
    if dd.size:
        dn = (dd - dd.min()) / (np.ptp(dd) + 1e-9)
        step = max(1, uu.shape[0] // max_points)
        draw = ImageDraw.Draw(img)
        for k in range(0, uu.shape[0], step):
            colour = (0, int(255 * (1.0 - dn[k])), int(255 * dn[k]))
            x, y = float(uu[k]), float(vv[k])
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=colour)

    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
    return img
