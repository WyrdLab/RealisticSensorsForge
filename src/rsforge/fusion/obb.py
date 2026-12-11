"""Oriented-bounding-box math for the annotation product — pure, no I/O.

Conventions (verified against the owner capture to 0.0 cm):

    world_corner = ((center ± extent) ∘ scale) @ R_ue(pitch, yaw, roll) + position

UE row-vector convention, angles in degrees, centimetres throughout. Projection
COMPOSES common.geometry's validated chain (world_to_camera_local ->
ue_camera_to_optical -> project_to_pixels) rather than re-deriving it — the
Mind's rule: prove new coordinate math by reproducing an already-validated
projector. The UE rotation-matrix functions moved to ``common.geometry``
(capture-contract math, ADR 0003 d.6); imported here for the composition and
for this module's pre-existing consumers.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from rsforge.common.geometry import (  # noqa: F401 — rotation fns re-exported
    project_to_pixels,
    pyr_from_rotation_matrix,
    rotation_matrix_ue,
    rotation_matrix_ue_4x4,
    ue_camera_to_optical,
    world_to_camera_local,
)

# Near-plane distance (optical z, cm). A corner at z <= 0 projects SIGN-FLIPPED,
# not merely wrong (spec §5c), so clipping is mandatory; the exact distance is
# a free choice and the goldens pin it.
NEAR_CM = 1.0

# The 12 edges of a box whose 8 corners are sign-bit ordered:
# corner index = 4*(sx>0) + 2*(sy>0) + (sz>0); edge pairs differ in exactly one bit.
EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
         (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]

_SIGNS = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)


def obb_corners(center: ArrayLike, extent: ArrayLike, position: ArrayLike,
                pyr: ArrayLike, scale: ArrayLike) -> np.ndarray:
    """Compute the 8 world-space corners of an actor's OBB.

    ``center``/``extent`` are ``bounding_box_local`` (NEVER
    ``bounding_box_extent`` — that is a rotation-contaminated frame-0 world
    AABB, spec §2.3). ``position``/``pyr``/``scale`` are the actor's transform
    at the SAME instant (the joined TrackedActors frame for tracked actors).

    Parameters
    ----------
    center : ArrayLike
        The local box's centre, cm, actor space.
    extent : ArrayLike
        The local box's half-extent, cm.
    position : ArrayLike
        The actor's world location, cm.
    pyr : ArrayLike
        The actor's rotation (pitch, yaw, roll), degrees.
    scale : ArrayLike
        The actor's scale, per axis.

    Returns
    -------
    np.ndarray
        (8, 3) world corners, cm, sign-bit ordered (see ``EDGES``).
    """
    local = np.asarray(center, dtype=float) + _SIGNS * np.asarray(extent, dtype=float)
    scaled = local * np.asarray(scale, dtype=float)
    return scaled @ rotation_matrix_ue(pyr) + np.asarray(position, dtype=float)


def clip_near(corners_optical: np.ndarray, near: float = NEAR_CM):
    """Clip the box polytope's 12 edges against optical ``z >= near``.

    Returns ``(points, straddles)``: the surviving polytope vertices (kept
    corners + edge/plane intersections — exactly the vertex set of the clipped
    convex polytope, so its projected 2D extent is exact) and whether any edge
    crossed the plane. Empty ``points`` == box fully behind the plane.

    Parameters
    ----------
    corners_optical : np.ndarray
        (8, 3) corners in the optical frame (z forward, cm), sign-bit ordered.
    near : float
        The near plane's optical z, cm. Default ``NEAR_CM``.

    Returns
    -------
    tuple
        ``(points, straddles)``: an (N, 3) array ((0, 3) when nothing
        survives) and a bool.
    """
    z = corners_optical[:, 2]
    keep = z >= near
    pts = [corners_optical[i] for i in range(8) if keep[i]]
    straddles = False
    for a, b in EDGES:
        if keep[a] == keep[b]:
            continue
        straddles = True
        pa, pb = corners_optical[a], corners_optical[b]
        t = (near - pa[2]) / (pb[2] - pa[2])
        pts.append(pa + t * (pb - pa))
    return (np.array(pts) if pts else np.empty((0, 3))), straddles


def project_obb(corners_world: np.ndarray, m_cam4x4: np.ndarray, intrinsics: dict,
                width: int, height: int, near: float = NEAR_CM) -> dict:
    """Project an OBB's 8 world corners into a camera; near-clip is mandatory.

    Returns ``{status, bbox_2d, bbox_2d_unclipped, truncated, corners_2d}``.
    ``status``: ``ok`` | ``behind`` (fully behind the near plane) | ``offscreen``
    (in front but zero area inside the image). ``bbox_2d_unclipped`` is the
    near-clipped extent BEFORE the image-bounds clip; ``truncated`` = the
    fraction of that extent's area lying outside the image. ``corners_2d`` is
    the 8 corners' pixels (sign-bit order), or None when the box straddles the
    near plane (a straddling corner has no valid pixel).

    ``bbox_2d`` is integer pixels: the visible extent truncated with ``int()``
    and its right/bottom edges capped at ``width - 1`` / ``height - 1``.
    Unclipped coordinates and corners are rounded to 4 places, ``truncated``
    to 6.

    Parameters
    ----------
    corners_world : np.ndarray
        (8, 3) world corners, cm, sign-bit ordered.
    m_cam4x4 : np.ndarray
        The camera's 4x4 sensor->world pose.
    intrinsics : dict
        ``fx``, ``fy``, ``cx``, ``cy`` in pixels.
    width : int
        Image width, pixels.
    height : int
        Image height, pixels.
    near : float
        The near plane's optical z, cm. Default ``NEAR_CM``.

    Returns
    -------
    dict
        ``{status, bbox_2d, bbox_2d_unclipped, truncated, corners_2d}`` as
        above; ``behind`` carries None in every other key, ``offscreen`` only
        ``bbox_2d_unclipped`` and ``truncated`` 1.0.
    """
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])
    cam = world_to_camera_local(np.asarray(corners_world, dtype=float), m_cam4x4)
    optical = ue_camera_to_optical(cam)
    pts, straddles = clip_near(optical, near)
    if len(pts) == 0:
        return {"status": "behind", "bbox_2d": None, "bbox_2d_unclipped": None,
                "truncated": None, "corners_2d": None}
    u, v, _depth = project_to_pixels(pts, fx, fy, cx, cy)
    full = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
    vis = [max(full[0], 0.0), max(full[1], 0.0),
           min(full[2], float(width)), min(full[3], float(height))]
    if vis[2] <= vis[0] or vis[3] <= vis[1]:
        return {"status": "offscreen", "bbox_2d": None,
                "bbox_2d_unclipped": [round(x, 4) for x in full],
                "truncated": 1.0, "corners_2d": None}
    area_full = (full[2] - full[0]) * (full[3] - full[1])
    area_vis = (vis[2] - vis[0]) * (vis[3] - vis[1])
    truncated = 0.0 if area_full <= 0 else round(1.0 - area_vis / area_full, 6)
    corners_2d = None
    if not straddles:
        cu, cv, _ = project_to_pixels(optical, fx, fy, cx, cy)
        corners_2d = [[round(float(a), 4), round(float(b), 4)]
                      for a, b in zip(cu, cv)]
    return {"status": "ok",
            "bbox_2d": [int(vis[0]), int(vis[1]),
                        min(int(vis[2]), width - 1), min(int(vis[3]), height - 1)],
            "bbox_2d_unclipped": [round(x, 4) for x in full],
            "truncated": truncated, "corners_2d": corners_2d}


def nested_obb_corners(center: ArrayLike, extent: ArrayLike, rel: dict,
                       position: ArrayLike, pyr: ArrayLike,
                       scale: ArrayLike) -> np.ndarray:
    """World corners of a COMPONENT's OBB: actor pose ∘ relative ∘ local box.

    ``center``/``extent`` are the component's OWN ``bounding_box_local``; ``rel``
    is its ``relative_transform`` — relative to the ACTOR, never to its immediate
    parent, which matters for nested components (the forklift's ``SM_Fork`` hangs
    off its skeletal mesh but is still expressed in actor space).

    UE applies scale in the PARENT's frame at each level, so the chain is::

        p_actor = (p_local * rel_scale) @ R(rel_pyr) + rel_loc
        p_world = (p_actor  * scale)    @ R(pyr)     + position

    Parameters
    ----------
    center : ArrayLike
        The component's local box centre, cm.
    extent : ArrayLike
        The component's local box half-extent, cm.
    rel : dict
        Its ``relative_transform``: ``location``, ``scale`` and the rotation
        under ``rotation_pyr`` (TrackedActors) or ``rotation``
        (``instance_map``); neither reads as zero rotation.
    position : ArrayLike
        The actor's world location, cm.
    pyr : ArrayLike
        The actor's rotation (pitch, yaw, roll), degrees.
    scale : ArrayLike
        The actor's scale, per axis.

    Returns
    -------
    np.ndarray
        (8, 3) world corners, cm, sign-bit ordered.
    """
    local = np.asarray(center, dtype=float) + _SIGNS * np.asarray(extent, dtype=float)
    in_actor = (local * np.asarray(rel["scale"], dtype=float)
                ) @ rotation_matrix_ue(_rel_pyr(rel)) + np.asarray(
                    rel["location"], dtype=float)
    return (in_actor * np.asarray(scale, dtype=float)
            ) @ rotation_matrix_ue(pyr) + np.asarray(position, dtype=float)


def _rel_pyr(rel) -> list:
    """Read a relative_transform's rotation, under either key.

    ``instance_map.json`` writes ``rotation``; ``TrackedActors`` writes
    ``rotation_pyr``. That split is the deliberate existing convention across
    those two files (capture-input §6a), so both must be accepted here.
    """
    r = rel.get("rotation_pyr")
    return list(r if r is not None else rel.get("rotation", [0.0, 0.0, 0.0]))


def nested_box_3d(center: ArrayLike, extent: ArrayLike, rel: dict,
                  position: ArrayLike, pyr: ArrayLike, scale: ArrayLike, *,
                  atol: float = 1e-6):
    """Lossless ``{center, extent, rotation_pyr}`` for a component, or ``None``.

    UE's scale-in-parent-frame rule means a NON-UNIFORM actor scale combined
    with a non-identity relative rotation SHEARS the component's box — the
    result is a parallelepiped, and no ``{center, extent, rotation}`` triple
    describes it. Rather than reason about when that happens, this builds the
    candidate factoring and CHECKS it against the true composed corners; a
    mismatch returns ``None`` so the caller emits no ``box_3d`` instead of a
    silently wrong one. ``corners_2d`` stays exact either way.

    On the 2026-08-05 ``series0`` every streamed actor scale is uniform
    ``[1,1,1]``, so the lossy branch is unexercised there by construction — which
    is exactly why it is decided by measurement here and not by assumption.

    Parameters
    ----------
    center : ArrayLike
        The component's local box centre, cm.
    extent : ArrayLike
        The component's local box half-extent, cm.
    rel : dict
        Its ``relative_transform`` (as :func:`nested_obb_corners` reads it).
    position : ArrayLike
        The actor's world location, cm.
    pyr : ArrayLike
        The actor's rotation (pitch, yaw, roll), degrees.
    scale : ArrayLike
        The actor's scale, per axis.
    atol : float
        Absolute tolerance, cm, between the rebuilt and the true corners.
        ``np.allclose`` also adds its default relative tolerance, 1e-5 of
        each true coordinate (about 0.5 cm at 50,000 cm). Default 1e-6.

    Returns
    -------
    dict or None
        ``{frame: "world_ue_cm", center, extent, rotation_pyr}``, each rounded
        to 6 places (extent non-negative); None when no such box reproduces the
        corners.
    """
    truth = nested_obb_corners(center, extent, rel, position, pyr, scale)

    s = np.asarray(scale, dtype=float)
    r_rel = rotation_matrix_ue(_rel_pyr(rel))
    r_act = rotation_matrix_ue(pyr)
    eff_r = r_rel @ r_act
    eff_scale = np.asarray(rel["scale"], dtype=float) * s
    eff_pos = (np.asarray(rel["location"], dtype=float) * s) @ r_act + np.asarray(
        position, dtype=float)

    c = np.asarray(center, dtype=float) * eff_scale
    e = np.abs(np.asarray(extent, dtype=float) * eff_scale)
    rebuilt = (c + _SIGNS * e) @ eff_r + eff_pos
    if not np.allclose(rebuilt, truth, atol=atol):
        return None

    pyr_c = pyr_from_rotation_matrix(eff_r)
    return {"frame": "world_ue_cm",
            "center": [round(float(x), 6) for x in (c @ eff_r + eff_pos)],
            "extent": [round(float(x), 6) for x in e],
            "rotation_pyr": [round(float(x), 6) for x in pyr_c]}
