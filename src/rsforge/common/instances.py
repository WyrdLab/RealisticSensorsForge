"""Instance-raster decode + per-instance pixel extents — pure, no I/O policy.

The **one** home for the instance-PNG encoding (capture contract §3) and the
pixel-tight bounding extent of an instance mask. Both the segmentation lane and
the fusion annotation product import from here; neither imports the other.

Why this lives in ``common`` and not in a lane
----------------------------------------------
Lane Doctrine §6.3 forbids a consumer reading *"another lane's in-memory objects
/ private derived state"* — a **data** rule. It does not forbid sharing a pure,
side-effect-free function. Sharing one by importing a *lane*, however, points a
dependency arrow sideways between peers, so the arrow points **down** instead:
lanes and fusion both depend on ``common``; neither depends on the other.

Before this module the decode existed twice and the min/max extent three times
(``segmentation.core.data``, ``segmentation.core.analysis``,
``segmentation.renderers.frames``, ``fusion.boxes``). See
``docs/decisions/0002-shared-primitives-live-in-common.md``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np


def decode_instance(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a decoded instance raster into class ids and instance ids.

    Capture contract §3 encoding: RGB PNG with ``R=class_id``, ``G=instance_high``,
    ``B=instance_low``, so ``instance_id = G*256 + B``. ``cv2`` loads BGR(A), hence
    ``B=idx0, G=idx1, R=idx2``.

    Parameters
    ----------
    img : np.ndarray
        (H, W, 3 or 4) uint8 raster in cv2's BGR(A) channel order.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(class_ids, instance_ids)``: (H, W) uint8 and (H, W) uint16.
    """
    b = img[:, :, 0].astype(np.uint16)
    g = img[:, :, 1].astype(np.uint16)
    r = img[:, :, 2].astype(np.uint16)
    return r.astype(np.uint8), g * 256 + b


def load_instance_raster(path: Union[str, Path]) -> tuple[np.ndarray, np.ndarray]:
    """Read an instance PNG from disk and decode it; fail loud on an unreadable file.

    Absence and corruption come back as ``FileNotFoundError`` / ``FrameDecodeError``
    from :func:`~rsforge.common.capture_reader.read_image`. The 3-channel check
    below stays a ``ValueError``: a file that DECODES but is not an instance
    raster is a contract fault, not a decode fault, and retrying it would only
    read the same wrong image twice.

    Parameters
    ----------
    path : Union[str, Path]
        The instance PNG.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(class_ids, instance_ids)`` as :func:`decode_instance` returns them.

    Raises
    ------
    ValueError
        If the decoded image does not have at least 3 channels.
    """
    import cv2

    from rsforge.common.capture_reader import read_image

    img = read_image(path, cv2.IMREAD_UNCHANGED)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"instance PNG is not 3-channel RGB: {path} (shape {img.shape})")
    return decode_instance(img)


def instance_extent(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return the pixel-tight extent of a boolean mask.

    An all-False mask raises ``IndexError`` (from the indexing, not a raise
    here) — callers that can produce one must guard first (the ids in a
    decoded raster always have at least one pixel).

    Parameters
    ----------
    mask : np.ndarray
        (H, W) boolean mask.

    Returns
    -------
    tuple[int, int, int, int]
        ``(cmin, rmin, cmax, rmax)`` in pixels, inclusive.
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = (int(x) for x in np.where(rows)[0][[0, -1]])
    cmin, cmax = (int(x) for x in np.where(cols)[0][[0, -1]])
    return cmin, rmin, cmax, rmax


def all_instance_extents(instance_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return every id's extent and pixel count, from one sort of the raster.

    Row ``k`` of the extents is what :func:`instance_extent` returns for
    ``instance_ids == ids[k]`` (same four numbers, same order, inclusive), but
    the cost does not grow with the number of ids: one per-id comparison is two
    full-image passes, and a frame with a few hundred objects in view paid for
    a few hundred. A stable sort keeps each id's flat indices ascending, so its
    first and last index give its rows; its columns are a reduce over the run.
    For a uint16 raster numpy's stable sort is a radix sort.

    Parameters
    ----------
    instance_ids : np.ndarray
        (H, W) instance-id raster.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(ids, extents, pixels)``: the ids present, ascending, id 0 included
        when present; (N, 4) int ``(cmin, rmin, cmax, rmax)``; (N,) int pixel
        counts. All three are empty for an empty raster.
    """
    w = instance_ids.shape[1]
    flat = instance_ids.ravel()
    if flat.size == 0:
        return (flat[:0].copy(), np.zeros((0, 4), dtype=np.intp),
                np.zeros(0, dtype=np.intp))
    order = np.argsort(flat, kind="stable")
    ordered = flat[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    ends = np.r_[starts[1:], flat.size]
    rows, cols = np.divmod(order, w)
    extents = np.stack([np.minimum.reduceat(cols, starts), rows[starts],
                        np.maximum.reduceat(cols, starts), rows[ends - 1]], axis=1)
    return ordered[starts], extents, ends - starts


def instance_records(class_ids: np.ndarray, instance_ids: np.ndarray, *,
                     include_background: bool = False,
                     declared_classes: dict[int, int] | None = None) -> list[dict]:
    """Build per-instance extent records, ascending by ``instance_id``.

    Each record is ``{instance_id, class_id, bbox: [cmin,rmin,cmax,rmax], pixels,
    bbox_fill}``. ``class_id`` is the per-instance **median** class (robust to
    stencil-edge bleed). ``bbox_fill`` is ``pixels / inclusive_box_area``, rounded
    to 3 dp. ``instance_id == 0`` is background and is excluded unless
    ``include_background`` (the segmentation lane's own analysis reports it).

    Callers name the box key themselves — the seg lane's schema calls it ``bbox``,
    the annotation schema calls it ``bbox_2d``.

    ``declared_classes`` (``{instance_id: class_id}``, normally from
    ``instance_map.json``) turns the median from a silent defence into a guard.
    The median is derived from PIXELS and the map is what the sensor DECLARED;
    keeping both and comparing them is the only independent cross-check rsforge
    has on the class channel, and it is what kept this lane a faithful consumer
    through the pre-``b4ac2a9`` defect that erased ``Cylinder_30B`` from 448 of
    448 class rasters. On a correct capture the two always agree (measured: 0
    disagreements over 168 instance observations on the 2026-08-05 ``series0``
    re-capture), so ``class_id_declared`` is emitted **only where they differ** —
    a correct capture's records keep their exact previous shape, and a
    disagreement is visible rather than quietly absorbed.

    Parameters
    ----------
    class_ids : np.ndarray
        (H, W) class ids, as :func:`decode_instance` returns them.
    instance_ids : np.ndarray
        (H, W) instance ids, the same shape.
    include_background : bool
        Include ``instance_id == 0``. Default False.
    declared_classes : dict[int, int] | None
        ``{instance_id: class_id}`` the sensor declared. Default None, no
        cross-check.

    Returns
    -------
    list[dict]
        One record per instance id present, in the shape above.
    """
    out: list[dict] = []
    for iid in np.unique(instance_ids):
        iid = int(iid)
        if iid == 0 and not include_background:
            continue
        mask = instance_ids == iid
        pixels = int(mask.sum())
        cid = int(np.median(class_ids[mask]))
        cmin, rmin, cmax, rmax = instance_extent(mask)
        area = (cmax - cmin + 1) * (rmax - rmin + 1)
        rec = {
            "instance_id": iid,
            "class_id": cid,
            "bbox": [cmin, rmin, cmax, rmax],
            "pixels": pixels,
            "bbox_fill": round(pixels / area, 3) if area > 0 else 0.0,
        }
        if declared_classes:
            declared = declared_classes.get(iid)
            if declared is not None and int(declared) != cid:
                rec["class_id_declared"] = int(declared)
        out.append(rec)
    return out
