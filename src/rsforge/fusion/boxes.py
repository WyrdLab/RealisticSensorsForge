"""Instance-raster decode + 2D bounding boxes, in fusion's vocabulary.

A thin adapter over ``common.instances``: reads the segmentation lane's
**published** instance raster (``raw_instance/NNNNNN.png``) from disk and names
the box ``bbox_2d`` (the annotation schema's key) rather than ``bbox`` (the seg
lane's key). No geometry, no capture-input.

Doctrine note (corrected 2026-07-09, in the box-annotation v2 review): Lane Doctrine §6.3 forbids
reading *another lane's in-memory objects / private derived state* — a **data**
rule. It never forbade sharing a pure function. An earlier version of this file
read it as forbidding both, and paid for that reading with a duplicate decode and
a third copy of the min/max extent. The shared primitive now lives *below* both
this module and the seg lane, in ``common.instances``; neither peer imports the
other. See ``docs/decisions/0002-shared-primitives-live-in-common.md``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

from rsforge.common.instances import instance_records, load_instance_raster


def decode_instance(path: Union[str, Path]) -> tuple[np.ndarray, np.ndarray]:
    """Decode an instance PNG into its class and instance ids.

    Through :func:`~rsforge.common.instances.load_instance_raster`, which
    raises ``FileNotFoundError`` for a missing file, ``FrameDecodeError`` for
    one that will not decode and ``ValueError`` for an image with fewer than
    3 channels.

    Parameters
    ----------
    path : Union[str, Path]
        A ``raw_instance/NNNNNN.png``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(class_ids, instance_ids)``: uint8 (H, W) and uint16 (H, W).
    """
    return load_instance_raster(path)


def instance_bboxes(class_ids: np.ndarray, instance_ids: np.ndarray) -> list[dict]:
    """Per-instance pixel-tight 2D boxes from a decoded instance raster.

    One dict per instance with ``instance_id > 0``:
    ``{instance_id, class_id, bbox_2d:[cmin,rmin,cmax,rmax], pixels, bbox_fill}``.
    ``bbox_2d`` is ``[x0,y0,x1,y1]`` in pixels, inclusive — identical to the seg
    lane's ``analyze_frame_instance`` box. Sorted by instance_id for stable output.

    Parameters
    ----------
    class_ids : np.ndarray
        uint8 (H, W) class ids, from :func:`decode_instance`.
    instance_ids : np.ndarray
        uint16 (H, W) instance ids, aligned with ``class_ids``.

    Returns
    -------
    list[dict]
        One dict per instance, as above.
    """
    return [
        {
            "instance_id": rec["instance_id"],
            "class_id": rec["class_id"],
            "bbox_2d": rec["bbox"],
            "pixels": rec["pixels"],
            "bbox_fill": rec["bbox_fill"],
        }
        for rec in instance_records(class_ids, instance_ids)
    ]
