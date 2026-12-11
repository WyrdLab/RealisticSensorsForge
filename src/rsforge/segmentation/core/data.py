"""Data loading, frame discovery, and image decoding."""
import cv2
import numpy as np
import os

from rsforge.common import (  # noqa: F401 (re-export for callers)
    load_sensor_config, load_frame_metadata,
)
from rsforge.common.discovery import discover_frames_multi
from rsforge.common.capture_reader import capture_window, read_image
from rsforge.common.instance_map import load_instance_map as _load_instance_map
from rsforge.common.instances import decode_instance as _decode_instance


def extract_timestamp(meta: dict, sensor_dir: str | None = None) -> float | None:
    """Return a frame's time, in SECONDS, from its metadata dict.

    The time is its ``capture_end_ns`` — the render instant (RS ADR-0034) — read through
    ``common.capture_reader.capture_window`` — which also converts captures
    written before ADR-0034 — else the first PRESENT of the legacy
    ``timestamp`` → ``timestamp_s`` → ``time`` keys (a literal ``0.0``
    counts). ``None`` when none is present. ``sensor_dir`` names the stream for
    the reader's once-per-stream old-form note.

    History: this lane-local reader once missed the key the captures actually
    wrote, so every ``_summary.json`` recorded ``has_timestamps: false`` on runs
    that had otherwise succeeded. Routing through the ONE shared reader is what
    keeps a lane from drifting off the capture's time field again.

    This is the LANE's own per-frame time axis. It is also the cross-export
    join key now (``capture_end_ns`` is the same integer on every sensor and
    on TrackedActors for one tick), but a join must use the exact integer from
    ``capture_reader``, never this float.

    Parameters
    ----------
    meta : dict
        One frame's parsed metadata JSON.
    sensor_dir : str | None
        The stream's folder, named in the old-form note. Default None.

    Returns
    -------
    float or None
        The time in seconds, or None.

    Raises
    ------
    CaptureTimeError
        If the capture-time fields are present but unusable.
    """  # noqa: DOC502 -- propagates from capture_window
    win = capture_window(meta, source=sensor_dir)
    if win is not None:
        return win[1] * 1e-9
    for key in ("timestamp", "timestamp_s", "time"):
        if key in meta and meta[key] is not None:
            return float(meta[key])
    return None


def load_instance_map(sensor_dir: str) -> dict:
    """Load ``instance_map.json`` as ``{instance_id: entry}``.

    Lane-local re-export of the shared schema-2 reader. Entries are per-COMPONENT
    (capture contract §3a) and carry a denormalised ``actor_name``, so the label
    call sites in this lane read the same key they always did. Schema-1 captures
    raise — see ``common.instance_map``.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.

    Returns
    -------
    dict
        ``{int instance_id: entry}``; empty when there is no map.

    Raises
    ------
    ValueError
        If the map is not schema 2.
    """  # noqa: DOC502 -- propagates from common.instance_map
    return _load_instance_map(sensor_dir)


def discover_frames(sensor_dir: str, semantic_dir: str = "raw",
                    instance_dir: str = "raw_instance") -> list[int]:
    """List the frames to analyse: ``semantic_dir``'s, else ``instance_dir``'s.

    Not the union: :func:`~rsforge.common.discovery.discover_frames_multi`
    returns the first subfolder's frames when it has any.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    semantic_dir : str
        The class-id subfolder. Default ``raw``.
    instance_dir : str
        The instance subfolder. Default ``raw_instance``.

    Returns
    -------
    list[int]
        Sorted frame numbers of ``.png`` files.
    """
    return discover_frames_multi(sensor_dir, [semantic_dir, instance_dir],
                                 extensions=("png",))


def load_frame(sensor_dir: str, frame: int, output_type: str) -> np.ndarray | None:
    """Load a single frame PNG. None if the file is ABSENT.

    Absence is legitimate here -- discovery takes ``raw/``'s frames (and
    ``raw_instance/``'s only when ``raw/`` has none), and ``raw_instance/``
    starts a frame later (contract hazard 15), so a frame one stream carries and
    the other does not is a normal shorter stream, not a fault. A file that is PRESENT and will not
    decode raises :class:`~rsforge.common.frame_drops.FrameDecodeError` from
    :func:`~rsforge.common.capture_reader.read_image` (after one page-cache-
    evicting retry); the two used to look identical here, so a corrupt frame
    merged as an empty result and vanished from the sequence.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    frame : int
        The frame number.
    output_type : str
        The subfolder (``raw``, ``raw_instance``, ...).

    Returns
    -------
    np.ndarray or None
        The PNG as decoded with ``IMREAD_UNCHANGED`` (2-D, or BGR(A)); None
        when absent.

    Raises
    ------
    FrameDecodeError
        If the file is present and will not decode.
    """  # noqa: DOC502 -- propagates from read_image
    path = os.path.join(sensor_dir, output_type, f"{frame:06d}.png")
    if not os.path.exists(path):
        return None
    return read_image(path, cv2.IMREAD_UNCHANGED)


def decode_semantic(img: np.ndarray) -> np.ndarray | None:
    """Extract the class ids from a decoded ``raw/`` image.

    Parameters
    ----------
    img : np.ndarray
        As :func:`load_frame` returns it; None passes through.

    Returns
    -------
    np.ndarray or None
        The (H, W) image itself when 2-D, else its channel 0 (B in cv2's
        order) — see the FIXME below; None for None.
    """
    # FIXME: for a 3-channel image this takes channel 0, which is B in cv2's
    # BGR order, while the contract puts the class id in R and the shared
    # reader common.capture_reader.load_class_png takes channel 2. A grayscale
    # raw/ PNG (2-D) is unaffected; an RGB one with R != B decodes the wrong
    # class here (an image with R=5, B=0 gives class 0, reproduced
    # 2026-10-27). Read R, or call the shared reader.
    if img is None:
        return None
    if len(img.shape) == 3:
        return img[:, :, 0]
    return img


def decode_instance(img: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Decode instance image → (class_ids uint8, instance_ids uint16).

    Lane-local wrapper: keeps this lane's ``None`` passthrough over the shared
    encoding in ``common.instances``.

    Parameters
    ----------
    img : np.ndarray
        A decoded ``raw_instance/`` image (BGR(A)); None passes through.

    Returns
    -------
    tuple[np.ndarray | None, np.ndarray | None]
        ``(class_ids, instance_ids)``: (H, W) uint8 (R) and uint16
        (``G * 256 + B``); ``(None, None)`` for None.
    """
    if img is None:
        return None, None
    return _decode_instance(img)
