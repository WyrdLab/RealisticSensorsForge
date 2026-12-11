"""Resolution detection and validation utilities."""

from pathlib import Path
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from rsforge.dvs.io.codecs.base import BaseCodec


# Standard event camera resolutions (width, height)
# Sorted by width for snapping logic
STANDARD_RESOLUTIONS = [
    (320, 240),    # Prophesee QVGA, iniVation DAVIS240
    (346, 260),    # iniVation DAVIS346
    (640, 480),    # Prophesee VGA (Gen3, Gen3.1, Gen4.1)
    (800, 600),    # CelePixel CeleX-V
    (1280, 720),   # Prophesee HD (Gen4, Gen4.1 HD)
    (1280, 800),   # CelePixel CeleX-V HD
    (1920, 1080),  # Future / high-res research sensors
]

# Flat lists for independent axis snapping (fallback)
COMMON_WIDTHS = sorted(set(w for w, h in STANDARD_RESOLUTIONS))
COMMON_HEIGHTS = sorted(set(h for w, h in STANDARD_RESOLUTIONS))


def detect_resolution(x: np.ndarray, y: np.ndarray) -> Tuple[int, int]:
    """Guess the sensor resolution from event coordinates.

    The raw size is ``max + 1`` on each axis. It snaps first to the smallest
    entry of :data:`STANDARD_RESOLUTIONS` (in list order) that is at least
    the raw size and at most 10% above it on both axes; failing that, each
    axis snaps alone to a common width or height the same way, or stays raw.

    Parameters
    ----------
    x : np.ndarray
        Event columns.
    y : np.ndarray
        Event rows.

    Returns
    -------
    Tuple[int, int]
        ``(width, height)``; ``(640, 480)`` when there are no events.
    """
    if len(x) == 0 or len(y) == 0:
        return 640, 480  # Default fallback

    raw_w = int(x.max()) + 1
    raw_h = int(y.max()) + 1

    # Try paired match first — both axes must fit a known sensor
    best = _snap_to_standard(raw_w, raw_h)
    if best is not None:
        return best

    # Fallback: snap each axis independently
    width = _snap_axis(raw_w, COMMON_WIDTHS)
    height = _snap_axis(raw_h, COMMON_HEIGHTS)

    return width, height


def _snap_to_standard(raw_w: int, raw_h: int, tolerance: float = 0.10) -> Optional[Tuple[int, int]]:
    """
    Try to match (raw_w, raw_h) to a known sensor resolution.

    Returns the standard resolution if raw values are within tolerance
    (raw coords can be slightly below the true resolution due to sparse
    activity near sensor edges). Returns None if no match.
    """
    for std_w, std_h in STANDARD_RESOLUTIONS:
        w_ok = raw_w <= std_w <= raw_w * (1 + tolerance)
        h_ok = raw_h <= std_h <= raw_h * (1 + tolerance)
        if w_ok and h_ok:
            return std_w, std_h
    return None


def _snap_axis(raw_val: int, standards: list) -> int:
    """Snap a single axis value to nearest standard if within 10%."""
    for s in standards:
        if raw_val <= s <= raw_val * 1.1:
            return s
    return raw_val


def quick_scan_resolution(path: Path, codec: Optional["BaseCodec"] = None,
                          max_events: int = 100_000) -> Tuple[int, int]:
    """Estimate a file's resolution from its header or its first events.

    A codec passed in with ``get_header`` (Prophesee RAW) is asked first, and
    a header with both dimensions wins; with ``codec`` None the codec is
    detected only AFTER that step, so a RAW header is never read. Otherwise the file is decoded -- streamed
    chunk by chunk until ``max_events`` are read, or loaded whole and cut to
    ``max_events`` -- and :func:`detect_resolution` guesses from those. Every
    failure is swallowed: a header that cannot be read falls through to the
    scan, and a decode error returns the fallback.

    Parameters
    ----------
    path : Path
        The event file.
    codec : Optional["BaseCodec"]
        The codec to read it with; None detects one from the file. Default
        None.
    max_events : int
        About how many events to scan; a streamed read stops at the first
        chunk that reaches it. Default 100_000.

    Returns
    -------
    Tuple[int, int]
        ``(width, height)``; ``(640, 480)`` when no codec matches, decoding
        fails or nothing is decoded.
    """
    path = Path(path)

    # Try file header first (RAW files embed resolution)
    if codec is not None and hasattr(codec, 'get_header'):
        try:
            header = codec.get_header(path)
            if header.width > 0 and header.height > 0:
                return header.width, header.height
        except Exception:
            pass

    # Stream-decode first chunk and scan coordinates
    if codec is None:
        from rsforge.dvs.io.codecs import detect_codec
        codec = detect_codec(path)

    if codec is None:
        return 640, 480  # Can't detect

    # Read first chunk via streaming
    all_x = []
    all_y = []
    total = 0

    try:
        if codec.codec_info.can_stream:
            for batch in codec.load_file_streaming(path):
                all_x.append(batch.x)
                all_y.append(batch.y)
                total += batch.num_events
                if total >= max_events:
                    break
        else:
            batch = codec.load_file(path)
            all_x.append(batch.x[:max_events])
            all_y.append(batch.y[:max_events])
    except Exception:
        return 640, 480

    if not all_x:
        return 640, 480

    x = np.concatenate(all_x)
    y = np.concatenate(all_y)

    return detect_resolution(x, y)


def validate_resolution(width: int, height: int) -> bool:
    """Check that a resolution is positive and at most 4096 on each axis.

    Parameters
    ----------
    width : int
        Width in pixels.
    height : int
        Height in pixels.

    Returns
    -------
    bool
        Whether ``0 < width <= 4096`` and ``0 < height <= 4096``.
    """
    return width > 0 and height > 0 and width <= 4096 and height <= 4096
