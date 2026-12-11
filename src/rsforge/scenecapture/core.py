"""Data loading, statistics, and discovery for scenecapture analysis."""
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import cv2

from rsforge.common.capture_reader import read_image
from rsforge.common.frame_drops import guarded_item


# ============================================================================
# Data Loading
# ============================================================================

def load_frame(path: Path) -> np.ndarray:
    """Load an ``rgb/`` frame as BGR uint8 (H, W, 3); NEVER None.

    ABSENT and UNDECODABLE are different facts, and this lane no longer collapses
    them into one ``None``: :func:`~rsforge.common.capture_reader.read_image`
    raises ``FileNotFoundError`` for a file that is not there (discovery walks
    ``rgb/``, so a named frame that has vanished is a loud miss) and
    ``FrameDecodeError`` -- after one page-cache-evicting retry, which alone would
    have recovered the frame this lane lost on 2026-08-10 -- for a file that is
    there and will not decode. Both reach the ledger through
    :func:`read_frame_item`. The private one-attempt loader this lane used to
    keep -- which swallowed every exception into a printed warning nothing
    counted -- is deleted with it.

    Parameters
    ----------
    path : Path
        The PNG.

    Returns
    -------
    np.ndarray
        (H, W, 3) uint8, BGR order (cv2's, not inverted).
    """
    return read_image(path, cv2.IMREAD_COLOR)


def _read_frame_payload(path) -> dict:
    """Read the frame, in ``guarded_item``'s payload shape."""
    return {"image": load_frame(Path(path))}


def read_frame_item(path: Union[str, Path], frame_number: int) -> dict:
    """Read one frame under the shared per-item guard (ADR 0007).

    Called by BOTH the pipeline's block worker and the console path's loop, so
    the two cannot drift on what they catch.

    Parameters
    ----------
    path : Union[str, Path]
        The frame's PNG.
    frame_number : int
        The frame number, the result's identity.

    Returns
    -------
    dict
        ``{"frame": n, "image": ndarray}`` on success; ``guarded_item``'s
        failure shape -- carrying the file that would not decode -- on any
        exception, which the caller hands to
        :meth:`~rsforge.common.frame_drops.DropLedger.record_item_failures`.
    """
    return guarded_item(_read_frame_payload, path,
                        identity={"frame": int(frame_number)})


# ============================================================================
# Frame Statistics
# ============================================================================

@dataclass
class FrameStats:
    """Per-frame RGB image statistics; brightness and channel values in 8-bit units (0-255).

    Attributes
    ----------
    frame_number : int
        The frame number.
    mean_brightness : float
        Mean luminance, ``0.299 R + 0.587 G + 0.114 B``.
    std_brightness : float
        Standard deviation of that luminance.
    sharpness : float
        Variance of the 8-bit grayscale image's Laplacian (cv2 default ksize=1), in
        squared 8-bit intensity units; not bounded by 255.
    mean_r : float
        Mean of the R channel.
    mean_g : float
        Mean of the G channel.
    mean_b : float
        Mean of the B channel.
    std_r : float
        Standard deviation of the R channel.
    std_g : float
        Standard deviation of the G channel.
    std_b : float
        Standard deviation of the B channel.
    pixel_count : int
        Width x height, in pixels.
    """

    frame_number: int
    mean_brightness: float  # mean of luminance channel
    std_brightness: float
    sharpness: float  # Laplacian variance
    mean_r: float
    mean_g: float
    mean_b: float
    std_r: float
    std_g: float
    std_b: float
    pixel_count: int


def compute_frame_stats(data: np.ndarray, frame_number: int) -> FrameStats:
    """Compute one frame's RGB image statistics.

    Parameters
    ----------
    data : np.ndarray
        (H, W, 3) uint8 image, BGR order (as :func:`load_frame` returns it).
    frame_number : int
        The frame number.

    Returns
    -------
    FrameStats
        The frame's statistics.
    """
    h, w = data.shape[:2]
    # Convert to float for stats
    b, g, r = cv2.split(data)
    # Luminance approximation: 0.299R + 0.587G + 0.114B
    lum = 0.299 * r.astype(np.float64) + 0.587 * g + 0.114 * b

    # Sharpness via Laplacian variance
    gray = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(lap.var())

    return FrameStats(
        frame_number=frame_number,
        mean_brightness=float(np.mean(lum)),
        std_brightness=float(np.std(lum)),
        sharpness=sharpness,
        mean_r=float(np.mean(r)),
        mean_g=float(np.mean(g)),
        mean_b=float(np.mean(b)),
        std_r=float(np.std(r)),
        std_g=float(np.std(g)),
        std_b=float(np.std(b)),
        pixel_count=h * w,
    )


# ============================================================================
# Workers
# ============================================================================
