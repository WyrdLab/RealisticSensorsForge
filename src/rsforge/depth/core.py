"""Data loading, statistics, and discovery for depth analysis."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import cv2

from rsforge.common.capture_reader import valid_depth_mask
from rsforge.common.frame_drops import read_with_retry

# Optional EXR support
try:
    import OpenEXR
    import Imath
    HAS_OPENEXR = True
except ImportError:
    HAS_OPENEXR = False


# ============================================================================
# Data Loading
# ============================================================================

def load_frame(path: Path) -> Optional[np.ndarray]:
    """Load a raw depth EXR's R channel, or None if it cannot be read.

    None must be ACCOUNTED for by the caller, never skipped — see
    :mod:`rsforge.common.frame_drops`. Retried once after a page-cache evict;
    each failed attempt prints a warning. An absent file is None too.

    Parameters
    ----------
    path : Path
        The ``raw/`` EXR.

    Returns
    -------
    np.ndarray or None
        (H, W) float32 UE planar optical-z in centimetres (65504 where nothing
        was hit), or None.

    Raises
    ------
    RuntimeError
        If the OpenEXR package is not installed.
    """
    if not HAS_OPENEXR:
        raise RuntimeError(
            "OpenEXR is required to read depth .exr frames but is not installed. "
            "Install it: uv sync --all-extras (or pip install OpenEXR)."
        )
    return read_with_retry(_read_exr_r, path)


def _read_exr_r(path: Path) -> Optional[np.ndarray]:
    """Read the R channel with OpenEXR, once; return None on any failure."""
    try:
        exr = OpenEXR.InputFile(str(path))
        header = exr.header()
        dw = header["dataWindow"]
        w = dw.max.x - dw.min.x + 1
        h = dw.max.y - dw.min.y + 1
        pt = Imath.PixelType(Imath.PixelType.FLOAT)
        buf = exr.channel("R", pt)
        return np.frombuffer(buf, dtype=np.float32).reshape(h, w)
    except Exception as e:
        print(f"  Warning: Failed to load EXR {path.name}: {e}")
        return None


# ============================================================================
# Frame Statistics
# ============================================================================

# Which pixels are surfaces is capture_reader.valid_depth_mask's decision, the
# ONE depth-validity policy: finite, > 0, and below the 65504 half-float
# saturation the EXR holds for sky / no-hit. This lane used its own
# 1e7 cm cut until 2026-10-26, which let saturated sky (86-90% of a MultiCamera
# fixture frame) through as a surface 655 m away: coverage read 1.0 and
# max_depth 65504 on every frame. The config's depth_config.max_depth is NOT
# applied here (no sensor_cfg is passed): it is the colorization range.


@dataclass
class FrameStats:
    """Per-frame depth statistics, over the frame's valid pixels.

    Valid means a surface hit by
    :func:`~rsforge.common.capture_reader.valid_depth_mask` (finite, > 0, below
    the 65504 no-hit saturation); depths are UE planar optical-z in
    centimetres. A frame with NO valid pixel (all sky) is EMPTY: every depth
    is None, never a 0 cm sentinel, and a caller lists it and leaves it out
    of every depth reduction (a None that reaches arithmetic raises). Its
    pixel counts and coverage (0.0) are real measurements and stay.

    Attributes
    ----------
    frame_number : int
        The frame number.
    min_depth : Optional[float]
        Smallest valid depth, cm; None when empty.
    max_depth : Optional[float]
        Largest valid depth, cm; None when empty.
    mean_depth : Optional[float]
        Mean valid depth, cm; None when empty.
    std_depth : Optional[float]
        Standard deviation of the valid depths, cm; None when empty.
    median_depth : Optional[float]
        Median valid depth, cm; None when empty.
    valid_pixels : int
        The number of valid pixels.
    total_pixels : int
        The frame's pixel count.
    coverage : float
        ``valid_pixels / total_pixels``.
    """

    frame_number: int
    min_depth: Optional[float]
    max_depth: Optional[float]
    mean_depth: Optional[float]
    std_depth: Optional[float]
    median_depth: Optional[float]
    valid_pixels: int
    total_pixels: int
    coverage: float  # fraction of pixels with valid depth

    @property
    def empty(self) -> bool:
        """Whether no pixel was valid, so the frame has no depths."""
        return self.valid_pixels == 0


def compute_frame_stats(data: np.ndarray, frame_number: int) -> FrameStats:
    """Compute one frame's depth statistics.

    Excludes everything :func:`~rsforge.common.capture_reader.valid_depth_mask`
    rejects: non-finite, non-positive, and the 65504 no-hit saturation (sky).

    Parameters
    ----------
    data : np.ndarray
        (H, W) depth, UE planar optical-z in centimetres.
    frame_number : int
        The frame number.

    Returns
    -------
    FrameStats
        The frame's statistics; empty (every depth None) when no pixel is
        valid.
    """
    total = data.size
    valid_mask = valid_depth_mask(data)
    valid = data[valid_mask]
    n_valid = len(valid)

    if n_valid == 0:
        return FrameStats(
            frame_number=frame_number,
            min_depth=None, max_depth=None, mean_depth=None,
            std_depth=None, median_depth=None,
            valid_pixels=0, total_pixels=total, coverage=0.0,
        )
    return FrameStats(
        frame_number=frame_number,
        min_depth=float(np.min(valid)),
        max_depth=float(np.max(valid)),
        mean_depth=float(np.mean(valid)),
        std_depth=float(np.std(valid)),
        median_depth=float(np.median(valid)),
        valid_pixels=n_valid,
        total_pixels=total,
        coverage=n_valid / total,
    )


# ============================================================================
# Colorization
# ============================================================================

def colorize_depth(data: np.ndarray, min_d: float, max_d: float) -> np.ndarray:
    """Colorize a depth array with the INFERNO colormap.

    ``[min_d, max_d]`` maps linearly onto the colormap and is clipped at both
    ends. Pixels that are not surface hits (non-finite, <= 0, or the 65504
    no-hit saturation: sky) are black.

    Parameters
    ----------
    data : np.ndarray
        (H, W) depth, cm.
    min_d : float
        The depth drawn at the colormap's low end, cm.
    max_d : float
        The depth drawn at its high end, cm.

    Returns
    -------
    np.ndarray
        (H, W, 3) uint8, BGR.
    """
    valid_mask = valid_depth_mask(data)
    safe = np.where(valid_mask, data, min_d)
    rng = max(max_d - min_d, 0.001)
    normalized = np.clip((safe - min_d) / rng, 0.0, 1.0)
    idx = (normalized * 255).astype(np.uint8)
    colorized = cv2.applyColorMap(idx, cv2.COLORMAP_INFERNO)
    colorized[~valid_mask] = [0, 0, 0]
    return colorized


def compute_edge_map(data: np.ndarray) -> np.ndarray:
    """Compute a depth discontinuity map from the Sobel gradient magnitude.

    Invalid pixels are zeroed before the Sobel (so a valid/invalid border is
    an edge) and are 0 in the result; the magnitude is scaled so its 99th
    percentile over valid pixels is 255.

    Parameters
    ----------
    data : np.ndarray
        (H, W) depth, cm.

    Returns
    -------
    np.ndarray
        (H, W) uint8.
    """
    valid_mask = valid_depth_mask(data)
    safe = np.where(valid_mask, data, 0).astype(np.float32)
    gx = cv2.Sobel(safe, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(safe, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    # Normalize to 0-255
    mag_max = np.percentile(mag[valid_mask], 99) if valid_mask.any() else 1.0
    mag_max = max(mag_max, 0.001)
    result = np.clip(mag / mag_max * 255, 0, 255).astype(np.uint8)
    result[~valid_mask] = 0
    return result


def compute_coverage_map(data: np.ndarray) -> np.ndarray:
    """Compute a binary coverage map: 255 = valid depth, 0 = invalid.

    Validity is :func:`~rsforge.common.capture_reader.valid_depth_mask`'s:
    sky (the 65504 saturation) is 0.

    Parameters
    ----------
    data : np.ndarray
        (H, W) depth, cm.

    Returns
    -------
    np.ndarray
        (H, W) uint8.
    """
    valid_mask = valid_depth_mask(data)
    result = np.zeros(data.shape, dtype=np.uint8)
    result[valid_mask] = 255
    return result


# ============================================================================
# Workers
# ============================================================================

def stats_worker(args: tuple) -> Optional[FrameStats]:
    """Load one frame and compute its stats (a pool worker).

    Parameters
    ----------
    args : tuple
        ``(frame_path_str, frame_num)``.

    Returns
    -------
    FrameStats or None
        The stats, or None when the frame could not be read.
    """
    frame_path_str, frame_num = args
    data = load_frame(Path(frame_path_str))
    if data is None:
        return None
    return compute_frame_stats(data, frame_num)


def render_worker(args: tuple) -> bool:
    """Load one frame and write its colorized, edge and coverage PNGs (a pool worker).

    Parameters
    ----------
    args : tuple
        ``(frame_path_str, frame_num, colorized_dir, edge_dir, coverage_dir,
        min_d, max_d)``: the three existing output dirs and the colorization
        range in cm.

    Returns
    -------
    bool
        True when the frame was read and the PNGs written; False when it could
        not be read. ``cv2.imwrite`` results are not checked.
    """
    (frame_path_str, frame_num, colorized_dir, edge_dir,
     coverage_dir, min_d, max_d) = args
    data = load_frame(Path(frame_path_str))
    if data is None:
        return False

    fname = f"{frame_num:06d}.png"

    colorized = colorize_depth(data, min_d, max_d)
    cv2.imwrite(str(Path(colorized_dir) / fname), colorized)

    edge = compute_edge_map(data)
    cv2.imwrite(str(Path(edge_dir) / fname), edge)

    coverage = compute_coverage_map(data)
    cv2.imwrite(str(Path(coverage_dir) / fname), coverage)

    return True
