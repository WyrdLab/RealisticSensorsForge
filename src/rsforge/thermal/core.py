"""Data loading, statistics, colorization, and discovery."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import cv2

from rsforge.common.frame_drops import read_with_retry

# Optional EXR support
try:
    import OpenEXR
    import Imath
    HAS_OPENEXR = True
except ImportError:
    HAS_OPENEXR = False


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class ThermalConfig:
    """The thermal sensor's configuration, from ``sensor_config.json``.

    Each field is the ``thermal_config`` value of the same name when present,
    else the default here. Temperatures are °C.

    Attributes
    ----------
    ambient_temperature_c : float
        Ambient air temperature, °C.
    sky_temperature_c : float
        Sky temperature, °C.
    sky_view_factor : float
        The sky view factor (dimensionless).
    solar_gain_c : float
        Solar gain, °C.
    sun_exposure_factor : float
        The sun exposure factor (dimensionless).
    min_display_temp_c : float
        Low end of the sensor's display range, °C.
    max_display_temp_c : float
        High end of the sensor's display range, °C.
    netd_c : float
        Noise-equivalent temperature difference, °C.
    class_list : list
        ``thermal_config.class_list``, else empty.
    stencil_allocations : list
        The top-level ``stencil_allocations`` (per-actor stencil ids), else
        empty.
    """

    ambient_temperature_c: float = 20.0
    sky_temperature_c: float = -40.0
    sky_view_factor: float = 0.3
    solar_gain_c: float = 15.0
    sun_exposure_factor: float = 0.5
    min_display_temp_c: float = -10.0
    max_display_temp_c: float = 50.0
    netd_c: float = 0.05
    class_list: list = field(default_factory=list)
    stencil_allocations: list = field(default_factory=list)

    @staticmethod
    def from_json(sensor_dir: Path) -> "ThermalConfig":
        """Load the configuration from a sensor folder's ``sensor_config.json``.

        Through :func:`~rsforge.common.load_sensor_config`: a file that is
        absent or will not load gives the defaults.

        Parameters
        ----------
        sensor_dir : Path
            The thermal sensor folder.

        Returns
        -------
        ThermalConfig
            The configuration.
        """
        from rsforge.common import load_sensor_config

        data = load_sensor_config(str(sensor_dir)) or {}

        cfg = ThermalConfig()
        tc = data.get("thermal_config", {})
        for key in [
            "ambient_temperature_c", "sky_temperature_c", "sky_view_factor",
            "solar_gain_c", "sun_exposure_factor", "min_display_temp_c",
            "max_display_temp_c", "netd_c",
        ]:
            if key in tc:
                setattr(cfg, key, tc[key])
        cfg.class_list = tc.get("class_list", [])
        cfg.stencil_allocations = data.get("stencil_allocations", [])
        return cfg

    @property
    def display_range(self) -> float:
        """The display range's width, °C (at least 0.001)."""
        return max(self.max_display_temp_c - self.min_display_temp_c, 0.001)


# ============================================================================
# Frame Statistics
# ============================================================================

@dataclass
class FrameStats:
    """One frame's temperature statistics, over its non-NaN pixels.

    Temperatures are °C. A frame whose every pixel is NaN (no hit: a view of
    open sky) is EMPTY: ``pixel_count`` is 0 and every temperature is None,
    never a 0 °C sentinel. A caller lists an empty frame and leaves it out of
    every reduction; a None that reaches arithmetic or a ``min`` raises.

    Attributes
    ----------
    frame_number : int
        The frame number.
    min_temp : Optional[float]
        Lowest temperature, °C; None when empty.
    max_temp : Optional[float]
        Highest temperature, °C; None when empty.
    mean_temp : Optional[float]
        Mean temperature, °C; None when empty.
    std_temp : Optional[float]
        Standard deviation, °C; None when empty.
    median_temp : Optional[float]
        Median temperature, °C; None when empty.
    pixel_count : int
        The number of non-NaN pixels.
    """

    frame_number: int
    min_temp: Optional[float]
    max_temp: Optional[float]
    mean_temp: Optional[float]
    std_temp: Optional[float]
    median_temp: Optional[float]
    pixel_count: int

    @property
    def empty(self) -> bool:
        """Whether every pixel was NaN, so the frame has no temperatures."""
        return self.pixel_count == 0


# ============================================================================
# EXR Loading
# ============================================================================

def load_exr_temperature(path: Path) -> Optional[np.ndarray]:
    """Load a raw thermal EXR's R channel, or None if it cannot be read.

    None must be ACCOUNTED for by the caller, never skipped — see
    :mod:`rsforge.common.frame_drops`. Retried once after a page-cache evict;
    each failed attempt prints a warning. Also None, silently, when OpenEXR
    is not installed.

    Parameters
    ----------
    path : Path
        The ``raw/`` EXR.

    Returns
    -------
    np.ndarray or None
        (H, W) float32 temperature, °C, NaN where nothing was hit
        (capture-input contract, thermal); or None.
    """
    if not HAS_OPENEXR:
        return None
    return read_with_retry(_read_exr_temperature, path)


def _read_exr_temperature(path: Path) -> Optional[np.ndarray]:
    """Read the R channel with OpenEXR, once; return None on any failure."""
    try:
        exr = OpenEXR.InputFile(str(path))
        header = exr.header()
        dw = header["dataWindow"]
        w = dw.max.x - dw.min.x + 1
        h = dw.max.y - dw.min.y + 1
        pt = Imath.PixelType(Imath.PixelType.FLOAT)
        r_str = exr.channel("R", pt)
        arr = np.frombuffer(r_str, dtype=np.float32).reshape(h, w)
        return arr
    except Exception as e:
        print(f"  Warning: Failed to load EXR {path.name}: {e}")
        return None


def compute_frame_stats(temp_array: np.ndarray, frame_number: int) -> FrameStats:
    """Compute one frame's temperature statistics, ignoring NaN pixels.

    Parameters
    ----------
    temp_array : np.ndarray
        (H, W) temperature, °C, NaN for no hit.
    frame_number : int
        The frame number.

    Returns
    -------
    FrameStats
        The statistics; empty (every temperature None) when every pixel is
        NaN.
    """
    flat = temp_array.ravel()
    valid = flat[~np.isnan(flat)]
    n_valid = len(valid)
    if n_valid == 0:
        return FrameStats(
            frame_number=frame_number,
            min_temp=None, max_temp=None, mean_temp=None,
            std_temp=None, median_temp=None, pixel_count=0,
        )
    return FrameStats(
        frame_number=frame_number,
        min_temp=float(np.min(valid)),
        max_temp=float(np.max(valid)),
        mean_temp=float(np.mean(valid)),
        std_temp=float(np.std(valid)),
        median_temp=float(np.median(valid)),
        pixel_count=n_valid,
    )


# ============================================================================
# Normalization
# ============================================================================

def should_use_log(min_t: float, max_t: float) -> bool:
    """Decide whether log normalisation would help.

    Uses log when the ratio of max to min is large (>10x), indicating detail
    would be lost at the low end with linear. NOTE: the ratio is of the °C
    values, so it depends on where 0 °C falls: never log when ``min_t`` is at
    or below 0 °C, and log for a span as small as 1 to 11 °C.

    Parameters
    ----------
    min_t : float
        Low end of the range, °C.
    max_t : float
        High end of the range, °C.

    Returns
    -------
    bool
        True when ``min_t > 0`` and ``max_t / min_t > 10``.
    """
    if min_t <= 0.0:
        return False  # log undefined for negative/zero temps
    return max_t / min_t > 10.0


def normalize_temperature(temp_array: np.ndarray, min_t: float,
                          max_t: float, log_scale: bool = False) -> np.ndarray:
    """Normalise temperatures to [0, 1] over ``[min_t, max_t]``.

    Values outside the range are clipped to its ends. NaN stays NaN (the
    caller masks it; :func:`colorize_temperature` replaces it first). Log
    mode maps ``log(T - min_t + 1) / log(range + 1)``, with T in °C.

    Parameters
    ----------
    temp_array : np.ndarray
        Temperatures, °C.
    min_t : float
        Low end of the range, °C.
    max_t : float
        High end of the range, °C (a range under 0.001 is taken as 0.001).
    log_scale : bool
        Log instead of linear. Default False.

    Returns
    -------
    np.ndarray
        The normalised values, same shape.
    """
    rng = max(max_t - min_t, 0.001)
    shifted = np.clip(temp_array - min_t, 0.0, rng)

    if log_scale and rng > 0:
        # log(1) = 0, log(range+1) = max -> maps [min_t, max_t] to [0, 1]
        log_max = np.log(rng + 1.0)
        normalized = np.log(shifted + 1.0) / log_max
    else:
        normalized = shifted / rng

    return np.clip(normalized, 0.0, 1.0)


# ============================================================================
# Colorization
# ============================================================================

_IRONBOW_LUT = None


def _get_ironbow_lut() -> np.ndarray:
    """Get or build 256-entry Ironbow LUT (BGR for OpenCV)."""
    global _IRONBOW_LUT
    if _IRONBOW_LUT is not None:
        return _IRONBOW_LUT
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        if t < 0.25:
            s = t / 0.25
            r, g, b = 0, 0, int(128 * s)
        elif t < 0.5:
            s = (t - 0.25) / 0.25
            r, g, b = int(200 * s), 0, int(128 + 50 * s)
        elif t < 0.75:
            s = (t - 0.5) / 0.25
            r, g, b = int(200 + 55 * s), int(200 * s), int(178 * (1 - s))
        else:
            s = (t - 0.75) / 0.25
            r, g, b = 255, int(200 + 55 * s), int(128 * s)
        lut[i] = [b, g, r]  # BGR
    _IRONBOW_LUT = lut
    return lut


def get_ironbow_colormap():
    """Build a matplotlib colormap matching the Ironbow LUT.

    Returns
    -------
    ListedColormap or None
        The 256-entry ``ironbow`` colormap; None without matplotlib.
    """
    try:
        from matplotlib.colors import ListedColormap
    except ImportError:
        return None
    lut = _get_ironbow_lut()
    # LUT is BGR uint8 -> convert to RGB float [0,1]
    rgb = lut[:, ::-1].astype(np.float64) / 255.0
    return ListedColormap(rgb, name="ironbow")


def colorize_temperature(temp_array: np.ndarray, min_t: float,
                         max_t: float, log_scale: bool = False) -> np.ndarray:
    """Colourise temperatures with the Ironbow palette.

    Values outside ``[min_t, max_t]`` take the palette's ends; NaN (no hit)
    pixels are black.

    Parameters
    ----------
    temp_array : np.ndarray
        (H, W) temperatures, °C.
    min_t : float
        Temperature at the palette's low end, °C.
    max_t : float
        Temperature at the palette's high end, °C.
    log_scale : bool
        Log instead of linear normalisation. Default False.

    Returns
    -------
    np.ndarray
        (H, W, 3) BGR uint8.
    """
    nan_mask = np.isnan(temp_array)
    safe = np.where(nan_mask, min_t, temp_array)
    normalized = normalize_temperature(safe, min_t, max_t, log_scale)
    idx = (normalized * 255).astype(np.uint8)
    lut = _get_ironbow_lut()
    h, w = idx.shape
    colorized = lut[idx.ravel()].reshape(h, w, 3)
    colorized[nan_mask] = [0, 0, 0]
    return colorized


# ============================================================================
# Workers (run in subprocess)
# ============================================================================

def stats_worker(args: tuple) -> Optional[FrameStats]:
    """Load one EXR and compute its statistics; a worker.

    Parameters
    ----------
    args : tuple
        ``(frame_path_str, frame_num)``.

    Returns
    -------
    FrameStats or None
        The statistics; None when the EXR does not load.
    """
    frame_path_str, frame_num = args
    temp = load_exr_temperature(Path(frame_path_str))
    if temp is None:
        return None
    return compute_frame_stats(temp, frame_num)


def colorize_worker(args: tuple) -> bool:
    """Load one EXR, colourise it and write ``<frame:06d>.png``; a worker.

    Parameters
    ----------
    args : tuple
        ``(frame_path_str, frame_num, min_t, max_t, log_scale,
        colorized_dir_str)``; temperatures in °C.

    Returns
    -------
    bool
        False when the EXR does not load; True otherwise (the
        ``cv2.imwrite`` result is not checked).
    """
    frame_path_str, frame_num, min_t, max_t, log_scale, \
        colorized_dir_str = args
    temp = load_exr_temperature(Path(frame_path_str))
    if temp is None:
        return False
    colorized = colorize_temperature(temp, min_t, max_t, log_scale)
    out_path = Path(colorized_dir_str) / f"{frame_num:06d}.png"
    cv2.imwrite(str(out_path), colorized)
    return True
