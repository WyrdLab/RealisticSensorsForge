"""Thermal analysis for RealisticSensors."""

from rsforge.thermal.core import (
    ThermalConfig, FrameStats,
    load_exr_temperature, compute_frame_stats,
    colorize_temperature, get_ironbow_colormap,
    normalize_temperature, should_use_log,
)

__all__ = [
    "ThermalConfig", "FrameStats",
    "load_exr_temperature", "compute_frame_stats",
    "colorize_temperature", "get_ironbow_colormap",
    "normalize_temperature", "should_use_log",
]
