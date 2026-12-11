"""Core data structures and utilities."""

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics, compute_statistics
from rsforge.dvs.core.resolution import detect_resolution, validate_resolution
from rsforge.dvs.core.batch_summary import (
    BatchSummary, FrameSummary, AnomalyThresholds, compute_batch_summary
)
from rsforge.dvs.core.windowing import (
    WindowMode, WindowConfig, split_into_windows, iterate_windows,
    estimate_window_count, detect_continuous_data
)

__all__ = [
    "EventBatch",
    "FrameStatistics",
    "compute_statistics",
    "detect_resolution",
    "validate_resolution",
    "BatchSummary",
    "FrameSummary",
    "AnomalyThresholds",
    "compute_batch_summary",
    "WindowMode",
    "WindowConfig",
    "split_into_windows",
    "iterate_windows",
    "estimate_window_count",
    "detect_continuous_data",
]
