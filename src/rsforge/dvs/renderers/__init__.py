"""Rendering utilities for visualizations."""

from rsforge.dvs.renderers.matplotlib_renderer import render_single
from rsforge.dvs.renderers.raw_image_renderer import save_raw_image, save_all_raw
from rsforge.dvs.renderers.parallel import (
    BatchConfig, BatchResult, process_batch_parallel
)
from rsforge.dvs.renderers.comparison import (
    render_comparison, render_validation_comparison, compute_comparison_metrics,
    compute_spatial_diff
)
from rsforge.dvs.renderers.summary_renderer import render_batch_summary

__all__ = [
    "render_single",
    "save_raw_image",
    "save_all_raw",
    "BatchConfig",
    "BatchResult",
    "process_batch_parallel",
    "render_comparison",
    "render_validation_comparison",
    "compute_comparison_metrics",
    "compute_spatial_diff",
    "render_batch_summary",
]
