"""Centralized statistics computation for DVS events."""

from dataclasses import dataclass, field
from typing import List
import numpy as np

from rsforge.dvs.core.events import EventBatch


@dataclass
class FrameStatistics:
    """Statistics of one frame's events (see :func:`compute_statistics`).

    The spatial fields stay 0 when the batch has no size or no event falls
    inside it.

    Attributes
    ----------
    total_events : int
        All events, in bounds or not. Default 0.
    positive_events : int
        Events with polarity 1. Default 0.
    negative_events : int
        All other events. Default 0.
    positive_ratio : float
        ``positive_events / total_events``; 0 for an empty frame. Default 0.0.
    duration_ns : int
        Last minus first event timestamp, ns (the span of the events, not of
        the capture window). Default 0.
    duration_us : float
        ``duration_ns`` in microseconds. Default 0.0.
    duration_ms : float
        ``duration_ns`` in milliseconds. Default 0.0.
    t_min_ns : int
        Earliest event timestamp, ns. Default 0.
    t_max_ns : int
        Latest event timestamp, ns. Default 0.
    active_pixels : int
        In-bounds pixels with at least one event. Default 0.
    coverage_percent : float
        ``100 * active_pixels / (width * height)``. Default 0.0.
    events_per_active_pixel : float
        ``total_events / active_pixels`` -- out-of-bounds events included in
        the numerator. Default 0.0.
    max_events_per_pixel : int
        The busiest pixel's event count. Default 0.
    hotspot_x : int
        The busiest pixel's column (the first in row-major order on a tie).
        Default 0.
    hotspot_y : int
        The busiest pixel's row. Default 0.
    centroid_x : float
        Mean column of the in-bounds events. Default 0.0.
    centroid_y : float
        Mean row of the in-bounds events. Default 0.0.
    std_x : float
        Standard deviation of their columns. Default 0.0.
    std_y : float
        Standard deviation of their rows. Default 0.0.
    frame_number : int
        The batch's frame number. Default -1.
    width : int
        The batch's width. Default 0.
    height : int
        The batch's height. Default 0.
    """
    
    # Basic counts
    total_events: int = 0
    positive_events: int = 0
    negative_events: int = 0
    positive_ratio: float = 0.0
    
    # Timing
    duration_ns: int = 0
    duration_us: float = 0.0
    duration_ms: float = 0.0
    t_min_ns: int = 0
    t_max_ns: int = 0
    
    # Spatial coverage
    active_pixels: int = 0
    coverage_percent: float = 0.0
    events_per_active_pixel: float = 0.0
    
    # Hotspot (pixel with most events)
    max_events_per_pixel: int = 0
    hotspot_x: int = 0
    hotspot_y: int = 0
    
    # Spatial distribution
    centroid_x: float = 0.0
    centroid_y: float = 0.0
    std_x: float = 0.0
    std_y: float = 0.0
    
    # Metadata
    frame_number: int = -1
    width: int = 0
    height: int = 0


@dataclass
class BatchStatistics:
    """Statistics over several frames (see :func:`compute_batch_statistics`).

    Attributes
    ----------
    num_frames : int
        Frames summarised. Default 0.
    total_events : int
        Events over all frames. Default 0.
    events_per_frame : List[int]
        Each frame's event count, in input order. Default empty.
    avg_events_per_frame : float
        Mean events per frame. Default 0.0.
    std_events_per_frame : float
        Their population standard deviation. Default 0.0.
    min_events_per_frame : int
        The fewest events in a frame. Default 0.
    max_events_per_frame : int
        The most events in a frame. Default 0.
    total_positive : int
        ON events over all frames. Default 0.
    total_negative : int
        OFF events over all frames. Default 0.
    avg_positive_ratio : float
        Mean positive ratio over the non-empty frames. Default 0.0.
    avg_coverage_percent : float
        Mean coverage over all frames, empty ones included. Default 0.0.
    width : int
        The first frame's width. Default 0.
    height : int
        The first frame's height. Default 0.
    """
    
    num_frames: int = 0
    total_events: int = 0
    
    # Per-frame aggregates
    events_per_frame: List[int] = field(default_factory=list)
    avg_events_per_frame: float = 0.0
    std_events_per_frame: float = 0.0
    min_events_per_frame: int = 0
    max_events_per_frame: int = 0
    
    # Polarity
    total_positive: int = 0
    total_negative: int = 0
    avg_positive_ratio: float = 0.0
    
    # Spatial
    avg_coverage_percent: float = 0.0
    
    # Resolution (from first frame)
    width: int = 0
    height: int = 0


def compute_statistics(batch: EventBatch) -> FrameStatistics:
    """Compute one batch's :class:`FrameStatistics`.

    Counts and timing use every event; the spatial fields only events inside
    ``width x height``, and only when the batch has a size.

    Parameters
    ----------
    batch : EventBatch
        The events.

    Returns
    -------
    FrameStatistics
        The statistics; all zero but frame number and size for an empty batch.
    """
    stats = FrameStatistics(
        frame_number=batch.frame_number,
        width=batch.width,
        height=batch.height,
    )
    
    n = batch.num_events
    stats.total_events = n
    
    if n == 0:
        return stats
    
    # Polarity breakdown
    stats.positive_events = int(np.sum(batch.p == 1))
    stats.negative_events = n - stats.positive_events
    stats.positive_ratio = stats.positive_events / n
    
    # Timing
    stats.t_min_ns = int(batch.t.min())
    stats.t_max_ns = int(batch.t.max())
    stats.duration_ns = stats.t_max_ns - stats.t_min_ns
    stats.duration_us = stats.duration_ns / 1e3
    stats.duration_ms = stats.duration_ns / 1e6
    
    # Spatial analysis
    width = batch.width
    height = batch.height
    
    if width > 0 and height > 0:
        x = batch.x.astype(np.int32)
        y = batch.y.astype(np.int32)
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y = x[valid], y[valid]
        
        if len(x) > 0:
            # Active pixels
            pixel_ids = y * width + x
            unique_pixels = np.unique(pixel_ids)
            stats.active_pixels = len(unique_pixels)
            stats.coverage_percent = 100.0 * len(unique_pixels) / (width * height)
            stats.events_per_active_pixel = n / len(unique_pixels)
            
            # Hotspot
            pixel_counts = np.bincount(pixel_ids, minlength=width * height)
            hotspot_idx = np.argmax(pixel_counts)
            stats.max_events_per_pixel = int(pixel_counts[hotspot_idx])
            stats.hotspot_x = int(hotspot_idx % width)
            stats.hotspot_y = int(hotspot_idx // width)
            
            # Spatial centroid and spread
            stats.centroid_x = float(np.mean(x))
            stats.centroid_y = float(np.mean(y))
            stats.std_x = float(np.std(x))
            stats.std_y = float(np.std(y))
    
    return stats


def compute_batch_statistics(frame_stats: List[FrameStatistics]) -> BatchStatistics:
    """Aggregate per-frame statistics into a :class:`BatchStatistics`.

    Parameters
    ----------
    frame_stats : List[FrameStatistics]
        One entry per frame.

    Returns
    -------
    BatchStatistics
        The aggregate; an all-default one for an empty list.
    """
    if not frame_stats:
        return BatchStatistics()
    
    stats = BatchStatistics(
        num_frames=len(frame_stats),
        width=frame_stats[0].width,
        height=frame_stats[0].height,
    )
    
    events_list = [fs.total_events for fs in frame_stats]
    stats.events_per_frame = events_list
    stats.total_events = sum(events_list)
    stats.avg_events_per_frame = float(np.mean(events_list))
    stats.std_events_per_frame = float(np.std(events_list))
    stats.min_events_per_frame = min(events_list)
    stats.max_events_per_frame = max(events_list)
    
    stats.total_positive = sum(fs.positive_events for fs in frame_stats)
    stats.total_negative = sum(fs.negative_events for fs in frame_stats)
    
    pos_ratios = [fs.positive_ratio for fs in frame_stats if fs.total_events > 0]
    stats.avg_positive_ratio = float(np.mean(pos_ratios)) if pos_ratios else 0.0
    
    coverages = [fs.coverage_percent for fs in frame_stats]
    stats.avg_coverage_percent = float(np.mean(coverages))
    
    return stats
