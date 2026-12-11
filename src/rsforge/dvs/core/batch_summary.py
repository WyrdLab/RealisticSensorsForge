"""Batch summary statistics and visualization.

Based on common practices from DVS literature:
- ESIM simulator (Rebecq et al., 2018) validation metrics
- MVSEC/DSEC dataset QC procedures  
- Prophesee sensor characterization

Key metrics tracked:
- Event rate: should be consistent for similar scenes
- Polarity balance: ~50/50 for natural scenes (imbalance suggests artifacts)
- Spatial coverage: identifies dead regions and hot pixels
- Temporal consistency: detects sensor issues
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import json
import numpy as np

from rsforge.common.frame_drops import DropLedger
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics


@dataclass
class FrameSummary:
    """One frame's row in a :class:`BatchSummary`.

    Attributes
    ----------
    frame_number : int
        The frame number (the stats' own, else the frame's position).
    num_events : int
        Events in the frame.
    positive_events : int
        ON events.
    negative_events : int
        OFF events.
    positive_ratio : float
        ON share of the events.
    coverage_percent : float
        Percent of pixels with an event.
    active_pixels : int
        Pixels with an event.
    duration_us : float
        Span of the event timestamps, microseconds.
    max_events_per_pixel : int
        The busiest pixel's count.
    centroid_x : float
        Mean event column.
    centroid_y : float
        Mean event row.
    is_empty : bool
        Fewer than ``AnomalyThresholds.min_events`` events. Default False.
    is_event_spike : bool
        More events than the batch mean plus ``event_spike_sigma`` standard
        deviations. Default False.
    is_polarity_imbalanced : bool
        A non-empty frame whose positive ratio is outside
        ``[polarity_min, polarity_max]``. Default False.
    """

    frame_number: int
    num_events: int
    positive_events: int
    negative_events: int
    positive_ratio: float
    coverage_percent: float
    active_pixels: int
    duration_us: float
    max_events_per_pixel: int
    centroid_x: float
    centroid_y: float
    
    # Anomaly flags
    is_empty: bool = False
    is_event_spike: bool = False
    is_polarity_imbalanced: bool = False
    
    @classmethod
    def from_stats(cls, stats: FrameStatistics, frame_number: int) -> 'FrameSummary':
        """Copy a frame's statistics into a row, the anomaly flags all False.

        Parameters
        ----------
        stats : FrameStatistics
            The frame's statistics.
        frame_number : int
            The frame number to record (not taken from ``stats``).

        Returns
        -------
        FrameSummary
            The row.
        """
        return cls(
            frame_number=frame_number,
            num_events=stats.total_events,
            positive_events=stats.positive_events,
            negative_events=stats.negative_events,
            positive_ratio=stats.positive_ratio,
            coverage_percent=stats.coverage_percent,
            active_pixels=stats.active_pixels,
            duration_us=stats.duration_us,
            max_events_per_pixel=stats.max_events_per_pixel,
            centroid_x=stats.centroid_x,
            centroid_y=stats.centroid_y,
        )


@dataclass
class AnomalyThresholds:
    """Thresholds for the per-frame anomaly flags.

    The original author attributes the defaults to ESIM validation (polarity
    balance) and DSEC dataset QC (event spikes); that is not checked here.

    Attributes
    ----------
    min_events : int
        A frame with fewer events is empty. Default 10.
    event_spike_sigma : float
        A frame with more events than ``mean + event_spike_sigma * std`` over
        the batch is a spike. Default 3.0.
    polarity_min : float
        A positive ratio below this is imbalanced. Default 0.30.
    polarity_max : float
        A positive ratio above this is imbalanced. Default 0.70.
    """

    # Empty frame threshold
    min_events: int = 10
    
    # Event spike: > mean + n*std
    event_spike_sigma: float = 3.0
    
    # Polarity imbalance: outside [30%, 70%] is suspicious
    # Natural scenes typically 45-55%
    polarity_min: float = 0.30
    polarity_max: float = 0.70


@dataclass 
class BatchSummary:
    """Aggregate statistics over a batch of frames: dvs's ``_summary.json``.

    Means and standard deviations are population statistics over the frames
    (the polarity ones and the centroid ones over the non-empty frames
    only, keeping their defaults when there are none).

    Attributes
    ----------
    num_frames : int
        Frames summarised. Default 0.
    width : int
        The first frame's width. Default 0.
    height : int
        The first frame's height. Default 0.
    total_events : int
        Events over all frames. Default 0.
    events_mean : float
        Mean events per frame. Default 0.0.
    events_std : float
        Their standard deviation. Default 0.0.
    events_min : int
        Fewest events in a frame. Default 0.
    events_max : int
        Most events in a frame. Default 0.
    events_median : float
        Median events per frame. Default 0.0.
    polarity_ratio_mean : float
        Mean positive ratio. Default 0.5.
    polarity_ratio_std : float
        Its standard deviation. Default 0.0.
    coverage_mean : float
        Mean coverage percent, empty frames included. Default 0.0.
    coverage_std : float
        Its standard deviation. Default 0.0.
    centroid_x_mean : float
        Mean of the frames' centroid columns. Default 0.0.
    centroid_y_mean : float
        Mean of their centroid rows. Default 0.0.
    centroid_drift_std : float
        Standard deviation of each centroid's distance from that mean
        centroid. Default 0.0.
    empty_frames : int
        Frames flagged empty. Default 0.
    event_spike_frames : int
        Frames flagged as spikes. Default 0.
    polarity_imbalanced_frames : int
        Frames flagged as polarity-imbalanced. Default 0.
    drops : DropLedger
        The frames the run could not use (Lane Doctrine §4.2), set by the
        caller. Default an empty ledger.
    frames : List[FrameSummary]
        One row per frame, in input order. Default empty.
    cumulative_density : Optional[np.ndarray]
        ``(height, width)`` events per pixel summed over all frames. Default
        None.
    """
    
    # Recording info
    num_frames: int = 0
    width: int = 0
    height: int = 0
    total_events: int = 0
    
    # Event statistics
    events_mean: float = 0.0
    events_std: float = 0.0
    events_min: int = 0
    events_max: int = 0
    events_median: float = 0.0
    
    # Polarity statistics
    polarity_ratio_mean: float = 0.5
    polarity_ratio_std: float = 0.0
    
    # Coverage statistics
    coverage_mean: float = 0.0
    coverage_std: float = 0.0
    
    # Centroid drift (spatial consistency)
    centroid_x_mean: float = 0.0
    centroid_y_mean: float = 0.0
    centroid_drift_std: float = 0.0  # std of distance from mean centroid
    
    # Anomaly counts
    empty_frames: int = 0
    event_spike_frames: int = 0
    polarity_imbalanced_frames: int = 0
    
    # Drop accounting (Lane Doctrine §4.2). Every other image-decoding lane
    # merges DropLedger.as_summary() into a dict literal; dvs's summary is this
    # typed dataclass, which is why it was the one lane whose _summary.json
    # carried no frames_dropped at all. The LEDGER is held rather than a bare
    # count, and to_dict spreads as_summary() rather than formatting its own
    # keys: §4.2 wants the integer AND a dropped_frames list of
    # {frame, stage, path} when it is non-zero, and a second implementation of
    # that shape is exactly what would drift from the other six lanes. The
    # caller assigns the SAME ledger that names the failed frames on the console
    # and makes the lane exit non-zero — a summary that says 0 while the console
    # says DROPPED would be worse than the missing key was.
    drops: DropLedger = field(default_factory=DropLedger)

    # Per-frame data
    frames: List[FrameSummary] = field(default_factory=list)
    
    # Cumulative spatial data (sum of all events per pixel)
    cumulative_density: Optional[np.ndarray] = field(default=None, repr=False)
    
    def to_dict(self) -> dict:
        """Return the summary as the ``_summary.json`` dictionary.

        Sections ``recording_info``, ``aggregate`` (rounded), ``anomalies``,
        the drop ledger's ``frames_dropped`` (and ``dropped_frames`` when
        non-zero), and ``per_frame``. The density map is not included.

        Returns
        -------
        dict
            The JSON-serialisable summary.
        """
        return {
            'recording_info': {
                'num_frames': self.num_frames,
                'resolution': [self.width, self.height],
                'total_events': self.total_events,
            },
            'aggregate': {
                'events': {
                    'mean': round(self.events_mean, 1),
                    'std': round(self.events_std, 1),
                    'min': self.events_min,
                    'max': self.events_max,
                    'median': round(self.events_median, 1),
                },
                'polarity_ratio': {
                    'mean': round(self.polarity_ratio_mean, 4),
                    'std': round(self.polarity_ratio_std, 4),
                },
                'coverage_percent': {
                    'mean': round(self.coverage_mean, 2),
                    'std': round(self.coverage_std, 2),
                },
                'centroid': {
                    'x_mean': round(self.centroid_x_mean, 1),
                    'y_mean': round(self.centroid_y_mean, 1),
                    'drift_std': round(self.centroid_drift_std, 2),
                },
            },
            'anomalies': {
                'empty_frames': self.empty_frames,
                'event_spike_frames': self.event_spike_frames,
                'polarity_imbalanced_frames': self.polarity_imbalanced_frames,
            },
            # frames_dropped always; dropped_frames only when non-zero (§4.2).
            **self.drops.as_summary(),
            'per_frame': [
                {
                    'frame': f.frame_number,
                    'events': f.num_events,
                    'positive': f.positive_events,
                    'negative': f.negative_events,
                    'polarity_ratio': round(f.positive_ratio, 4),
                    'coverage': round(f.coverage_percent, 2),
                    'duration_us': round(f.duration_us, 1),
                    'centroid': [round(f.centroid_x, 1), round(f.centroid_y, 1)],
                    'is_empty': f.is_empty,
                    'is_spike': f.is_event_spike,
                    'is_polarity_imbalanced': f.is_polarity_imbalanced,
                }
                for f in self.frames
            ],
        }
    
    def save_json(self, path: str | Path) -> Path:
        """Write :meth:`to_dict` as indented JSON, creating parent directories.

        Parameters
        ----------
        path : str | Path
            The JSON file to write.

        Returns
        -------
        Path
            The path written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        return path


def compute_batch_summary_from_frames(
    stats_list: List[FrameStatistics],
    cumulative: np.ndarray,
    thresholds: AnomalyThresholds = None,
) -> BatchSummary:
    """Compute the batch summary from per-frame stats + a pre-accumulated map.

    Equivalent to :func:`compute_batch_summary`, but no EventBatch is needed:
    the caller supplies the cumulative density map, having accumulated each
    frame's contribution as it was produced. That lets the summary fold into
    the pass that already loads and stats every frame, instead of re-loading
    the whole capture and holding every batch in the parent — memory that grew
    linearly with frame count and does not scale to the captures this lane is
    for. FrameStatistics is flat scalars, so keeping one per frame is cheap.

    Values are identical to compute_batch_summary's, not merely close: the
    only cross-frame reduction over event data is the density map, and int64
    addition is exactly associative, so accumulating per-frame counts in any
    order gives the same map. Pinned by
    test_batch_summary_streaming_matches_batch_holding.

    Parameters
    ----------
    stats_list : List[FrameStatistics]
        One per frame, IN FRAME ORDER; the size is read off the first.
    cumulative : np.ndarray
        ``(height, width)`` int64 map, already summed over all frames.
    thresholds : AnomalyThresholds
        The anomaly thresholds; None takes the defaults. Default None.

    Returns
    -------
    BatchSummary
        The aggregate and per-frame statistics; an all-default summary for an
        empty list.
    """
    if not stats_list:
        return BatchSummary()

    thresholds = thresholds or AnomalyThresholds()

    width, height = stats_list[0].width, stats_list[0].height

    frames = []
    event_counts = []
    polarity_ratios = []
    coverages = []
    centroids_x = []
    centroids_y = []

    for stats in stats_list:
        # Mirrors compute_batch_summary: batch.frame_number when valid, else
        # the frame's position in the list.
        frame_num = stats.frame_number if stats.frame_number >= 0 else len(frames)
        summary = FrameSummary.from_stats(stats, frame_num)

        event_counts.append(summary.num_events)
        if summary.num_events > 0:
            polarity_ratios.append(summary.positive_ratio)
            centroids_x.append(summary.centroid_x)
            centroids_y.append(summary.centroid_y)
        coverages.append(summary.coverage_percent)

        summary.is_empty = summary.num_events < thresholds.min_events
        if summary.num_events > 0:
            summary.is_polarity_imbalanced = (
                summary.positive_ratio < thresholds.polarity_min or
                summary.positive_ratio > thresholds.polarity_max
            )

        frames.append(summary)

    return _finalize_batch_summary(frames, event_counts, polarity_ratios,
                                   coverages, centroids_x, centroids_y,
                                   cumulative, width, height, thresholds)


def compute_batch_summary(
    batches: List[EventBatch],
    stats_list: List[FrameStatistics],
    thresholds: AnomalyThresholds = None,
) -> BatchSummary:
    """Compute the batch summary from the frames' batches and statistics.

    Holds every batch; :func:`compute_batch_summary_from_frames` is the
    streaming twin, pinned identical. The density map is accumulated from
    the batches (coordinates must lie inside the first batch's size). Pairs
    are taken with ``zip``, so the shorter list sets the frame count.

    Parameters
    ----------
    batches : List[EventBatch]
        One per frame, in frame order; the size is read off the first.
    stats_list : List[FrameStatistics]
        The matching statistics.
    thresholds : AnomalyThresholds
        The anomaly thresholds; None takes the defaults. Default None.

    Returns
    -------
    BatchSummary
        The aggregate and per-frame statistics; an all-default summary when
        ``batches`` is empty.
    """
    if not batches:
        return BatchSummary()
    
    thresholds = thresholds or AnomalyThresholds()
    
    width, height = batches[0].width, batches[0].height
    
    # Build per-frame summaries
    frames = []
    event_counts = []
    polarity_ratios = []
    coverages = []
    centroids_x = []
    centroids_y = []
    
    # Cumulative density map (sum of all events)
    cumulative = np.zeros((height, width), dtype=np.int64)
    
    for batch, stats in zip(batches, stats_list):
        frame_num = batch.frame_number if batch.frame_number >= 0 else len(frames)
        summary = FrameSummary.from_stats(stats, frame_num)
        
        # Track values for aggregation
        event_counts.append(summary.num_events)
        if summary.num_events > 0:
            polarity_ratios.append(summary.positive_ratio)
            centroids_x.append(summary.centroid_x)
            centroids_y.append(summary.centroid_y)
        coverages.append(summary.coverage_percent)
        
        # Accumulate density (sum, not count of frames)
        if batch.num_events > 0:
            np.add.at(cumulative, (batch.y, batch.x), 1)
        
        # Basic anomaly flags
        summary.is_empty = summary.num_events < thresholds.min_events
        if summary.num_events > 0:
            summary.is_polarity_imbalanced = (
                summary.positive_ratio < thresholds.polarity_min or
                summary.positive_ratio > thresholds.polarity_max
            )
        
        frames.append(summary)

    return _finalize_batch_summary(frames, event_counts, polarity_ratios,
                                   coverages, centroids_x, centroids_y,
                                   cumulative, width, height, thresholds)


def _finalize_batch_summary(frames, event_counts, polarity_ratios, coverages,
                            centroids_x, centroids_y, cumulative,
                            width, height, thresholds):
    """Aggregate per-frame summaries into a BatchSummary.

    Shared by compute_batch_summary and compute_batch_summary_from_frames so
    the two entry points cannot drift in their aggregate maths — they differ
    only in how each frame's contribution is obtained.
    """
    # Compute aggregates
    events = np.array(event_counts)

    summary = BatchSummary()
    summary.num_frames = len(frames)
    summary.width = width
    summary.height = height
    summary.total_events = int(events.sum())
    summary.frames = frames
    summary.cumulative_density = cumulative
    
    # Event statistics
    summary.events_mean = float(events.mean())
    summary.events_std = float(events.std())
    summary.events_min = int(events.min())
    summary.events_max = int(events.max())
    summary.events_median = float(np.median(events))
    
    # Polarity statistics (from non-empty frames)
    if polarity_ratios:
        pol = np.array(polarity_ratios)
        summary.polarity_ratio_mean = float(pol.mean())
        summary.polarity_ratio_std = float(pol.std())
    
    # Coverage statistics
    cov = np.array(coverages)
    summary.coverage_mean = float(cov.mean())
    summary.coverage_std = float(cov.std())
    
    # Centroid statistics (spatial consistency)
    if centroids_x:
        cx = np.array(centroids_x)
        cy = np.array(centroids_y)
        summary.centroid_x_mean = float(cx.mean())
        summary.centroid_y_mean = float(cy.mean())
        # Drift = std of distance from mean centroid
        dists = np.sqrt((cx - summary.centroid_x_mean)**2 + (cy - summary.centroid_y_mean)**2)
        summary.centroid_drift_std = float(dists.std())
    
    # Event spike detection (need mean/std first)
    spike_threshold = summary.events_mean + thresholds.event_spike_sigma * summary.events_std
    for frame in frames:
        frame.is_event_spike = frame.num_events > spike_threshold
    
    # Count anomalies
    summary.empty_frames = sum(1 for f in frames if f.is_empty)
    summary.event_spike_frames = sum(1 for f in frames if f.is_event_spike)
    summary.polarity_imbalanced_frames = sum(1 for f in frames if f.is_polarity_imbalanced)
    
    return summary
