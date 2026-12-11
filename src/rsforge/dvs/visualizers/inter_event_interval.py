"""Inter-event interval histogram - time gaps between consecutive events."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ThemeConfig, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class InterEventIntervalVisualizer(BaseVisualizer):
    """Histogram of the intervals between consecutive events at the same pixel.

    Useful for validating the plugin's timestamp modes:
    - Uniform: events at frame boundaries, intervals cluster at the frame
      duration
    - RateBased: even spacing, intervals cluster at duration / (N + 1)
    - Stochastic: a spread of intervals following an inverse Gaussian

    Attributes
    ----------
    name
        ``"inter_event_interval"``, the registry key.
    category
        ``"validation"``.
    """
    
    name = "inter_event_interval"
    category = "validation"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics,
                n_bins: int = 50) -> VisualizerResult:
        """Compute the same-pixel inter-event intervals and their histogram.

        Events are grouped by ``y * width + x`` (int64; out-of-bounds events are
        not removed) and ordered by time within a pixel.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.
        n_bins : int
            Histogram bins. Default 50.

        Returns
        -------
        VisualizerResult
            data: the bin counts; metadata ``bins`` (edges, us), ``num_intervals``,
            ``mean_us``, ``std_us``, ``median_us``, ``min_us``, ``max_us``,
            ``frame_duration_us``, ``empty``. With fewer than two events or no
            pixel firing twice, empty data and ``empty`` True.
        """
        if batch.num_events < 2:
            return VisualizerResult(
                name=self.name,
                data=np.array([]),
                metadata={'empty': True, 'bins': np.array([])}
            )
        
        # Group events by pixel
        pixel_ids = batch.y.astype(np.int64) * batch.width + batch.x.astype(np.int64)
        
        # Sort by pixel, then by time
        sort_idx = np.lexsort((batch.t, pixel_ids))
        sorted_pixels = pixel_ids[sort_idx]
        sorted_times = batch.t[sort_idx]
        
        # Find consecutive events at same pixel
        same_pixel = sorted_pixels[1:] == sorted_pixels[:-1]
        intervals = sorted_times[1:] - sorted_times[:-1]
        
        # Keep only intervals at same pixel
        valid_intervals = intervals[same_pixel]
        
        if len(valid_intervals) == 0:
            return VisualizerResult(
                name=self.name,
                data=np.array([]),
                metadata={'empty': True, 'bins': np.array([])}
            )
        
        # Convert to microseconds
        intervals_us = valid_intervals / 1e3
        
        # Compute histogram
        counts, bin_edges = np.histogram(intervals_us, bins=n_bins)
        
        # Statistics
        mean_interval = float(np.mean(intervals_us))
        std_interval = float(np.std(intervals_us))
        median_interval = float(np.median(intervals_us))
        
        return VisualizerResult(
            name=self.name,
            data=counts,
            metadata={
                'bins': bin_edges,
                'num_intervals': len(valid_intervals),
                'mean_us': mean_interval,
                'std_us': std_interval,
                'median_us': median_interval,
                'min_us': float(intervals_us.min()),
                'max_us': float(intervals_us.max()),
                'frame_duration_us': stats.duration_us,
                'empty': False,
            }
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw the histogram with its mean, or "No multi-event pixels".

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        ax : "Axes"
            The axes to draw on.
        theme : ThemeConfig
            The theme; None takes ``DEFAULT_THEME``. Default None.
        **kwargs : Any
            Options it does not use (the renderers pass ``colors`` and ``theme``
            to every visualizer).
        """
        theme = theme or DEFAULT_THEME
        
        ax.set_facecolor(theme.ax_facecolor)
        
        if result.metadata.get('empty', True):
            ax.text(0.5, 0.5, 'No multi-event pixels', ha='center', va='center',
                   color=theme.label_color, fontsize=12, transform=ax.transAxes)
            ax.set_title('Inter-Event Intervals', color=theme.text_color, fontsize=11)
            return
        
        bins = result.metadata['bins']
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_width = bins[1] - bins[0]
        
        ax.bar(bin_centers, result.data, width=bin_width * 0.9,
               color='#44aa88', edgecolor=theme.ax_facecolor, alpha=0.9)
        
        # Add mean line
        mean_us = result.metadata['mean_us']
        ax.axvline(mean_us, color='#ffaa44', linestyle='--', linewidth=2,
                   label=f'Mean: {mean_us:.1f} μs')
        
        # Add expected spacing for RateBased (if we had N events, spacing = duration/(N+1))
        # This is approximate since we don't know N per pixel
        
        ax.set_xlabel('Inter-event interval (μs)', color=theme.label_color)
        ax.set_ylabel('Count', color=theme.label_color)
        ax.set_title('Inter-Event Intervals', color=theme.text_color, fontsize=11)
        ax.tick_params(colors=theme.label_color)
        
        ax.spines['bottom'].set_color(theme.label_color)
        ax.spines['left'].set_color(theme.label_color)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=theme.grid_alpha, color=theme.label_color)
        
        # Legend with stats
        stats_text = f'n={result.metadata["num_intervals"]}, μ={mean_us:.1f}μs, σ={result.metadata["std_us"]:.1f}μs'
        ax.legend(loc='upper right', facecolor=theme.ax_facecolor, 
                  edgecolor=theme.label_color, labelcolor=theme.text_color,
                  title=stats_text, title_fontsize=8)
