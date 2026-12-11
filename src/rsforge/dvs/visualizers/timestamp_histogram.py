"""Timestamp histogram visualizer - event timing distribution."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ThemeConfig, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class TimestampHistogramVisualizer(BaseVisualizer):
    """Histogram of the event timestamps within the frame.

    Times are relative to the frame's first event, microseconds.

    Attributes
    ----------
    name
        ``"timestamp_histogram"``, the registry key.
    category
        ``"temporal"``.
    """
    
    name = "timestamp_histogram"
    category = "temporal"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics,
                n_bins: int = None) -> VisualizerResult:
        """Bin the event times.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.
        n_bins : int
            Bin count; None takes ``events // 100``, clamped to 10-50. Default
            None.

        Returns
        -------
        VisualizerResult
            data: the bin counts; metadata ``bins`` (edges, us), ``duration_us``,
            ``empty`` (True, with empty data, for no events).
        """
        if batch.num_events == 0:
            return VisualizerResult(
                name=self.name,
                data=np.array([]),
                metadata={'bins': np.array([]), 'empty': True}
            )
        
        # Auto bin count
        if n_bins is None:
            n_bins = min(50, max(10, batch.num_events // 100))
        
        # Convert to microseconds relative to frame start
        t_relative_us = (batch.t - stats.t_min_ns) / 1e3
        
        counts, bin_edges = np.histogram(t_relative_us, bins=n_bins)
        
        return VisualizerResult(
            name=self.name,
            data=counts,
            metadata={
                'bins': bin_edges,
                'duration_us': stats.duration_us,
                'empty': False,
            }
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw the histogram as bars, or "No Events".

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
            ax.text(0.5, 0.5, 'No Events', ha='center', va='center',
                   color=theme.label_color, fontsize=12, transform=ax.transAxes)
            ax.set_title('Event Timing Distribution', color=theme.text_color, fontsize=11)
            return
        
        bins = result.metadata['bins']
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_width = bins[1] - bins[0]
        
        ax.bar(bin_centers, result.data, width=bin_width * 0.9,
               color='#4488cc', edgecolor=theme.ax_facecolor, alpha=0.9)
        
        ax.set_xlabel('Time within frame (μs)', color=theme.label_color)
        ax.set_ylabel('Event count', color=theme.label_color)
        ax.set_title('Event Timing Distribution', color=theme.text_color, fontsize=11)
        ax.tick_params(colors=theme.label_color)
        
        ax.spines['bottom'].set_color(theme.label_color)
        ax.spines['left'].set_color(theme.label_color)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=theme.grid_alpha, color=theme.label_color)
