"""Statistics panel visualizer - text summary."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ThemeConfig, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class StatisticsPanelVisualizer(BaseVisualizer):
    """Text panel of the frame statistics.

    Attributes
    ----------
    name
        ``"statistics_panel"``, the registry key.
    category
        ``"summary"``.
    """
    
    name = "statistics_panel"
    category = "summary"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics) -> VisualizerResult:
        """Carry the statistics and the frame size to the renderer.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.

        Returns
        -------
        VisualizerResult
            data: an empty array; metadata ``stats``, ``width``, ``height``.
        """
        return VisualizerResult(
            name=self.name,
            data=np.array([]),  # No image data
            metadata={'stats': stats, 'width': batch.width, 'height': batch.height}
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Write the statistics as monospace text on a panel without axes.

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
        stats = result.metadata['stats']
        width = result.metadata['width']
        height = result.metadata['height']
        
        ax.set_facecolor(theme.panel_facecolor)
        ax.axis('off')
        
        neg_ratio = 1.0 - stats.positive_ratio if stats.total_events > 0 else 0.0
        
        text = f"""
FRAME STATISTICS
{'─' * 28}

Resolution:      {width} × {height}
Total Events:    {stats.total_events:,}
Frame Duration:  {stats.duration_us:.1f} μs

POLARITY
{'─' * 28}
Positive (ON):   {stats.positive_events:,} ({stats.positive_ratio*100:.1f}%)
Negative (OFF):  {stats.negative_events:,} ({neg_ratio*100:.1f}%)

SPATIAL
{'─' * 28}
Active Pixels:   {stats.active_pixels:,}
Coverage:        {stats.coverage_percent:.2f}%
Events/Pixel:    {stats.events_per_active_pixel:.2f}

HOTSPOT
{'─' * 28}
Location:        ({stats.hotspot_x}, {stats.hotspot_y})
Peak Events:     {stats.max_events_per_pixel}
"""
        
        ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', fontfamily='monospace',
                color=theme.text_color if theme.dark_mode else '#333333',
                linespacing=1.4)
