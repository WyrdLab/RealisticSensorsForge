"""Polarity distribution visualizer - pie chart."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ColorConfig, ThemeConfig, DEFAULT_COLORS, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class PolarityDistributionVisualizer(BaseVisualizer):
    """Pie chart of ON against OFF events.

    Attributes
    ----------
    name
        ``"polarity_distribution"``, the registry key.
    category
        ``"summary"``.
    """
    
    name = "polarity_distribution"
    category = "summary"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics) -> VisualizerResult:
        """Take the ON and OFF counts from the statistics.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.

        Returns
        -------
        VisualizerResult
            data: ``[positive, negative]``; metadata ``positive``, ``negative``,
            ``total``.
        """
        return VisualizerResult(
            name=self.name,
            data=np.array([stats.positive_events, stats.negative_events]),
            metadata={
                'positive': stats.positive_events,
                'negative': stats.negative_events,
                'total': stats.total_events,
            }
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          colors: ColorConfig = None,
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw the pie in the positive and negative colours, or "No Events".

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        ax : "Axes"
            The axes to draw on.
        colors : ColorConfig
            The event colours; None takes ``DEFAULT_COLORS``. Default None.
        theme : ThemeConfig
            The theme; None takes ``DEFAULT_THEME``. Default None.
        **kwargs : Any
            Options it does not use (the renderers pass ``colors`` and ``theme``
            to every visualizer).
        """
        colors = colors or DEFAULT_COLORS
        theme = theme or DEFAULT_THEME
        
        ax.set_facecolor(theme.ax_facecolor)
        
        pos = result.metadata['positive']
        neg = result.metadata['negative']
        total = result.metadata['total']
        
        if total == 0:
            ax.text(0.5, 0.5, 'No Events', ha='center', va='center',
                   color=theme.label_color, fontsize=12, transform=ax.transAxes)
            ax.set_title('Polarity Distribution', color=theme.text_color, fontsize=11)
            return
        
        # Format colors as hex for matplotlib
        pos_color = '#{:02x}{:02x}{:02x}'.format(*colors.positive_rgb)
        neg_color = '#{:02x}{:02x}{:02x}'.format(*colors.negative_rgb)
        
        sizes = [pos, neg]
        labels = [f"ON (+)\n{pos:,}", f"OFF (−)\n{neg:,}"]
        pie_colors = [pos_color, neg_color]
        explode = (0.02, 0.02)
        
        ax.pie(sizes, labels=labels, colors=pie_colors, explode=explode,
               startangle=90, textprops={'color': theme.text_color, 'fontsize': 10})
        ax.set_title('Polarity Distribution', color=theme.text_color, fontsize=11)
