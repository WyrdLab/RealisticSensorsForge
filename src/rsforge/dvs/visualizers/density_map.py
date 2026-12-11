"""Density map visualizer - event count per pixel."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ThemeConfig, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class DensityMapVisualizer(BaseVisualizer):
    """Event density: events per pixel, either polarity.

    Out-of-bounds events are ignored.

    Attributes
    ----------
    name
        ``"density_map"``, the registry key.
    category
        ``"spatial"``.
    """
    
    name = "density_map"
    category = "spatial"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics) -> VisualizerResult:
        """Count the events at each pixel.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.

        Returns
        -------
        VisualizerResult
            data: ``(height, width)`` float32 counts; metadata ``max_count`` and
            the stats' ``hotspot_x``/``hotspot_y``.
        """
        density = np.zeros((batch.height, batch.width), dtype=np.float32)
        
        if batch.num_events > 0:
            x = batch.x.astype(np.int32)
            y = batch.y.astype(np.int32)
            valid = (x >= 0) & (x < batch.width) & (y >= 0) & (y < batch.height)
            x, y = x[valid], y[valid]
            
            np.add.at(density, (y, x), 1)
        
        return VisualizerResult(
            name=self.name,
            data=density,
            metadata={
                'max_count': int(density.max()),
                'hotspot_x': stats.hotspot_x,
                'hotspot_y': stats.hotspot_y,
            }
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw the counts in the ``hot`` colormap, the hotspot marked with a cross.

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
        im = ax.imshow(result.data, cmap='hot', vmin=0)
        ax.set_title('Event Density', color=theme.text_color, fontsize=11)
        ax.set_xlabel('X', color=theme.label_color)
        ax.set_ylabel('Y', color=theme.label_color)
        ax.tick_params(colors=theme.label_color)
        
        # Mark hotspot
        if result.metadata.get('max_count', 0) > 0:
            ax.plot(result.metadata['hotspot_x'], result.metadata['hotspot_y'],
                   'c+', markersize=12, markeredgewidth=2)
        
        cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Count', color=theme.label_color)
        cbar.ax.yaxis.set_tick_params(color=theme.label_color)
        for label in cbar.ax.get_yticklabels():
            label.set_color(theme.label_color)
    
    def render_raw(self, result: VisualizerResult, **kwargs: Any) -> np.ndarray:
        """Render the counts as grey levels, the busiest pixel white.

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        **kwargs : Any
            Options it does not use (the renderers pass ``colors`` and ``theme``
            to every visualizer).

        Returns
        -------
        np.ndarray
            ``(height, width, 3)`` uint8.
        """
        density = result.data
        max_val = max(density.max(), 1)
        normalized = (density / max_val * 255).astype(np.uint8)
        
        # Return grayscale as RGB
        return np.stack([normalized, normalized, normalized], axis=-1)
