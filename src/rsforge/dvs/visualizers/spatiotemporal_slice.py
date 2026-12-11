"""Spatiotemporal slice visualizer - X-T or Y-T plots showing motion patterns."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ColorConfig, ThemeConfig, DEFAULT_COLORS, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class SpatiotemporalSliceVisualizer(BaseVisualizer):
    """X-T (or Y-T) slice: events in a band of rows, position against time.

    Common in DVS literature for showing motion: the slope of an event
    trail is its direction and speed, an edge at rest a vertical line. By
    default a band of rows at mid-height, X against normalised time.

    Attributes
    ----------
    name
        ``"spatiotemporal_slice"``, the registry key.
    category
        ``"ml"``.
    """
    
    name = "spatiotemporal_slice"
    category = "ml"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics,
                slice_position: float = 0.5,
                slice_width: int = 5,
                horizontal: bool = True) -> VisualizerResult:
        """Select the events in the slice band and normalise their times.

        The band is ``slice_width // 2`` rows (or columns) either side of
        ``int(slice_position * height)`` (or width), clipped to the frame --
        ``2 * (slice_width // 2) + 1`` rows, so an even width gives one more. Times
        are normalised over ALL the frame's events.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.
        slice_position : float
            Where the band sits, 0-1. Default 0.5, the centre.
        slice_width : int
            Rows (or columns) in the band, rounded up to odd. Default 5.
        horizontal : bool
            True: a band of rows, X against time; False: of columns, Y against
            time. Default True.

        Returns
        -------
        VisualizerResult
            data: ``(n, 3)`` rows of ``[position, normalised time, polarity]``;
            metadata ``horizontal``, ``slice_center``, ``slice_width``,
            ``spatial_size``, ``num_events_in_slice``, ``slice_position``,
            ``empty`` (True, with empty data, when no event is in the band).
        """
        if batch.num_events == 0:
            return VisualizerResult(
                name=self.name,
                data=np.array([]),
                metadata={'empty': True, 'horizontal': horizontal}
            )
        
        # Determine slice range
        if horizontal:
            slice_dim = batch.height
            slice_center = int(slice_position * slice_dim)
            spatial_coord = batch.x
            filter_coord = batch.y
            spatial_size = batch.width
        else:
            slice_dim = batch.width
            slice_center = int(slice_position * slice_dim)
            spatial_coord = batch.y
            filter_coord = batch.x
            spatial_size = batch.height
        
        # Filter events within slice
        half_width = slice_width // 2
        slice_min = max(0, slice_center - half_width)
        slice_max = min(slice_dim, slice_center + half_width + 1)
        
        mask = (filter_coord >= slice_min) & (filter_coord < slice_max)
        
        if not np.any(mask):
            return VisualizerResult(
                name=self.name,
                data=np.array([]),
                metadata={'empty': True, 'horizontal': horizontal}
            )
        
        # Extract filtered events
        x_slice = spatial_coord[mask]
        t_slice = batch.t[mask]
        p_slice = batch.p[mask]
        
        # Normalize time to [0, 1]
        t_min = batch.t.min()
        t_max = batch.t.max()
        t_range = max(t_max - t_min, 1)
        t_normalized = (t_slice - t_min) / t_range
        
        return VisualizerResult(
            name=self.name,
            data=np.column_stack([x_slice, t_normalized, p_slice]),
            metadata={
                'empty': False,
                'horizontal': horizontal,
                'slice_center': slice_center,
                'slice_width': slice_width,
                'spatial_size': spatial_size,
                'num_events_in_slice': len(x_slice),
                'slice_position': slice_position,
            }
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          colors: ColorConfig = None,
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Scatter the slice's OFF then ON events, or "No Events in Slice".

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
        
        horizontal = result.metadata.get('horizontal', True)
        
        if result.metadata.get('empty', True):
            ax.text(0.5, 0.5, 'No Events in Slice', ha='center', va='center',
                   color=theme.label_color, fontsize=12, transform=ax.transAxes)
            title = 'X-T Slice' if horizontal else 'Y-T Slice'
            ax.set_title(title, color=theme.text_color, fontsize=11)
            return
        
        x = result.data[:, 0]
        t = result.data[:, 1]
        p = result.data[:, 2]
        
        # Separate by polarity
        pos_mask = p == 1
        neg_mask = ~pos_mask
        
        # Convert colors to normalized RGB
        pos_color = tuple(c/255 for c in colors.positive_rgb)
        neg_color = tuple(c/255 for c in colors.negative_rgb)
        
        # Plot negative first (background), then positive
        if np.any(neg_mask):
            ax.scatter(x[neg_mask], t[neg_mask], s=1, c=[neg_color], alpha=0.7, label='OFF')
        if np.any(pos_mask):
            ax.scatter(x[pos_mask], t[pos_mask], s=1, c=[pos_color], alpha=0.7, label='ON')
        
        spatial_label = 'X' if horizontal else 'Y'
        slice_label = 'Y' if horizontal else 'X'
        
        ax.set_xlabel(f'{spatial_label} (pixels)', color=theme.label_color)
        ax.set_ylabel('Normalized time', color=theme.label_color)
        
        slice_center = result.metadata['slice_center']
        title = f'{spatial_label}-T Slice ({slice_label}={slice_center})'
        ax.set_title(title, color=theme.text_color, fontsize=11)
        
        ax.set_xlim(0, result.metadata['spatial_size'])
        ax.set_ylim(0, 1)
        
        ax.tick_params(colors=theme.label_color)
        ax.spines['bottom'].set_color(theme.label_color)
        ax.spines['left'].set_color(theme.label_color)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        ax.legend(loc='upper right', facecolor=theme.ax_facecolor,
                  edgecolor=theme.label_color, labelcolor=theme.text_color,
                  fontsize=8, markerscale=3)
