"""Time surface visualizer - exponential decay of recent events."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ColorConfig, ThemeConfig, DEFAULT_COLORS, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class TimeSurfaceVisualizer(BaseVisualizer):
    """Time surface: how recently each pixel fired, one surface per polarity.

    A pixel's value is ``exp(-(t_max - t_last) / tau)`` for its latest event
    of that polarity, ``t_max`` being the frame's latest timestamp (so 1 at
    it, and 0 where the pixel never fired).
    Out-of-bounds events are ignored.

    Attributes
    ----------
    name
        ``"time_surface"``, the registry key.
    category
        ``"temporal"``.
    """
    
    name = "time_surface"
    category = "temporal"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics,
                tau_ms: float = None) -> VisualizerResult:
        """Compute the OFF and ON time surfaces.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.
        tau_ms : float
            Decay time constant, ms; None takes half the events' span, at least
            1 ms. Default None.

        Returns
        -------
        VisualizerResult
            data: ``(height, width, 2)`` float64, OFF then ON; metadata
            ``tau_ms``. An empty frame gives a black ``(height, width, 3)`` uint8
            image instead, and no metadata.
        """
        surface_pos = np.zeros((batch.height, batch.width), dtype=np.float64)
        surface_neg = np.zeros((batch.height, batch.width), dtype=np.float64)
        
        if batch.num_events == 0:
            rgb = np.zeros((batch.height, batch.width, 3), dtype=np.uint8)
            return VisualizerResult(name=self.name, data=rgb)
        
        # Auto tau if not specified
        if tau_ms is None:
            tau_ms = max(stats.duration_ms * 0.5, 1.0)
        
        tau_ns = tau_ms * 1e6
        t_max = batch.t.max()

        x = batch.x.astype(np.int32)
        y = batch.y.astype(np.int32)
        valid = (x >= 0) & (x < batch.width) & (y >= 0) & (y < batch.height)

        # Max decay at a pixel == decay of that pixel's LATEST event, because
        # exp(-(t_max - t)/tau) increases monotonically with t. So take the
        # latest timestamp per pixel first, then exponentiate once per pixel
        # instead of once per event. Bit-identical to the per-event max it
        # replaces (same exp applied to the same winning t), and measured
        # 14-49x faster: 831ms -> 19ms on a 367k-event frame. This loop was
        # the single largest per-event cost in the lane.
        #
        # np.maximum.at, not `arr[idx] = t` on time-sorted events: both give
        # the right answer, but maximum.at is documented as unbuffered for
        # duplicate indices and says what it means, for ~1ms.
        flat = y[valid].astype(np.int64) * batch.width + x[valid]
        t_valid = batch.t[valid]
        p_valid = batch.p[valid]

        NEVER = np.iinfo(np.int64).min
        for polarity_mask, surface in ((p_valid != 1, surface_neg),
                                       (p_valid == 1, surface_pos)):
            latest = np.full(batch.height * batch.width, NEVER, dtype=np.int64)
            np.maximum.at(latest, flat[polarity_mask], t_valid[polarity_mask])
            fired = latest != NEVER
            # Only exponentiate where a pixel actually fired — feeding the
            # sentinel to exp() overflows (harmlessly, but it warns).
            decayed = np.zeros(latest.shape, dtype=np.float64)
            decayed[fired] = np.exp(-(t_max - latest[fired]) / tau_ns)
            surface[:] = decayed.reshape(batch.height, batch.width)
        
        return VisualizerResult(
            name=self.name,
            data=np.stack([surface_neg, surface_pos], axis=-1),  # 2-channel
            metadata={'tau_ms': tau_ms}
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          colors: ColorConfig = None,
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw :meth:`render_raw`'s image, bright meaning recent.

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
        
        rgb = self.render_raw(result, colors=colors)
        
        ax.set_facecolor(theme.ax_facecolor)
        ax.imshow(rgb)
        ax.set_title('Time Surface (bright=recent)', color=theme.text_color, fontsize=11)
        ax.set_xlabel('X', color=theme.label_color)
        ax.set_ylabel('Y', color=theme.label_color)
        ax.tick_params(colors=theme.label_color)
    
    def render_raw(self, result: VisualizerResult,
                   colors: ColorConfig = None, **kwargs: Any) -> np.ndarray:
        """Render the surfaces as RGB: OFF in the red channel, ON in the blue.

        Red is the OFF surface times the negative colour's RED component, blue
        the ON surface times the positive colour's BLUE component; the other
        components of the two colours and the background colour are not used,
        and green is 0.

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        colors : ColorConfig
            The event colours; None takes ``DEFAULT_COLORS``. Default None.
        **kwargs : Any
            Options it does not use (the renderers pass ``colors`` and ``theme``
            to every visualizer).

        Returns
        -------
        np.ndarray
            ``(height, width, 3)`` uint8 (an empty frame's black image as is).
        """
        colors = colors or DEFAULT_COLORS
        
        data = result.data
        if data.ndim == 3 and data.shape[-1] == 2:
            surface_neg = data[:, :, 0]
            surface_pos = data[:, :, 1]
        else:
            # Already RGB (empty frame case)
            return data
        
        height, width = surface_neg.shape
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Red channel = negative events
        rgb[:, :, 0] = (surface_neg * colors.negative_rgb[0]).astype(np.uint8)
        # Blue channel = positive events
        rgb[:, :, 2] = (surface_pos * colors.positive_rgb[2]).astype(np.uint8)
        
        return rgb
