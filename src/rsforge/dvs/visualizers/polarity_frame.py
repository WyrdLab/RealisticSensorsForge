"""Polarity frame visualizer - accumulated events per pixel."""

from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ColorConfig, ThemeConfig, make_diverging_colormap, DEFAULT_COLORS, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


def _signed_polarity_frame(batch: EventBatch):
    """Net events per pixel (ON = +1, OFF = -1), plus the shared display scale.

    Shared by the combined frame and the two single-polarity views, so all
    three compute the same thing and — importantly — are scaled identically:
    vmax comes from the FULL signed frame, so a given brightness means the same
    event count in polarity_frame, polarity_frame_pos and polarity_frame_neg,
    and the three can be compared by eye.
    """
    frame = np.zeros((batch.height, batch.width), dtype=np.float32)

    if batch.num_events > 0:
        x = batch.x.astype(np.int32)
        y = batch.y.astype(np.int32)
        valid = (x >= 0) & (x < batch.width) & (y >= 0) & (y < batch.height)
        x, y, p = x[valid], y[valid], batch.p[valid]

        np.add.at(frame, (y, x), np.where(p == 1, 1, -1))

    vmax = max(abs(frame.min()), abs(frame.max()), 1)
    return frame, vmax


@register
class PolarityFrameVisualizer(BaseVisualizer):
    """Polarity frame: net events per pixel, ON +1 and OFF -1.

    Out-of-bounds events are ignored. The display scale is the frame's
    largest absolute net count (at least 1).

    Attributes
    ----------
    name
        ``"polarity_frame"``, the registry key.
    category
        ``"spatial"``.
    """

    name = "polarity_frame"
    category = "spatial"

    def compute(self, batch: EventBatch, stats: FrameStatistics) -> VisualizerResult:
        """Accumulate the signed polarity frame.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.

        Returns
        -------
        VisualizerResult
            data: ``(height, width)`` float32 net counts; metadata ``vmax``, the
            display scale.
        """
        frame, vmax = _signed_polarity_frame(batch)
        return VisualizerResult(
            name=self.name,
            data=frame,
            metadata={'vmax': vmax}
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          colors: ColorConfig = None,
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw the frame with a diverging OFF / background / ON colormap.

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
        
        cmap = make_diverging_colormap(colors.negative_rgb, colors.background_rgb, colors.positive_rgb)
        vmax = result.metadata.get('vmax', 1)
        
        ax.set_facecolor(theme.ax_facecolor)
        im = ax.imshow(result.data, cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set_title('Event Polarity', color=theme.text_color, fontsize=11)
        ax.set_xlabel('X', color=theme.label_color)
        ax.set_ylabel('Y', color=theme.label_color)
        ax.tick_params(colors=theme.label_color)
        
        cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Events (−/+)', color=theme.label_color)
        cbar.ax.yaxis.set_tick_params(color=theme.label_color)
        for label in cbar.ax.get_yticklabels():
            label.set_color(theme.label_color)
    
    def render_raw(self, result: VisualizerResult,
                   colors: ColorConfig = None, **kwargs: Any) -> np.ndarray:
        """Render the frame as RGB: ON and OFF pixels scaled from black, others background.

        A pixel's channel is ``|net| / vmax`` times its polarity colour's
        channel (truncated to uint8); a pixel with net 0 is the background colour.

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
            ``(height, width, 3)`` uint8.
        """
        colors = colors or DEFAULT_COLORS
        
        frame = result.data
        vmax = result.metadata.get('vmax', 1)
        height, width = frame.shape
        
        # Normalize to -1..1
        normalized = np.clip(frame / vmax, -1, 1)
        
        # Map to RGB
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Positive events -> positive color
        pos_mask = normalized > 0
        for i, c in enumerate(colors.positive_rgb):
            rgb[:, :, i] = np.where(pos_mask, (normalized * c).astype(np.uint8), rgb[:, :, i])
        
        # Negative events -> negative color
        neg_mask = normalized < 0
        for i, c in enumerate(colors.negative_rgb):
            rgb[:, :, i] = np.where(neg_mask, (-normalized * c).astype(np.uint8), rgb[:, :, i])
        
        # Background where no events
        zero_mask = normalized == 0
        for i, c in enumerate(colors.background_rgb):
            rgb[:, :, i] = np.where(zero_mask, c, rgb[:, :, i])
        
        return rgb


# --- single-polarity views -------------------------------------------------
#
# polarity_frame superimposes brightening and darkening in one image, so a
# region's ON and OFF structure cannot be read separately. These two split it.
# On a moving edge the pair separates the leading from the trailing side.
#
# They are views of the SAME computation, clipped: pos keeps the brightening
# pixels, neg keeps the darkening ones, both on polarity_frame's scale. Note
# that on captures where a pixel emits one polarity per frame (see
# capture-input.md hazard 12) the two are exactly complementary and together
# reconstruct polarity_frame; on hardware where a pixel can do both inside one
# window they are not, which is precisely when this split earns its keep.


class _SinglePolarityFrame(PolarityFrameVisualizer):
    """Shared behaviour for the ON-only and OFF-only frames.

    Attributes
    ----------
    keep_positive
        True keeps the positive net counts, False the negative ones.
    """

    keep_positive = True

    def compute(self, batch: EventBatch, stats: FrameStatistics) -> VisualizerResult:
        frame, vmax = _signed_polarity_frame(batch)
        clipped = (np.maximum(frame, 0) if self.keep_positive
                   else np.minimum(frame, 0))
        return VisualizerResult(
            name=self.name,
            data=clipped,
            metadata={'vmax': vmax},   # the SHARED scale, not the clipped one
        )


@register
class PolarityFramePositiveVisualizer(_SinglePolarityFrame):
    """Brightening only: pixels whose net event count is positive (ON).

    On polarity_frame's scale, so the three views compare by eye.

    Attributes
    ----------
    name
        ``"polarity_frame_pos"``, the registry key.
    category
        ``"spatial"``.
    keep_positive
        True.
    """

    name = "polarity_frame_pos"
    category = "spatial"
    keep_positive = True

    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          colors: Optional[ColorConfig] = None,
                          theme: Optional[ThemeConfig] = None, **kwargs: Any):
        """Draw as polarity_frame does, titled "Brightening (ON)".

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        ax : "Axes"
            The axes to draw on.
        colors : Optional[ColorConfig]
            The event colours; None takes ``DEFAULT_COLORS``. Default None.
        theme : Optional[ThemeConfig]
            The theme; None takes ``DEFAULT_THEME``. Default None.
        **kwargs : Any
            Options it does not use (the renderers pass ``colors`` and ``theme``
            to every visualizer).
        """
        super().render_matplotlib(result, ax, colors=colors, theme=theme, **kwargs)
        ax.set_title('Brightening (ON)', color=(theme or DEFAULT_THEME).text_color,
                     fontsize=11)


@register
class PolarityFrameNegativeVisualizer(_SinglePolarityFrame):
    """Darkening only: pixels whose net event count is negative (OFF).

    On polarity_frame's scale, so the three views compare by eye.

    Attributes
    ----------
    name
        ``"polarity_frame_neg"``, the registry key.
    category
        ``"spatial"``.
    keep_positive
        False.
    """

    name = "polarity_frame_neg"
    category = "spatial"
    keep_positive = False

    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          colors: Optional[ColorConfig] = None,
                          theme: Optional[ThemeConfig] = None, **kwargs: Any):
        """Draw as polarity_frame does, titled "Darkening (OFF)".

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        ax : "Axes"
            The axes to draw on.
        colors : Optional[ColorConfig]
            The event colours; None takes ``DEFAULT_COLORS``. Default None.
        theme : Optional[ThemeConfig]
            The theme; None takes ``DEFAULT_THEME``. Default None.
        **kwargs : Any
            Options it does not use (the renderers pass ``colors`` and ``theme``
            to every visualizer).
        """
        super().render_matplotlib(result, ax, colors=colors, theme=theme, **kwargs)
        ax.set_title('Darkening (OFF)', color=(theme or DEFAULT_THEME).text_color,
                     fontsize=11)
