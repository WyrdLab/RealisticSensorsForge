"""Event frame visualizer - binary event presence per pixel."""

from typing import TYPE_CHECKING, Any, Tuple

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ThemeConfig, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class EventFrameVisualizer(BaseVisualizer):
    """Binary event frame: foreground where events occurred, background elsewhere.

    Out-of-bounds events are ignored. Its colours are its own keyword
    arguments, white on black by default; the shared ``colors`` option is
    not used.

    Attributes
    ----------
    name
        ``"event_frame"``, the registry key.
    category
        ``"spatial"``.
    """

    name = "event_frame"
    category = "spatial"

    def compute(self, batch: EventBatch, stats: FrameStatistics) -> VisualizerResult:
        """Mark the pixels that had at least one event.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.

        Returns
        -------
        VisualizerResult
            data: ``(height, width)`` uint8 mask, 1 where an event fired;
            metadata ``active_pixels`` and ``coverage`` (a 0-1 fraction).
        """
        mask = np.zeros((batch.height, batch.width), dtype=np.uint8)

        if batch.num_events > 0:
            x = batch.x.astype(np.int32)
            y = batch.y.astype(np.int32)
            valid = (x >= 0) & (x < batch.width) & (y >= 0) & (y < batch.height)
            mask[y[valid], x[valid]] = 1

        return VisualizerResult(
            name=self.name,
            data=mask,
            metadata={
                'active_pixels': int(mask.sum()),
                'coverage': float(mask.sum() / max(mask.size, 1)),
            }
        )

    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          theme: ThemeConfig = None,
                          foreground_color: Tuple[int, int, int] = (255, 255, 255),
                          background_color: Tuple[int, int, int] = (0, 0, 0),
                          **kwargs: Any) -> None:
        """Draw the mask in the foreground and background colours, without axes.

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        ax : "Axes"
            The axes to draw on.
        theme : ThemeConfig
            The theme; None takes ``DEFAULT_THEME``. Default None.
        foreground_color : Tuple[int, int, int]
            Colour of a pixel with events. Default ``(255, 255, 255)``.
        background_color : Tuple[int, int, int]
            Colour of a pixel without. Default ``(0, 0, 0)``.
        **kwargs : Any
            Options it does not use (the renderers pass ``colors`` and ``theme``
            to every visualizer).
        """
        theme = theme or DEFAULT_THEME
        rgb = self._to_rgb(result.data, foreground_color, background_color)

        ax.set_facecolor(theme.ax_facecolor)
        ax.imshow(rgb)
        ax.set_title('Event Frame', color=theme.text_color, fontsize=11)
        ax.axis('off')

    def render_raw(self, result: VisualizerResult,
                   foreground_color: Tuple[int, int, int] = (255, 255, 255),
                   background_color: Tuple[int, int, int] = (0, 0, 0),
                   **kwargs: Any) -> np.ndarray:
        """Render the mask in the foreground and background colours.

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        foreground_color : Tuple[int, int, int]
            Colour of a pixel with events. Default ``(255, 255, 255)``.
        background_color : Tuple[int, int, int]
            Colour of a pixel without. Default ``(0, 0, 0)``.
        **kwargs : Any
            Options it does not use (the renderers pass ``colors`` and ``theme``
            to every visualizer).

        Returns
        -------
        np.ndarray
            ``(height, width, 3)`` uint8.
        """
        return self._to_rgb(result.data, foreground_color, background_color)

    @staticmethod
    def _to_rgb(mask, fg, bg):
        h, w = mask.shape
        rgb = np.empty((h, w, 3), dtype=np.uint8)
        for i in range(3):
            rgb[:, :, i] = np.where(mask, fg[i], bg[i])
        return rgb
