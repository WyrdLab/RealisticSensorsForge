"""Cumulative timing curve - CDF of event timestamps within frame."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ThemeConfig, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class CumulativeTimingVisualizer(BaseVisualizer):
    """CDF of the event timestamps over the frame, against a uniform diagonal.

    Times are normalised to 0-1 between the frame's FIRST AND LAST EVENT,
    not its capture window, so the CDF always starts at 0 and ends at 1 and
    ``first_event_pos`` / ``last_event_pos`` are always 0.0 / 1.0 (both 0.0
    when every event has one timestamp). The intended reading -- Uniform
    touching both ends, RateBased and Stochastic starting above 0 and ending
    below 1 -- needs the capture window; see the FIXME in :meth:`compute`.
    The shape between the ends (against the diagonal, and the KS statistic)
    is still meaningful.

    Attributes
    ----------
    name
        ``"cumulative_timing"``, the registry key.
    category
        ``"validation"``.
    """
    
    name = "cumulative_timing"
    category = "validation"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics) -> VisualizerResult:
        """Compute the normalised timestamps' empirical CDF.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.

        Returns
        -------
        VisualizerResult
            data: ``(n, 2)``, sorted normalised times and their CDF values;
            metadata ``num_events``, ``first_event_pos``, ``last_event_pos``,
            ``ks_statistic`` (the largest gap between the CDF and the diagonal),
            ``duration_us``, ``empty`` (True, with empty data, for no events).
        """
        if batch.num_events == 0:
            return VisualizerResult(
                name=self.name,
                data=np.array([]),
                metadata={'empty': True}
            )
        
        # FIXME: normalises by the events' own first/last timestamp, so the
        # first and last event always sit at 0 and 1 and first_event_pos /
        # last_event_pos carry no information. It should normalise by the
        # frame's capture_start_ns / capture_end_ns (the capture window).
        # Normalize timestamps to [0, 1] within frame
        t_min = batch.t.min()
        t_max = batch.t.max()
        t_range = max(t_max - t_min, 1)
        
        t_normalized = (batch.t - t_min) / t_range
        
        # Sort for CDF
        t_sorted = np.sort(t_normalized)
        
        # CDF values (0 to 1)
        cdf = np.arange(1, len(t_sorted) + 1) / len(t_sorted)
        
        # Compute statistics about boundary behavior
        # How close are first/last events to frame boundaries?
        first_event_pos = float(t_sorted[0])  # 0 = at start, >0 = interior
        last_event_pos = float(t_sorted[-1])  # 1 = at end, <1 = interior
        
        # Kolmogorov-Smirnov statistic vs uniform
        uniform_cdf = t_sorted  # Expected CDF if uniform
        ks_stat = float(np.max(np.abs(cdf - uniform_cdf)))
        
        return VisualizerResult(
            name=self.name,
            data=np.column_stack([t_sorted, cdf]),
            metadata={
                'num_events': batch.num_events,
                'first_event_pos': first_event_pos,
                'last_event_pos': last_event_pos,
                'ks_statistic': ks_stat,
                'duration_us': stats.duration_us,
                'empty': False,
            }
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw the CDF, the diagonal and the first/last event lines, or "No Events".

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
            ax.set_title('Cumulative Timing (CDF)', color=theme.text_color, fontsize=11)
            return
        
        t_sorted = result.data[:, 0]
        cdf = result.data[:, 1]
        
        # Plot diagonal (uniform reference)
        ax.plot([0, 1], [0, 1], '--', color=theme.label_color, alpha=0.5,
                linewidth=1, label='Uniform reference')
        
        # Plot actual CDF
        ax.plot(t_sorted, cdf, color='#4488cc', linewidth=2, label='Event CDF')
        
        # Mark first and last event positions
        first_pos = result.metadata['first_event_pos']
        last_pos = result.metadata['last_event_pos']
        
        ax.axvline(first_pos, color='#44cc44', linestyle=':', alpha=0.7,
                   label=f'First: {first_pos:.3f}')
        ax.axvline(last_pos, color='#cc4444', linestyle=':', alpha=0.7,
                   label=f'Last: {last_pos:.3f}')
        
        # FIXME: the label says frame start/end, but 0 and 1 are the first
        # and last EVENT (see compute's FIXME).
        ax.set_xlabel('Normalized time (0=frame start, 1=frame end)', color=theme.label_color)
        ax.set_ylabel('Cumulative fraction', color=theme.label_color)
        ax.set_title('Cumulative Timing (CDF)', color=theme.text_color, fontsize=11)
        ax.tick_params(colors=theme.label_color)
        
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        
        ax.spines['bottom'].set_color(theme.label_color)
        ax.spines['left'].set_color(theme.label_color)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=theme.grid_alpha, color=theme.label_color)
        
        ax.legend(loc='lower right', facecolor=theme.ax_facecolor,
                  edgecolor=theme.label_color, labelcolor=theme.text_color,
                  fontsize=8)
