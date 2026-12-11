"""Event rate over time - events per time bin within frame."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ThemeConfig, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class EventRateVisualizer(BaseVisualizer):
    """Event rate over the frame: events per microsecond in time bins.

    Shows the temporal distribution of events:
    - constant intensity change: a fairly flat rate
    - accelerating motion: a rising rate; decelerating, a falling one
    It also shows timestamp mode artifacts: Uniform peaks at the
    boundaries, RateBased and Stochastic spread more evenly.

    Attributes
    ----------
    name
        ``"event_rate"``, the registry key.
    category
        ``"validation"``.
    """
    
    name = "event_rate"
    category = "validation"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics,
                n_bins: int = 20) -> VisualizerResult:
        """Bin the normalised event times and turn the counts into rates.

        The bins split the events' span evenly; a bin's rate is its count over
        ``duration_us / n_bins``.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.
        n_bins : int
            Time bins. Default 20.

        Returns
        -------
        VisualizerResult
            data: the rates, events/us; metadata ``bins`` (normalised edges),
            ``counts``, ``bin_width_us``, ``mean_rate``, ``std_rate``, ``cv``,
            ``first_bin_ratio`` and ``last_bin_ratio`` (against the mean of the
            interior bins), ``duration_us``, ``num_events``, ``empty`` (True, with
            empty data, for no events).
        """
        if batch.num_events == 0:
            return VisualizerResult(
                name=self.name,
                data=np.array([]),
                metadata={'empty': True, 'bins': np.array([])}
            )
        
        # Normalize timestamps to [0, 1]
        t_min = batch.t.min()
        t_max = batch.t.max()
        t_range = max(t_max - t_min, 1)
        
        t_normalized = (batch.t - t_min) / t_range
        
        # Bin events
        counts, bin_edges = np.histogram(t_normalized, bins=n_bins, range=(0, 1))
        
        # Convert to rate (events per microsecond)
        bin_width_us = stats.duration_us / n_bins
        rates = counts / max(bin_width_us, 1e-6)
        
        # Statistics
        mean_rate = float(np.mean(rates))
        std_rate = float(np.std(rates))
        cv = std_rate / mean_rate if mean_rate > 0 else 0  # Coefficient of variation
        
        # Boundary analysis - are first/last bins different?
        interior_rates = rates[1:-1] if len(rates) > 2 else rates
        interior_mean = float(np.mean(interior_rates)) if len(interior_rates) > 0 else 0
        first_bin_ratio = rates[0] / interior_mean if interior_mean > 0 else 0
        last_bin_ratio = rates[-1] / interior_mean if interior_mean > 0 else 0
        
        return VisualizerResult(
            name=self.name,
            data=rates,
            metadata={
                'bins': bin_edges,
                'counts': counts,
                'bin_width_us': bin_width_us,
                'mean_rate': mean_rate,
                'std_rate': std_rate,
                'cv': cv,
                'first_bin_ratio': first_bin_ratio,
                'last_bin_ratio': last_bin_ratio,
                'duration_us': stats.duration_us,
                'num_events': batch.num_events,
                'empty': False,
            }
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw the rates as bars with their mean and a 1-sigma band, or "No Events".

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
            ax.set_title('Event Rate Over Time', color=theme.text_color, fontsize=11)
            return
        
        bins = result.metadata['bins']
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_width = bins[1] - bins[0]
        
        # Plot rate bars
        ax.bar(bin_centers, result.data, width=bin_width * 0.9,
               color='#cc8844', edgecolor=theme.ax_facecolor, alpha=0.9)
        
        # Add mean line
        mean_rate = result.metadata['mean_rate']
        ax.axhline(mean_rate, color='#44cc44', linestyle='--', linewidth=2,
                   label=f'Mean: {mean_rate:.1f} ev/μs')
        
        # Add ±1 std band
        std_rate = result.metadata['std_rate']
        ax.axhspan(mean_rate - std_rate, mean_rate + std_rate, 
                   alpha=0.2, color='#44cc44', label=f'±1σ: {std_rate:.1f}')
        
        ax.set_xlabel('Normalized frame time', color=theme.label_color)
        ax.set_ylabel('Event rate (events/μs)', color=theme.label_color)
        ax.set_title('Event Rate Over Time', color=theme.text_color, fontsize=11)
        ax.tick_params(colors=theme.label_color)
        
        ax.set_xlim(-0.05, 1.05)
        
        ax.spines['bottom'].set_color(theme.label_color)
        ax.spines['left'].set_color(theme.label_color)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=theme.grid_alpha, color=theme.label_color)
        
        # Add CV annotation
        cv = result.metadata['cv']
        ax.text(0.02, 0.98, f'CV: {cv:.2f}', transform=ax.transAxes,
                color=theme.text_color, fontsize=9, va='top',
                bbox=dict(boxstyle='round', facecolor=theme.ax_facecolor, alpha=0.8))
        
        ax.legend(loc='upper right', facecolor=theme.ax_facecolor,
                  edgecolor=theme.label_color, labelcolor=theme.text_color,
                  fontsize=8)
