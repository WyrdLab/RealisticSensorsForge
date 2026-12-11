"""Event tensor preview - visualization of common ML input formats."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ColorConfig, ThemeConfig, DEFAULT_COLORS, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class EventTensorPreviewVisualizer(BaseVisualizer):
    """Four common ML tensor representations of one frame, side by side.

    1. Event count (either polarity), scaled by its maximum
    2. Polarity balance, ON minus OFF, mapped to 0-1 (0.5 neutral)
    3. Mean normalised timestamp per pixel
    4. Latest normalised timestamp per pixel (time-surface style; 0 for a
       pixel that never fired, as for one that fired only at the start)

    It shows what each representation keeps and loses. Coordinates are not
    bounds-checked: an event outside the frame raises IndexError. There is
    no raw render.

    Attributes
    ----------
    name
        ``"event_tensor_preview"``, the registry key.
    category
        ``"ml"``.
    """
    
    name = "event_tensor_preview"
    category = "ml"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics) -> VisualizerResult:
        """Compute the four representations.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.

        Returns
        -------
        VisualizerResult
            data: a dict of ``(height, width)`` arrays ``event_count``,
            ``polarity_balance``, ``mean_timestamp``, ``latest_timestamp``;
            metadata ``empty``, ``max_event_count``, ``active_pixels``. An empty
            frame gives zero arrays and ``empty`` True.
        """
        height, width = batch.height, batch.width
        
        # Initialize tensors
        event_count = np.zeros((height, width), dtype=np.float32)
        polarity_sum = np.zeros((height, width), dtype=np.float32)
        timestamp_sum = np.zeros((height, width), dtype=np.float64)
        timestamp_max = np.zeros((height, width), dtype=np.float64)
        pixel_count = np.zeros((height, width), dtype=np.int32)
        
        if batch.num_events == 0:
            return VisualizerResult(
                name=self.name,
                data={
                    'event_count': event_count,
                    'polarity_balance': polarity_sum,
                    'mean_timestamp': timestamp_sum,
                    'latest_timestamp': timestamp_max,
                },
                metadata={'empty': True}
            )
        
        # Normalize timestamps
        t_min = batch.t.min()
        t_max = batch.t.max()
        t_range = max(t_max - t_min, 1)
        t_normalized = (batch.t - t_min) / t_range
        
        # Accumulate
        x = batch.x.astype(np.int32)
        y = batch.y.astype(np.int32)
        
        for i in range(batch.num_events):
            yi, xi = y[i], x[i]
            event_count[yi, xi] += 1
            polarity_sum[yi, xi] += 1 if batch.p[i] == 1 else -1
            timestamp_sum[yi, xi] += t_normalized[i]
            timestamp_max[yi, xi] = max(timestamp_max[yi, xi], t_normalized[i])
            pixel_count[yi, xi] += 1
        
        # Compute mean timestamp (avoid division by zero)
        mean_timestamp = np.divide(timestamp_sum, pixel_count, 
                                   out=np.zeros_like(timestamp_sum),
                                   where=pixel_count > 0)
        
        # Normalize for visualization
        if event_count.max() > 0:
            event_count_norm = event_count / event_count.max()
        else:
            event_count_norm = event_count
        
        # Polarity balance: normalize to [-1, 1] then shift to [0, 1]
        max_pol = max(abs(polarity_sum.min()), abs(polarity_sum.max()), 1)
        polarity_norm = (polarity_sum / max_pol + 1) / 2  # Now in [0, 1]
        
        return VisualizerResult(
            name=self.name,
            data={
                'event_count': event_count_norm,
                'polarity_balance': polarity_norm,
                'mean_timestamp': mean_timestamp,
                'latest_timestamp': timestamp_max,
            },
            metadata={
                'empty': False,
                'max_event_count': int(event_count.max()),
                'active_pixels': int(np.sum(pixel_count > 0)),
            }
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          colors: ColorConfig = None,
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw the four representations in a labelled 2 x 2 grid, or "No Events".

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
        
        if result.metadata.get('empty', True):
            ax.text(0.5, 0.5, 'No Events', ha='center', va='center',
                   color=theme.label_color, fontsize=12, transform=ax.transAxes)
            ax.set_title('Event Tensor Preview', color=theme.text_color, fontsize=11)
            ax.axis('off')
            return
        
        data = result.data
        height, width = data['event_count'].shape
        
        # Create 2x2 grid of representations
        gap = 4
        combined_h = height * 2 + gap
        combined_w = width * 2 + gap
        combined = np.zeros((combined_h, combined_w, 3), dtype=np.float32)
        
        bg = np.array(colors.background_rgb) / 255.0
        combined[:, :] = bg
        
        # Helper to create grayscale with color tint
        def tinted_gray(data_2d, tint_color):
            # An RGB image blending the background towards tint_color by data_2d.
            img = np.zeros((data_2d.shape[0], data_2d.shape[1], 3), dtype=np.float32)
            for c in range(3):
                img[:, :, c] = bg[c] + data_2d * (tint_color[c] - bg[c])
            return np.clip(img, 0, 1)
        
        # Event count - white/gray
        img1 = tinted_gray(data['event_count'], (1.0, 1.0, 1.0))
        combined[0:height, 0:width] = img1
        
        # Polarity balance - use red-blue diverging
        pol = data['polarity_balance']
        img2 = np.zeros((height, width, 3), dtype=np.float32)
        neg_color = np.array(colors.negative_rgb) / 255.0
        pos_color = np.array(colors.positive_rgb) / 255.0
        # pol is in [0, 1], 0.5 = neutral
        for c in range(3):
            img2[:, :, c] = np.where(
                pol < 0.5,
                bg[c] + (0.5 - pol) * 2 * (neg_color[c] - bg[c]),
                bg[c] + (pol - 0.5) * 2 * (pos_color[c] - bg[c])
            )
        combined[0:height, width + gap:] = np.clip(img2, 0, 1)
        
        # Mean timestamp - cyan tint
        img3 = tinted_gray(data['mean_timestamp'], (0.3, 0.8, 0.8))
        combined[height + gap:, 0:width] = img3
        
        # Latest timestamp - yellow tint  
        img4 = tinted_gray(data['latest_timestamp'], (1.0, 0.9, 0.3))
        combined[height + gap:, width + gap:] = img4
        
        ax.imshow(combined)
        ax.axis('off')
        
        # Add labels
        labels = ['Event Count', 'Polarity', 'Mean Time', 'Latest Time']
        positions = [
            (width / 2, -3),
            (width + gap + width / 2, -3),
            (width / 2, height + gap - 3),
            (width + gap + width / 2, height + gap - 3),
        ]
        
        for label, (x, y) in zip(labels, positions):
            ax.text(x, y, label, ha='center', va='bottom',
                   color=theme.text_color, fontsize=8)
        
        ax.set_title('Event Tensor Preview', color=theme.text_color, fontsize=11)
        ax.set_xlim(-5, combined_w + 5)
        ax.set_ylim(combined_h + 5, -15)
