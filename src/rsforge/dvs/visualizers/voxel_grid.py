"""Voxel grid visualizer - time-binned event representation for ML."""

from typing import TYPE_CHECKING, Any

import numpy as np

from rsforge.dvs.visualizers.base import BaseVisualizer, VisualizerResult, register
from rsforge.dvs.visualizers.colors import ColorConfig, ThemeConfig, DEFAULT_COLORS, DEFAULT_THEME
from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@register
class VoxelGridVisualizer(BaseVisualizer):
    """Voxel grid: the events binned into time slices, per polarity.

    The standard ML representation ``(C, T, H, W)``: C = 2 polarity
    channels (0 OFF, 1 ON), T time bins, H x W the image -- what event-based
    networks typically see. Drawn as a strip, one image per bin.

    Attributes
    ----------
    name
        ``"voxel_grid"``, the registry key.
    category
        ``"ml"``.
    """
    
    name = "voxel_grid"
    category = "ml"
    
    def compute(self, batch: EventBatch, stats: FrameStatistics,
                n_bins: int = 5,
                normalize: bool = True) -> VisualizerResult:
        """Bin the events into a ``(2, n_bins, height, width)`` grid.

        A bin is ``floor(normalised time * n_bins)``, the last event folded into
        the last bin. Coordinates are not bounds-checked: an event outside the
        frame raises IndexError.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics.
        n_bins : int
            Time bins. Default 5.
        normalize : bool
            Divide each bin (both channels together) by its largest value.
            Default True.

        Returns
        -------
        VisualizerResult
            data: the float32 grid; metadata ``empty``, ``n_bins``,
            ``normalized``, ``events_per_bin`` (counted before normalising),
            ``shape``. An empty frame gives a zero grid and ``empty`` True.
        """
        if batch.num_events == 0:
            return VisualizerResult(
                name=self.name,
                data=np.zeros((2, n_bins, batch.height, batch.width), dtype=np.float32),
                metadata={'empty': True, 'n_bins': n_bins}
            )
        
        # Create voxel grid: (2, T, H, W)
        voxel = np.zeros((2, n_bins, batch.height, batch.width), dtype=np.float32)
        
        # Normalize timestamps to [0, 1)
        t_min = batch.t.min()
        t_max = batch.t.max()
        t_range = max(t_max - t_min, 1)
        t_normalized = (batch.t - t_min) / t_range
        
        # Assign to bins (clip to avoid edge case where t_normalized == 1.0)
        bin_indices = np.clip((t_normalized * n_bins).astype(np.int32), 0, n_bins - 1)
        
        # Accumulate events
        x = batch.x.astype(np.int32)
        y = batch.y.astype(np.int32)
        
        for i in range(batch.num_events):
            channel = 1 if batch.p[i] == 1 else 0  # 1=positive, 0=negative
            voxel[channel, bin_indices[i], y[i], x[i]] += 1
        
        # Compute statistics before normalization
        events_per_bin = np.array([
            np.sum(voxel[:, b, :, :]) for b in range(n_bins)
        ])
        
        # Normalize if requested
        if normalize:
            for b in range(n_bins):
                max_val = voxel[:, b, :, :].max()
                if max_val > 0:
                    voxel[:, b, :, :] /= max_val
        
        return VisualizerResult(
            name=self.name,
            data=voxel,
            metadata={
                'empty': False,
                'n_bins': n_bins,
                'normalized': normalize,
                'events_per_bin': events_per_bin.tolist(),
                'shape': voxel.shape,
            }
        )
    
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          colors: ColorConfig = None,
                          theme: ThemeConfig = None, **kwargs: Any) -> None:
        """Draw the bins side by side, labelled with their event counts.

        Each bin blends from the background towards the negative and positive
        colours by its channels' values, clipped.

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
        
        n_bins = result.metadata['n_bins']
        
        if result.metadata.get('empty', True):
            ax.text(0.5, 0.5, 'No Events', ha='center', va='center',
                   color=theme.label_color, fontsize=12, transform=ax.transAxes)
            ax.set_title(f'Voxel Grid ({n_bins} bins)', color=theme.text_color, fontsize=11)
            ax.axis('off')
            return
        
        voxel = result.data  # (2, T, H, W)
        
        # Create composite images for each time bin
        # Combine polarity channels: R=negative, G=0, B=positive
        pos_color = np.array(colors.positive_rgb) / 255.0
        neg_color = np.array(colors.negative_rgb) / 255.0
        bg_color = np.array(colors.background_rgb) / 255.0
        
        height, width = voxel.shape[2], voxel.shape[3]
        
        # Create strip image showing all bins horizontally
        strip = np.zeros((height, width * n_bins + (n_bins - 1) * 2, 3), dtype=np.float32)
        strip[:, :, :] = bg_color  # Background
        
        for b in range(n_bins):
            neg_channel = voxel[0, b, :, :]  # Negative polarity
            pos_channel = voxel[1, b, :, :]  # Positive polarity
            
            # Create RGB image for this bin
            bin_img = np.zeros((height, width, 3), dtype=np.float32)
            bin_img[:, :, :] = bg_color
            
            # Blend colors based on event intensity
            for c in range(3):
                bin_img[:, :, c] += neg_channel * (neg_color[c] - bg_color[c])
                bin_img[:, :, c] += pos_channel * (pos_color[c] - bg_color[c])
            
            bin_img = np.clip(bin_img, 0, 1)
            
            # Place in strip
            x_start = b * (width + 2)
            strip[:, x_start:x_start + width, :] = bin_img
        
        ax.imshow(strip)
        ax.axis('off')
        
        # Add time bin labels
        events_per_bin = result.metadata['events_per_bin']
        for b in range(n_bins):
            x_center = b * (width + 2) + width / 2
            ax.text(x_center, -5, f't{b}', ha='center', va='bottom',
                   color=theme.text_color, fontsize=8)
            ax.text(x_center, height + 5, f'{int(events_per_bin[b])}', 
                   ha='center', va='top', color=theme.label_color, fontsize=7)
        
        ax.set_title(f'Voxel Grid ({n_bins} time bins)', color=theme.text_color, fontsize=11)
        ax.set_xlim(-10, strip.shape[1] + 10)
        ax.set_ylim(height + 20, -15)
    
    def render_raw(self, result: VisualizerResult, colors: ColorConfig = None, **kwargs: Any) -> np.ndarray:
        """Render the bins side by side, 2-pixel gaps between them, as RGB.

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
            ``(height, n_bins * width + 2 * (n_bins - 1), 3)`` uint8; a black
            100 x 100 placeholder for an empty frame.
        """
        colors = colors or DEFAULT_COLORS
        
        if result.metadata.get('empty', True):
            # Return small placeholder
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        voxel = result.data
        n_bins = result.metadata['n_bins']
        height, width = voxel.shape[2], voxel.shape[3]
        
        pos_color = np.array(colors.positive_rgb, dtype=np.float32)
        neg_color = np.array(colors.negative_rgb, dtype=np.float32)
        bg_color = np.array(colors.background_rgb, dtype=np.float32)
        
        # Create strip with 2-pixel gaps between bins
        gap = 2
        strip_width = width * n_bins + gap * (n_bins - 1)
        strip = np.zeros((height, strip_width, 3), dtype=np.float32)
        strip[:, :, :] = bg_color
        
        for b in range(n_bins):
            neg_channel = voxel[0, b, :, :]
            pos_channel = voxel[1, b, :, :]
            
            bin_img = np.zeros((height, width, 3), dtype=np.float32)
            bin_img[:, :, :] = bg_color
            
            for c in range(3):
                bin_img[:, :, c] += neg_channel * (neg_color[c] - bg_color[c])
                bin_img[:, :, c] += pos_channel * (pos_color[c] - bg_color[c])
            
            bin_img = np.clip(bin_img, 0, 255)
            
            x_start = b * (width + gap)
            strip[:, x_start:x_start + width, :] = bin_img
        
        return strip.astype(np.uint8)
