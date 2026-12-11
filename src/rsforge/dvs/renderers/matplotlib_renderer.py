"""Matplotlib-based rendering for publication-quality figures."""

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics, compute_statistics
from rsforge.dvs.visualizers import (
    get_visualizer, ColorConfig, ThemeConfig, DEFAULT_COLORS, DEFAULT_THEME,
)


def render_single(
    batch: EventBatch,
    visualizer_name: str,
    output_path: str | Path,
    stats: FrameStatistics = None,
    colors: ColorConfig = None,
    theme: ThemeConfig = None,
    figsize: tuple = (8, 6),
) -> Path:
    """Render one visualizer for one frame to an image file with matplotlib.

    Parameters
    ----------
    batch : EventBatch
        The frame's events.
    visualizer_name : str
        The registered visualizer.
    output_path : str | Path
        The image to write; its parent is created.
    stats : FrameStatistics
        The frame's statistics; None computes them. Default None.
    colors : ColorConfig
        The event colours; None takes ``DEFAULT_COLORS``. Default None.
    theme : ThemeConfig
        The theme (and its DPI); None takes ``DEFAULT_THEME``. Default None.
    figsize : tuple
        Figure size, inches. Default ``(8, 6)``.

    Returns
    -------
    Path
        ``output_path``.
    """
    output_path = Path(output_path)
    stats = stats or compute_statistics(batch)
    colors = colors or DEFAULT_COLORS
    theme = theme or DEFAULT_THEME
    
    viz = get_visualizer(visualizer_name)
    result = viz.compute(batch, stats)
    
    fig, ax = plt.subplots(figsize=figsize, facecolor=theme.fig_facecolor)
    viz.render_matplotlib(result, ax, colors=colors, theme=theme)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    
    return output_path
