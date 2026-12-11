"""Comparison renderer for side-by-side visualization of two event batches."""

from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics, compute_statistics
from rsforge.dvs.visualizers import get_visualizer, ColorConfig, ThemeConfig, DEFAULT_COLORS, DEFAULT_THEME

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


def compute_comparison_metrics(stats_a: FrameStatistics, stats_b: FrameStatistics) -> dict:
    """Compare two frames' statistics, B against A.

    Parameters
    ----------
    stats_a : FrameStatistics
        The first frame's statistics.
    stats_b : FrameStatistics
        The second's.

    Returns
    -------
    dict
        ``events_a``/``_b``, ``events_diff`` (B - A), ``events_diff_pct``
        (against A, at least 1), ``pos_ratio_a``/``_b``/``_diff``,
        ``coverage_a``/``_b``/``_diff``, ``active_pixels_a``/``_b``,
        ``duration_a_us``/``duration_b_us``.
    """
    metrics = {}
    
    # Event counts
    metrics['events_a'] = stats_a.total_events
    metrics['events_b'] = stats_b.total_events
    metrics['events_diff'] = stats_b.total_events - stats_a.total_events
    metrics['events_diff_pct'] = (
        100 * metrics['events_diff'] / max(stats_a.total_events, 1)
    )
    
    # Polarity
    metrics['pos_ratio_a'] = stats_a.positive_ratio
    metrics['pos_ratio_b'] = stats_b.positive_ratio
    metrics['pos_ratio_diff'] = stats_b.positive_ratio - stats_a.positive_ratio
    
    # Coverage
    metrics['coverage_a'] = stats_a.coverage_percent
    metrics['coverage_b'] = stats_b.coverage_percent
    metrics['coverage_diff'] = stats_b.coverage_percent - stats_a.coverage_percent
    
    # Active pixels
    metrics['active_pixels_a'] = stats_a.active_pixels
    metrics['active_pixels_b'] = stats_b.active_pixels
    
    # Duration
    metrics['duration_a_us'] = stats_a.duration_us
    metrics['duration_b_us'] = stats_b.duration_us
    
    return metrics


def compute_spatial_diff(batch_a: EventBatch, batch_b: EventBatch) -> dict:
    """Compare where two frames had events, pixel by pixel.

    Both count maps take ``batch_a``'s size; coordinates are not
    bounds-checked, so an event outside it raises IndexError.

    Parameters
    ----------
    batch_a : EventBatch
        The first frame.
    batch_b : EventBatch
        The second.

    Returns
    -------
    dict
        Boolean maps ``only_a``, ``only_b``, ``both``; int32 count maps
        ``count_a``, ``count_b``; float32 ``count_diff`` (B - A); and the
        pixel totals ``pixels_only_a``, ``pixels_only_b``, ``pixels_both``.
    """
    height, width = batch_a.height, batch_a.width
    
    # Build event count maps
    count_a = np.zeros((height, width), dtype=np.int32)
    count_b = np.zeros((height, width), dtype=np.int32)
    
    if batch_a.num_events > 0:
        np.add.at(count_a, (batch_a.y, batch_a.x), 1)
    if batch_b.num_events > 0:
        np.add.at(count_b, (batch_b.y, batch_b.x), 1)
    
    # Compute masks
    has_a = count_a > 0
    has_b = count_b > 0
    
    only_a = has_a & ~has_b
    only_b = has_b & ~has_a
    both = has_a & has_b
    
    # Count difference
    count_diff = count_b.astype(np.float32) - count_a.astype(np.float32)
    
    return {
        'only_a': only_a,
        'only_b': only_b,
        'both': both,
        'count_a': count_a,
        'count_b': count_b,
        'count_diff': count_diff,
        'pixels_only_a': int(np.sum(only_a)),
        'pixels_only_b': int(np.sum(only_b)),
        'pixels_both': int(np.sum(both)),
    }


def render_diff_image(
    diff_data: dict,
    ax: "Axes",
    colors: ColorConfig = None,
    theme: ThemeConfig = None,
    label_a: str = "A",
    label_b: str = "B",
):
    """Draw a spatial diff: cyan only in A, magenta only in B, grey in both.

    Pixels with no events take the theme's background; a legend sits under
    the image.

    Parameters
    ----------
    diff_data : dict
        From :func:`compute_spatial_diff`.
    ax : "Axes"
        The axes to draw on.
    colors : ColorConfig
        Not used. Default None.
    theme : ThemeConfig
        The theme; None takes ``DEFAULT_THEME``. Default None.
    label_a : str
        The first's legend label. Default ``"A"``.
    label_b : str
        The second's. Default ``"B"``.
    """
    theme = theme or DEFAULT_THEME
    
    only_a = diff_data['only_a']
    only_b = diff_data['only_b']
    both = diff_data['both']
    
    height, width = only_a.shape
    
    # Create RGB image
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Background
    bg = (26, 26, 26) if theme.dark_mode else (240, 240, 240)
    img[:, :] = bg
    
    # Only in A: Cyan
    img[only_a] = (0, 200, 200)
    
    # Only in B: Magenta  
    img[only_b] = (200, 0, 200)
    
    # Both: White/light gray
    img[both] = (200, 200, 200)
    
    ax.imshow(img)
    ax.set_title('Spatial Diff', color=theme.text_color, fontsize=11)
    ax.axis('off')
    
    # Legend
    legend_y = height + 5
    ax.text(width * 0.15, legend_y, f'●{label_a} only', color='#00c8c8', fontsize=8, ha='center', va='top')
    ax.text(width * 0.5, legend_y, '●Both', color='#c8c8c8', fontsize=8, ha='center', va='top')
    ax.text(width * 0.85, legend_y, f'●{label_b} only', color='#c800c8', fontsize=8, ha='center', va='top')
    
    ax.set_ylim(height + 20, -5)


def render_overlaid_cumulative(
    batch_a: EventBatch,
    batch_b: EventBatch,
    ax: "Axes",
    colors: ColorConfig = None,
    theme: ThemeConfig = None,
    label_a: str = "A",
    label_b: str = "B",
):
    """Draw both frames' timestamp CDFs on one axes, against a uniform diagonal.

    Times are normalised per frame; each CDF is subsampled to 1000 points.

    Parameters
    ----------
    batch_a : EventBatch
        The first recording's frame.
    batch_b : EventBatch
        The second's.
    ax : "Axes"
        The axes to draw on.
    colors : ColorConfig
        Not used. Default None.
    theme : ThemeConfig
        The theme; None takes ``DEFAULT_THEME``. Default None.
    label_a : str
        The first's legend label. Default ``"A"``.
    label_b : str
        The second's. Default ``"B"``.
    """
    theme = theme or DEFAULT_THEME
    
    ax.set_facecolor(theme.ax_facecolor)
    
    # Plot diagonal reference
    ax.plot([0, 1], [0, 1], '--', color=theme.label_color, alpha=0.5, linewidth=1, label='Uniform')
    
    def plot_cdf(batch, color, label):
        if batch.num_events == 0:
            return
        t = batch.t
        t_min, t_max = t.min(), t.max()
        t_range = max(t_max - t_min, 1)
        t_norm = (t - t_min) / t_range
        t_sorted = np.sort(t_norm)
        cdf = np.arange(1, len(t_sorted) + 1) / len(t_sorted)
        
        # Subsample for performance
        if len(t_sorted) > 1000:
            idx = np.linspace(0, len(t_sorted) - 1, 1000, dtype=int)
            t_sorted = t_sorted[idx]
            cdf = cdf[idx]
        
        ax.plot(t_sorted, cdf, color=color, linewidth=1.5, label=label, alpha=0.8)
    
    # Plot both CDFs
    plot_cdf(batch_a, '#00c8c8', label_a)  # Cyan
    plot_cdf(batch_b, '#c800c8', label_b)  # Magenta
    
    ax.set_xlabel('Normalized time', color=theme.label_color)
    ax.set_ylabel('CDF', color=theme.label_color)
    ax.set_title('Cumulative Timing', color=theme.text_color, fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.tick_params(colors=theme.label_color)
    ax.legend(loc='lower right', facecolor=theme.ax_facecolor,
              edgecolor=theme.label_color, labelcolor=theme.text_color, fontsize=8)
    ax.grid(True, alpha=0.2, color=theme.label_color)
    
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color(theme.label_color)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)


def render_comparison(
    batch_a: EventBatch,
    batch_b: EventBatch,
    output_path: str | Path,
    stats_a: FrameStatistics = None,
    stats_b: FrameStatistics = None,
    colors: ColorConfig = None,
    theme: ThemeConfig = None,
    label_a: str = "A",
    label_b: str = "B",
) -> Path:
    """Render a side-by-side comparison of two frames as one PNG.

    Layout (2 rows, 4 columns): polarity A, polarity B, spatial diff, and a
    metrics panel spanning both rows; density A, density B, overlaid
    cumulative timing.

    Parameters
    ----------
    batch_a : EventBatch
        The first recording's frame.
    batch_b : EventBatch
        The second's.
    output_path : str | Path
        The PNG to write; its parent is created.
    stats_a : FrameStatistics
        ``batch_a``'s statistics; None computes them. Default None.
    stats_b : FrameStatistics
        ``batch_b``'s, likewise. Default None.
    colors : ColorConfig
        The event colours for the panels; None takes ``DEFAULT_COLORS``.
        Default None.
    theme : ThemeConfig
        The theme (and its DPI); None takes ``DEFAULT_THEME``. Default None.
    label_a : str
        The first's label. Default ``"A"``.
    label_b : str
        The second's. Default ``"B"``.

    Returns
    -------
    Path
        ``output_path``.
    """
    output_path = Path(output_path)
    stats_a = stats_a or compute_statistics(batch_a)
    stats_b = stats_b or compute_statistics(batch_b)
    colors = colors or DEFAULT_COLORS
    theme = theme or DEFAULT_THEME
    
    # Compute diff data
    diff_data = compute_spatial_diff(batch_a, batch_b)
    
    fig = plt.figure(figsize=(16, 8), facecolor=theme.fig_facecolor)
    
    # Title
    title = f'Comparison: {label_a} vs {label_b}'
    if batch_a.frame_number >= 0:
        title += f' (Frame {batch_a.frame_number})'
    fig.suptitle(title, fontsize=14, color=theme.text_color, fontweight='bold', y=0.98)
    
    # Grid: 2 rows, 4 columns
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 0.8],
                  hspace=0.25, wspace=0.25,
                  left=0.04, right=0.96, top=0.91, bottom=0.06)
    
    # Row 1: Polarity frames + Diff + Stats
    viz_polarity = get_visualizer('polarity_frame')
    
    # Polarity A
    ax_pol_a = fig.add_subplot(gs[0, 0])
    result_a = viz_polarity.compute(batch_a, stats_a)
    viz_polarity.render_matplotlib(result_a, ax_pol_a, colors=colors, theme=theme)
    ax_pol_a.set_title(f'{label_a}: Polarity', color=theme.text_color, fontsize=10)
    
    # Polarity B
    ax_pol_b = fig.add_subplot(gs[0, 1])
    result_b = viz_polarity.compute(batch_b, stats_b)
    viz_polarity.render_matplotlib(result_b, ax_pol_b, colors=colors, theme=theme)
    ax_pol_b.set_title(f'{label_b}: Polarity', color=theme.text_color, fontsize=10)
    
    # Diff view
    ax_diff = fig.add_subplot(gs[0, 2])
    render_diff_image(diff_data, ax_diff, colors, theme, label_a, label_b)
    
    # Row 2: Density frames + Cumulative timing
    viz_density = get_visualizer('density_map')
    
    # Density A
    ax_den_a = fig.add_subplot(gs[1, 0])
    result_da = viz_density.compute(batch_a, stats_a)
    viz_density.render_matplotlib(result_da, ax_den_a, colors=colors, theme=theme)
    ax_den_a.set_title(f'{label_a}: Density', color=theme.text_color, fontsize=10)
    
    # Density B
    ax_den_b = fig.add_subplot(gs[1, 1])
    result_db = viz_density.compute(batch_b, stats_b)
    viz_density.render_matplotlib(result_db, ax_den_b, colors=colors, theme=theme)
    ax_den_b.set_title(f'{label_b}: Density', color=theme.text_color, fontsize=10)
    
    # Overlaid cumulative timing
    ax_cdf = fig.add_subplot(gs[1, 2])
    render_overlaid_cumulative(batch_a, batch_b, ax_cdf, colors, theme, label_a, label_b)
    
    # Stats panel (spans both rows)
    ax_stats = fig.add_subplot(gs[:, 3])
    ax_stats.set_facecolor(theme.panel_facecolor)
    ax_stats.axis('off')
    
    metrics = compute_comparison_metrics(stats_a, stats_b)
    
    # Format helpers
    def diff_fmt(val, is_pct=False):
        sign = "+" if val > 0 else ""
        if is_pct:
            return f"{sign}{val:.1f}%"
        return f"{sign}{val:,.0f}" if abs(val) >= 1 else f"{sign}{val:.2f}"
    
    metrics_text = f"""COMPARISON METRICS
{'─' * 26}

EVENTS
  {label_a}: {metrics['events_a']:>10,}
  {label_b}: {metrics['events_b']:>10,}
  Δ: {diff_fmt(metrics['events_diff']):>10} ({diff_fmt(metrics['events_diff_pct'], True)})

POLARITY (+ ratio)
  {label_a}: {metrics['pos_ratio_a']:>10.1%}
  {label_b}: {metrics['pos_ratio_b']:>10.1%}
  Δ: {diff_fmt(metrics['pos_ratio_diff']*100):>10}%

COVERAGE
  {label_a}: {metrics['coverage_a']:>10.2f}%
  {label_b}: {metrics['coverage_b']:>10.2f}%
  Δ: {diff_fmt(metrics['coverage_diff']):>10}%

SPATIAL DIFF
  Only {label_a}: {diff_data['pixels_only_a']:>8,} px
  Only {label_b}: {diff_data['pixels_only_b']:>8,} px
  Both: {diff_data['pixels_both']:>12,} px

DURATION
  {label_a}: {metrics['duration_a_us']:>10.1f} μs
  {label_b}: {metrics['duration_b_us']:>10.1f} μs
"""
    
    ax_stats.text(0.05, 0.98, metrics_text, transform=ax_stats.transAxes,
                  fontsize=9, verticalalignment='top', fontfamily='monospace',
                  color=theme.text_color, linespacing=1.2)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    
    return output_path


def render_validation_comparison(
    batch_a: EventBatch,
    batch_b: EventBatch,
    output_path: str | Path,
    stats_a: FrameStatistics = None,
    stats_b: FrameStatistics = None,
    colors: ColorConfig = None,  # DEBT: unused parameter; delete with its callers
    theme: ThemeConfig = None,
    label_a: str = "A",
    label_b: str = "B",
) -> Path:
    """Render a timestamp-validation comparison of two frames as one PNG.

    Layout (2 rows, 4 columns): timestamp histogram A, B, overlaid cumulative
    timing, and a metrics panel spanning both rows; event rate A, B,
    overlaid inter-event intervals.

    Parameters
    ----------
    batch_a : EventBatch
        The first recording's frame.
    batch_b : EventBatch
        The second's.
    output_path : str | Path
        The PNG to write; its parent is created.
    stats_a : FrameStatistics
        ``batch_a``'s statistics; None computes them. Default None.
    stats_b : FrameStatistics
        ``batch_b``'s, likewise. Default None.
    colors : ColorConfig
        Not used: it is passed on to the histogram and rate panels, which
        ignore it. Default None.
    theme : ThemeConfig
        The theme (and its DPI); None takes ``DEFAULT_THEME``. Default None.
    label_a : str
        The first's label. Default ``"A"``.
    label_b : str
        The second's. Default ``"B"``.

    Returns
    -------
    Path
        ``output_path``.
    """
    output_path = Path(output_path)
    stats_a = stats_a or compute_statistics(batch_a)
    stats_b = stats_b or compute_statistics(batch_b)
    colors = colors or DEFAULT_COLORS
    theme = theme or DEFAULT_THEME
    
    fig = plt.figure(figsize=(16, 8), facecolor=theme.fig_facecolor)
    
    # Title
    title = f'Timestamp Validation: {label_a} vs {label_b}'
    if batch_a.frame_number >= 0:
        title += f' (Frame {batch_a.frame_number})'
    fig.suptitle(title, fontsize=14, color=theme.text_color, fontweight='bold', y=0.98)
    
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 0.8],
                  hspace=0.3, wspace=0.25,
                  left=0.05, right=0.96, top=0.91, bottom=0.08)
    
    viz_hist = get_visualizer('timestamp_histogram')
    viz_rate = get_visualizer('event_rate')
    
    # Row 1: Histograms + Cumulative
    ax_hist_a = fig.add_subplot(gs[0, 0])
    result = viz_hist.compute(batch_a, stats_a)
    viz_hist.render_matplotlib(result, ax_hist_a, colors=colors, theme=theme)
    ax_hist_a.set_title(f'{label_a}: Timestamp Histogram', color=theme.text_color, fontsize=10)
    
    ax_hist_b = fig.add_subplot(gs[0, 1])
    result = viz_hist.compute(batch_b, stats_b)
    viz_hist.render_matplotlib(result, ax_hist_b, colors=colors, theme=theme)
    ax_hist_b.set_title(f'{label_b}: Timestamp Histogram', color=theme.text_color, fontsize=10)
    
    ax_cdf = fig.add_subplot(gs[0, 2])
    render_overlaid_cumulative(batch_a, batch_b, ax_cdf, colors, theme, label_a, label_b)
    
    # Row 2: Event rate + Inter-event intervals
    ax_rate_a = fig.add_subplot(gs[1, 0])
    result = viz_rate.compute(batch_a, stats_a)
    viz_rate.render_matplotlib(result, ax_rate_a, colors=colors, theme=theme)
    ax_rate_a.set_title(f'{label_a}: Event Rate', color=theme.text_color, fontsize=10)
    
    ax_rate_b = fig.add_subplot(gs[1, 1])
    result = viz_rate.compute(batch_b, stats_b)
    viz_rate.render_matplotlib(result, ax_rate_b, colors=colors, theme=theme)
    ax_rate_b.set_title(f'{label_b}: Event Rate', color=theme.text_color, fontsize=10)
    
    # Overlaid inter-event intervals
    ax_interval = fig.add_subplot(gs[1, 2])
    render_overlaid_intervals(batch_a, batch_b, ax_interval, colors, theme, label_a, label_b)
    
    # Stats panel
    ax_stats = fig.add_subplot(gs[:, 3])
    ax_stats.set_facecolor(theme.panel_facecolor)
    ax_stats.axis('off')
    
    metrics = compute_comparison_metrics(stats_a, stats_b)
    
    def diff_fmt(val, is_pct=False):
        sign = "+" if val > 0 else ""
        if is_pct:
            return f"{sign}{val:.1f}%"
        return f"{sign}{val:,.0f}" if abs(val) >= 1 else f"{sign}{val:.2f}"
    
    metrics_text = f"""VALIDATION METRICS
{'─' * 26}

EVENTS
  {label_a}: {metrics['events_a']:>10,}
  {label_b}: {metrics['events_b']:>10,}
  Δ: {diff_fmt(metrics['events_diff']):>10}

DURATION
  {label_a}: {metrics['duration_a_us']:>10.1f} μs
  {label_b}: {metrics['duration_b_us']:>10.1f} μs

POLARITY
  {label_a}: {metrics['pos_ratio_a']:>10.1%}
  {label_b}: {metrics['pos_ratio_b']:>10.1%}

{'─' * 26}

Cyan = {label_a}
Magenta = {label_b}
Dashed = Uniform reference
"""
    
    ax_stats.text(0.05, 0.98, metrics_text, transform=ax_stats.transAxes,
                  fontsize=9, verticalalignment='top', fontfamily='monospace',
                  color=theme.text_color, linespacing=1.2)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    
    return output_path


def render_overlaid_intervals(
    batch_a: EventBatch,
    batch_b: EventBatch,
    ax: "Axes",
    colors: ColorConfig = None,
    theme: ThemeConfig = None,
    label_a: str = "A",
    label_b: str = "B",
):
    """Draw both frames' same-pixel inter-event interval histograms, overlaid.

    Shared bins -- 30 edges, so 29 bins -- from 0 to the 99th percentile of
    all the intervals, as densities. NOTE: the pixel grouping is wrong past 65,535 -- see the
    FIXME below.

    Parameters
    ----------
    batch_a : EventBatch
        The first recording's frame.
    batch_b : EventBatch
        The second's.
    ax : "Axes"
        The axes to draw on.
    colors : ColorConfig
        Not used. Default None.
    theme : ThemeConfig
        The theme; None takes ``DEFAULT_THEME``. Default None.
    label_a : str
        The first's legend label. Default ``"A"``.
    label_b : str
        The second's. Default ``"B"``.
    """
    theme = theme or DEFAULT_THEME
    
    ax.set_facecolor(theme.ax_facecolor)
    
    def compute_intervals(batch):
        if batch.num_events < 2:
            return np.array([])
        
        # Group by pixel
        # FIXME: y and x are uint16 and width a Python int, so under numpy 2
        # the pixel id is computed in uint16 and wraps past 65,535: at width
        # 640, (y=102, x=256) and (y=0, x=0) both give id 0, and an "interval"
        # is taken between events at different pixels. The
        # inter_event_interval visualizer casts to int64 first; this copy
        # does not.
        pixel_ids = batch.y * batch.width + batch.x
        sort_idx = np.lexsort((batch.t, pixel_ids))
        
        sorted_pixels = pixel_ids[sort_idx]
        sorted_t = batch.t[sort_idx]
        
        # Find intervals within same pixel
        same_pixel = sorted_pixels[1:] == sorted_pixels[:-1]
        intervals = np.diff(sorted_t)[same_pixel]
        
        return intervals / 1000.0  # Convert to microseconds
    
    intervals_a = compute_intervals(batch_a)
    intervals_b = compute_intervals(batch_b)
    
    if len(intervals_a) == 0 and len(intervals_b) == 0:
        ax.text(0.5, 0.5, 'No intervals', ha='center', va='center',
               color=theme.label_color, transform=ax.transAxes)
        ax.set_title('Inter-Event Intervals', color=theme.text_color, fontsize=10)
        return
    
    # Determine common bin range
    all_intervals = np.concatenate([intervals_a, intervals_b]) if len(intervals_a) > 0 and len(intervals_b) > 0 else (intervals_a if len(intervals_a) > 0 else intervals_b)
    
    if len(all_intervals) > 0:
        max_val = np.percentile(all_intervals, 99)
        bins = np.linspace(0, max_val, 30)
        
        if len(intervals_a) > 0:
            ax.hist(intervals_a, bins=bins, alpha=0.6, color='#00c8c8', label=label_a, density=True)
        if len(intervals_b) > 0:
            ax.hist(intervals_b, bins=bins, alpha=0.6, color='#c800c8', label=label_b, density=True)
    
    ax.set_xlabel('Interval (μs)', color=theme.label_color)
    ax.set_ylabel('Density', color=theme.label_color)
    ax.set_title('Inter-Event Intervals', color=theme.text_color, fontsize=10)
    ax.tick_params(colors=theme.label_color)
    ax.legend(loc='upper right', facecolor=theme.ax_facecolor,
              edgecolor=theme.label_color, labelcolor=theme.text_color, fontsize=8)
    
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_color(theme.label_color)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
