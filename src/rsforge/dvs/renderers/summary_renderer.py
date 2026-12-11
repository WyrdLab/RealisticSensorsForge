"""Batch summary visualization renderer."""

from pathlib import Path
from typing import Dict
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from rsforge.dvs.core.batch_summary import BatchSummary
from rsforge.dvs.visualizers import ColorConfig, ThemeConfig, DEFAULT_COLORS, DEFAULT_THEME


def render_batch_summary(
    summary: BatchSummary,
    output_path: str | Path,
    colors: ColorConfig = None,
    theme: ThemeConfig = None,
    save_individual: bool = True,
) -> Dict[str, Path]:
    """Render a batch summary as a composite image, and optionally each panel.

    Layout (2 rows, 3 columns): events over time, polarity ratio, coverage;
    cumulative activity heatmap, centroid drift, statistics panel.

    Parameters
    ----------
    summary : BatchSummary
        The summary to draw.
    output_path : str | Path
        The composite PNG; its parent is created.
    colors : ColorConfig
        Not used. Default None.
    theme : ThemeConfig
        The theme (and its DPI); None takes ``DEFAULT_THEME``. Default None.
    save_individual : bool
        Also save each panel to ``summary/`` beside ``output_path``
        (``event_count``, ``polarity_balance``, ``pixel_coverage``,
        ``cumulative_activity``, ``centroid_drift``, ``statistics``, each
        ``.png``), plus ``summary/statistics.json``, the panel's numbers.
        Default True.

    Returns
    -------
    Dict[str, Path]
        Panel name to its path (with ``save_individual``), plus
        ``composite``.
    """
    output_path = Path(output_path)
    colors = colors or DEFAULT_COLORS
    theme = theme or DEFAULT_THEME
    
    saved_paths = {}
    
    # Save individual plots first
    if save_individual:
        summary_folder = output_path.parent / "summary"
        summary_folder.mkdir(parents=True, exist_ok=True)
        
        saved_paths['event_count'] = _render_event_count(summary, summary_folder / "event_count.png", theme)
        saved_paths['polarity_balance'] = _render_polarity_balance(summary, summary_folder / "polarity_balance.png", theme)
        saved_paths['pixel_coverage'] = _render_pixel_coverage(summary, summary_folder / "pixel_coverage.png", theme)
        saved_paths['cumulative_activity'] = _render_cumulative_activity(summary, summary_folder / "cumulative_activity.png", theme)
        saved_paths['centroid_drift'] = _render_centroid_drift(summary, summary_folder / "centroid_drift.png", theme)
        saved_paths['statistics'] = _render_statistics_panel(summary, summary_folder / "statistics.png", theme)
    
    # Create composite
    fig = plt.figure(figsize=(16, 10), facecolor=theme.fig_facecolor)
    
    title = f'Batch Summary: {summary.num_frames} frames, {summary.total_events:,} total events'
    fig.suptitle(title, fontsize=14, color=theme.text_color, fontweight='bold', y=0.98)
    
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.2],
                  hspace=0.3, wspace=0.25,
                  left=0.06, right=0.94, top=0.92, bottom=0.06)
    
    # Row 1
    ax1 = fig.add_subplot(gs[0, 0])
    _draw_event_count(ax1, summary, theme)
    
    ax2 = fig.add_subplot(gs[0, 1])
    _draw_polarity_balance(ax2, summary, theme)
    
    ax3 = fig.add_subplot(gs[0, 2])
    _draw_pixel_coverage(ax3, summary, theme)
    
    # Row 2
    ax4 = fig.add_subplot(gs[1, 0])
    _draw_cumulative_activity(ax4, summary, theme)
    
    ax5 = fig.add_subplot(gs[1, 1])
    _draw_centroid_drift(ax5, summary, theme)
    
    ax6 = fig.add_subplot(gs[1, 2])
    _draw_statistics_panel(ax6, summary, theme)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    
    saved_paths['composite'] = output_path
    return saved_paths


def _render_event_count(summary: BatchSummary, path: Path, theme: ThemeConfig) -> Path:
    """Render standalone event count plot."""
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=theme.fig_facecolor)
    _draw_event_count(ax, summary, theme)
    fig.suptitle('Event Count Over Time', fontsize=12, color=theme.text_color, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=theme.dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _render_polarity_balance(summary: BatchSummary, path: Path, theme: ThemeConfig) -> Path:
    """Render standalone polarity balance plot."""
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=theme.fig_facecolor)
    _draw_polarity_balance(ax, summary, theme)
    fig.suptitle('Polarity Balance Over Time', fontsize=12, color=theme.text_color, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=theme.dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _render_pixel_coverage(summary: BatchSummary, path: Path, theme: ThemeConfig) -> Path:
    """Render standalone pixel coverage plot."""
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=theme.fig_facecolor)
    _draw_pixel_coverage(ax, summary, theme)
    fig.suptitle('Pixel Coverage Over Time', fontsize=12, color=theme.text_color, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=theme.dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _render_cumulative_activity(summary: BatchSummary, path: Path, theme: ThemeConfig) -> Path:
    """Render standalone cumulative activity heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=theme.fig_facecolor)
    _draw_cumulative_activity(ax, summary, theme, standalone=True)
    fig.suptitle('Cumulative Activity Heatmap', fontsize=12, color=theme.text_color, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=theme.dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _render_centroid_drift(summary: BatchSummary, path: Path, theme: ThemeConfig) -> Path:
    """Render standalone centroid drift plot."""
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=theme.fig_facecolor)
    _draw_centroid_drift(ax, summary, theme)
    fig.suptitle(f'Centroid Drift (σ={summary.centroid_drift_std:.1f}px)', 
                fontsize=12, color=theme.text_color, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=theme.dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _render_statistics_panel(summary: BatchSummary, path: Path, theme: ThemeConfig) -> Path:
    """Render standalone statistics panel and save JSON."""
    import json
    
    fig, ax = plt.subplots(figsize=(6, 8), facecolor=theme.fig_facecolor)
    _draw_statistics_panel(ax, summary, theme)
    plt.tight_layout()
    plt.savefig(path, dpi=theme.dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    
    # Save JSON alongside image
    json_path = path.with_suffix('.json')
    total_anomalies = summary.empty_frames + summary.event_spike_frames + summary.polarity_imbalanced_frames
    
    stats_data = {
        "resolution": [summary.width, summary.height],
        "num_frames": summary.num_frames,
        "total_events": summary.total_events,
        "events_per_frame": {
            "mean": round(summary.events_mean, 1),
            "std": round(summary.events_std, 1),
            "min": summary.events_min,
            "max": summary.events_max,
        },
        "polarity_ratio": {
            "mean": round(summary.polarity_ratio_mean, 4),
            "std": round(summary.polarity_ratio_std, 4),
        },
        "coverage_percent": {
            "mean": round(summary.coverage_mean, 2),
            "std": round(summary.coverage_std, 2),
        },
        "anomalies": {
            "total": total_anomalies,
            "empty_frames": summary.empty_frames,
            "event_spikes": summary.event_spike_frames,
            "polarity_imbalanced": summary.polarity_imbalanced_frames,
        },
    }
    
    with open(json_path, 'w') as f:
        json.dump(stats_data, f, indent=2)
    
    return path


def _draw_event_count(ax, summary: BatchSummary, theme: ThemeConfig):
    """Draw event count time series on given axes."""
    ax.set_facecolor(theme.ax_facecolor)
    
    frames = [f.frame_number for f in summary.frames]
    events = [f.num_events for f in summary.frames]
    
    ax.plot(frames, events, color='#4488cc', linewidth=1, alpha=0.8)
    ax.fill_between(frames, events, alpha=0.3, color='#4488cc')
    
    # Mark anomalies
    spike_frames = [f.frame_number for f in summary.frames if f.is_event_spike]
    empty_frames = [f.frame_number for f in summary.frames if f.is_empty]
    
    if spike_frames:
        spike_events = [f.num_events for f in summary.frames if f.is_event_spike]
        ax.scatter(spike_frames, spike_events, color='#ff6666', s=25, zorder=5, 
                   marker='^', label='Spike')
    if empty_frames:
        empty_events = [f.num_events for f in summary.frames if f.is_empty]
        ax.scatter(empty_frames, empty_events, color='#ffaa44', s=25, zorder=5,
                   marker='v', label='Empty')
    
    # Mean ± std band
    ax.axhline(summary.events_mean, color='#44cc88', linestyle='--', linewidth=1.5, 
               alpha=0.8, label=f'Mean: {summary.events_mean:,.0f}')
    ax.axhspan(max(0, summary.events_mean - summary.events_std), 
                summary.events_mean + summary.events_std,
                alpha=0.15, color='#44cc88')
    
    ax.set_xlabel('Frame', color=theme.label_color)
    ax.set_ylabel('Events', color=theme.label_color)
    ax.set_title('Event Count', color=theme.text_color, fontsize=11)
    ax.tick_params(colors=theme.label_color)
    ax.legend(loc='upper right', fontsize=8, facecolor=theme.ax_facecolor,
               edgecolor=theme.label_color, labelcolor=theme.text_color)
    _style_axes(ax, theme)


def _draw_polarity_balance(ax, summary: BatchSummary, theme: ThemeConfig):
    """Draw polarity balance time series on given axes."""
    ax.set_facecolor(theme.ax_facecolor)
    
    frames = [f.frame_number for f in summary.frames]
    pol_ratios = [f.positive_ratio for f in summary.frames]
    
    ax.plot(frames, pol_ratios, color='#cc88cc', linewidth=1, alpha=0.8)
    ax.fill_between(frames, pol_ratios, 0.5, alpha=0.3, color='#cc88cc')
    
    # Reference lines for healthy range
    ax.axhline(0.5, color=theme.label_color, linestyle='--', linewidth=1, alpha=0.5)
    ax.axhspan(0.30, 0.70, alpha=0.08, color='#44cc88')
    
    # Mark polarity anomalies
    pol_frames = [f.frame_number for f in summary.frames if f.is_polarity_imbalanced]
    if pol_frames:
        pol_vals = [f.positive_ratio for f in summary.frames if f.is_polarity_imbalanced]
        ax.scatter(pol_frames, pol_vals, color='#ff6666', s=25, zorder=5, marker='o')
    
    ax.set_xlabel('Frame', color=theme.label_color)
    ax.set_ylabel('Positive Ratio', color=theme.label_color)
    ax.set_title('Polarity Balance', color=theme.text_color, fontsize=11)
    ax.set_ylim(0, 1)
    ax.tick_params(colors=theme.label_color)
    _style_axes(ax, theme)


def _draw_pixel_coverage(ax, summary: BatchSummary, theme: ThemeConfig):
    """Draw pixel coverage time series on given axes."""
    ax.set_facecolor(theme.ax_facecolor)
    
    frames = [f.frame_number for f in summary.frames]
    coverages = [f.coverage_percent for f in summary.frames]
    
    ax.plot(frames, coverages, color='#88cccc', linewidth=1, alpha=0.8)
    ax.fill_between(frames, coverages, alpha=0.3, color='#88cccc')
    
    ax.axhline(summary.coverage_mean, color='#44cc88', linestyle='--', linewidth=1.5, alpha=0.8)
    
    ax.set_xlabel('Frame', color=theme.label_color)
    ax.set_ylabel('Coverage (%)', color=theme.label_color)
    ax.set_title('Pixel Coverage', color=theme.text_color, fontsize=11)
    ax.tick_params(colors=theme.label_color)
    _style_axes(ax, theme)


def _draw_cumulative_activity(ax, summary: BatchSummary, theme: ThemeConfig, standalone: bool = False):
    """Draw cumulative activity heatmap on given axes."""
    ax.set_facecolor(theme.ax_facecolor)
    
    if summary.cumulative_density is not None and summary.cumulative_density.max() > 0:
        density = summary.cumulative_density.astype(np.float32)
        density_log = np.log1p(density)
        im = ax.imshow(density_log, cmap='hot')
        cbar = plt.colorbar(im, ax=ax, shrink=0.8 if not standalone else 0.9, pad=0.02)
        cbar.set_label('log(1 + events)', color=theme.label_color)
        cbar.ax.yaxis.set_tick_params(color=theme.label_color)
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=theme.label_color)
    else:
        ax.text(0.5, 0.5, 'No events', ha='center', va='center', 
                color=theme.label_color, fontsize=12, transform=ax.transAxes)
    
    ax.set_title('Cumulative Activity', color=theme.text_color, fontsize=11)
    ax.axis('off')


def _draw_centroid_drift(ax, summary: BatchSummary, theme: ThemeConfig):
    """Draw centroid drift scatter plot on given axes."""
    ax.set_facecolor(theme.ax_facecolor)
    
    centroids_x = [f.centroid_x for f in summary.frames if f.num_events > 0]
    centroids_y = [f.centroid_y for f in summary.frames if f.num_events > 0]
    
    if centroids_x:
        n_pts = len(centroids_x)
        colors_scatter = plt.cm.viridis(np.linspace(0, 1, n_pts))
        ax.scatter(centroids_x, centroids_y, c=colors_scatter, s=15, alpha=0.7)
        
        ax.scatter([summary.centroid_x_mean], [summary.centroid_y_mean], 
                   color='#ff4444', s=100, marker='+', linewidths=2, zorder=10)
        
        ax.plot(centroids_x, centroids_y, color='white', alpha=0.3, linewidth=0.5)
        
        ax.set_xlim(0, summary.width)
        ax.set_ylim(summary.height, 0)
        ax.set_xlabel('X', color=theme.label_color)
        ax.set_ylabel('Y', color=theme.label_color)
    else:
        ax.text(0.5, 0.5, 'No events', ha='center', va='center',
                color=theme.label_color, fontsize=12, transform=ax.transAxes)
    
    ax.set_title(f'Centroid Drift (σ={summary.centroid_drift_std:.1f}px)', 
                 color=theme.text_color, fontsize=11)
    ax.tick_params(colors=theme.label_color)
    _style_axes(ax, theme)


def _draw_statistics_panel(ax, summary: BatchSummary, theme: ThemeConfig):
    """Draw statistics text panel on given axes."""
    ax.set_facecolor(theme.panel_facecolor)
    ax.axis('off')
    
    total_anomalies = summary.empty_frames + summary.event_spike_frames + summary.polarity_imbalanced_frames
    
    stats_text = f"""AGGREGATE STATISTICS
{'─' * 32}

Resolution:     {summary.width} × {summary.height}
Frames:         {summary.num_frames:>10}
Total Events:   {summary.total_events:>10,}

EVENTS PER FRAME
  Mean:         {summary.events_mean:>10,.0f}
  Std:          {summary.events_std:>10,.0f}
  Range:        {summary.events_min:,} – {summary.events_max:,}

POLARITY (positive ratio)
  Mean:         {summary.polarity_ratio_mean:>10.1%}
  Std:          {summary.polarity_ratio_std:>10.4f}

COVERAGE
  Mean:         {summary.coverage_mean:>10.2f}%
  Std:          {summary.coverage_std:>10.2f}%

{'─' * 32}
ANOMALIES ({total_anomalies} total)

  Empty frames:        {summary.empty_frames:>5}
  Event spikes:        {summary.event_spike_frames:>5}
  Polarity imbalance:  {summary.polarity_imbalanced_frames:>5}
"""
    
    ax.text(0.05, 0.98, stats_text, transform=ax.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             color=theme.text_color, linespacing=1.2)


def _style_axes(ax, theme):
    """Apply consistent styling to axes."""
    ax.spines['bottom'].set_color(theme.label_color)
    ax.spines['left'].set_color(theme.label_color)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.2, color=theme.label_color)
