"""Matplotlib visualizations for depth analysis."""
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

from rsforge.common.plotting import gap_style


def _series(all_stats: list, field: str):
    """One FrameStats depth field over every frame, NaN where a frame is empty.

    An empty frame's depths are None (see
    :class:`~rsforge.depth.core.FrameStats`); NaN makes it a gap in a line or
    band while the frame keeps its place on the x axis.
    """
    return np.array([np.nan if getattr(s, field) is None
                     else getattr(s, field) for s in all_stats], dtype=float)


def render_sequence_plots(all_stats: list, sequence_dir: Path, dpi: int):
    """Generate depth-specific time-series and aggregate plots.

    Writes ``depth_range.png``, ``coverage.png`` and ``depth_std.png`` (only
    with more than one frame; an empty frame is a gap in the depth plots, a
    0 in coverage) and ``histogram_mean_depth.png`` (unless every frame is
    empty). Does nothing without matplotlib.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.depth.core.FrameStats`, at least one, in frame order;
        empty frames included.
    sequence_dir : Path
        The existing directory the plots go to.
    dpi : int
        Plot resolution.

    Returns
    -------
    None
        Nothing; the plots are files.
    """
    if not HAS_MATPLOTLIB:
        return

    frame_nums = [s.frame_number for s in all_stats]
    means = _series(all_stats, "mean_depth")
    mins = _series(all_stats, "min_depth")
    maxs = _series(all_stats, "max_depth")
    medians = _series(all_stats, "median_depth")
    covs = [s.coverage * 100 for s in all_stats]

    # --- Depth range over time ---
    if len(all_stats) > 1:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.fill_between(frame_nums, mins, maxs,
                        alpha=0.15, color="#4c72b0", label="Min-Max range")
        ax.plot(frame_nums, means, color="#4c72b0", lw=1.5, label="Mean",
                **gap_style(means))
        ax.plot(frame_nums, medians, color="#dd8452", lw=1, ls="--",
                label="Median", **gap_style(medians))
        ax.set_xlabel("Frame")
        ax.set_ylabel("Depth (cm)")
        ax.set_title("Depth Range Over Time")
        ax.legend()
        fig.tight_layout()
        fig.savefig(sequence_dir / "depth_range.png", dpi=dpi)
        plt.close(fig)

    # --- Depth histogram (aggregated) ---
    all_means = means[~np.isnan(means)]
    if len(all_means):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(all_means, bins=min(50, len(all_means)),
                color="#c44e52", alpha=0.8, edgecolor="none")
        ax.set_xlabel("Mean Depth (cm)")
        ax.set_ylabel("Frame Count")
        ax.set_title("Distribution of Per-Frame Mean Depth")
        fig.tight_layout()
        fig.savefig(sequence_dir / "histogram_mean_depth.png", dpi=dpi)
        plt.close(fig)

    # --- Coverage over time ---
    if len(all_stats) > 1:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(frame_nums, covs, color="#55a868", lw=1.5)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Valid Depth Coverage (%)")
        ax.set_title("Depth Coverage Over Time")
        ax.set_ylim(0, 105)
        fig.tight_layout()
        fig.savefig(sequence_dir / "coverage.png", dpi=dpi)
        plt.close(fig)

    # --- Std deviation over time ---
    if len(all_stats) > 1:
        stds = _series(all_stats, "std_depth")
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(frame_nums, stds, color="#8172b2", lw=1.5, **gap_style(stds))
        ax.set_xlabel("Frame")
        ax.set_ylabel("Std Deviation (cm)")
        ax.set_title("Depth Variance Over Time")
        fig.tight_layout()
        fig.savefig(sequence_dir / "depth_std.png", dpi=dpi)
        plt.close(fig)


def render_summary_composite(all_stats: list, output_path: Path, dpi: int):
    """Write the single ``_summary.png`` overview.

    Three panels: the per-frame depth range and mean (cm, an empty frame a
    gap), the histogram of per-frame mean depth (a note instead when every
    frame is empty), and coverage by frame. Does nothing without matplotlib.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.depth.core.FrameStats`, in frame order; empty frames
        included.
    output_path : Path
        The PNG to write.
    dpi : int
        Plot resolution.

    Returns
    -------
    None
        Nothing; the overview is a file.
    """
    if not HAS_MATPLOTLIB:
        return

    frame_nums = [s.frame_number for s in all_stats]
    means = _series(all_stats, "mean_depth")
    mins = _series(all_stats, "min_depth")
    maxs = _series(all_stats, "max_depth")
    covs = [s.coverage * 100 for s in all_stats]
    measured_means = means[~np.isnan(means)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Depth Analysis Summary", fontsize=14, fontweight="bold")

    # Left: range over time
    axes[0].fill_between(frame_nums, mins, maxs,
                         alpha=0.15, color="#4c72b0")
    axes[0].plot(frame_nums, means, color="#4c72b0", lw=1,
                 **gap_style(means))
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel("Depth (cm)")
    axes[0].set_title("Depth Range")

    # Center: histogram
    if len(measured_means):
        axes[1].hist(measured_means, bins=min(50, len(measured_means)),
                     color="#c44e52", alpha=0.8, edgecolor="none")
    else:
        axes[1].text(0.5, 0.5, "Every frame has no valid pixel (all sky)",
                     ha="center", va="center", transform=axes[1].transAxes)
    axes[1].set_xlabel("Mean Depth (cm)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Distribution")

    # Right: coverage
    axes[2].plot(frame_nums, covs, color="#55a868", lw=1)
    axes[2].set_xlabel("Frame")
    axes[2].set_ylabel("Coverage (%)")
    axes[2].set_title("Valid Pixel Coverage")
    axes[2].set_ylim(0, 105)

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
