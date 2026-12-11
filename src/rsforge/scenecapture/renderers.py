"""Matplotlib visualizations for scenecapture analysis."""
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def render_sequence_plots(all_stats: list, sequence_dir: Path, dpi: int):
    """Generate RGB image quality time-series and aggregate plots.

    Writes ``brightness.png``, ``sharpness.png`` and ``rgb_channels.png``
    (only with more than one frame) and ``histogram_brightness.png``. Does
    nothing without matplotlib.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.scenecapture.core.FrameStats`, at least one, in
        frame order.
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
    brights = [s.mean_brightness for s in all_stats]
    sharps = [s.sharpness for s in all_stats]
    mr = [s.mean_r for s in all_stats]
    mg = [s.mean_g for s in all_stats]
    mb = [s.mean_b for s in all_stats]

    # --- Brightness over time ---
    if len(all_stats) > 1:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(frame_nums, brights, color="#4c72b0", lw=1.5)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Mean Luminance (0-255)")
        ax.set_title("Brightness Over Time")
        ax.set_ylim(0, 260)
        fig.tight_layout()
        fig.savefig(sequence_dir / "brightness.png", dpi=dpi)
        plt.close(fig)

    # --- Sharpness over time ---
    if len(all_stats) > 1:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(frame_nums, sharps, color="#c44e52", lw=1.5)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Laplacian Variance")
        ax.set_title("Sharpness Over Time")
        fig.tight_layout()
        fig.savefig(sequence_dir / "sharpness.png", dpi=dpi)
        plt.close(fig)

    # --- Per-channel means over time ---
    if len(all_stats) > 1:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(frame_nums, mr, color="red", lw=1, alpha=0.8, label="R")
        ax.plot(frame_nums, mg, color="green", lw=1, alpha=0.8, label="G")
        ax.plot(frame_nums, mb, color="blue", lw=1, alpha=0.8, label="B")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Mean Channel Value (0-255)")
        ax.set_title("RGB Channel Means Over Time")
        ax.set_ylim(0, 260)
        ax.legend()
        fig.tight_layout()
        fig.savefig(sequence_dir / "rgb_channels.png", dpi=dpi)
        plt.close(fig)

    # --- Brightness histogram ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(brights, bins=min(50, len(brights)),
            color="#4c72b0", alpha=0.8, edgecolor="none")
    ax.set_xlabel("Mean Luminance")
    ax.set_ylabel("Frame Count")
    ax.set_title("Distribution of Per-Frame Brightness")
    fig.tight_layout()
    fig.savefig(sequence_dir / "histogram_brightness.png", dpi=dpi)
    plt.close(fig)


def render_summary_composite(all_stats: list, output_path: Path, dpi: int):
    """Write the single ``_summary.png`` overview: brightness and sharpness by frame.

    Does nothing without matplotlib.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.scenecapture.core.FrameStats`, in frame order.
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
    brights = [s.mean_brightness for s in all_stats]
    sharps = [s.sharpness for s in all_stats]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("SceneCapture Analysis Summary", fontsize=14,
                 fontweight="bold")

    axes[0].plot(frame_nums, brights, color="#4c72b0", lw=1)
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel("Mean Luminance")
    axes[0].set_title("Brightness")
    axes[0].set_ylim(0, 260)

    axes[1].plot(frame_nums, sharps, color="#c44e52", lw=1)
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Laplacian Variance")
    axes[1].set_title("Sharpness")

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
