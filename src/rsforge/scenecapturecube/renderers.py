"""Matplotlib visualizations for scenecapturecube analysis."""
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

from .core import FACE_NAMES, FACE_LABELS

_FACE_COLORS = {
    "PosX": "#4c72b0", "NegX": "#dd8452",
    "PosY": "#55a868", "NegY": "#c44e52",
    "PosZ": "#8172b2", "NegZ": "#937860",
}


def render_sequence_plots(all_stats: list, sequence_dir: Path, dpi: int):
    """Write the cube sequence plots.

    With more than one frame: ``face_brightness.png`` (luma, 0-255),
    ``face_sharpness.png`` (Laplacian variance) and ``seam_quality.png``
    (the mean seam difference per frame). Does nothing without matplotlib or
    with one frame.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.scenecapturecube.core.FrameStats`, at least one, in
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

    # --- Per-face brightness over time ---
    if len(all_stats) > 1:
        fig, ax = plt.subplots(figsize=(12, 5))
        for fname in FACE_NAMES:
            brights = [s.face_brightness[fname] for s in all_stats]
            ax.plot(frame_nums, brights, lw=1, alpha=0.8,
                    color=_FACE_COLORS[fname],
                    label=FACE_LABELS[fname])
        ax.set_xlabel("Frame")
        ax.set_ylabel("Mean Luminance (0-255)")
        ax.set_title("Per-Face Brightness Over Time")
        ax.set_ylim(0, 260)
        ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig(sequence_dir / "face_brightness.png", dpi=dpi)
        plt.close(fig)

    # --- Per-face sharpness over time ---
    if len(all_stats) > 1:
        fig, ax = plt.subplots(figsize=(12, 5))
        for fname in FACE_NAMES:
            sharps = [s.face_sharpness[fname] for s in all_stats]
            ax.plot(frame_nums, sharps, lw=1, alpha=0.8,
                    color=_FACE_COLORS[fname],
                    label=FACE_LABELS[fname])
        ax.set_xlabel("Frame")
        ax.set_ylabel("Laplacian Variance")
        ax.set_title("Per-Face Sharpness Over Time")
        ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig(sequence_dir / "face_sharpness.png", dpi=dpi)
        plt.close(fig)

    # --- Mean seam difference over time ---
    if len(all_stats) > 1 and all_stats[0].seam_diffs:
        seam_keys = list(all_stats[0].seam_diffs.keys())
        fig, ax = plt.subplots(figsize=(12, 4))
        mean_seams = []
        for s in all_stats:
            vals = [s.seam_diffs[k] for k in seam_keys]
            mean_seams.append(np.mean(vals))
        ax.plot(frame_nums, mean_seams, lw=1.5, color="#c44e52")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Mean Edge Difference")
        ax.set_title("Seam Quality Over Time (lower = better)")
        fig.tight_layout()
        fig.savefig(sequence_dir / "seam_quality.png", dpi=dpi)
        plt.close(fig)


def render_summary_composite(all_stats: list, output_path: Path, dpi: int):
    """Write the ``_summary.png`` overview.

    Per-face brightness and the mean seam difference over frames. Does
    nothing without matplotlib.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.scenecapturecube.core.FrameStats`, at least one, in
        frame order.
    output_path : Path
        The PNG to write.
    dpi : int
        Plot resolution.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    if not HAS_MATPLOTLIB:
        return

    frame_nums = [s.frame_number for s in all_stats]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("SceneCaptureCube Analysis Summary", fontsize=14,
                 fontweight="bold")

    # Left: per-face brightness
    for fname in FACE_NAMES:
        brights = [s.face_brightness[fname] for s in all_stats]
        axes[0].plot(frame_nums, brights, lw=1, alpha=0.7,
                     color=_FACE_COLORS[fname],
                     label=FACE_LABELS[fname])
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel("Luminance")
    axes[0].set_title("Per-Face Brightness")
    axes[0].legend(fontsize=7, ncol=2)

    # Right: seam quality
    if all_stats[0].seam_diffs:
        seam_keys = list(all_stats[0].seam_diffs.keys())
        mean_seams = [np.mean([s.seam_diffs[k] for k in seam_keys])
                      for s in all_stats]
        axes[1].plot(frame_nums, mean_seams, lw=1, color="#c44e52")
        axes[1].set_xlabel("Frame")
        axes[1].set_ylabel("Mean Edge Diff")
        axes[1].set_title("Seam Quality")

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
