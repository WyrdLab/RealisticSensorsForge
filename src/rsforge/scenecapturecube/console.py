"""Console display for scenecapturecube analysis."""
import numpy as np

from .core import FACE_NAMES, FACE_LABELS


def print_config(config: dict):
    """Print the cube configuration.

    The ``face_resolution`` and the number of ``faces``, when present; then a
    blank line.

    Parameters
    ----------
    config : dict
        The parsed ``sensor_config.json``.
    """
    res = config.get("face_resolution")
    if res:
        print(f"Face resolution: {res}x{res}")
    n_faces = len(config.get("faces", []))
    if n_faces:
        print(f"Faces: {n_faces}")
    print()


def print_stats_table(all_stats: list):
    """Print the per-face brightness / sharpness and seam summary.

    Per face, the mean over frames of brightness (luma, 0-255) and sharpness
    (Laplacian variance); the mean and worst seam difference (each seam
    averaged over frames); and the first frame's face size.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.scenecapturecube.core.FrameStats`, at least one.
    """
    # Per-face brightness
    print(f"{'Face':<20} {'Brightness':>14} {'Sharpness':>14}")
    print("-" * 50)
    for fname in FACE_NAMES:
        brights = [s.face_brightness[fname] for s in all_stats]
        sharps = [s.face_sharpness[fname] for s in all_stats]
        label = FACE_LABELS.get(fname, fname)
        print(f"{label:<20} {np.mean(brights):>14.1f} "
              f"{np.mean(sharps):>14.1f}")

    # Seam quality
    if all_stats[0].seam_diffs:
        print()
        seam_keys = list(all_stats[0].seam_diffs.keys())
        all_seam_means = []
        for key in seam_keys:
            vals = [s.seam_diffs[key] for s in all_stats]
            all_seam_means.append(np.mean(vals))

        mean_seam = np.mean(all_seam_means)
        max_seam = max(all_seam_means)
        max_key = seam_keys[all_seam_means.index(max_seam)]
        print(f"Mean seam difference: {mean_seam:.1f}")
        print(f"Worst seam:          {max_seam:.1f} ({max_key})")

    print(f"Face size:           {all_stats[0].face_size}x{all_stats[0].face_size}")


def print_pipeline_summary(n_frames: int, elapsed: float, out_dir: str):
    """Print the pipeline completion summary.

    Parameters
    ----------
    n_frames : int
        Frames analysed.
    elapsed : float
        Wall time, in seconds.
    out_dir : str
        The output directory; its files are counted.
    """
    import os
    fps = n_frames / max(elapsed, 0.001)
    file_count = sum(len(files) for _, _, files in os.walk(out_dir))
    print(f"\n{'='*60}")
    print("  SCENECAPTURECUBE ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"  Frames:        {n_frames}")
    print(f"  Speed:         {fps:.1f} fps")
    print(f"\n  Output:        {out_dir}")
    print(f"  Files:         {file_count}")
    print(f"  Time:          {elapsed:.1f}s")
    print(f"{'='*60}")
