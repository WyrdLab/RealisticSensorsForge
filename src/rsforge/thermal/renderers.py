"""Matplotlib plot renderers for thermal analysis."""
from pathlib import Path

import numpy as np

from rsforge.common.plotting import gap_style
from rsforge.thermal.core import ThermalConfig

# Optional matplotlib
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def _log_ticks(min_t: float, max_t: float, max_ticks: int = 8) -> np.ndarray:
    """Generate nicely spaced tick values for log-scale colorbars.

    Returns tick values in original temperature units.
    """
    import math
    rng = max_t - min_t
    if rng <= 0:
        return np.array([min_t])
    log_min = math.log10(1.0)
    log_max = math.log10(rng + 1.0)
    raw_step = (log_max - log_min) / max_ticks
    if raw_step < 0.3:
        step = 0.25
    elif raw_step < 0.7:
        step = 0.5
    else:
        step = 1.0
    log_ticks = np.arange(log_min, log_max + step * 0.5, step)
    ticks_temp = (10.0 ** log_ticks) - 1.0 + min_t
    ticks_temp = ticks_temp[(ticks_temp >= min_t) & (ticks_temp <= max_t)]
    if len(ticks_temp) == 0 or ticks_temp[0] > min_t + rng * 0.05:
        ticks_temp = np.concatenate([[min_t], ticks_temp])
    if ticks_temp[-1] < max_t - rng * 0.05:
        ticks_temp = np.concatenate([ticks_temp, [max_t]])
    return ticks_temp


def _linear_ticks(min_t: float, max_t: float, max_ticks: int = 6) -> np.ndarray:
    """Generate evenly spaced tick values for linear colorbars."""
    rng = max_t - min_t
    if rng <= 0:
        return np.array([min_t])
    # Pick a nice step from the range
    raw_step = rng / max_ticks
    # Snap to 1, 2, 5, 10, 20, 50, ... series
    import math
    mag = 10 ** math.floor(math.log10(max(raw_step, 1e-9)))
    residual = raw_step / mag
    if residual <= 1.5:
        nice = 1
    elif residual <= 3.5:
        nice = 2
    elif residual <= 7.5:
        nice = 5
    else:
        nice = 10
    step = nice * mag
    start = math.ceil(min_t / step) * step
    ticks = np.arange(start, max_t + step * 0.01, step)
    ticks = ticks[(ticks >= min_t - step * 0.01) & (ticks <= max_t + step * 0.01)]
    # Always include endpoints
    if len(ticks) == 0 or ticks[0] > min_t + rng * 0.05:
        ticks = np.concatenate([[min_t], ticks])
    if ticks[-1] < max_t - rng * 0.05:
        ticks = np.concatenate([ticks, [max_t]])
    return ticks


def render_frame_with_legend(args: tuple) -> bool:
    """Draw the temperature legend onto a colorized PNG; a worker.

    Pure OpenCV — no matplotlib needed. Draws a semi-transparent bar
    along the bottom edge with the Ironbow gradient and temperature ticks.

    Parameters
    ----------
    args : tuple
        ``(colorized_png_str, output_png_str, min_t, max_t, log_scale)``;
        temperatures in °C.

    Returns
    -------
    bool
        True when no exception was raised; False on any exception
        (including a colorized PNG that will not decode). True does NOT
        mean the legend PNG was written: ``cv2.imwrite``'s result is not
        checked (see the FIXME in the body).
    """
    import cv2
    from rsforge.common.capture_reader import read_image
    from rsforge.thermal.core import _get_ironbow_lut

    colorized_png_str, output_png_str, min_t, max_t, log_scale = args

    try:
        # Re-reading the colorized PNG this lane just wrote goes through the same
        # primitive as every other read, so it gets the page-cache evict-and-
        # retry too. A file that still will not decode raises, the except below
        # catches it, and the frame lands in the ledger as a RENDER drop naming
        # the legend PNG that is now missing -- which is what it is: the source
        # EXR read fine one pass earlier.
        img = read_image(colorized_png_str)

        h, w = img.shape[:2]
        lut = _get_ironbow_lut()  # (256, 3) BGR

        # Bar dimensions
        bar_h = max(28, h // 16)       # gradient strip height
        tick_h = max(16, h // 30)      # space for tick labels
        pad = 4                        # padding around bar
        margin_x = max(12, w // 30)    # left/right inset
        total_h = bar_h + tick_h + pad * 2
        bar_w = w - 2 * margin_x

        # Semi-transparent dark backdrop
        y_top = h - total_h
        overlay = img.copy()
        cv2.rectangle(overlay, (0, y_top), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)

        # Draw gradient strip
        bar_y = y_top + pad
        gradient = np.zeros((bar_h, bar_w, 3), dtype=np.uint8)
        for x in range(bar_w):
            idx = int(x / max(bar_w - 1, 1) * 255)
            gradient[:, x] = lut[idx]
        img[bar_y:bar_y + bar_h, margin_x:margin_x + bar_w] = gradient

        # Thin border around gradient
        cv2.rectangle(img, (margin_x - 1, bar_y - 1),
                      (margin_x + bar_w, bar_y + bar_h),
                      (180, 180, 180), 1)

        # Tick labels
        rng = max(max_t - min_t, 0.001)
        if log_scale:
            ticks = _log_ticks(min_t, max_t)
        else:
            ticks = _linear_ticks(min_t, max_t)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.3, min(0.5, w / 1600))
        thickness = 1
        tick_y = bar_y + bar_h + tick_h - 2

        # Compute x position and label for each tick
        tick_items = []
        for t_val in ticks:
            if log_scale and rng > 0:
                import math
                shifted = t_val - min_t + 1.0
                log_min = math.log10(1.0)
                log_max = math.log10(rng + 1.0)
                frac = (math.log10(max(shifted, 1e-9)) - log_min) / max(log_max - log_min, 1e-9)
            else:
                frac = (t_val - min_t) / rng
            frac = max(0.0, min(1.0, frac))
            x_pos = margin_x + int(frac * (bar_w - 1))

            if abs(t_val) < 1:
                label = f"{t_val:.1f}C"
            else:
                label = f"{t_val:.0f}C"

            (tw, _th), _ = cv2.getTextSize(label, font, font_scale, thickness)
            tick_items.append((x_pos, label, tw))

        # Filter overlapping labels (keep first, skip if too close)
        min_gap = 6
        prev_right = -999
        for x_pos, label, tw in tick_items:
            tx = max(2, min(x_pos - tw // 2, w - tw - 2))
            if tx < prev_right + min_gap:
                continue  # skip this label, too close to previous

            cv2.line(img, (x_pos, bar_y + bar_h),
                     (x_pos, bar_y + bar_h + 3), (180, 180, 180), 1)
            cv2.putText(img, label, (tx, tick_y), font, font_scale,
                        (220, 220, 220), thickness, cv2.LINE_AA)
            prev_right = tx + tw

        # FIXME: cv2.imwrite's result is ignored. A write that fails returns
        # False rather than raising (reproduced 2026-10-27: a missing output
        # folder gave True and no file), and run_pipeline counts legend drops
        # from THIS return, so the missing legend PNG is never a drop. Same
        # defect as the FIXME at scenecapturecube/core.py _render_cubemap_views.
        # Return imwrite's result.
        cv2.imwrite(output_png_str, img)
        return True
    except Exception:
        return False


def _series(all_stats: list, field: str) -> np.ndarray:
    """One FrameStats field over every frame, NaN where a frame is empty.

    An empty frame's temperatures are None (see
    :class:`~rsforge.thermal.core.FrameStats`); NaN makes it a gap in a line
    or band while the frame keeps its place on the x axis.
    """
    return np.array([np.nan if getattr(s, field) is None
                     else getattr(s, field) for s in all_stats], dtype=float)


def render_summary_plots(all_stats: list, config: ThermalConfig, sequence_dir: Path,
                         dpi: int, frames: list):
    """Write the thermal sequence plots.

    ``histogram_mean_temperature.png`` unless every frame is empty;
    ``temporal_temperature.png`` with more than one frame (an empty frame is
    a gap); then, from up to 16 frames spread evenly over ``frames`` and
    re-read, ``histogram_pixel_temperature.png`` (non-NaN pixels) and, with
    more than one readable sample, ``spatial_variance.png`` (per-pixel
    NaN-aware std, NaN shown as 0). Temperatures are °C.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.thermal.core.FrameStats`, at least one, in frame
        order; empty frames included.
    config : ThermalConfig
        The sensor configuration; its ambient temperature is marked.
    sequence_dir : Path
        The existing directory the plots go to.
    dpi : int
        Plot resolution.
    frames : list
        The raw EXR paths to sample from.

    Returns
    -------
    None
        Nothing; the plots are files. The pixel-level plots are skipped
        when no sampled EXR loads.
    """
    from rsforge.thermal.core import load_exr_temperature

    means = [s.mean_temp for s in all_stats if not s.empty]

    # 1. Histogram of per-frame mean temperatures
    if means:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(means, bins=min(50, len(means)),
                color="#c44e52", alpha=0.8, edgecolor="none")
        ax.axvline(config.ambient_temperature_c, color="blue", ls="--", lw=1,
                   label=f"Ambient ({config.ambient_temperature_c}\u00b0C)")
        ax.set_xlabel("Mean Frame Temperature (\u00b0C)")
        ax.set_ylabel("Frame Count")
        ax.set_title("Distribution of Per-Frame Mean Temperature")
        ax.legend()
        fig.tight_layout()
        fig.savefig(sequence_dir / "histogram_mean_temperature.png", dpi=dpi)
        plt.close(fig)

    # 2. Temporal min/mean/max
    if len(all_stats) > 1:
        frame_nums = [s.frame_number for s in all_stats]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.fill_between(frame_nums,
                        _series(all_stats, "min_temp"),
                        _series(all_stats, "max_temp"),
                        alpha=0.2, color="#4c72b0", label="Min-Max range")
        mean_series = _series(all_stats, "mean_temp")
        ax.plot(frame_nums, mean_series, color="#4c72b0", lw=1.5,
                label="Mean", **gap_style(mean_series))
        ax.axhline(config.ambient_temperature_c, color="gray", ls=":", lw=1,
                   label=f"Ambient ({config.ambient_temperature_c}\u00b0C)")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Temperature (\u00b0C)")
        ax.set_title("Temperature Over Time")
        ax.legend()
        fig.tight_layout()
        fig.savefig(sequence_dir / "temporal_temperature.png", dpi=dpi)
        plt.close(fig)

    # Sample up to 16 frames for pixel-level plots
    n_sample = min(16, len(frames))
    indices = np.linspace(0, len(frames) - 1, n_sample, dtype=int)
    sample_frames = [frames[i] for i in indices]
    sample_temps = [load_exr_temperature(fp) for fp in sample_frames]
    sample_temps = [t for t in sample_temps if t is not None]

    if not sample_temps:
        return

    # 3. Global pixel temperature histogram
    all_pixels = np.concatenate([t[~np.isnan(t)].ravel() for t in sample_temps])
    if len(all_pixels) > 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(all_pixels, bins=200, color="#4c72b0", alpha=0.8,
                edgecolor="none", log=True)
        ax.axvline(config.ambient_temperature_c, color="red", ls="--", lw=1,
                   label=f"Ambient ({config.ambient_temperature_c}\u00b0C)")
        ax.set_xlabel("Pixel Temperature (\u00b0C)")
        ax.set_ylabel("Pixel Count (log)")
        ax.set_title(f"Pixel Temperature Distribution ({n_sample} sampled frames)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(sequence_dir / "histogram_pixel_temperature.png", dpi=dpi)
        plt.close(fig)

    # 4. Spatial variance map (per-pixel std across sampled frames)
    if len(sample_temps) > 1:
        stack = np.stack(sample_temps, axis=0)
        with np.errstate(all='ignore'):
            pixel_std = np.nanstd(stack, axis=0)
        pixel_std = np.where(np.isnan(pixel_std), 0, pixel_std)

        fig, ax = plt.subplots(figsize=(10, 7))
        im = ax.imshow(pixel_std, cmap="inferno")
        fig.colorbar(im, ax=ax, label="Std Dev (\u00b0C)")
        ax.set_title(f"Spatial Temperature Variance ({n_sample} frames)")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(sequence_dir / "spatial_variance.png", dpi=dpi)
        plt.close(fig)


def render_summary_composite(all_stats: list, config: ThermalConfig,
                             output_path: Path, dpi: int):
    """Write the ``_summary.png`` composite.

    The per-frame mean temperature histogram (a note instead when every
    frame is empty), and with more than one frame the min / mean / max over
    time, an empty frame a gap; °C, ambient marked.

    Parameters
    ----------
    all_stats : list
        :class:`~rsforge.thermal.core.FrameStats`, at least one, in frame
        order; empty frames included.
    config : ThermalConfig
        The sensor configuration.
    output_path : Path
        The PNG to write.
    dpi : int
        Plot resolution.
    """
    means = [s.mean_temp for s in all_stats if not s.empty]
    frame_nums = [s.frame_number for s in all_stats]

    n_panels = 2 if len(all_stats) > 1 else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    # Panel 1: histogram
    ax = axes[0]
    if means:
        ax.hist(means, bins=min(50, len(means)),
                color="#c44e52", alpha=0.8, edgecolor="none")
        ax.axvline(config.ambient_temperature_c, color="blue", ls="--", lw=1,
                   label=f"Ambient ({config.ambient_temperature_c}\u00b0C)")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "Every frame is empty (all NaN, no hit)",
                ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Mean Temp (\u00b0C)")
    ax.set_ylabel("Count")
    ax.set_title("Mean Temperature Distribution")

    # Panel 2: temporal
    if n_panels > 1:
        ax = axes[1]
        ax.fill_between(frame_nums,
                        _series(all_stats, "min_temp"),
                        _series(all_stats, "max_temp"),
                        alpha=0.2, color="#4c72b0")
        mean_series = _series(all_stats, "mean_temp")
        ax.plot(frame_nums, mean_series, color="#4c72b0", lw=1.5,
                label="Mean", **gap_style(mean_series))
        ax.axhline(config.ambient_temperature_c, color="gray", ls=":", lw=1)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Temp (\u00b0C)")
        ax.set_title("Temperature Over Time")

    n_empty = len(all_stats) - len(means)
    title = f"Thermal Summary -- {len(all_stats)} frames"
    if n_empty:
        title += f" ({n_empty} empty)"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
