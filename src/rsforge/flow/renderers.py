# flow/renderers.py
"""Plot renderers for optical flow analysis."""
import colorsys
import numpy as np
from pathlib import Path


def _theme(dark: bool = True):
    if dark:
        return dict(fig_fc='#1a1a1a', ax_fc='#1a1a1a', text='white',
                    label='gray', grid_alpha=0.2, panel_fc='#252525')
    return dict(fig_fc='#ffffff', ax_fc='#ffffff', text='black',
                label='#333333', grid_alpha=0.3, panel_fc='#f5f5f5')


def _style(ax, t):
    ax.spines['bottom'].set_color(t['label'])
    ax.spines['left'].set_color(t['label'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=t['grid_alpha'], color=t['label'])


def _x_axis(stats: list, timestamps: dict):
    """Resolve x-axis values and label from frame stats."""
    has_ts = len(timestamps) == len(stats)
    if has_ts:
        return [timestamps.get(s["frame"], s["frame"]) for s in stats], 'Time (s)'
    return [s["frame"] for s in stats], 'Frame'


# ═══════════════════════════════════════════════════════════════════════════
# Sequence plots
# ═══════════════════════════════════════════════════════════════════════════

def render_magnitude_timeseries(data: dict, output_path: Path,
                                dark: bool = True, dpi: int = 150):
    """Plot the per-frame mean, P95 and max flow magnitude (px).

    Against time (s) when every frame has a timestamp, else frame number.
    Writes nothing when there are no frame statistics.

    Parameters
    ----------
    data : dict
        The sequence result of :func:`~rsforge.flow.core.collect_sequence_data`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt

    stats = data["frame_stats"]
    if not stats:
        return
    t = _theme(dark)
    x_vals, x_label = _x_axis(stats, data["timestamps"])

    mean_m = [s["mean_magnitude"] for s in stats]
    p95_m = [s["p95_magnitude"] for s in stats]
    max_m = [s["max_magnitude"] for s in stats]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=t['fig_fc'])
    ax.set_facecolor(t['ax_fc'])
    ax.fill_between(x_vals, mean_m, alpha=0.3, color='#4488cc', label='Mean')
    ax.plot(x_vals, mean_m, color='#4488cc', linewidth=1.5)
    ax.plot(x_vals, p95_m, color='#ff8844', linewidth=1, label='P95')
    ax.plot(x_vals, max_m, color='#ff4444', linewidth=0.8, alpha=0.7, label='Max')
    ax.set_xlabel(x_label, color=t['label'])
    ax.set_ylabel('Magnitude (px)', color=t['label'])
    ax.set_title('Flow Magnitude Over Time', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    ax.legend(fontsize=8, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
    _style(ax, t)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def render_direction_timeseries(data: dict, output_path: Path,
                                dark: bool = True, dpi: int = 150):
    """Plot the per-frame mean dx and mean dy (px, signed).

    Against time (s) when every frame has a timestamp, else frame number.
    Writes nothing when there are no frame statistics.

    Parameters
    ----------
    data : dict
        The sequence result of :func:`~rsforge.flow.core.collect_sequence_data`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt

    stats = data["frame_stats"]
    if not stats:
        return
    t = _theme(dark)
    x_vals, x_label = _x_axis(stats, data["timestamps"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), facecolor=t['fig_fc'],
                                    sharex=True)
    for ax, key, label, color in [
        (ax1, "mean_dx", 'Mean dx (px)', '#44cc88'),
        (ax2, "mean_dy", 'Mean dy (px)', '#cc8844'),
    ]:
        vals = [s[key] for s in stats]
        ax.set_facecolor(t['ax_fc'])
        ax.fill_between(x_vals, vals, alpha=0.3, color=color)
        ax.plot(x_vals, vals, color=color, linewidth=1.2)
        ax.axhline(0, color=t['label'], linewidth=0.5, alpha=0.5)
        ax.set_ylabel(label, color=t['label'])
        ax.tick_params(colors=t['label'])
        _style(ax, t)
    ax1.set_title('Mean Flow Direction Over Time', color=t['text'], fontsize=11)
    ax2.set_xlabel(x_label, color=t['label'])
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def render_temporal_consistency(data: dict, output_path: Path,
                                dark: bool = True, dpi: int = 150):
    """Plot the frame-to-frame change in mean magnitude (px).

    Reveals jitter, cuts and sudden motion; changes above mean + 2 std are
    marked (the first 20). Writes nothing with fewer than two changes.

    Parameters
    ----------
    data : dict
        The sequence result of :func:`~rsforge.flow.core.collect_sequence_data`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt

    diffs = data.get("temporal_diffs", [])
    if len(diffs) < 2:
        return
    t = _theme(dark)
    timestamps = data["timestamps"]
    has_ts = len(timestamps) >= len(data["frame_stats"])

    frames = [d["frame"] for d in diffs]
    changes = [d["magnitude_change"] for d in diffs]
    x_vals = [timestamps.get(f, f) for f in frames] if has_ts else frames
    x_label = 'Time (s)' if has_ts else 'Frame'

    fig, ax = plt.subplots(figsize=(10, 4), facecolor=t['fig_fc'])
    ax.set_facecolor(t['ax_fc'])
    ax.plot(x_vals, changes, color='#cc6688', linewidth=1)
    ax.fill_between(x_vals, changes, alpha=0.25, color='#cc6688')

    # Highlight spikes > 2σ
    arr = np.array(changes)
    threshold = np.mean(arr) + 2 * np.std(arr)
    if threshold > 0:
        spikes = [(x, c) for x, c in zip(x_vals, changes) if c > threshold]
        if spikes:
            ax.axhline(threshold, color='#ff6666', linewidth=0.8, linestyle='--', alpha=0.6)
            for x, c in spikes[:20]:
                ax.plot(x, c, 'v', color='#ff6666', markersize=4)

    ax.set_xlabel(x_label, color=t['label'])
    ax.set_ylabel('Δ Mean Magnitude (px)', color=t['label'])
    ax.set_title('Temporal Consistency (frame-to-frame change)', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    _style(ax, t)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def render_magnitude_histogram(sensor_dir: str, sample_frames: list[int],
                               flow_dir: str, output_path: Path,
                               dark: bool = True, dpi: int = 150):
    """Plot the histogram of flow magnitudes over sampled frames (px, log).

    Each frame contributes at most 100,000 pixels, a random (unseeded)
    subsample, so the plot can differ run to run. Magnitudes above 0.01 px
    are binned; the share below it is annotated. Frames that do not load are
    skipped; writes nothing when none loads.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    sample_frames : list[int]
        The frames to read.
    flow_dir : str
        The flow subfolder of ``sensor_dir``.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt
    from rsforge.flow.core import load_flow, detect_flow_format

    fmt = detect_flow_format(sensor_dir, flow_dir)
    all_mags = []
    for frame in sample_frames:
        flow = load_flow(sensor_dir, frame, flow_dir, fmt)
        if flow is not None:
            mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2).ravel()
            if len(mag) > 100000:
                mag = np.random.choice(mag, 100000, replace=False)
            all_mags.append(mag)
    if not all_mags:
        return

    t = _theme(dark)
    mags = np.concatenate(all_mags)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=t['fig_fc'])
    ax.set_facecolor(t['ax_fc'])

    # 0.01 px "numerically zero" threshold: separates true zero/quantization
    # noise from real sub-pixel motion for the log-scale binning. Deliberately
    # tighter than compute_flow_stats' 0.1 px "effectively static" threshold
    # (flow#7) — the histogram asks "is this value numerically nonzero?", not
    # "is this pixel perceptibly moving?". Both intentional; do not unify.
    nonzero = mags[mags > 0.01]
    if len(nonzero) > 0:
        bins = np.logspace(np.log10(0.01), np.log10(max(nonzero.max(), 1.0)), 80)
        ax.hist(nonzero, bins=bins, color='#4488cc', edgecolor='none', alpha=0.8)
        ax.set_xscale('log')

    zero_pct = 100.0 * np.sum(mags < 0.01) / len(mags)
    ax.annotate(f'Near-zero (<0.01 px): {zero_pct:.1f}%', xy=(0.98, 0.95),
                xycoords='axes fraction', ha='right', va='top',
                fontsize=9, color=t['label'])
    ax.set_xlabel('Magnitude (px, log scale)', color=t['label'])
    ax.set_ylabel('Count', color=t['label'])
    ax.set_title(f'Flow Magnitude Distribution ({len(sample_frames)} frames sampled)',
                 color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    _style(ax, t)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def render_direction_rose(sensor_dir: str, sample_frames: list[int],
                          flow_dir: str, output_path: Path,
                          dark: bool = True, dpi: int = 150):
    """Plot the polar histogram of flow directions, weighted by magnitude.

    Only pixels moving more than 0.5 px count; each frame contributes at most
    200,000 of them, a random (unseeded) subsample. 36 bins, normalised to
    the largest. Direction is image-space: +dy is down. Frames that do not
    load are skipped; writes nothing when no pixel qualifies.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    sample_frames : list[int]
        The frames to read.
    flow_dir : str
        The flow subfolder of ``sensor_dir``.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt
    from rsforge.flow.core import load_flow, detect_flow_format

    fmt = detect_flow_format(sensor_dir, flow_dir)
    all_angles, all_mags = [], []

    for frame in sample_frames:
        flow = load_flow(sensor_dir, frame, flow_dir, fmt)
        if flow is None:
            continue
        dx, dy = flow[:, :, 0].ravel(), flow[:, :, 1].ravel()
        mag = np.sqrt(dx ** 2 + dy ** 2)
        mask = mag > 0.5
        if np.sum(mask) > 0:
            angles = np.arctan2(dy[mask], dx[mask])
            mags_f = mag[mask]
            if len(angles) > 200000:
                idx = np.random.choice(len(angles), 200000, replace=False)
                angles, mags_f = angles[idx], mags_f[idx]
            all_angles.append(angles)
            all_mags.append(mags_f)

    if not all_angles:
        return

    t = _theme(dark)
    angles = np.concatenate(all_angles)
    mags = np.concatenate(all_mags)

    n_bins = 36
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    hist, _ = np.histogram(angles, bins=bin_edges, weights=mags)
    hist /= max(hist.max(), 1e-9)

    fig = plt.figure(figsize=(6, 6), facecolor=t['fig_fc'])
    ax = fig.add_subplot(111, projection='polar')
    ax.set_facecolor(t['ax_fc'])

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    width = 2 * np.pi / n_bins
    bars = ax.bar(centers, hist, width=width, bottom=0, alpha=0.8)
    for bar, angle in zip(bars, centers):
        hue = (angle + np.pi) / (2 * np.pi)
        r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        bar.set_facecolor((r, g, b))
        bar.set_edgecolor('none')

    ax.set_title('Flow Direction (weighted by magnitude)',
                 color=t['text'], fontsize=11, pad=20)
    ax.tick_params(colors=t['label'])
    ax.set_yticklabels([])
    ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    ax.set_xticklabels(['Right', 'Down', 'Left', 'Up'], color=t['label'], fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# Per-frame rendering
# ═══════════════════════════════════════════════════════════════════════════

def render_frame_colorized(sensor_dir: str, frame: int, flow_dir: str,
                           fmt: str | None, output_path: str | Path):
    """Write one frame's flow as an HSV colour-wheel PNG. Headless-safe.

    Writes a raw cv2 PNG, so it takes no theme/dpi (flow#3) — unlike the
    matplotlib sequence renderers. Hue is the direction, saturation the
    magnitude relative to the frame's 99th percentile, value full.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    frame : int
        The frame number.
    flow_dir : str
        The flow subfolder.
    fmt : str | None
        As for :func:`~rsforge.flow.core.load_flow`.
    output_path : str | Path
        The PNG to write.

    Returns
    -------
    None
        Nothing; writes nothing when the flow does not load.
    """
    import cv2
    from rsforge.flow.core import load_flow

    flow = load_flow(sensor_dir, frame, flow_dir, fmt)
    if flow is None:
        return

    dx, dy = flow[:, :, 0], flow[:, :, 1]
    mag = np.sqrt(dx ** 2 + dy ** 2)
    angle = np.arctan2(dy, dx)
    h, w = flow.shape[:2]

    max_mag = max(np.percentile(mag, 99), 0.001)
    hue = (angle + np.pi) / (2 * np.pi)
    sat = np.clip(mag / max_mag, 0, 1)

    # OpenCV HSV: H=[0,179], S=[0,255], V=[0,255]
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[:, :, 0] = (hue * 179).astype(np.uint8)
    hsv[:, :, 1] = (sat * 255).astype(np.uint8)
    hsv[:, :, 2] = 255
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # FIXME: cv2.imwrite's result is ignored. A write that fails returns False
    # rather than raising (reproduced 2026-10-27: a missing output folder gave
    # render_frame_item success True and no PNG), so the missing PNG is never
    # a render drop. Same defect as the FIXME at scenecapturecube/core.py
    # _render_cubemap_views. Check the result and raise.
    cv2.imwrite(str(output_path), rgb)


# ═══════════════════════════════════════════════════════════════════════════
# Summary composite
# ═══════════════════════════════════════════════════════════════════════════

def render_summary_composite(data: dict, output_path: Path,
                             dark: bool = True, dpi: int = 150):
    """Write the 2x2 ``_summary.png`` composite.

    Magnitude, mean direction, frame-to-frame change, and a text panel of
    the headline statistics. Writes nothing when there are no frame
    statistics.

    Parameters
    ----------
    data : dict
        The sequence result of :func:`~rsforge.flow.core.collect_sequence_data`.
    output_path : Path
        The PNG to write.
    dark : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt

    stats = data["frame_stats"]
    if not stats:
        return
    t = _theme(dark)
    x_vals, x_label = _x_axis(stats, data["timestamps"])

    mean_m = [s["mean_magnitude"] for s in stats]
    p95_m = [s["p95_magnitude"] for s in stats]
    max_m = [s["max_magnitude"] for s in stats]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor=t['fig_fc'])
    fig.suptitle(f'Optical Flow Summary: {len(stats)} frames',
                 fontsize=14, color=t['text'], fontweight='bold', y=0.98)

    # [0,0] Magnitude
    ax = axes[0, 0]
    ax.set_facecolor(t['ax_fc'])
    ax.fill_between(x_vals, mean_m, alpha=0.3, color='#4488cc')
    ax.plot(x_vals, mean_m, color='#4488cc', linewidth=1.2, label='Mean')
    ax.plot(x_vals, p95_m, color='#ff8844', linewidth=0.8, label='P95')
    ax.plot(x_vals, max_m, color='#ff4444', linewidth=0.6, alpha=0.7, label='Max')
    ax.set_xlabel(x_label, color=t['label'])
    ax.set_ylabel('px', color=t['label'])
    ax.set_title('Magnitude', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    ax.legend(fontsize=7, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
    _style(ax, t)

    # [0,1] Direction
    ax = axes[0, 1]
    ax.set_facecolor(t['ax_fc'])
    ax.plot(x_vals, [s["mean_dx"] for s in stats], color='#44cc88', linewidth=1, label='dx')
    ax.plot(x_vals, [s["mean_dy"] for s in stats], color='#cc8844', linewidth=1, label='dy')
    ax.axhline(0, color=t['label'], linewidth=0.5, alpha=0.5)
    ax.set_xlabel(x_label, color=t['label'])
    ax.set_ylabel('px', color=t['label'])
    ax.set_title('Mean Direction', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    ax.legend(fontsize=7, facecolor=t['ax_fc'], edgecolor=t['label'], labelcolor=t['text'])
    _style(ax, t)

    # [1,0] Temporal consistency
    ax = axes[1, 0]
    ax.set_facecolor(t['ax_fc'])
    diffs = data.get("temporal_diffs", [])
    if diffs:
        has_ts = len(data["timestamps"]) >= len(stats)
        dx_vals = [data["timestamps"].get(d["frame"], d["frame"]) for d in diffs] if has_ts else [d["frame"] for d in diffs]
        changes = [d["magnitude_change"] for d in diffs]
        ax.plot(dx_vals, changes, color='#cc6688', linewidth=0.8)
        ax.fill_between(dx_vals, changes, alpha=0.25, color='#cc6688')
    ax.set_xlabel(x_label, color=t['label'])
    ax.set_ylabel('Δ px', color=t['label'])
    ax.set_title('Frame-to-Frame Change', color=t['text'], fontsize=11)
    ax.tick_params(colors=t['label'])
    _style(ax, t)

    # [1,1] Stats panel
    ax = axes[1, 1]
    ax.set_facecolor(t['panel_fc'])
    ax.axis('off')

    image_size = data.get("image_size")
    size_str = f"{image_size[0]} x {image_size[1]}" if image_size else "?"
    has_ts = len(data["timestamps"]) == len(stats)
    ts_str = ""
    if has_ts:
        t_vals = list(data["timestamps"].values())
        ts_str = f"\nTime range:     {min(t_vals):.3f} — {max(t_vals):.3f} s"

    zero_fracs = [s["zero_fraction"] * 100 for s in stats]
    tc_arr = [d["magnitude_change"] for d in diffs] if diffs else [0]

    stats_text = (
        f"OPTICAL FLOW SUMMARY\n"
        f"{'—' * 30}\n\n"
        f"Resolution:     {size_str}\n"
        f"Frames:         {len(stats)}\n"
        f"Format:         {data['flow_format'] or '?'}{ts_str}\n\n"
        f"Avg magnitude:  {np.mean(mean_m):.3f} px\n"
        f"Peak magnitude: {np.max(max_m):.1f} px\n"
        f"Avg P95:        {np.mean(p95_m):.3f} px\n"
        f"Avg static %:   {np.mean(zero_fracs):.1f}%\n"
        f"Avg Δ/frame:    {np.mean(tc_arr):.4f} px\n"
    )
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            color=t['text'], linespacing=1.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
