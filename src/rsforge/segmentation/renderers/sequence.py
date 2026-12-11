"""Sequence-level plot renderers."""
import numpy as np
from pathlib import Path

from rsforge.common.plotting import gap_style
from rsforge.segmentation.core.analysis import class_counts_array
from rsforge.segmentation.core.colors import (
    ThemeConfig, style_axes,
)


def render_class_distribution(data: dict, output_path: Path, class_colors: dict,
                              theme: ThemeConfig):
    """Plot each class's mean share of the frame, background excluded.

    The share is the mean pixel count over ``class_pixel_counts`` (frames
    with no semantic result left out) divided by ``total_pixels``; the
    background's is annotated. Writes nothing without
    a non-zero class or when ``total_pixels`` is 0.

    Parameters
    ----------
    data : dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    output_path : Path
        The PNG to write.
    class_colors : dict
        ``{class_id: (r, g, b)}``, 0-255.
    theme : ThemeConfig
        The plot theme and resolution.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt

    cpc = data["class_pixel_counts"]
    total = data["total_pixels"]
    if not cpc or total == 0:
        return

    fg_ids = sorted([c for c in cpc if c > 0])
    if not fg_ids:
        return

    names = []
    percents = []
    bar_colors = []
    for cid in fg_ids:
        counts = class_counts_array(cpc[cid])
        percents.append(100.0 * np.nanmean(counts) / total)
        name = data["class_names"].get(cid, f"class_{cid}")
        names.append(f"{name} ({cid})" if name else f"class_{cid}")
        c = class_colors.get(cid, (128, 128, 128))
        bar_colors.append(tuple(v / 255.0 for v in c))

    fig, ax = plt.subplots(figsize=(max(6, len(fg_ids) * 0.6), 5),
                           facecolor=theme.fig_facecolor)
    ax.set_facecolor(theme.ax_facecolor)

    ax.bar(range(len(fg_ids)), percents, color=bar_colors, edgecolor='none')
    ax.set_xticks(range(len(fg_ids)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Avg Pixel %', color=theme.label_color)
    ax.set_title('Class Distribution (excluding background)', color=theme.text_color, fontsize=11)
    ax.tick_params(colors=theme.label_color)
    style_axes(ax, theme)

    if 0 in cpc:
        bg_pct = 100.0 * np.nanmean(class_counts_array(cpc[0])) / total
        ax.annotate(f'Background: {bg_pct:.1f}%', xy=(0.98, 0.95),
                    xycoords='axes fraction', ha='right', va='top',
                    fontsize=8, color=theme.label_color)

    plt.tight_layout()
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)


def render_class_timeseries(data: dict, output_path: Path, class_colors: dict,
                            theme: ThemeConfig):
    """Plot each non-background class's share of the frame per frame.

    Against time (s) when every frame has a timestamp, else frame number;
    a frame with no semantic result is a gap.

    Parameters
    ----------
    data : dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    output_path : Path
        The PNG to write.
    class_colors : dict
        ``{class_id: (r, g, b)}``, 0-255.
    theme : ThemeConfig
        The plot theme and resolution.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt

    cpc = data["class_pixel_counts"]
    frames = data["frames"]
    total = data["total_pixels"]
    if not cpc or not frames or total == 0:
        return

    timestamps = data.get("frame_timestamps", {})
    has_ts = len(timestamps) == len(frames)
    x_vals = [timestamps[f] for f in frames] if has_ts else frames
    x_label = 'Time (s)' if has_ts else 'Frame'

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=theme.fig_facecolor)
    ax.set_facecolor(theme.ax_facecolor)

    for cid in sorted(cpc.keys()):
        if cid == 0:
            continue
        counts = class_counts_array(cpc[cid])
        pct = 100.0 * counts / total
        name = data["class_names"].get(cid, f"class_{cid}")
        c = class_colors.get(cid, (128, 128, 128))
        ax.plot(x_vals, pct, label=f"{name} ({cid})",
                color=tuple(v / 255.0 for v in c), linewidth=1.2,
                **gap_style(pct))

    ax.set_xlabel(x_label, color=theme.label_color)
    ax.set_ylabel('Pixel %', color=theme.label_color)
    ax.set_title('Class Pixel Coverage Over Time', color=theme.text_color, fontsize=11)
    ax.tick_params(colors=theme.label_color)
    ax.legend(fontsize=7, facecolor=theme.ax_facecolor, edgecolor=theme.label_color,
              labelcolor=theme.text_color, loc='upper right')
    style_axes(ax, theme)

    plt.tight_layout()
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)


def render_instance_visibility(data: dict, output_path: Path, class_colors: dict,
                               theme: ThemeConfig):
    """Plot each instance's visible spans as horizontal bars.

    A span breaks where consecutive sightings are more than 2.5 times the
    mean step apart; a ``registered_frame`` above 0 is marked. Coloured by
    the instance's class. Against time (s) when every frame has a timestamp, else frame number.

    Parameters
    ----------
    data : dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    output_path : Path
        The PNG to write.
    class_colors : dict
        ``{class_id: (r, g, b)}``, 0-255.
    theme : ThemeConfig
        The plot theme and resolution.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt

    vis = data["instance_visibility"]
    imap = data["instance_map"]
    if not vis:
        return

    timestamps = data.get("frame_timestamps", {})
    has_ts = len(timestamps) >= len(data["frames"])

    sorted_ids = sorted(vis.keys())
    fig, ax = plt.subplots(figsize=(10, max(3, len(sorted_ids) * 0.35)),
                           facecolor=theme.fig_facecolor)
    ax.set_facecolor(theme.ax_facecolor)

    y_labels = []
    for y_pos, iid in enumerate(sorted_ids):
        entry = imap.get(iid, {})
        cid = entry.get("class_id", 0)
        actor = entry.get("actor_name", f"inst_{iid}")
        c = class_colors.get(cid, (128, 128, 128))
        color = tuple(v / 255.0 for v in c)

        frame_list = sorted(vis[iid])
        if has_ts:
            x_vals = [timestamps[f] for f in frame_list]
        else:
            x_vals = frame_list

        # Draw continuous spans, splitting on gaps
        if len(x_vals) >= 2:
            avg_step = (x_vals[-1] - x_vals[0]) / (len(x_vals) - 1)
            gap_threshold = avg_step * 2.5
            start = x_vals[0]
            prev = x_vals[0]
            for x in x_vals[1:]:
                if x - prev > gap_threshold:
                    ax.barh(y_pos, prev - start + avg_step, left=start,
                            height=0.6, color=color, edgecolor='none')
                    start = x
                prev = x
            ax.barh(y_pos, prev - start + avg_step, left=start,
                    height=0.6, color=color, edgecolor='none')
        elif x_vals:
            ax.barh(y_pos, 0.5, left=x_vals[0], height=0.6, color=color, edgecolor='none')

        # Mark registered_frame for dynamic actors
        reg_frame = entry.get("registered_frame")
        if reg_frame is not None and reg_frame > 0:
            rx = timestamps.get(reg_frame, reg_frame) if has_ts else reg_frame
            ax.plot(rx, y_pos, 'v', color='white', markersize=5, zorder=5)

        y_labels.append(f"{actor} ({iid})")

    ax.set_yticks(range(len(sorted_ids)))
    ax.set_yticklabels(y_labels, fontsize=7)
    ax.set_xlabel('Time (s)' if has_ts else 'Frame', color=theme.label_color)
    ax.set_title('Instance Visibility Timeline', color=theme.text_color, fontsize=11)
    ax.tick_params(colors=theme.label_color)
    ax.invert_yaxis()
    style_axes(ax, theme)

    plt.tight_layout()
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)


def render_instance_coverage(data: dict, output_path: Path,
                             instance_colors: dict, theme: ThemeConfig):
    """Plot each instance's share of the frame, stacked, per frame.

    Instances are ordered by total pixels, largest at the bottom. Against time (s) when every frame has a timestamp, else frame number.

    Parameters
    ----------
    data : dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    output_path : Path
        The PNG to write.
    instance_colors : dict
        ``{instance_id: (r, g, b)}``, 0-255.
    theme : ThemeConfig
        The plot theme and resolution.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt

    ipc = data["instance_pixel_counts"]
    frames = data["frames"]
    total = data["total_pixels"]
    imap = data["instance_map"]
    if not ipc or not frames or total == 0:
        return

    timestamps = data.get("frame_timestamps", {})
    has_ts = len(timestamps) == len(frames)
    x_vals = [timestamps[f] for f in frames] if has_ts else frames

    sorted_ids = sorted(ipc.keys(),
                        key=lambda iid: sum(p for _, p in ipc[iid]), reverse=True)

    frame_idx = {f: i for i, f in enumerate(frames)}
    stacks = []
    labels = []

    for iid in sorted_ids:
        arr = np.zeros(len(frames))
        for f, px in ipc[iid]:
            if f in frame_idx:
                arr[frame_idx[f]] = 100.0 * px / total
        stacks.append(arr)
        entry = imap.get(iid, {})
        labels.append(entry.get("actor_name", f"inst_{iid}"))

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=theme.fig_facecolor)
    ax.set_facecolor(theme.ax_facecolor)

    colors_list = [tuple(v / 255.0 for v in instance_colors.get(iid, (128,)*3)) for iid in sorted_ids]
    ax.stackplot(x_vals, *stacks, labels=labels, colors=colors_list, alpha=0.8)

    ax.set_xlabel('Time (s)' if has_ts else 'Frame', color=theme.label_color)
    ax.set_ylabel('Pixel Coverage %', color=theme.label_color)
    ax.set_title('Instance Coverage (Stacked)', color=theme.text_color, fontsize=11)
    ax.tick_params(colors=theme.label_color)
    if len(sorted_ids) <= 15:
        ax.legend(fontsize=6, facecolor=theme.ax_facecolor, edgecolor=theme.label_color,
                  labelcolor=theme.text_color, loc='upper right')
    style_axes(ax, theme)

    plt.tight_layout()
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)


def render_instance_count(data: dict, output_path: Path, theme: ThemeConfig):
    """Plot the number of visible instances per frame, marking each change.

    Against time (s) when every frame has a timestamp, else frame number.

    Parameters
    ----------
    data : dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    output_path : Path
        The PNG to write.
    theme : ThemeConfig
        The plot theme and resolution.

    Returns
    -------
    None
        Nothing; the plot is a file.
    """
    import matplotlib.pyplot as plt

    fic = data["frame_instance_counts"]
    if not fic:
        return

    timestamps = data.get("frame_timestamps", {})
    has_ts = len(timestamps) >= len(data["frames"])

    frame_nums = [f for f, _ in fic]
    counts = [c for _, c in fic]
    x_vals = [timestamps.get(f, f) for f in frame_nums] if has_ts else frame_nums

    fig, ax = plt.subplots(figsize=(10, 4), facecolor=theme.fig_facecolor)
    ax.set_facecolor(theme.ax_facecolor)

    ax.plot(x_vals, counts, color='#4488cc', linewidth=1.5)
    ax.fill_between(x_vals, counts, alpha=0.2, color='#4488cc')

    for i in range(1, len(counts)):
        if counts[i] != counts[i - 1]:
            ax.axvline(x_vals[i], color='#ff6666', linewidth=0.8, alpha=0.5, linestyle='--')
            ax.annotate(str(counts[i]), (x_vals[i], counts[i]),
                        fontsize=7, color='#ff6666', ha='center', va='bottom')

    ax.set_xlabel('Time (s)' if has_ts else 'Frame', color=theme.label_color)
    ax.set_ylabel('Visible Instances', color=theme.label_color)
    ax.set_title('Instance Count Over Time', color=theme.text_color, fontsize=11)
    ax.tick_params(colors=theme.label_color)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    style_axes(ax, theme)

    plt.tight_layout()
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
