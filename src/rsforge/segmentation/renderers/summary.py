"""Summary composite renderer and JSON builder."""
import json
import numpy as np
from pathlib import Path

from rsforge.common.frame_drops import DropLedger
from rsforge.common.plotting import gap_style
from rsforge.segmentation.core.analysis import class_counts_array
from rsforge.segmentation.core.colors import (
    ThemeConfig, style_axes,
)


def build_summary_json(data: dict, dropped: DropLedger) -> dict:
    """Build JSON-serializable summary dict.

    ``dropped`` is the pipeline's ONE ledger, passed in rather than rebuilt from
    ``data`` here. Rebuilding it saw only the drops that came out of the
    collection pass, so a frame dropped later (the manifest join's metadata
    read, commit 2b) was reported on the console and missing from this file --
    two ledgers disagreeing about the same run.

    Parameters
    ----------
    data : dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    dropped : DropLedger
        The pipeline's drop ledger.

    Returns
    -------
    dict
        ``recording_info`` (frames, frame range, image size, pixels per
        frame, whether timestamps exist and their range in s), ``classes``
        (per class: name and mean / min / max / std pixels, mean percent,
        over the frames with a semantic result),
        ``instances`` (per instance: actor, class, frames visible, frame
        range, mean and max pixels, ``registered_frame``),
        ``frame_instance_counts`` (min / max) and the ledger's summary keys.
    """
    cpc = data["class_pixel_counts"]
    total = data["total_pixels"]
    frames = data["frames"]
    timestamps = data.get("frame_timestamps", {})

    class_stats = {}
    for cid in sorted(cpc.keys()):
        # A frame with no semantic result is NaN here and in no reduction.
        counts = class_counts_array(cpc[cid])
        mean = float(np.nanmean(counts))
        class_stats[str(cid)] = {
            "class_name": data["class_names"].get(cid, ""),
            "avg_pixels": round(mean, 1),
            "avg_percent": round(100.0 * mean / total, 2) if total > 0 else 0,
            "min_pixels": int(np.nanmin(counts)),
            "max_pixels": int(np.nanmax(counts)),
            "std_pixels": round(float(np.nanstd(counts)), 1),
        }

    instance_stats = {}
    for iid in sorted(data["instance_visibility"].keys()):
        entry = data["instance_map"].get(iid, {})
        pixel_vals = [p for _, p in data["instance_pixel_counts"][iid]]
        instance_stats[str(iid)] = {
            "actor_name": entry.get("actor_name", ""),
            "class_id": entry.get("class_id", 0),
            "class_name": entry.get("class_name", ""),
            "frames_visible": len(data["instance_visibility"][iid]),
            "frame_range": [min(data["instance_visibility"][iid]),
                            max(data["instance_visibility"][iid])],
            "avg_pixels": round(float(np.mean(pixel_vals)), 1),
            "max_pixels": int(max(pixel_vals)),
            "registered_frame": entry.get("registered_frame"),
        }

    summary = {
        "recording_info": {
            "num_frames": len(frames),
            "frame_range": [frames[0], frames[-1]] if frames else [],
            "image_size": data.get("image_size"),
            "total_pixels_per_frame": total,
            "has_timestamps": bool(timestamps),
        },
        "classes": class_stats,
        "instances": instance_stats,
        "frame_instance_counts": {
            "min": min(c for _, c in data["frame_instance_counts"]) if data["frame_instance_counts"] else 0,
            "max": max(c for _, c in data["frame_instance_counts"]) if data["frame_instance_counts"] else 0,
        },
        **dropped.as_summary(),
    }

    if timestamps:
        t_vals = list(timestamps.values())
        summary["recording_info"]["time_range_s"] = [round(min(t_vals), 4),
                                                      round(max(t_vals), 4)]

    return summary


def save_summary_json(data: dict, output_path: Path, dropped: DropLedger):
    """Write :func:`build_summary_json`'s summary to a file.

    Parameters
    ----------
    data : dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    output_path : Path
        The JSON file; its directory is created if absent.
    dropped : DropLedger
        The pipeline's drop ledger.
    """
    summary = build_summary_json(data, dropped)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)


def render_summary_composite(data: dict, output_path: Path, class_colors: dict,
                             instance_colors: dict, theme: ThemeConfig):
    """Write the 2x3 ``_summary.png`` composite.

    Class distribution, class share over time, instance count, instance
    visibility (the 20 lowest ids), instance coverage (the 10 largest) and a
    text panel.

    Parameters
    ----------
    data : dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    output_path : Path
        The PNG to write.
    class_colors : dict
        ``{class_id: (r, g, b)}``, 0-255.
    instance_colors : dict
        ``{instance_id: (r, g, b)}``, 0-255.
    theme : ThemeConfig
        The plot theme and resolution.
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(16, 10), facecolor=theme.fig_facecolor)

    n_frames = len(data["frames"])
    n_inst = len(data["instance_visibility"])
    title = f'Segmentation Summary: {n_frames} frames'
    if n_inst > 0:
        title += f', {n_inst} instances'
    fig.suptitle(title, fontsize=14, color=theme.text_color, fontweight='bold', y=0.98)

    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1],
                  hspace=0.3, wspace=0.3,
                  left=0.06, right=0.94, top=0.92, bottom=0.06)

    cpc = data["class_pixel_counts"]
    total = data["total_pixels"]
    frames = data["frames"]
    timestamps = data.get("frame_timestamps", {})
    has_ts = len(timestamps) == len(frames)
    x_vals = [timestamps[f] for f in frames] if has_ts else frames
    x_label = 'Time (s)' if has_ts else 'Frame'

    # [0,0] Class distribution (horizontal bars)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(theme.ax_facecolor)
    if cpc and total > 0:
        fg_ids = sorted([c for c in cpc if c > 0])
        names = [data["class_names"].get(c, str(c)) for c in fg_ids]
        pcts = [100.0 * np.nanmean(class_counts_array(cpc[c])) / total
                for c in fg_ids]
        bar_colors = [tuple(v / 255.0 for v in class_colors.get(c, (128,) * 3)) for c in fg_ids]
        ax1.barh(range(len(fg_ids)), pcts, color=bar_colors, edgecolor='none')
        ax1.set_yticks(range(len(fg_ids)))
        ax1.set_yticklabels(names, fontsize=7)
        ax1.set_xlabel('Avg %', color=theme.label_color)
        ax1.invert_yaxis()
    ax1.set_title('Class Distribution', color=theme.text_color, fontsize=11)
    ax1.tick_params(colors=theme.label_color)
    style_axes(ax1, theme)

    # [0,1] Class timeseries
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(theme.ax_facecolor)
    if cpc and frames and total > 0:
        for cid in sorted(cpc.keys()):
            if cid == 0:
                continue
            counts = class_counts_array(cpc[cid])
            pct = 100.0 * counts / total
            c = class_colors.get(cid, (128,) * 3)
            ax2.plot(x_vals, pct, color=tuple(v / 255.0 for v in c), linewidth=1,
                     **gap_style(pct))
        ax2.set_xlabel(x_label, color=theme.label_color)
        ax2.set_ylabel('%', color=theme.label_color)
    ax2.set_title('Class Over Time', color=theme.text_color, fontsize=11)
    ax2.tick_params(colors=theme.label_color)
    style_axes(ax2, theme)

    # [0,2] Instance count
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(theme.ax_facecolor)
    fic = data["frame_instance_counts"]
    if fic:
        fc_frames = [f for f, _ in fic]
        fc_counts = [c for _, c in fic]
        fx = [timestamps.get(f, f) for f in fc_frames] if has_ts else fc_frames
        ax3.plot(fx, fc_counts, color='#4488cc', linewidth=1.5)
        ax3.fill_between(fx, fc_counts, alpha=0.2, color='#4488cc')
        ax3.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax3.set_xlabel(x_label, color=theme.label_color)
        ax3.set_ylabel('Count', color=theme.label_color)
    ax3.set_title('Instance Count', color=theme.text_color, fontsize=11)
    ax3.tick_params(colors=theme.label_color)
    style_axes(ax3, theme)

    # [1,0] Instance visibility (capped at 20 for readability)
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(theme.ax_facecolor)
    vis = data["instance_visibility"]
    imap = data["instance_map"]
    if vis:
        sorted_ids = sorted(vis.keys())[:20]
        for y_pos, iid in enumerate(sorted_ids):
            entry = imap.get(iid, {})
            cid = entry.get("class_id", 0)
            c = class_colors.get(cid, (128,) * 3)
            color = tuple(v / 255.0 for v in c)
            fl = sorted(vis[iid])
            fmin, fmax = fl[0], fl[-1]
            xmin = timestamps.get(fmin, fmin) if has_ts else fmin
            xmax = timestamps.get(fmax, fmax) if has_ts else fmax
            width = max(xmax - xmin, 0.5)
            ax4.barh(y_pos, width, left=xmin, height=0.6,
                     color=color, edgecolor='none')
        ax4.set_yticks(range(len(sorted_ids)))
        ax4.set_yticklabels([imap.get(i, {}).get("actor_name", str(i))
                             for i in sorted_ids], fontsize=6)
        ax4.invert_yaxis()
        ax4.set_xlabel(x_label, color=theme.label_color)
    ax4.set_title('Instance Visibility', color=theme.text_color, fontsize=11)
    ax4.tick_params(colors=theme.label_color)
    style_axes(ax4, theme)

    # [1,1] Instance coverage stacked (top 10)
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(theme.ax_facecolor)
    ipc = data["instance_pixel_counts"]
    if ipc and frames and total > 0:
        sorted_cov = sorted(ipc.keys(),
                            key=lambda i: sum(p for _, p in ipc[i]), reverse=True)[:10]
        frame_idx = {f: i for i, f in enumerate(frames)}
        stacks = []
        for iid in sorted_cov:
            arr = np.zeros(len(frames))
            for f, px in ipc[iid]:
                if f in frame_idx:
                    arr[frame_idx[f]] = 100.0 * px / total
            stacks.append(arr)
        colors_list = [tuple(v / 255.0 for v in instance_colors.get(i, (128,)*3)) for i in sorted_cov]
        ax5.stackplot(x_vals, *stacks, colors=colors_list, alpha=0.8)
        ax5.set_xlabel(x_label, color=theme.label_color)
        ax5.set_ylabel('%', color=theme.label_color)
    ax5.set_title('Instance Coverage', color=theme.text_color, fontsize=11)
    ax5.tick_params(colors=theme.label_color)
    style_axes(ax5, theme)

    # [1,2] Stats panel
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(theme.panel_facecolor)
    ax6.axis('off')

    n_classes = len([c for c in cpc if c > 0]) if cpc else 0
    img_size = data.get("image_size")
    size_str = f"{img_size[0]} x {img_size[1]}" if img_size else "unknown"

    ts_info = ""
    if has_ts:
        t_vals = list(timestamps.values())
        ts_info = f"\nTime range:     {min(t_vals):.3f} — {max(t_vals):.3f} s"

    stats_text = (
        f"SEGMENTATION SUMMARY\n"
        f"{'—' * 30}\n\n"
        f"Resolution:     {size_str}\n"
        f"Frames:         {n_frames:>10}\n"
        f"Classes:        {n_classes:>10}  (excluding background)\n"
        f"Instances:      {n_inst:>10}{ts_info}\n\n"
        f"{'—' * 30}\n"
    )

    if cpc and total > 0:
        avg = {c: np.nanmean(class_counts_array(cpc[c])) for c in cpc if c > 0}
        fg_ids = sorted(sorted(avg), key=lambda c: avg[c], reverse=True)[:5]
        stats_text += "TOP CLASSES (by avg %)\n"
        for cid in fg_ids:
            name = data["class_names"].get(cid, str(cid))
            pct = 100.0 * avg[cid] / total
            stats_text += f"  {name:>15}: {pct:>5.1f}%\n"

    ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             color=theme.text_color, linespacing=1.2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=theme.dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
