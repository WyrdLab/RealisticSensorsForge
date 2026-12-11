"""Console display helpers for segmentation analysis."""
import numpy as np

from rsforge.segmentation.core.analysis import class_counts_array


def print_semantic_summary(result: dict):
    """Print one frame's class table, largest class first.

    Parameters
    ----------
    result : dict
        As :func:`~rsforge.segmentation.core.analysis.analyze_frame_semantic`
        returns it; an empty one prints "(no semantic data)".

    Returns
    -------
    None
        Nothing; the output is printed.
    """
    if not result:
        print("  (no semantic data)")
        return
    print(f"\n=== Semantic: Frame {result['frame']} ({result['total_pixels']} pixels) ===")
    print(f"{'ClassID':>7}  {'Name':>15}  {'Pixels':>8}  {'%':>6}")
    print("-" * 42)
    for c in sorted(result["classes"], key=lambda x: -x["pixels"]):
        print(f"{c['class_id']:>7}  {c['class_name']:>15}  {c['pixels']:>8}  {c['percent']:>5.1f}%")


def print_instance_summary(result: dict):
    """Print one frame's instance table, largest instance first.

    Parameters
    ----------
    result : dict
        As :func:`~rsforge.segmentation.core.analysis.analyze_frame_instance`
        returns it; an empty one prints "(no instance data)".

    Returns
    -------
    None
        Nothing; the output is printed.
    """
    if not result:
        print("  (no instance data)")
        return
    w, h = result["image_size"]
    print(f"\n=== Instance: Frame {result['frame']} ({w}x{h}, "
          f"{result['instance_count']} instances) ===")
    print(f"{'InstID':>6}  {'Class':>12}  {'Actor':>22}  {'Pixels':>7}  "
          f"{'%':>5}  {'BBox':>20}  {'Fill':>5}")
    print("-" * 95)
    for i in sorted(result["instances"], key=lambda x: -x["pixels"]):
        bbox_str = f"[{i['bbox'][0]},{i['bbox'][1]}]-[{i['bbox'][2]},{i['bbox'][3]}]"
        print(f"{i['instance_id']:>6}  {i['class_name']:>12}  {i['actor_name']:>22}  "
              f"{i['pixels']:>7}  {i['percent']:>4.1f}%  {bbox_str:>20}  {i['bbox_fill']:>5.2f}")


def pixel_probe(sensor_dir: str, frame: int, pixels: list[tuple[int, int]],
                instance_map: dict, semantic_dir: str, instance_dir: str):
    """Print the class and instance at given pixels of one frame.

    The class comes from :func:`~rsforge.segmentation.core.data.decode_semantic`,
    the instance id from the instance PNG as ``G * 256 + B``.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    frame : int
        The frame number.
    pixels : list[tuple[int, int]]
        ``(row, col)`` pairs.
    instance_map : dict
        The loaded instance map.
    semantic_dir : str
        The class-id subfolder.
    instance_dir : str
        The instance subfolder.
    """
    from rsforge.segmentation.core.data import load_frame, decode_semantic

    sem_img = load_frame(sensor_dir, frame, semantic_dir)
    ins_img = load_frame(sensor_dir, frame, instance_dir)

    print(f"\n--- Pixel Probe: Frame {frame} ---")
    print(f"{'Pixel':>12}  {'Sem Class':>9}  {'Ins R':>5}  {'Ins G':>5}  "
          f"{'Ins B':>5}  {'InstID':>6}  {'Actor':>20}  {'Class':>12}")
    print("-" * 95)

    for (row, col) in pixels:
        sem_class = "?"
        if sem_img is not None:
            sc = decode_semantic(sem_img)
            sem_class = str(sc[row, col])

        if ins_img is not None:
            bgra = ins_img[row, col]
            ins_r, ins_g, ins_b = int(bgra[2]), int(bgra[1]), int(bgra[0])
            iid = ins_g * 256 + ins_b
            entry = instance_map.get(iid, {})
            actor = entry.get("actor_name", "(bg)" if iid == 0 else "?")
            cname = entry.get("class_name", "")
            print(f"  ({row:4d},{col:4d})  {sem_class:>9}  {ins_r:>5}  {ins_g:>5}  "
                  f"{ins_b:>5}  {iid:>6}  {actor:>20}  {cname:>12}")
        else:
            print(f"  ({row:4d},{col:4d})  {sem_class:>9}  (no instance image)")


def print_sequence_summary(data: dict, instance_map: dict):
    """Print the sequence summary.

    Per class, the mean / min / max pixels over the frames with a semantic
    result and the mean as a percentage of ``total_pixels``; per instance, frames visible and mean /
    min / max pixels while visible; and where the visible-instance count
    changes.

    Parameters
    ----------
    data : dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    instance_map : dict
        The loaded instance map, for actor and class names.
    """
    frames = data["frames"]

    print(f"\n{'='*60}")
    print(f"Sequence Analysis: {len(frames)} frames")
    print(f"{'='*60}")

    if data["class_pixel_counts"]:
        total_per_frame = data["total_pixels"]
        # Every series has its None at the same frames: those with no result.
        any_series = next(iter(data["class_pixel_counts"].values()))
        n_read = sum(c is not None for c in any_series)
        print(f"\n--- Class Distribution (averaged across {n_read} frames) ---")
        print(f"{'ClassID':>7}  {'Name':>15}  {'Avg Pixels':>10}  {'Avg %':>6}  "
              f"{'Min':>8}  {'Max':>8}")
        print("-" * 62)
        for cid in sorted(data["class_pixel_counts"].keys()):
            counts = class_counts_array(data["class_pixel_counts"][cid])
            mean = np.nanmean(counts)
            name = data["class_names"].get(cid, "")
            avg_pct = 100.0 * mean / total_per_frame if total_per_frame > 0 else 0
            print(f"{cid:>7}  {name:>15}  {mean:>10.0f}  {avg_pct:>5.1f}%  "
                  f"{int(np.nanmin(counts)):>8}  {int(np.nanmax(counts)):>8}")

    if data["instance_visibility"]:
        print("\n--- Instance Visibility ---")
        print(f"{'InstID':>6}  {'Actor':>22}  {'Class':>12}  "
              f"{'Frames Visible':>14}  {'Avg Pixels':>10}  {'Min':>7}  {'Max':>7}")
        print("-" * 90)
        for iid in sorted(data["instance_visibility"].keys()):
            entry = instance_map.get(iid, {})
            actor = entry.get("actor_name", "?")
            cname = entry.get("class_name", "")
            frames_visible = len(data["instance_visibility"][iid])
            pixel_vals = [p for _, p in data["instance_pixel_counts"][iid]]
            print(f"{iid:>6}  {actor:>22}  {cname:>12}  "
                  f"{frames_visible:>14}  {np.mean(pixel_vals):>10.0f}  "
                  f"{min(pixel_vals):>7}  {max(pixel_vals):>7}")

        if data["frame_instance_counts"]:
            counts = [c for _, c in data["frame_instance_counts"]]
            if min(counts) != max(counts):
                print("\n--- Instance Count Changes ---")
                print(f"  Range: {min(counts)} to {max(counts)} visible instances")
                prev = counts[0]
                for frame, count in data["frame_instance_counts"]:
                    if count != prev:
                        print(f"  Frame {frame}: {prev} -> {count} instances")
                        prev = count
            else:
                print(f"\n  Consistent: {counts[0]} instances across all {len(frames)} frames")

    print(f"\n{'='*60}")
    print(f"Analysis complete: {len(frames)} frames processed")
    print(f"{'='*60}")


def print_pipeline_summary(summary_json_path: str):
    """Print a brief summary from the ``_summary.json`` the pipeline wrote.

    Resolution, frames, class and instance counts, time range, visible
    instance range, the five classes with the largest mean share and the
    ten instances with the most mean pixels.

    Parameters
    ----------
    summary_json_path : str
        The ``_summary.json`` file.

    Returns
    -------
    None
        Nothing; prints nothing when the file is absent.
    """
    import json
    import os

    if not os.path.exists(summary_json_path):
        return

    with open(summary_json_path) as f:
        data = json.load(f)

    info = data.get("recording_info", {})
    classes = data.get("classes", {})
    instances = data.get("instances", {})
    fic = data.get("frame_instance_counts", {})

    n_frames = info.get("num_frames", 0)
    img_size = info.get("image_size")
    size_str = f"{img_size[0]}x{img_size[1]}" if img_size else "?"
    n_classes = len([c for c in classes if int(c) > 0])
    n_instances = len(instances)

    print(f"\n{'='*60}")
    print(f"  Resolution:  {size_str}")
    print(f"  Frames:      {n_frames}")
    print(f"  Classes:     {n_classes}  (excluding background)")
    print(f"  Instances:   {n_instances}")

    if info.get("has_timestamps") and info.get("time_range_s"):
        tr = info["time_range_s"]
        print(f"  Time range:  {tr[0]:.3f} — {tr[1]:.3f} s")

    if fic:
        ic_min, ic_max = fic.get("min", 0), fic.get("max", 0)
        if ic_min != ic_max:
            print(f"  Inst. range: {ic_min} — {ic_max} visible per frame")

    # Top 5 classes by avg %
    if classes:
        sorted_cls = sorted(
            [(int(cid), cls) for cid, cls in classes.items() if int(cid) > 0],
            key=lambda x: x[1].get("avg_percent", 0), reverse=True
        )[:5]
        if sorted_cls:
            print(f"\n  {'Class':>15}  {'Avg %':>6}  {'Min px':>8}  {'Max px':>8}")
            print(f"  {'-'*43}")
            for cid, cls in sorted_cls:
                name = cls.get("class_name", str(cid))
                print(f"  {name:>15}  {cls['avg_percent']:>5.1f}%"
                      f"  {cls['min_pixels']:>8}  {cls['max_pixels']:>8}")

    # Instance summary (compact)
    if instances:
        sorted_inst = sorted(
            instances.items(),
            key=lambda x: x[1].get("avg_pixels", 0), reverse=True
        )[:10]
        print(f"\n  {'Instance':>20}  {'Class':>12}  {'Visible':>7}  {'Avg px':>8}")
        print(f"  {'-'*53}")
        for iid, inst in sorted_inst:
            actor = inst.get("actor_name", f"inst_{iid}")
            cname = inst.get("class_name", "")
            print(f"  {actor:>20}  {cname:>12}  {inst['frames_visible']:>7}"
                  f"  {inst['avg_pixels']:>8.0f}")

    print(f"{'='*60}")
