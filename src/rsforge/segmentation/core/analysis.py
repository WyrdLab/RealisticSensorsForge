"""Frame analysis and sequence data collection."""
import numpy as np
import os

from rsforge.common.frame_drops import DropLedger, STAGE_READ, guarded_item
from rsforge.common.instances import instance_records
from rsforge.segmentation.core.data import (
    load_frame, load_frame_metadata, decode_semantic, decode_instance,
    extract_timestamp,
)


def analyze_frame_semantic(sensor_dir: str, frame: int, class_names: dict,
                           semantic_dir: str = "raw") -> dict:
    """Count one frame's pixels per class.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    frame : int
        The frame number.
    class_names : dict
        ``{class_id: name}``.
    semantic_dir : str
        The class-id subfolder. Default ``raw``.

    Returns
    -------
    dict
        ``frame``, ``total_pixels`` and ``classes``: per class present,
        ``class_id``, ``class_name`` (``""`` when unnamed), ``pixels`` and
        ``percent`` (2 decimals). Empty when the frame's PNG is absent.

    Raises
    ------
    FrameDecodeError
        If the PNG is present and will not decode.
    """  # noqa: DOC502 -- propagates from load_frame
    img = load_frame(sensor_dir, frame, semantic_dir)
    if img is None:
        return {}

    class_ids = decode_semantic(img)
    total = class_ids.size

    unique, counts = np.unique(class_ids, return_counts=True)
    classes = []
    for cid, count in zip(unique, counts):
        classes.append({
            "class_id": int(cid),
            "class_name": class_names.get(int(cid), ""),
            "pixels": int(count),
            "percent": round(100.0 * count / total, 2),
        })

    return {"frame": frame, "total_pixels": total, "classes": classes}


def analyze_frame_instance(sensor_dir: str, frame: int, instance_map: dict,
                           instance_dir: str = "raw_instance") -> dict:
    """Describe one frame's instances, background (id 0) included.

    Each instance's class comes from the raster; where ``instance_map``
    declares a different one, the row also carries ``class_id_declared``.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    frame : int
        The frame number.
    instance_map : dict
        As :func:`~rsforge.segmentation.core.data.load_instance_map` returns
        it.
    instance_dir : str
        The instance subfolder. Default ``raw_instance``.

    Returns
    -------
    dict
        ``frame``, ``image_size`` ``[w, h]``, ``total_pixels``,
        ``instance_count`` (non-zero ids) and ``instances``: per id,
        ``instance_id``, ``class_id``, ``class_name``, ``actor_name``,
        ``pixels``, ``percent``, ``bbox`` and ``bbox_fill`` (see
        :func:`~rsforge.common.instances.instance_records`). Empty when the
        frame's PNG is absent.

    Raises
    ------
    FrameDecodeError
        If the PNG is present and will not decode.
    """  # noqa: DOC502 -- propagates from load_frame
    img = load_frame(sensor_dir, frame, instance_dir)
    if img is None:
        return {}

    class_ids, instance_ids = decode_instance(img)
    h, w = instance_ids.shape
    total = h * w

    instances = []

    # Cross-check the pixel-derived class against what instance_map DECLARED.
    # Agreement is the norm and costs nothing to report; disagreement means the
    # capture's class channel and its map contradict each other, which is exactly
    # the shape of the pre-b4ac2a9 defect.
    declared = {iid: e["class_id"] for iid, e in instance_map.items()
                if e.get("class_id") is not None}

    # This lane reports background (instance_id 0) alongside the real instances.
    for rec in instance_records(class_ids, instance_ids, include_background=True,
                                declared_classes=declared):
        iid_int = rec["instance_id"]
        pixel_count = rec["pixels"]
        entry = instance_map.get(iid_int, {})
        row = {
            "instance_id": iid_int,
            "class_id": rec["class_id"],
            "class_name": entry.get("class_name", ""),
            "actor_name": entry.get("actor_name", "(background)" if iid_int == 0 else "(unknown)"),
            "pixels": pixel_count,
            "percent": round(100.0 * pixel_count / total, 2),
            "bbox": rec["bbox"],
            "bbox_fill": rec["bbox_fill"],
        }
        if "class_id_declared" in rec:
            row["class_id_declared"] = rec["class_id_declared"]
        instances.append(row)

    return {
        "frame": frame,
        "image_size": [w, h],
        "total_pixels": total,
        "instance_count": len([i for i in instances if i["instance_id"] > 0]),
        "instances": instances,
    }


def compact_frame_result(result: dict) -> dict:
    """Strip a per-frame analysis dict to the fields ``merge_frame_results`` reads.

    Both collectors hold one entry per frame until the whole sequence is in,
    so anything carried on that entry is multiplied by the frame count. The
    instance rows are the expensive part: ``analyze_frame_instance`` emits nine
    keys per visible instance (including ``bbox``, ``actor_name``,
    ``class_name``, ``percent``, ``bbox_fill``) and the merge below reads
    exactly two of them.

    Measured on a synthetic capture (1000 frames x 200 visible instances): the
    retained record costs **0.781 KB per (frame x instance)** with the full
    rows and **0.276 KB** narrowed — 14.9 GB against 5.3 GB extrapolated to
    100k frames. The floor is not lower because each surviving row is still a
    dict, and a two-key dict is mostly overhead; representing the rows as
    parallel arrays would cut it further at the cost of changing what
    ``merge_frame_results`` reads.

    The single-frame inspection path (``segmentation.cli``) still wants the
    full rows, so the analyzers are unchanged and the narrowing happens here.

    The output keeps the same nesting as the input, so ``merge_frame_results``
    is untouched and cannot tell the two apart — pinned by
    ``test_merge_is_identical_on_compact_and_full_results``.

    Parameters
    ----------
    result : dict
        One frame's ``{frame, timestamp?, semantic?, instance?, error?}``.

    Returns
    -------
    dict
        The same keys, with only ``class_id`` / ``pixels`` per class and
        ``instance_id`` / ``pixels`` per instance (plus ``image_size``);
        ``error_path`` only when non-empty.
    """
    out = {"frame": result["frame"]}
    if "timestamp" in result:
        out["timestamp"] = result["timestamp"]
    if "error" in result:
        out["error"] = result["error"]
        # Only when there IS one: an always-present empty key would change the
        # compact shape for every existing error path (pinned by
        # test_compact_frame_result_preserves_the_error_path).
        if result.get("error_path"):
            out["error_path"] = result["error_path"]

    sem = result.get("semantic")
    if sem:
        out["semantic"] = {"classes": [
            {"class_id": c["class_id"], "pixels": c["pixels"]}
            for c in sem.get("classes", ())
        ]}

    ins = result.get("instance")
    if ins:
        out["instance"] = {
            "image_size": ins.get("image_size"),
            "instances": [
                {"instance_id": i["instance_id"], "pixels": i["pixels"]}
                for i in ins.get("instances", ())
            ],
        }
    return out


def merge_frame_results(raw_results: list[dict], frames: list[int],
                        class_names: dict, instance_map: dict,
                        has_semantic: bool, has_instance: bool) -> dict:
    """Merge ordered per-frame analysis dicts into the sequence data structure.

    ``raw_results`` is a list (one entry per frame, already in frame order) of
    dicts with keys: ``frame`` (int), optional ``timestamp`` (float), optional
    ``semantic`` (analyze_frame_semantic output), optional ``instance``
    (analyze_frame_instance output). Shared by the sequential and parallel
    collectors so the accumulation lives in exactly one place.

    Parameters
    ----------
    raw_results : list[dict]
        One (compacted) result per frame, in frame order.
    frames : list[int]
        The frames attempted.
    class_names : dict
        ``{class_id: name}``.
    instance_map : dict
        The loaded instance map.
    has_semantic : bool
        Whether the class-id subfolder exists.
    has_instance : bool
        Whether the instance subfolder exists.

    Returns
    -------
    dict
        The sequence data: ``frames``, ``has_semantic``, ``has_instance``,
        ``class_names``, ``class_pixel_counts`` (class -> one entry per
        frame of ``frames``, in its order: the pixel count, 0 where the
        frame was read and the class absent, None where the frame has no
        semantic result -- read it with :func:`class_counts_array`),
        ``instance_visibility`` (id -> frames visible),
        ``instance_pixel_counts`` (id -> ``(frame, pixels)``),
        ``frame_instance_counts`` (``(frame, visible)``),
        ``frame_timestamps`` (frame -> s), ``image_size``, ``total_pixels``
        (one frame's pixel count: the first frame with a semantic result;
        0 when none has), ``instance_map`` and ``frame_errors``
        (``(frame, path, message)``).
    """
    sem_by_frame = {}           # frame → {class_id: pixels}, read frames only
    instance_visibility = {}    # instance_id → list of frame numbers
    instance_pixel_counts = {}  # instance_id → list of (frame, pixel_count)
    frame_instance_counts = []  # (frame, visible_count)
    frame_timestamps = {}       # frame → timestamp
    frame_errors = []           # (frame, message) — see below
    image_size = None

    for result in raw_results:
        frame = result["frame"]

        # A frame that failed carries an "error" and contributes NOTHING to the
        # accumulators below — indistinguishable, after this loop, from a frame
        # that was genuinely empty. Carried out so the pipeline can report it
        # and exit non-zero (rsforge.common.frame_drops).
        if result.get("error"):
            frame_errors.append((frame, result.get("error_path", ""),
                                 result["error"]))

        if "timestamp" in result:
            frame_timestamps[frame] = result["timestamp"]

        sem = result.get("semantic", {})
        if sem:
            sem_by_frame[frame] = {c["class_id"]: c["pixels"]
                                   for c in sem.get("classes", [])}

        ins = result.get("instance", {})
        if ins:
            if image_size is None:
                image_size = ins.get("image_size")
            visible = 0
            for i in ins.get("instances", []):
                iid = i["instance_id"]
                if iid == 0:
                    continue
                visible += 1
                if iid not in instance_visibility:
                    instance_visibility[iid] = []
                    instance_pixel_counts[iid] = []
                instance_visibility[iid].append(frame)
                instance_pixel_counts[iid].append((frame, i["pixels"]))
            frame_instance_counts.append((frame, visible))

    # Each class's series is KEYED BY FRAME, one entry per frame of `frames`
    # (consumers join on frame number, never list position). A
    # frame with no semantic result -- a read drop, a frame the pool lost, an
    # absent PNG -- is None, not 0: 0 is a real count. Until 2026-10-27 the
    # series were appended per frame WITH a result, so a drop slid every
    # earlier-seen class one frame early. Classes keep first-seen order.
    class_ids = list(dict.fromkeys(
        cid for f in frames if f in sem_by_frame for cid in sem_by_frame[f]))
    class_pixel_counts = {
        cid: [sem_by_frame[f].get(cid, 0) if f in sem_by_frame else None
              for f in frames]
        for cid in class_ids
    }

    first_read = next((f for f in frames if f in sem_by_frame), None)
    total_pixels = (sum(sem_by_frame[first_read].values())
                    if first_read is not None else 0)

    return {
        "frames": frames,
        "has_semantic": has_semantic,
        "has_instance": has_instance,
        "class_names": class_names,
        "class_pixel_counts": class_pixel_counts,
        "instance_visibility": instance_visibility,
        "instance_pixel_counts": instance_pixel_counts,
        "frame_instance_counts": frame_instance_counts,
        "frame_timestamps": frame_timestamps,
        "image_size": image_size,
        "total_pixels": total_pixels,
        "instance_map": instance_map,
        "frame_errors": frame_errors,
    }


def class_counts_array(counts: list) -> np.ndarray:
    """One class's ``class_pixel_counts`` series as floats, NaN where missing.

    The series holds None for a frame with no semantic result (see
    :func:`merge_frame_results`); NaN keeps that frame a gap in a plot and
    out of a ``np.nan*`` reduction.

    Parameters
    ----------
    counts : list
        One entry of ``class_pixel_counts``.

    Returns
    -------
    np.ndarray
        Float64, same length, NaN for each None.
    """
    return np.array([np.nan if c is None else c for c in counts], dtype=float)


def drop_ledger(data: dict) -> DropLedger:
    """Return the sequence's failed frames as a ledger (empty when nothing failed).

    ``merge_frame_results`` carries ``frame_errors`` out precisely because a
    failed frame is invisible in the merged accumulators; this turns it back
    into something the pipeline can report and exit on.

    Parameters
    ----------
    data : dict
        The sequence data of :func:`merge_frame_results`.

    Returns
    -------
    DropLedger
        One READ-stage entry per ``frame_errors`` item, naming its path (or
        the message when there is none).
    """
    ledger = DropLedger()
    for frame, path, message in data.get("frame_errors", ()):
        ledger.record(frame, path or message, STAGE_READ)
    return ledger


def _analyze_one_frame(sensor_dir: str, frame: int, class_names: dict,
                       instance_map: dict, semantic_dir: str, instance_dir: str,
                       has_semantic: bool, has_instance: bool) -> dict:
    """One frame's timestamp + semantic + instance analysis, narrowed.

    Narrowed with ``compact_frame_result`` before returning: the parent holds one
    of these per frame until the whole sequence is collected, so the full instance
    rows made its memory O(frames x instances) at 2.8x the measured cost of what
    the merge actually reads. Narrowing here rather than in the parent also keeps
    the unused fields off the pickle boundary.
    """
    result = {"frame": frame}

    meta = load_frame_metadata(sensor_dir, frame)
    if meta:
        ts = extract_timestamp(meta, sensor_dir)
        if ts is not None:
            result["timestamp"] = ts

    if has_semantic:
        result["semantic"] = analyze_frame_semantic(
            sensor_dir, frame, class_names, semantic_dir)

    if has_instance:
        result["instance"] = analyze_frame_instance(
            sensor_dir, frame, instance_map, instance_dir)

    return compact_frame_result(result)


def analyze_frame_item(sensor_dir: str, frame: int, class_names: dict,
                       instance_map: dict, semantic_dir: str, instance_dir: str,
                       has_semantic: bool, has_instance: bool) -> dict:
    """One frame's analysis under the shared per-item guard (ADR 0007).

    Called by BOTH this module's sequential collector and ``parallel``'s worker,
    so neither can drift from the other on what it catches or on what a failure
    looks like. The metadata read is INSIDE the guard: until 2026-08-25 it sat
    ABOVE the sequential path's own ``except FrameDecodeError`` and a metadata
    file that would not decode aborted the lane there, while the worker recorded
    the same file as a frame error and carried on.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    frame : int
        The frame number.
    class_names : dict
        ``{class_id: name}``.
    instance_map : dict
        The loaded instance map.
    semantic_dir : str
        The class-id subfolder.
    instance_dir : str
        The instance subfolder.
    has_semantic : bool
        Analyse the class ids.
    has_instance : bool
        Analyse the instances.

    Returns
    -------
    dict
        The compacted result (:func:`compact_frame_result`), or the failure
        dict (``frame``, ``success`` False, ``error``, ``error_path``).
    """
    return guarded_item(_analyze_one_frame, sensor_dir, frame, class_names,
                        instance_map, semantic_dir, instance_dir,
                        has_semantic, has_instance, identity={"frame": frame})


def collect_sequence_data(sensor_dir: str, instance_map: dict, class_names: dict,
                          frames: list[int], semantic_dir: str = "raw",
                          instance_dir: str = "raw_instance") -> dict:
    """Collect and merge every frame's analysis, sequentially.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    instance_map : dict
        The loaded instance map.
    class_names : dict
        ``{class_id: name}``.
    frames : list[int]
        The frames to analyse.
    semantic_dir : str
        The class-id subfolder. Default ``raw``.
    instance_dir : str
        The instance subfolder. Default ``raw_instance``.

    Returns
    -------
    dict
        The sequence data of :func:`merge_frame_results`.
    """
    has_semantic = os.path.isdir(os.path.join(sensor_dir, semantic_dir))
    has_instance = os.path.isdir(os.path.join(sensor_dir, instance_dir))

    raw_results = [
        analyze_frame_item(sensor_dir, frame, class_names, instance_map,
                           semantic_dir, instance_dir, has_semantic, has_instance)
        for frame in frames
    ]

    return merge_frame_results(raw_results, frames, class_names, instance_map,
                               has_semantic, has_instance)
