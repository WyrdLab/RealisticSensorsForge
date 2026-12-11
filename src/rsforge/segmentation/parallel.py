"""Parallel batch processing for segmentation analysis.

Every stage here exposes ONE guarded entry point (``analyze_frame_item`` lives
in ``core.analysis``; ``render_frame_item`` and ``render_instance_item`` live
here) that the worker AND the pipeline's sequential loop both call. The workers
used to catch ``Exception`` while the sequential loops caught nothing, so which
behaviour a run got depended on the core count ``resolve_workers`` picked.
"""
from rsforge.common.frame_drops import guarded_item
from rsforge.common.parallel import (  # noqa: F401
    WorkerPoolDied, resolve_workers, run_parallel,
)
from rsforge.segmentation.core.colors import ThemeConfig


# ── Data collection worker ──────────────────────────────────────────────────

def _analyze_frame_worker(args: tuple) -> dict:
    """Worker: analyze a single frame. Returns per-frame results for the merge.

    The same ``analyze_frame_item`` the sequential collector calls, so the two
    cannot drift; the narrowing and the guard both live there.
    """
    from rsforge.segmentation.core.analysis import analyze_frame_item
    return analyze_frame_item(*args)


def collect_sequence_parallel(sensor_dir: str, instance_map: dict, class_names: dict,
                              frames: list[int], semantic_dir: str, instance_dir: str,
                              has_semantic: bool, has_instance: bool,
                              workers: int = 1) -> dict:
    """Collect and merge every frame's analysis in a worker pool.

    The parallel twin of
    :func:`~rsforge.segmentation.core.analysis.collect_sequence_data`; the
    results are merged in frame order. If the pool dies, the frames that did
    return are kept and each lost frame becomes a frame error.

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
        The class-id subfolder.
    instance_dir : str
        The instance subfolder.
    has_semantic : bool
        Analyse the class ids.
    has_instance : bool
        Analyse the instances.
    workers : int
        The worker count. Default 1.

    Returns
    -------
    dict
        The sequence data of
        :func:`~rsforge.segmentation.core.analysis.merge_frame_results`.
    """
    work_items = [
        (sensor_dir, frame, class_names, instance_map,
         semantic_dir, instance_dir, has_semantic, has_instance)
        for frame in frames
    ]

    try:
        raw_results = run_parallel(_analyze_frame_worker, work_items,
                                   workers=workers, label="collect", quiet=True)
    except WorkerPoolDied as died:
        # A worker was killed at OS level (2026-08-13: this lane died 30.8 s in
        # and wrote nothing). Keep every frame that finished and turn the rest
        # into the SAME error shape a frame that failed inside its worker
        # produces, so merge_frame_results routes them to `frame_errors` and the
        # lane reports and exits non-zero through the path that already exists.
        # Degrading to "analysed what it could, named what it lost" beats an
        # abort that discards both.
        raw_results = list(died.results)
        for i in died.missing:
            raw_results[i] = {"frame": frames[i], "success": False,
                              "error_path": "",
                              "error": "worker pool died before this frame returned"}
        print(f"  WARNING: {died}", flush=True)

    # Sort back to frame order
    raw_results.sort(key=lambda r: r["frame"])

    # Merge via the shared accumulator (single source of truth, see seg#3).
    from rsforge.segmentation.core.analysis import merge_frame_results
    return merge_frame_results(raw_results, frames, class_names, instance_map,
                               has_semantic, has_instance)


# ── Frame overlay worker ────────────────────────────────────────────────────
#
# Each of a frame's three overlays is guarded SEPARATELY, and each carries its
# own output path in its identity. One guard around all three named a single
# path for whichever sub-render failed, so a failed INSTANCE overlay was recorded
# as the CLASS overlay -- a file that exists on disk. A drop whose path points at
# a file that is present is worse than one with no path: it sends the reader to
# the wrong artifact.

def _render_class_overlay(sensor_dir: str, frame: int, cls_path,
                          class_colors: dict, class_names: dict,
                          semantic_dir: str, theme) -> dict:
    from rsforge.segmentation.renderers.frames import render_frame_class_overlay
    render_frame_class_overlay(sensor_dir, frame, cls_path, class_colors,
                               class_names, semantic_dir, theme)
    return {"success": True}


def _render_instance_overlay(sensor_dir: str, frame: int, ins_path,
                             instance_map: dict, instance_colors: dict,
                             instance_dir: str, theme) -> dict:
    from rsforge.segmentation.renderers.frames import render_frame_instance_overlay
    render_frame_instance_overlay(sensor_dir, frame, ins_path, instance_map,
                                  instance_colors, instance_dir, theme)
    return {"success": True}


def _render_actor_overlay(sensor_dir: str, frame: int, act_path,
                          instance_map: dict, instance_colors: dict,
                          instance_dir: str, theme) -> dict:
    from rsforge.segmentation.renderers.frames import render_frame_actor_overlay
    render_frame_actor_overlay(sensor_dir, frame, act_path, instance_map,
                               instance_colors, instance_dir, theme)
    return {"success": True}


def render_frame_item(sensor_dir: str, frame: int, cls_path: str | None,
                      ins_path: str | None, act_path: str | None,
                      class_colors: dict, class_names: dict, instance_map: dict,
                      instance_colors: dict, semantic_dir: str,
                      instance_dir: str, theme: ThemeConfig) -> dict:
    """One frame's overlays under the per-item guard (ADR 0007).

    ``pipeline``'s sequential loop calls this directly and ``_render_frame_worker``
    calls it after building the theme its process cannot be handed. The first
    failure returns immediately: the remaining overlays were never attempted
    before this commit either (the exception aborted them), and the frame is one
    drop however many of its outputs are missing.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    frame : int
        The frame number.
    cls_path : str | None
        The class overlay PNG to write, or None to skip it.
    ins_path : str | None
        The instance overlay PNG to write, or None to skip it.
    act_path : str | None
        The actor overlay PNG to write, or None to skip it.
    class_colors : dict
        ``{class_id: (r, g, b)}``, 0-255.
    class_names : dict
        ``{class_id: name}``.
    instance_map : dict
        The loaded instance map.
    instance_colors : dict
        ``{instance_id: (r, g, b)}``, 0-255.
    semantic_dir : str
        The class-id subfolder.
    instance_dir : str
        The instance subfolder.
    theme : ThemeConfig
        The plot theme and resolution.

    Returns
    -------
    dict
        ``{"frame": n, "success": True}``, or the failure dict of the first
        overlay that failed (``frame``, ``output_path``, ``success`` False,
        ``error``, ``error_path``).
    """
    jobs = []
    if cls_path:
        jobs.append((cls_path, _render_class_overlay,
                     (sensor_dir, frame, cls_path, class_colors, class_names,
                      semantic_dir, theme)))
    if ins_path:
        jobs.append((ins_path, _render_instance_overlay,
                     (sensor_dir, frame, ins_path, instance_map,
                      instance_colors, instance_dir, theme)))
    if act_path:
        jobs.append((act_path, _render_actor_overlay,
                     (sensor_dir, frame, act_path, instance_map,
                      instance_colors, instance_dir, theme)))

    for output_path, render, render_args in jobs:
        result = guarded_item(render, *render_args,
                              identity={"frame": frame,
                                        "output_path": str(output_path)})
        if not result.get("success"):
            return result
    return {"frame": frame, "success": True}


def _worker_theme(dark_mode: bool, dpi: int) -> dict:
    """Per-process matplotlib + theme setup (a worker cannot be handed a theme).

    Guarded like any other payload: this used to sit inside the single ``try``
    the worker had, and an import failure here is still that frame's failure
    rather than a reason to abort the pool.
    """
    import matplotlib
    matplotlib.use('Agg')
    from rsforge.segmentation.core.colors import ThemeConfig
    return {"theme": ThemeConfig(dark_mode=dark_mode, dpi=dpi), "success": True}


def _render_frame_worker(args: tuple) -> dict:
    """Worker: render class + instance overlays for a single frame."""
    (sensor_dir, frame, cls_path, ins_path, act_path, class_colors, class_names,
     instance_map, instance_colors, semantic_dir, instance_dir, dark_mode, dpi) = args

    setup = guarded_item(_worker_theme, dark_mode, dpi, identity={"frame": frame})
    if not setup.get("success"):
        return setup

    return render_frame_item(sensor_dir, frame, cls_path, ins_path, act_path,
                             class_colors, class_names, instance_map,
                             instance_colors, semantic_dir, instance_dir,
                             setup["theme"])


def render_frames_parallel(work_items: list[tuple], workers: int,
                           label: str = "frames", quiet: bool = False) -> list[dict]:
    """Render the frame overlays in a worker pool.

    Results are the caller's to record: discarding them is how a failed
    render left no trace until 2026-08-25.

    Parameters
    ----------
    work_items : list[tuple]
        Per frame, :func:`render_frame_item`'s arguments with ``theme``
        replaced by ``dark_mode, dpi``.
    workers : int
        The worker count.
    label : str
        The label in progress messages. Default ``"frames"``.
    quiet : bool
        Suppress progress output. Default False.

    Returns
    -------
    list[dict]
        :func:`render_frame_item`'s result per item (or the theme setup's
        failure dict), in submission order.

    Raises
    ------
    WorkerPoolDied
        If a worker process dies.
    """  # noqa: DOC502 -- propagates from run_parallel
    return run_parallel(_render_frame_worker, work_items, workers=workers,
                        label=label, quiet=quiet)


# ── Instance mask/crop worker ───────────────────────────────────────────────

def _render_mask(sensor_dir: str, iid: int, frame: int, mask_path,
                 instance_dir: str) -> dict:
    from rsforge.segmentation.renderers.instances import render_instance_mask
    render_instance_mask(sensor_dir, iid, frame, mask_path, instance_dir)
    return {"success": True}


def _render_crop(sensor_dir: str, iid: int, frame: int, crop_path,
                 class_colors: dict, semantic_dir: str,
                 instance_dir: str) -> dict:
    from rsforge.segmentation.renderers.instances import render_instance_crop
    render_instance_crop(sensor_dir, iid, frame, crop_path, class_colors,
                         semantic_dir, instance_dir)
    return {"success": True}


def render_instance_item(sensor_dir: str, iid: int, frame: int, mask_path: str,
                         crop_path: str | None, class_colors: dict, semantic_dir: str,
                         instance_dir: str) -> dict:
    """One (instance, frame) pair under the per-item guard (ADR 0007).

    The mask and the crop are guarded separately, for the same reason the three
    frame overlays are: each names the file it was writing, so the recorded path
    is the one now missing. The failure is per instance; the DROP is per frame
    (``record_item_failures`` uses ``record_unique``), because one unreadable
    raster fails every instance on that frame.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    iid : int
        The instance id.
    frame : int
        The frame number.
    mask_path : str
        The mask PNG to write.
    crop_path : str | None
        The crop PNG to write, or None to skip it.
    class_colors : dict
        ``{class_id: (r, g, b)}``, 0-255.
    semantic_dir : str
        The class-id subfolder.
    instance_dir : str
        The instance subfolder.

    Returns
    -------
    dict
        ``iid``, ``frame``, ``output_path`` and ``success`` True; or the
        failure dict of whichever of the two failed first.
    """
    identity = {"iid": iid, "frame": frame}

    result = guarded_item(_render_mask, sensor_dir, iid, frame, mask_path,
                          instance_dir,
                          identity={**identity, "output_path": str(mask_path)})
    if not result.get("success") or not crop_path:
        return result

    return guarded_item(_render_crop, sensor_dir, iid, frame, crop_path,
                        class_colors, semantic_dir, instance_dir,
                        identity={**identity, "output_path": str(crop_path)})


def _render_instance_worker(args: tuple) -> dict:
    """Worker: render mask + crop for one instance at one frame."""
    return render_instance_item(*args)


def render_instances_parallel(work_items: list[tuple], workers: int,
                              quiet: bool = False) -> list[dict]:
    """Render the per-instance masks and crops in a worker pool.

    Parameters
    ----------
    work_items : list[tuple]
        :func:`render_instance_item`'s arguments, per (instance, frame).
    workers : int
        The worker count.
    quiet : bool
        Suppress progress output. Default False.

    Returns
    -------
    list[dict]
        :func:`render_instance_item`'s result per item, in submission order.

    Raises
    ------
    WorkerPoolDied
        If a worker process dies.
    """  # noqa: DOC502 -- propagates from run_parallel
    return run_parallel(_render_instance_worker, work_items, workers=workers,
                        label="instances", quiet=quiet)
