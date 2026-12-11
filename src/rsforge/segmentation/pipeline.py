"""Pipeline orchestrator for segmentation analysis image generation."""
import argparse
import numpy as np
import os
import time
from pathlib import Path

from rsforge.common import load_sensor_config, filter_frame_range
from rsforge.common.frame_drops import STAGE_READ, STAGE_RENDER
from rsforge.common.parallel import resolve_workers
from rsforge.segmentation.core.data import load_instance_map, discover_frames
from rsforge.segmentation.core.colors import (
    ThemeConfig, resolve_class_colors, resolve_class_names,
    generate_instance_colors,
)
from rsforge.segmentation.core.analysis import collect_sequence_data, drop_ledger
from rsforge.segmentation.parallel import (
    collect_sequence_parallel,
    render_frame_item, render_frames_parallel,
    render_instance_item, render_instances_parallel,
)
from rsforge.segmentation.renderers.sequence import (
    render_class_distribution, render_class_timeseries,
    render_instance_visibility, render_instance_coverage, render_instance_count,
)
from rsforge.segmentation.renderers.summary import (
    save_summary_json, render_summary_composite,
)

#: The outputs ``--only`` can select, each named by its path under the output
#: folder, exactly as written on disk; the lane renders them in this order.
#: ``_summary.json`` is not here: it carries the counts and the dropped-frame
#: ledger, so every run writes it. ``instances/`` is not here either: it has
#: its own opt-in, ``--instance-outputs``, which ``--only`` does not touch.
#: run-all's ``--keep`` validates against this tuple (``run_all_analysis``).
SELECTABLE_OUTPUTS = ("frames/class", "frames/instance", "frames/actor",
                      "sequence", "_summary.png")


def run_pipeline(sensor_dir: str, output_dir: str, args: argparse.Namespace):
    """Run the segmentation image pipeline.

    Writes the sequence plots under ``sequence/`` (class plots when the
    class-id folder exists, instance plots when the instance folder does);
    per-frame class, instance and (when some actor has several components)
    actor overlays under ``frames/`` with their frame manifests, for every
    frame or ``--sample-frames`` evenly spaced ones; with
    ``--instance-outputs``, a mask and a crop per instance per visible frame
    under ``instances/``; ``_summary.json`` and ``_summary.png``; then prints
    the summary and the drop report. With ``--only``, only the named
    :data:`SELECTABLE_OUTPUTS` are rendered; the data collection, the drop
    ledger and ``_summary.json`` run either way.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    output_dir : str
        Where the outputs go; created if absent.
    args : argparse.Namespace
        The parsed CLI arguments; ``light``, ``dpi``, ``semantic_dir``,
        ``instance_dir``, ``color_dir``, ``quiet``, ``start_frame``,
        ``end_frame``, ``max_frames``, ``workers``, ``sample_frames``,
        ``instance_outputs`` and ``only`` (None for every output, else a
        sequence of :data:`SELECTABLE_OUTPUTS` names) are read.

    Returns
    -------
    DropLedger or None
        The frames dropped at read or render (empty when none); None when
        no frame was found.
    """
    import matplotlib
    matplotlib.use('Agg')

    theme = ThemeConfig(dark_mode=not args.light, dpi=args.dpi)
    semantic_dir = args.semantic_dir
    instance_dir = args.instance_dir
    color_dir = args.color_dir
    quiet = getattr(args, 'quiet', False)
    wanted = set(SELECTABLE_OUTPUTS if args.only is None else args.only)

    def log(msg: str):
        if not quiet:
            print(msg)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Load config and metadata
    sensor_config = load_sensor_config(sensor_dir)
    instance_map = load_instance_map(sensor_dir)

    if sensor_config:
        log(f"Loaded sensor_config.json ({sensor_config.get('semantic_config', {}).get('palette', '?')} palette)")
    if instance_map:
        log(f"Loaded instance_map.json: {len(instance_map)} instances")

    # Resolve class names from all sources
    class_names = resolve_class_names(instance_map, sensor_config)

    frames = discover_frames(sensor_dir, semantic_dir, instance_dir)
    if not frames:
        print("No frames found.")
        return

    frames = filter_frame_range(frames, args.start_frame, args.end_frame,
                                args.max_frames)

    has_semantic = os.path.isdir(os.path.join(sensor_dir, semantic_dir))
    has_instance = os.path.isdir(os.path.join(sensor_dir, instance_dir))

    workers = resolve_workers(len(frames), args.workers)
    log(f"Processing {len(frames)} frames with {workers} workers...")
    log(f"  Semantic: {'yes' if has_semantic else 'no'}")
    log(f"  Instance: {'yes' if has_instance else 'no'}")
    if args.only is not None:
        log(f"  Only: {', '.join(n for n in SELECTABLE_OUTPUTS if n in wanted)}")

    # === Collect sequence data ===
    t0 = time.perf_counter()

    if workers > 1:
        data = collect_sequence_parallel(
            sensor_dir, instance_map, class_names, frames,
            semantic_dir, instance_dir, has_semantic, has_instance,
            workers=workers)
    else:
        data = collect_sequence_data(
            sensor_dir, instance_map, class_names, frames,
            semantic_dir, instance_dir)

    elapsed = time.perf_counter() - t0
    log(f"  Data collection: {elapsed:.1f}s")

    # === Drop ledger =====================================================
    # ONE ledger for the whole run, built HERE -- ahead of the render stages,
    # not just ahead of the manifest join. Order matters: a frame whose raster
    # would not decode during collection fails its render too, and `record_
    # unique` keeps the FIRST report, so the read-stage entries have to be in
    # first for the fault to be named where it actually is. Everything after
    # this point adds to this ledger, and `_summary.json` is written from it --
    # a drop cannot be visible on the console and absent from the JSON.
    dropped = drop_ledger(data)

    # Resolve colors (sensor_config > color images > generated)
    all_class_ids = sorted(data["class_pixel_counts"].keys())
    class_colors = resolve_class_colors(sensor_dir, semantic_dir, color_dir,
                                        all_class_ids, sensor_config)

    # Stable instance colors: all known IDs from instance_map + discovered in data
    all_instance_ids = sorted(set(instance_map.keys()) |
                              set(data["instance_pixel_counts"].keys()))
    instance_colors = generate_instance_colors(all_instance_ids)

    # === Sequence-level images ===
    if "sequence" in wanted:
        seq_dir = output / "sequence"
        seq_dir.mkdir(parents=True, exist_ok=True)
        log("Generating sequence plots...")

        if has_semantic:
            render_class_distribution(data, seq_dir / "class_distribution.png",
                                      class_colors, theme)
            render_class_timeseries(data, seq_dir / "class_timeseries.png",
                                    class_colors, theme)

        if has_instance:
            render_instance_visibility(data, seq_dir / "instance_visibility.png",
                                       class_colors, theme)
            render_instance_coverage(data, seq_dir / "instance_coverage.png",
                                     instance_colors, theme)
            render_instance_count(data, seq_dir / "instance_count.png", theme)

    # === Per-frame overlays ===
    render_frames = frames
    if args.sample_frames is not None:
        n_samples = min(args.sample_frames, len(frames))
        indices = np.linspace(0, len(frames) - 1, n_samples, dtype=int)
        render_frames = [frames[i] for i in indices]

    # The actor-grouped overlay is emitted ONLY when some actor actually has more
    # than one labeled component. On a 1:1 capture it would be the same image as
    # the instance overlay, and this project has already paid for shipping
    # redundant near-identical plots once (the three DVS spatial maps).
    has_multi_component = any(
        len((e.get("actor") or {}).get("instance_ids") or []) > 1
        for e in instance_map.values())

    # NOTE: an overlay left out by --only is never attempted, and that loses no
    # drop: collection, above, read every frame's raster AND its metadata inside
    # the per-frame guard, so an undecodable PNG, an undecodable metadata JSON
    # and an unusable capture time are already in the ledger at READ. The
    # manifest join below reads the metadata a second time; only a fault that
    # second read alone would see -- a transient one, or a stale PNG left in a
    # reused -o -- can go unreported when no frames folder is kept.
    want_cls = has_semantic and "frames/class" in wanted
    want_ins = has_instance and "frames/instance" in wanted
    want_act = has_instance and has_multi_component and "frames/actor" in wanted

    cls_dir = ins_dir = act_dir = None
    if render_frames and (want_cls or want_ins or want_act):
        frame_workers = resolve_workers(len(render_frames), args.workers)
        log(f"Generating per-frame overlays ({len(render_frames)} frames, "
              f"{frame_workers} workers)...")

        if want_cls:
            cls_dir = output / "frames" / "class"
            cls_dir.mkdir(parents=True, exist_ok=True)
        if want_ins:
            ins_dir = output / "frames" / "instance"
            ins_dir.mkdir(parents=True, exist_ok=True)
        if want_act:
            act_dir = output / "frames" / "actor"
            act_dir.mkdir(parents=True, exist_ok=True)

        work_items = []
        for f in render_frames:
            cls_path = str(cls_dir / f"{f:06d}.png") if cls_dir else None
            ins_path = str(ins_dir / f"{f:06d}.png") if ins_dir else None
            act_path = str(act_dir / f"{f:06d}.png") if act_dir else None
            work_items.append((
                sensor_dir, f, cls_path, ins_path, act_path,
                class_colors, data["class_names"], instance_map, instance_colors,
                semantic_dir, instance_dir, theme.dark_mode, theme.dpi,
            ))

        if frame_workers > 1:
            frame_results = render_frames_parallel(work_items, frame_workers,
                                                   label="frames", quiet=quiet)
        else:
            log_interval = max(1, len(render_frames) // 10)
            frame_results = []
            for i, item in enumerate(work_items):
                (sd, f, cls_p, ins_p, act_p, cc, cn, imap, icol,
                 semd, insd, _dark, _dpi) = item
                frame_results.append(render_frame_item(
                    sd, f, cls_p, ins_p, act_p, cc, cn, imap, icol,
                    semd, insd, theme))
                if (i + 1) % log_interval == 0:
                    log(f"  frames: {i + 1}/{len(render_frames)}")

        # A failed overlay leaves no PNG. Both paths' results are recorded here;
        # discarding them is exactly how that used to be a silent short stream.
        # Each result names the overlay it was writing (see render_frame_item).
        dropped.record_item_failures(frame_results)

    # === Frame manifests (for grid video sync) ===
    from rsforge.common.manifest import (
        build_frame_rows, write_frame_manifest_rows)
    if cls_dir:
        write_frame_manifest_rows(
            cls_dir, "segmentation_class",
            build_frame_rows(cls_dir, sensor_dir, ("png",), dropped=dropped))
    if ins_dir:
        write_frame_manifest_rows(
            ins_dir, "segmentation_instance",
            build_frame_rows(ins_dir, sensor_dir, ("png",), dropped=dropped))
    if act_dir:
        write_frame_manifest_rows(
            act_dir, "segmentation_actor",
            build_frame_rows(act_dir, sensor_dir, ("png",), dropped=dropped))

    # === Per-instance masks and crops (every visible frame) ===
    #
    # OPT-IN since 2026-08-25: this stage runs only for --instance-outputs.
    #
    # It is THE LANE'S DOMINANT COST. One work item per (instance x visible
    # frame), two PNGs each: measured on one 69k-frame capture at 617 instances
    # -> 2,183,465 observations -> 4,366,930 files, and the work-item list is
    # what drives the memory peak (29.07 GB across the pool, against 2.38 GB for
    # the whole collection phase before it). Nothing downstream reads instances/
    # — the grid video consumes frames/class and frames/instance, both written
    # earlier. A cost that large, with no in-repo consumer, is not what a bare
    # `segmentation-analysis <dir>` should buy by default.
    #
    # run_all_analysis's SENSORS table therefore passes --instance-outputs in
    # its `extra` set (the `full` profile) and nothing in `extra_primary`, so
    # `--outputs primary` — the default — skips the stage and `--outputs full`
    # opts back into it.
    if not args.instance_outputs:
        log("Skipping per-instance outputs (pass --instance-outputs to render them)")
    elif has_instance and data["instance_pixel_counts"]:
        work_items = []
        for iid, frame_pixels in data["instance_pixel_counts"].items():
            iid_str = f"{iid:06d}"
            mask_dir = output / "instances" / "mask" / iid_str
            mask_dir.mkdir(parents=True, exist_ok=True)

            crop_dir = None
            if has_semantic:
                crop_dir = output / "instances" / "crop" / iid_str
                crop_dir.mkdir(parents=True, exist_ok=True)

            for frame_num, _ in frame_pixels:
                crop_path = str(crop_dir / f"{frame_num:06d}.png") if crop_dir else None
                work_items.append((
                    sensor_dir, iid, frame_num,
                    str(mask_dir / f"{frame_num:06d}.png"), crop_path,
                    class_colors, semantic_dir, instance_dir,
                ))

        inst_workers = resolve_workers(len(work_items), args.workers)
        log(f"Generating per-instance outputs ({len(data['instance_pixel_counts'])} instances, "
              f"{len(work_items)} frames, {inst_workers} workers)...")

        if inst_workers > 1:
            inst_results = render_instances_parallel(work_items, inst_workers,
                                                     quiet=quiet)
        else:
            log_interval = max(1, len(work_items) // 10)
            inst_results = []
            for i, item in enumerate(work_items):
                inst_results.append(render_instance_item(*item))
                if (i + 1) % log_interval == 0:
                    log(f"  instances: {i + 1}/{len(work_items)}")

        # Per (instance, frame) failures, recorded once per FRAME.
        dropped.record_item_failures(inst_results)

    # === Summary ===
    log("Generating summary...")
    save_summary_json(data, output / "_summary.json", dropped)
    if "_summary.png" in wanted:
        render_summary_composite(data, output / "_summary.png", class_colors,
                                 instance_colors, theme)

    total_time = time.perf_counter() - t0
    print(f"\nDone. Output: {output}")
    print(f"  {len(frames)} frames analyzed in {total_time:.1f}s")

    # Print brief summary from the JSON we just wrote
    from rsforge.segmentation.console import print_pipeline_summary
    print_pipeline_summary(str(output / "_summary.json"))

    # The consequence is PER STAGE: the two drops mean opposite things about the
    # statistics. A read drop contributed nothing to the accumulators; a render
    # drop's frame was analysed and IS counted -- what it lost is a file. One
    # sentence for both told the reader a counted frame was missing from the
    # counts (fresh-context review, 2026-08-25).
    consequence = []
    if dropped.count_at(STAGE_READ):
        consequence.append(
            "Frames dropped at READ contributed nothing to the class/instance "
            "accumulators, so the sequence reads as if they were empty.")
    if dropped.count_at(STAGE_RENDER):
        consequence.append(
            "Frames dropped at RENDER are still counted in the statistics; "
            "what is missing is the named output file.")
    dropped.report(len(frames), consequence=" ".join(consequence))
    return dropped
