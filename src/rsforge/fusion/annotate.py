"""Bounding-box annotation: v1 raster copy and v2 metadata projection.

The v2 path projects oriented world OBBs, so it also serves misaligned targets.

Draws the segmentation lane's per-instance 2D boxes onto another camera's frames,
emitting **canonical annotation data** (per-frame JSON) + a QA **overlay** PNG.
Aligned targets keep the raster copy (the accuracy ceiling) and gain metadata
``box_3d``; misaligned targets with a published camera model get everything from
the metadata projection path.

Reads only published lane output (``raw_instance/*.png``, ``instance_map.json``,
target ``rgb/*.png``) + capture-input geometry (per-frame extrinsics, intrinsics,
timestamps, TrackedActors) — no lane internals (Lane Doctrine §6.3).

Design: the lane's TECHNICAL.md and README.md
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Optional, Sequence, Union

from rsforge.common.capture_reader import camera_model, capture_end_ns
from rsforge.common.config import load_frame_metadata, metadata_cache
from rsforge.common.discovery import discover_frames, frame_number_from_stem
from rsforge.common.frame_drops import DropLedger, FrameDecodeError, STAGE_READ
from rsforge.common.instance_map import read_instance_map
from rsforge.common.manifest import make_frame_row, write_frame_manifest_rows
from rsforge.common.parallel import progress_filter
from rsforge.fusion.actors import load_session_tracking
from rsforge.fusion.annotate_filters import (_keep, _validate_filters,
                                             capture_class_list)
from rsforge.fusion.annotate_overlay import (_DRAW_CHOICES, _OverlayQueue,
                                             _overlay_dirs,
                                             _validate_label_fields)
from rsforge.fusion.annotate_prepare import _prepare_all
from rsforge.fusion.annotate_rows import (_metadata_rows, _raster_annotations,
                                          _raster_row, _translate_row)
from rsforge.fusion.annotate_streams import _decoded_rasters, _read_per_frame
from rsforge.fusion.annotate_targets import (_annotatable, _capture_sensors,
                                             _expand_units,
                                             _find_segmentation_dir,
                                             _qualified, _source_scope,
                                             select_targets)
from rsforge.scenecapturecube.api import COMBINED_VIEWS, FACE_NAMES, tile_origin


# Schema version stamped on every per-frame record and on _index.json. Bump when
# a key's MEANING changes or a key is removed; adding a key is not a bump.
# 2 (RS ADR-0034): the two per-frame time keys were replaced by
# ``capture_start_ns``/``capture_end_ns``.
SCHEMA_VERSION = 2


def _frame_pose(sensor_dir, frame: int) -> Optional[dict]:
    """Read the frame's capture-time ``extrinsics`` block, for a manifest row.

    Same field ``common.manifest.build_frame_rows`` joins; read through
    ``load_frame_metadata`` so it is a cache hit inside ``metadata_cache()``.
    """
    meta = load_frame_metadata(sensor_dir, frame)
    return meta.get("extrinsics") if meta else None


def _frame_record(p: dict, inst, seg_dir, tf: int, rows: list,
                  write_image: bool, extra: dict) -> dict:
    """Build one canonical per-frame annotation record (spec §6).

    The embedded ``camera`` block makes annotations/ self-describing — a
    downstream KITTI/COCO converter needs nothing but this directory.
    """
    cam = p["cam"]
    return {"schema_version": SCHEMA_VERSION,
            "frame": tf,
            "capture_start_ns": p["tgt_win"][tf][0],
            "capture_end_ns": p["tgt_win"][tf][1],
            "tracked_frame": p["joins"].get(tf),
            "image_size": [cam["width"], cam["height"]],
            "source_sensor": Path(seg_dir).name,
            "target_sensor": inst.path.name,
            "target_actor": inst.actor,
            "target_stream": p["data_sub"],
            "overlay_stream": p["overlay_sub"] if write_image else None,
            "alignment": p["alignment"],
            "camera": (None if p["path"] == "combined" else
                       {"intrinsics": {k: cam[k] for k in ("fx", "fy", "cx", "cy")},
                        "extrinsics_4x4": [float(x)
                                           for x in p["pose_fn"](tf).reshape(-1)]}),
            **extra,
            "annotations": rows}


def _cached_metadata_reads(fn):
    """Run ``fn`` with :func:`metadata_cache` active — the whole body, once.

    A decorator rather than a ``with`` indenting the whole body: same scope
    (entry to return, cleared in the context manager's ``finally``), a diff a
    reviewer can read, and ``functools.wraps`` keeps the signature intact for
    callers and for ``inspect``.

    This is the ONLY opt-in. ``fuse-annotate`` is a single sequential pass in the
    parent process — the overlay render workers were measured 2026-08-18 taking
    zero metadata reads (3 renders, 3 child pids, 0 reads outside the parent) —
    so the cache never crosses a process boundary and no other command's
    behaviour changes.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with metadata_cache():
            return fn(*args, **kwargs)
    return wrapper


@_cached_metadata_reads
def run_annotate(session_dir: Union[str, Path], out_dir: Union[str, Path], *,
                 source_sensor: Optional[str] = None,
                 target_sensors: Sequence[str] = (),
                 all_targets: bool = False,
                 target_stream: Optional[str] = None,
                 overlay_stream: Optional[str] = None,
                 box_source: str = "auto",
                 exclude_actors: Sequence[str] = (),
                 exclude_classes: Sequence[str] = (),
                 classes: Sequence[str] = (),
                 actors: Sequence[str] = (),
                 instances: Sequence[str] = (),
                 components: Sequence[str] = (),
                 min_pixels: int = 0,
                 min_bbox_area: int = 0,
                 mask_tint: bool = False,
                 label: Sequence[str] = (),
                 draw: Sequence[str] = ("2d",),
                 lane_output: Optional[str] = None,
                 tolerance_ns: Optional[int] = None,
                 start_frame: Optional[int] = None,
                 limit: Optional[int] = None,
                 write_image: bool = True,
                 workers: Optional[int] = None,
                 quiet: bool = False) -> dict:
    """Annotate targets with seg-raster boxes and/or projected metadata OBBs.

    Raster boxes go onto aligned targets, projected OBBs onto any target with
    a published camera model. Spec §4-§8.

    Output mirrors the capture: ``<out>/<Actor>/<Sensor>/annotations/<stream>/``
    (keyed by DATA stream — a flat annotations/ silently clobbers multi-stream
    sensors, spec §7 fence) + one ``<overlay_stream>_<draw mode>/`` per
    requested ``--draw`` mode (``_2d`` by default, then ``_3d``/``_2d3d``; there
    is no bare ``<overlay_stream>/`` folder any more) + a per-sensor
    ``_summary.json`` (streams keyed the same way) + a run-level ``_index.json``.

    ``start_frame``/``limit`` SLICE the run, in TARGET frame numbers. A slice
    writes frame-keyed files into the same tree without collision, but every
    closing file it writes -- ``_summary.json``, ``_index.json``, every
    ``_frame_manifest.json`` -- describes only the slice, so two slices do not
    merge into one tree that describes the union. The index says so
    (``partial``/``frame_range``); a resume that would make the closing files
    whole-run is I071, deliberately not this.

    Every usage error (an unknown ``box_source``, ``--label`` field or
    ``--draw`` mode, a filter token this capture cannot match) raises before
    any per-target work. A target that fails to prepare is recorded as
    ``error`` when it was named (``target_sensors``, or the one-camera
    default) and ``skipped`` when it was discovered (``all_targets``); the
    run goes on either way. A frame whose source raster or overlay image will
    not decode is a named drop, reported at the end.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session; it must hold exactly one segmentation sensor
        unless ``source_sensor`` names one. TrackedActors is found from here
        either way.
    out_dir : Union[str, Path]
        Output root, created if absent.
    source_sensor : Optional[str]
        The segmentation sensor that drives the boxes, ``Sensor`` or
        ``Actor/Sensor``, resolved as a target name is (exactly one match)
        and refused when it is not a segmentation sensor. It bounds the
        targets by its actor: ``all_targets`` and the default take that
        actor's cameras only, and a named target on another actor is
        refused. Default None: the capture's one segmentation sensor, with
        targets from every actor.
    target_sensors : Sequence[str]
        Targets named ``Sensor`` or ``Actor/Sensor``. Default (): the one
        planar RGB camera.
    all_targets : bool
        Every annotatable camera, the segmentation sensor included; not with
        ``target_sensors``. Default False.
    target_stream : Optional[str]
        The data stream (subfolder) to annotate; None takes the kind's
        default, and every declared face for a cube. A cube's combined view
        (cross/strip) needs ``lane_output``. Default None.
    overlay_stream : Optional[str]
        The stream the overlay is drawn on; None takes the kind's default (or
        ``target_stream`` when that is given). Default None.
    box_source : str
        ``auto`` (raster when aligned, else metadata), ``raster`` or
        ``metadata``. Default ``auto``.
    exclude_actors : Sequence[str]
        Actor names or globs whose rows are dropped. Default ().
    exclude_classes : Sequence[str]
        Class names, ids, id ranges or name globs whose rows are dropped.
        Default ().
    classes : Sequence[str]
        Class tokens, as ``exclude_classes``, to keep. Default ().
    actors : Sequence[str]
        Actor names or globs to keep. Default ().
    instances : Sequence[str]
        Instance ids or inclusive id ranges to keep. Default ().
    components : Sequence[str]
        Component names or globs to keep. Default ().
    min_pixels : int
        Drop raster rows with fewer mask pixels; nonzero raises when a target
        takes the metadata or combined path. Default 0.
    min_bbox_area : int
        Drop rows whose ``bbox_2d`` area is smaller, px². Default 0.
    mask_tint : bool
        Tint each instance's mask in the overlays (raster path). Default
        False.
    label : Sequence[str]
        Row fields drawn as each box's label; () draws ``actor_name`` and
        ``class_name``. Default ().
    draw : Sequence[str]
        Overlay renderings, one folder each: ``2d``, ``3d``, ``2d3d``.
        Default ``("2d",)``.
    lane_output : Optional[str]
        The ``-o`` of a scenecapturecube lane run, for a combined view.
        Default None.
    tolerance_ns : Optional[int]
        Largest seg/target ``capture_end_ns`` gap, ns; None is 0, an exact
        match. Default None.
    start_frame : Optional[int]
        Skip target frames numbered below this. Default None.
    limit : Optional[int]
        Take at most this many frames per target, after ``start_frame``.
        Default None.
    write_image : bool
        Render the overlay PNGs. Default True.
    workers : Optional[int]
        Workers for the raster decode and the overlay renders; None takes
        :func:`~rsforge.common.parallel.resolve_workers`' default. Default
        None.
    quiet : bool
        Suppress progress lines and notices. Default False.

    Returns
    -------
    dict
        The ``_index.json`` content: the run's settings, filters and class
        list, ``partial`` / ``frame_range``, one record per target and the
        ``totals``.

    Raises
    ------
    ValueError
        On a usage error, a capture with no instance frames, a combined view
        without ``lane_output``, or ``min_pixels`` with a metadata or combined
        target (and from target selection: no segmentation sensor, or
        several and none named; an unknown or ambiguous name; a
        ``source_sensor`` that is not a segmentation sensor; a named target
        on another actor than the named source; no default camera).
    """
    label_fields, draw = _validate_run_options(box_source, label, draw)

    # ONE discovery walk for the whole run. The three consumers below
    # (_find_segmentation_dir, select_targets, and the default-path
    # candidates notice) each used to walk the capture themselves --
    # three identical walks, and on a large capture over NFS that was
    # minutes of silence apiece. Threaded explicitly rather than cached:
    # a module-level memo would outlive the run and leak between the
    # in-process main() calls the test harness makes.
    sensors = _capture_sensors(session_dir)
    seg_dir = _find_segmentation_dir(session_dir, sensors, source_sensor)

    # A usage error raises BEFORE any per-target or per-frame work (explicitness
    # rule). Both universes come from the capture's own files.
    _imap = read_instance_map(seg_dir)
    class_list = capture_class_list(seg_dir)
    resolved = _validate_filters(class_list, _imap.actors, classes=classes,
                                 exclude_classes=exclude_classes,
                                 exclude_actors=exclude_actors,
                                 actors_filter=actors,
                                 instances_map=_imap.instances,
                                 instances_filter=instances,
                                 components=components)
    if not quiet:
        for note in resolved.notes:
            print(f"note: {note}")

    targets, explicit = select_targets(session_dir, seg_dir, target_sensors,
                                       all_targets, instances=sensors,
                                       source_sensor=source_sensor)
    if not quiet and not all_targets and not target_sensors:
        _announce_default_selection(
            _source_scope(sensors, seg_dir, source_sensor), seg_dir, targets)

    units = _expand_units(targets, target_stream, overlay_stream)

    seg_frames = discover_frames(seg_dir, "raw_instance", ("png",))
    if not seg_frames:
        raise ValueError(f"no instance frames under {seg_dir}/raw_instance "
                         "(is bEnableInstanceOutput on?)")
    seg_ts = _read_per_frame("reading segmentation timestamps", seg_frames,
                             lambda f: capture_end_ns(seg_dir, f), quiet)
    seg_cam = camera_model(seg_dir)
    imap = _imap.instances          # already read for filter validation
    tracking = load_session_tracking(session_dir, seg_dir, quiet=quiet)

    # Already EXPANDED by _validate_filters: `_keep` sees plain sets and never
    # learns that a glob or a range existed.
    excluded_actors = resolved.exclude_actors
    excluded_classes = resolved.exclude_classes
    keep_classes = resolved.classes
    keep_actors = resolved.actors
    keep_instances = resolved.instances
    keep_components = resolved.components
    tol = 0 if tolerance_ns is None else int(tolerance_ns)
    out = Path(out_dir)

    def keep(ann: dict) -> bool:
        return _keep(ann, exclude_actors=excluded_actors, exclude_classes=excluded_classes,
                     classes=keep_classes, actors=keep_actors,
                     instances=keep_instances, components=keep_components,
                     min_pixels=min_pixels, min_bbox_area=min_bbox_area)

    if target_stream in COMBINED_VIEWS and not lane_output:
        raise ValueError(
            f"{target_stream!r} is produced by the cube LANE, not the capture: "
            "pass --lane-output <the -o directory of a scenecapturecube-"
            "analysis run> (run the lane first)")

    prepared, records, slice_emptied = _prepare_all(
        units, seg_dir, seg_cam, seg_ts, tracking, explicit=explicit,
        box_source=box_source, tolerance_ns=tolerance_ns,
        start_frame=start_frame, limit=limit, write_image=write_image,
        lane_output=lane_output, quiet=quiet)

    # --min-pixels counts MASK pixels; the metadata path has none. A silent
    # no-op filter would give a different label set per sensor (spec §8).
    if min_pixels and any(p["path"] in ("metadata", "combined") for p in prepared):
        raise ValueError(
            "--min-pixels counts segmentation-mask pixels, which the metadata "
            "path does not have; use --min-bbox-area (px², defined on both paths)")

    tally = _Tally(prepared, out, seg_dir, write_image=write_image, quiet=quiet)
    overlays = _OverlayQueue(draw=draw, mask_tint=mask_tint,
                             label_fields=label_fields, workers=workers,
                             quiet=quiet, dropped=tally.dropped)

    _annotate_raster(prepared, tally, overlays, seg_dir=seg_dir, imap=imap,
                     tracking=tracking, keep=keep, workers=workers, quiet=quiet,
                     write_image=write_image)
    _annotate_metadata(prepared, tally, overlays, imap=imap, tracking=tracking,
                       keep=keep, write_image=write_image)
    _annotate_combined(prepared, tally, overlays, imap=imap, tracking=tracking,
                       keep=keep, write_image=write_image)

    # Close the \r-rewritten progress line before anything else prints, or the
    # next line lands on top of it in a terminal.
    if not quiet and tally.done_units:
        print()

    # ── overlays: the one stage that fans out ──────────────────────────────
    overlays.flush(force=True)
    if write_image and not quiet and overlays.frames:
        print(f"Rendered {overlays.images} overlay image(s) from "
              f"{overlays.frames} source frame(s).")

    filters = {**resolved.record, "min_pixels": min_pixels,
               "min_bbox_area": min_bbox_area}

    _write_summaries(prepared, tally, out, session_dir=session_dir,
                     seg_dir=seg_dir, tol=tol, filters=filters)
    _write_frame_manifests(prepared, tally, out, draw=draw,
                           write_image=write_image)

    index = _build_index(prepared, records, tally, session_dir=session_dir,
                         seg_dir=seg_dir, all_targets=all_targets,
                         target_sensors=target_sensors, box_source=box_source,
                         draw=draw, label_fields=label_fields,
                         mask_tint=mask_tint, tol=tol, filters=filters,
                         class_list=class_list, slice_emptied=slice_emptied)
    out.mkdir(parents=True, exist_ok=True)
    (out / "_index.json").write_text(json.dumps(index, indent=2, sort_keys=True))

    _report_run_drops(tally)
    return index


# ── run_annotate's steps, in the order it calls them ───────────────────────

def _validate_run_options(box_source: str, label: Sequence[str],
                          draw: Sequence[str]) -> tuple[tuple, list]:
    """Check the usage errors that need no capture.

    Those are ``box_source``, ``--label`` and ``--draw``. Returns
    ``(label_fields, draw)``, draw deduplicated in order.
    """
    if box_source not in ("auto", "raster", "metadata"):
        raise ValueError(f"unknown box_source {box_source!r} "
                         "(choose auto, raster or metadata)")
    label_fields = _validate_label_fields(label)
    draw = list(dict.fromkeys(draw))          # dedupe, keep order
    bad = [d for d in draw if d not in _DRAW_CHOICES]
    if bad:
        raise ValueError(f"unknown draw rendering(s) {bad} "
                         f"(choose from {list(_DRAW_CHOICES)})")
    return label_fields, draw


def _announce_default_selection(sensors, seg_dir, targets) -> None:
    """Say what the default selected and what it did not, BEFORE the work.

    The default selects ONE camera out of however many the capture offers, and
    said so nowhere the user would see: an owner ran the bare command on a
    3-camera capture (2026-08-20), got one annotated, and reasonably read the
    other two as broken. They were not — `--list-targets` reported all three
    aligned. So SAY what was selected and what was not, BEFORE the work rather
    than after (cli_annotate prints its `Source:` line from the returned index,
    by which point the run is already paid for).

    A printed NOTICE, never a prompt: the harness runs main() in-process and
    run-all pipes stdout, and a prompt on a lane CLI's default path hangs both.

    "candidates", not "targets that will work" — _annotatable filters on KIND
    and does not probe alignment, so one of them may still fail its guard. The
    second discovery walk is paid ONLY here, on the default path, immediately
    before a full annotation run that costs orders of magnitude more.

    ``sensors`` is the selection's scope (``_source_scope``): under
    ``--source-sensor`` only that actor's, the same set ``--all-targets``
    would then run.
    """
    cands = _annotatable(sensors, seg_dir)
    others = sorted(_qualified(i) for i in cands
                    if i.path not in {t.path for t in targets})
    if others:
        print(f"Targets: {len(targets)} of {len(cands)} candidates — "
              "the one planar RGB camera (default).")
        print(f"         Not selected: {', '.join(others)}")
        print(f"         Use --all-targets for all {len(cands)}, "
              "or --list-targets to inspect them.")


class _Tally:
    """Per-target accumulators for one run, plus ``emit``.

    ``emit`` is the ONE place a frame's annotation record is written. ``pi``
    is the target's index in ``prepared``.

    Parameters
    ----------
    prepared : list
        The prepared targets, one accumulator slot each.
    out : Path
        The output root.
    seg_dir : Path
        The segmentation sensor, named in every record.
    write_image : bool
        Whether overlays are written (sets each record's ``overlay_stream``).
    quiet : bool
        Suppress the ``annotating: i/N`` progress line.
    """

    def __init__(self, prepared: list, out: Path, seg_dir: Path, *,
                 write_image: bool, quiet: bool):
        self._out = out
        self._seg_dir = seg_dir
        self._write_image = write_image
        self._quiet = quiet
        self.counts = [{} for _ in prepared]
        self.rosters: list[dict] = [{} for _ in prepared]
        self.totals = [0] * len(prepared)
        self.missing = [[] for _ in prepared]
        # Beside `missing`, and deliberately NOT folded into it: a frame whose
        # overlay source was ABSENT is not a drop (discovery never enumerated it),
        # while one that was present and would not decode is (Doctrine §4.2). Both
        # subtract from the manifest rows; only this one makes the run exit non-zero.
        self.dropped = [DropLedger() for _ in prepared]
        self.culled_behind = [0] * len(prepared)
        self.culled_offscreen = [0] * len(prepared)
        self.culled_absent = [0] * len(prepared)

        # Progress over the ANNOTATION pass. Every fusion tool printed only its final
        # summary, so a run was indistinguishable from a hang — owner-reported
        # 2026-08-05 after fuse-annotate sat silent ~1 min on 447 frames, steer
        # "MINIMAL, a periodic X/N". The unit is one (target, frame) pair, counted in
        # emit() because that is the single place all three paths (raster fan-out,
        # metadata, combined) converge; the raster loop's own iteration is over
        # SOURCE frames, which is not what a reader is waiting on when several
        # targets share one. The overlay stage reports separately, after this.
        self.total_units = sum(len(p["pairs"]) if p["path"] == "raster"
                               else len(p["joined"]) for p in prepared)
        self._should_report = progress_filter(self.total_units)
        self.done_units = 0

    def emit(self, pi, p, tf, rows, extra) -> Path:
        inst = p["inst"]
        base_dir = self._out / inst.actor / inst.path.name
        record = _frame_record(p, inst, self._seg_dir, tf, rows,
                               self._write_image, extra)
        ann_dir = base_dir / "annotations" / p["data_sub"]
        ann_dir.mkdir(parents=True, exist_ok=True)
        (ann_dir / f"{tf:06d}.json").write_text(json.dumps(record, indent=2))
        self.counts[pi][tf] = len(rows)
        self.totals[pi] += len(rows)
        for a in rows:
            self.rosters[pi].setdefault(a["instance_id"], {
                "actor_name": a["actor_name"], "class_name": a["class_name"],
                "class_id": a["class_id"]})
        self.done_units += 1
        if not self._quiet and self._should_report(self.done_units):
            print(f"\r  annotating: {self.done_units}/{self.total_units}",
                  end="", flush=True)
        return base_dir

    def cull(self, pi, behind: int, offscreen: int, absent: int) -> None:
        self.culled_behind[pi] += behind
        self.culled_offscreen[pi] += offscreen
        self.culled_absent[pi] += absent


def _annotate_raster(prepared, tally: _Tally, overlays: _OverlayQueue, *,
                     seg_dir, imap, tracking, keep, workers, quiet,
                     write_image) -> None:
    """Run the raster path: decode each seg raster ONCE, fan out (v1 invariant)."""
    plan: dict[int, list] = {}
    for pi, p in enumerate(prepared):
        if p["path"] != "raster":
            continue
        for tf, sf, dt in p["pairs"]:
            plan.setdefault(sf, []).append((pi, tf, dt))

    for sf, _boxes in _decoded_rasters(seg_dir, sorted(plan), workers, quiet):
        seg_raster = seg_dir / "raw_instance" / f"{sf:06d}.png"
        if isinstance(_boxes, FrameDecodeError):
            # One unreadable SOURCE frame loses the rows of every target paired
            # to it — that is the semantics of a fan-out, and the summary says so
            # per target rather than reporting one drop for the source. Nothing
            # is emitted for those pairs: a count without the rows it counts
            # would be exactly the short-stream lie §4.2 exists to prevent.
            #
            # `.path` off the error, on BOTH branches: BaseException's own
            # __reduce__ carries the instance __dict__, so a FrameDecodeError
            # raised in a pool worker reaches the parent with `.path` intact
            # (probed 2026-08-25 through a real ProcessPoolExecutor). The
            # pool-crossing test asserts the recorded path, so a regression here
            # reddens rather than silently naming a rebuilt guess.
            for pi, tf, _dt in plan[sf]:
                tally.dropped[pi].record(tf, _boxes.path, STAGE_READ)
            continue
        anns = _raster_annotations(_boxes, imap, keep)

        for pi, tf, dt in plan[sf]:
            p = prepared[pi]
            jf = p["joins"].get(tf)
            m_cam = p["pose_fn"](tf) if (tracking is not None and jf is not None) else None
            rows = [_raster_row(b, p["cam"], imap, tracking, jf, m_cam)
                    for b in anns]
            base_dir = tally.emit(pi, p, tf, rows,
                                  {"source_frame": sf, "timestamp_delta_ns": int(dt)})
            if write_image:
                src = p["inst"].path / p["overlay_sub"] / f"{tf:06d}.{p['overlay_ext']}"
                if src.is_file():
                    overlays.queue(pi, src, base_dir, p["overlay_sub"], tf, rows,
                                   seg_raster=seg_raster)
                else:
                    tally.missing[pi].append(tf)


def _annotate_metadata(prepared, tally: _Tally, overlays: _OverlayQueue, *,
                       imap, tracking, keep, write_image) -> None:
    """Run the metadata path: the raster is never read (spec §4)."""
    for pi, p in enumerate(prepared):
        if p["path"] != "metadata":
            continue
        for tf, jf in p["joined"]:
            rows, behind, offs, absent = _metadata_rows(imap, tracking, jf, p["cam"],
                                                p["pose_fn"](tf), keep)
            tally.cull(pi, behind, offs, absent)
            base_dir = tally.emit(pi, p, tf, rows, {})
            if write_image:
                src = p["inst"].path / p["overlay_sub"] / f"{tf:06d}.{p['overlay_ext']}"
                if src.is_file():
                    overlays.queue(pi, src, base_dir, p["overlay_sub"], tf, rows)
                else:
                    tally.missing[pi].append(tf)


def _annotate_combined(prepared, tally: _Tally, overlays: _OverlayQueue, *,
                       imap, tracking, keep, write_image) -> None:
    """Run the combined views: six face projections onto one frozen tiling."""
    for pi, p in enumerate(prepared):
        if p["path"] != "combined":
            continue
        layout_block = {"name": p["layout"], "face_size": p["face_size"],
                        "canvas": [p["cam"]["width"], p["cam"]["height"]],
                        "tiles": {n: list(tile_origin(n, p["face_size"], p["layout"]))
                                  for n in FACE_NAMES}}
        tile_rects = {n: (x, y, x + p["face_size"], y + p["face_size"])
                      for n, (x, y) in layout_block["tiles"].items()}
        for tf, jf in p["joined"]:
            all_rows = []
            for name in FACE_NAMES:
                cam_f, pose_fn = p["faces"][name]
                rows, behind, offs, absent = _metadata_rows(imap, tracking, jf, cam_f,
                                                    pose_fn(tf), keep)
                tally.cull(pi, behind, offs, absent)
                dx, dy = tile_origin(name, p["face_size"], p["layout"])
                all_rows += [_translate_row(r, dx, dy, name) for r in rows]
            base_dir = tally.emit(pi, p, tf, all_rows, {"layout": layout_block})
            if write_image:
                src = p["overlay_src_dir"] / f"{tf:06d}.png"
                if src.is_file():
                    overlays.queue(pi, src, base_dir, p["overlay_sub"], tf, all_rows,
                                   tile_clips=tile_rects)
                else:
                    tally.missing[pi].append(tf)


def _write_summaries(prepared, tally: _Tally, out: Path, *, session_dir, seg_dir,
                     tol: int, filters: dict) -> None:
    """ONE ``_summary.json`` per sensor, streams keyed by data stream.

    Also completes each target's index entry in place (``p["entry"]`` is the
    same dict ``records`` holds), so it runs before the index is built.
    """
    by_sensor: dict[tuple, dict] = {}
    for pi, p in enumerate(prepared):
        inst = p["inst"]
        e = p["entry"]
        e["overlay_missing"] = len(tally.missing[pi])
        # Set at prepare time to the number of PAIRS planned; corrected here to
        # what emit() actually wrote. The two differ by exactly the read-stage
        # drops, and TECHNICAL.md has always defined this as "frames that
        # produced a record" -- so before this a dropped frame was counted as
        # processed, and `frames_processed` disagreed with `per_frame_counts`.
        e["frames_processed"] = len(tally.counts[pi])
        e["annotations"] = tally.totals[pi]
        e["rows_culled_behind"] = tally.culled_behind[pi]
        e["rows_culled_offscreen"] = tally.culled_offscreen[pi]
        e["rows_culled_absent"] = tally.culled_absent[pi]
        # Doctrine §4.2's own shape, from the ledger rather than re-spelled here:
        # `frames_dropped` always, `dropped_frames` only when non-zero.
        e.update(tally.dropped[pi].as_summary())
        stream_stats = {k: e[k] for k in
                        ("status", "box_source", "alignment", "overlay_stream",
                         "frames_available", "frames_processed", "frames_skipped",
                         "overlay_missing", "annotations", "rows_culled_behind",
                         "rows_culled_offscreen", "rows_culled_absent",
                         "frames_dropped")}
        if "dropped_frames" in e:
            stream_stats["dropped_frames"] = e["dropped_frames"]
        stream_stats["image_size"] = [p["cam"]["width"], p["cam"]["height"]]
        stream_stats["per_frame_counts"] = {str(k): v
                                            for k, v in sorted(tally.counts[pi].items())}
        stream_stats["instances"] = {str(k): tally.rosters[pi][k]
                                     for k in sorted(tally.rosters[pi])}
        key = (inst.actor, inst.path.name)
        s = by_sensor.setdefault(key, {
            "target": _qualified(inst), "actor": inst.actor,
            "sensor": inst.path.name, "kind": inst.kind,
            "session_dir": str(session_dir),
            "source_sensor": Path(seg_dir).name, "source_dir": str(seg_dir),
            "target_dir": str(inst.path), "tolerance_ns": tol,
            "filters": filters, "streams": {}})
        s["streams"][p["data_sub"]] = stream_stats
    for (actor, sensor), s in by_sensor.items():
        base = out / actor / sensor
        base.mkdir(parents=True, exist_ok=True)
        (base / "_summary.json").write_text(json.dumps(s, indent=2, sort_keys=True))


def _write_frame_manifests(prepared, tally: _Tally, out: Path, *, draw,
                           write_image: bool) -> None:
    """Frame manifests: one per STREAM dir (Lane Doctrine §5.3).

    annotations/<stream>/ and every <overlay_stream>_<mode>/ get the same
    `_frame_manifest.json` the eight analysis lanes write, so an overlay can
    sit on the viewer's shared timeline (it keys on capture_end_ns) and each PNG
    is tied to its annotations/*.json as one frame's pair.

    ROWS COME FROM MEMORY, NOT FROM A RE-READ. The lane-standard
    `build_frame_rows` would iterdir each stream dir and re-open
    <target>/metadata/NNNNNN.json once per frame per stream — on the owner's
    68,038-frame capture that is the per-item flat tax this command spent
    2026-08-21 removing. Nothing here needs it: counts[pi] holds exactly the
    frames emit() wrote, missing[pi] the frames whose overlay source was
    absent and dropped[pi] the frames whose overlay source would not decode
    (so counts minus both is exactly what the overlay dirs hold),
    p["tgt_win"] every target capture window, and load_frame_metadata is a
    cache HIT under _cached_metadata_reads — the same file frame_window
    already opened.
    Extra I/O for the whole feature: zero reads, one write per stream dir.

    CONSTRAINT, and the one way this goes wrong. The overlay frame set is
    DERIVED (counts − missing − dropped), not listed from disk. Each term is a
    frame that produced no PNG for a different reason: `missing` its source
    image was absent, `dropped` its source image would not decode. That stays
    exact only while every non-writing job is one of the three — an overlay
    worker REPORTS a decode failure (it is in `dropped` before this runs) and
    WorkerPoolDied still aborts before this block. If anyone ever catches
    WorkerPoolDied at the flush site to salvage a partial run, the subtraction
    stops describing what is on disk — its gaps are unattributed by
    construction — and these rows must instead be rebuilt from ONE os.scandir
    of each overlay dir (NAMES ONLY — never a per-frame stat, which is the flat
    tax this block was written to avoid).
    """
    manifested: set = set()          # two prepared pairs can share a base dir
    for pi, p in enumerate(prepared):
        inst = p["inst"]
        base = out / inst.actor / inst.path.name
        frames = sorted(tally.counts[pi])
        gone = set(tally.missing[pi]) | set(tally.dropped[pi].frames)
        streams = [(base / "annotations" / p["data_sub"], frames, "json")]
        if write_image:
            streams += [(base / sub, [f for f in frames if f not in gone], "png")
                        for sub, _d2, _d3 in _overlay_dirs(p["overlay_sub"], draw)]
        for stream_dir, stream_frames, ext in streams:
            # A pair that emitted nothing has no directory — do not create one.
            if stream_dir in manifested or not stream_dir.is_dir():
                continue
            manifested.add(stream_dir)
            # tgt_win[tf], never .get: the capture window is the ONE field this
            # manifest exists to carry, so a frame without one is a contract
            # breach that must fail loud, not a null a consumer discovers later.
            # (It cannot miss today — _frame_record already indexes tgt_win[tf]
            # before counts[pi][tf] is set, and all three prepare paths build
            # tgt_win over a superset of the emitted frames.)
            #
            # POSE is the SENSOR's extrinsics block (doctrine: pose := the
            # metadata extrinsics, the same field the cube lane's own manifests
            # carry) — for a cube FACE stream that is the sensor root pose, NOT
            # the composed per-face camera; a consumer wanting the face camera
            # reads the per-frame record's camera.extrinsics_4x4.
            rows = [make_frame_row(tf, [f"{tf:06d}.{ext}"],
                                   capture_window=p["tgt_win"][tf],
                                   pose=_frame_pose(inst.path, tf))
                    for tf in stream_frames]
            write_frame_manifest_rows(stream_dir, f"annotate_{stream_dir.name}",
                                      rows)


def _build_index(prepared, records, tally: _Tally, *, session_dir, seg_dir,
                 all_targets, target_sensors, box_source, draw, label_fields,
                 mask_tint, tol, filters, class_list, slice_emptied) -> dict:
    """Build the run-level ``_index.json`` content (written LAST: it is the marker)."""
    processed_frames = sorted({tf for c in tally.counts for tf in c})

    return {
        # First key here and in every per-frame record. (_index.json is dumped
        # with sort_keys=True, so the FILE orders it alphabetically; the source
        # order is what a reader of this dict sees.)
        "schema_version": SCHEMA_VERSION,
        "session_dir": str(session_dir),
        "source_sensor": Path(seg_dir).name,
        "source_dir": str(seg_dir),
        "selection": "all-targets" if all_targets else ("explicit" if target_sensors
                                                        else "default-rgb"),
        "box_source": box_source,
        "draw": draw,
        # What produced the OVERLAY images, not just the annotation rows: a
        # published overlay set could not previously say which label fields or
        # whether the mask tint was on. Same one-line shape for both — recording
        # one and not the other is an inconsistency with no defence.
        "label": list(label_fields),
        "mask_tint": mask_tint,
        "tolerance_ns": tol,
        "filters": filters,
        # The capture's OWN palette, copied verbatim beside the filters it
        # validates — same reason the per-frame record embeds the camera model:
        # an export directory should be self-describing, and a consumer must
        # never need our source to decode a class_id. Per-capture, never a
        # constant (the palette renumbers between captures).
        "class_list": class_list,
        # WHAT THIS RUN COVERED, always written -- both keys, on every run,
        # including the whole-capture one where the honest answer is `false`
        # over the full range. `check_output` reads them with `.get` because it
        # reads trees written before this commit; the writer never omits.
        #
        # `partial` comes from the SLICE, per target, not from comparing
        # processed to available at the end: drops also make processed < avail
        # and a dropped frame is not a narrowed frame set. `frame_range` spans
        # the frames that actually produced a record, across every target --
        # null when the run produced none.
        # `p["sliced"]`, never `.get`: all three prepare paths set it, and a
        # fourth that forgot must fail loud rather than quietly publish a slice
        # as a whole run.
        "partial": slice_emptied or any(p["sliced"] for p in prepared),
        "frame_range": ([processed_frames[0], processed_frames[-1]]
                        if processed_frames else None),
        "targets": records,
        "totals": {
            "targets_ok": sum(1 for r in records if r["status"] == "ok"),
            "targets_error": sum(1 for r in records if r["status"] == "error"),
            "targets_skipped": sum(1 for r in records if r["status"] == "skipped"),
            "annotations": sum(tally.totals),
            # The run-level total the CLI's exit code reads. Summed over targets,
            # so a source frame lost to N targets counts N times — the unit here
            # is a (target, frame) pair, the same unit `annotations` counts over.
            "frames_dropped": sum(d.count for d in tally.dropped),
        },
    }


def _report_run_drops(tally: _Tally) -> None:
    """Report the whole run's drops once, through the ledger's own method.

    ADR 0007: no second reporting mechanism. Built by re-recording rather than
    by `merge`, which de-duplicates on frame number and would fold two targets
    that lost the SAME source frame into one line.
    """
    run_drops = DropLedger()
    for d in tally.dropped:
        for frame, stage, path in d.drops:
            run_drops.record(frame, path, stage)
    run_drops.report(tally.total_units, consequence=(
        "An unreadable SOURCE frame loses the rows of every target paired to "
        "it; an unreadable TARGET frame loses only that overlay."))


def check_output(out_dir: Union[str, Path]) -> tuple[bool, list[str]]:
    """Check whether the tree at ``out_dir`` accounts for itself.

    THE INDEX IS THE MARKER. ``_index.json`` is the last file ``run_annotate``
    writes, so its presence already means "the run reached the end"; there is no
    second marker file to keep in sync. Its absence is the whole finding, and
    the only one worth printing -- everything below reads that index.

    What is checked, with an index in hand: every ``ok`` target's
    ``annotations/<stream>/`` must hold as many numeric-stem records as the
    index says were processed. That is the pair a half-finished run breaks, and
    it is the pair nobody looks at -- five failed runs on the owner's cluster
    left ~380,000 PNGs and no summary at all, detectable only by the ABSENCE of
    files (report review §2.D).

    A DROP IS NOT AN INCOMPLETENESS, and neither is a FAILED TARGET. A run that
    named its drops exited ``EXIT_DROPPED_FRAMES`` when it ran, and a run whose
    named target failed exited 1; both left a tree in which every file the index
    promises is on disk, and the index itself names what went wrong. So both are
    printed as INFORMATION and neither flips ``ok`` -- otherwise no tree from a
    lossy host could ever check out, and the check would be trained out of being
    read. A *skipped* target is not even that: discovery reporting a target it
    cannot use is routine, not a run event, so it stays silent.

    A SURPLUS IS NOT CHECKED, deliberately: a slice (``--start-frame``, plan §8)
    writes frame-keyed files into a shared tree while its index describes only
    the slice, so more files than records is a legitimate state. Fewer is not.

    A ``partial`` index is reported and is not ok: the tree is a complete run
    over PART of the frame set, never the whole capture.

    Parameters
    ----------
    out_dir : Union[str, Path]
        A ``fuse-annotate`` output root.

    Returns
    -------
    tuple[bool, list[str]]
        ``(ok, lines)``: ok is False for a missing directory, a missing or
        unparseable ``_index.json``, a partial run or a short
        ``annotations/<stream>/``; lines name each finding, failed targets
        and dropped frames included.
    """
    out = Path(out_dir)
    # A typo in OUT_DIR is a DIFFERENT problem from a dead run, and the operator
    # acts on the message: "the run did not finish" sends someone to the cluster
    # logs for a path no run was ever pointed at.
    if not out.is_dir():
        return False, [f"not a directory: {out}"]

    index_path = out / "_index.json"
    if not index_path.is_file():
        return False, ["incomplete: no _index.json (the run did not finish)"]

    # The index write is not atomic (a plain `write_text` above), so a kill lands
    # exactly here: a file that EXISTS and does not parse. Letting the decode
    # error escape would take the verdict line with it -- and the verdict line
    # always being last is this command's whole promise.
    try:
        index = json.loads(index_path.read_text())
    except ValueError:
        return False, ["incomplete: _index.json unreadable (truncated write?)"]
    ok, lines = True, []

    # Written by commit 8, read here now: a slice is a real, complete run over
    # PART of the frame set, and a consumer that took it for the whole capture
    # would be wrong in the one way this command exists to prevent.
    if index.get("partial"):
        rng = index.get("frame_range")
        # `frame_range: null` on a partial run is not a missing field: it is a
        # slice that emptied every target and produced no record at all.
        span = f"{rng[0]}–{rng[-1]}" if rng else "nothing"
        lines.append(f"partial: covers {span}")
        ok = False

    for rec in index.get("targets", []):
        status = rec.get("status")
        if status == "error":
            # Silence here was the same "looks populated" failure in a smaller
            # costume: the index says targets_error, the tree holds nothing for
            # that target, and the check printed a bare `complete`.
            lines.append(f"{rec['target']}: error — {rec.get('reason')}")
            continue
        if status != "ok":
            continue                # a skipped target promises no files
        stream = rec["target_stream"]
        ann_dir = out / rec["actor"] / rec["sensor"] / "annotations" / stream
        # Same stem rule as capture-input discovery (ADR 0001 §8.0): `_`-prefixed
        # sidecars in a stream dir are not frames and must not be counted.
        written = sum(1 for p in ann_dir.glob("*.json")
                      if frame_number_from_stem(p.stem) is not None)
        # `.get` on both this and `frames_dropped` below: THIS IS A READER of
        # trees a past run wrote, and `frames_dropped` only reached the index
        # record in 1d2d28c (2026-08-25) -- series0/1, completed 21 Aug, have an
        # index without it. A reader tolerates a key that did not exist yet; the
        # writer never omits it, which is what the drop tests pin.
        expected = rec.get("frames_processed", 0)
        if written < expected:
            lines.append(f"{rec['target']}: annotations/{stream} holds "
                         f"{written} of {expected} records")
            ok = False

        # From the INDEX, not from a second read of `_summary.json`: the same
        # dict object carries the ledger's summary into both files (`e.update(
        # dropped[pi].as_summary())`), so the per-stream block would only be a
        # slower spelling of a number already in hand.
        if rec.get("frames_dropped"):
            lines.append(f"{rec['target']}: {rec['frames_dropped']} "
                         "frame(s) dropped — see _summary.json")

    return ok, lines
