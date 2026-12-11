"""Per-target preparation: the frame-slicing rule and the path router.

The router sends each target down the raster, metadata or combined-view path
(spec §5d).

Part of ``fuse-annotate`` (:mod:`rsforge.fusion.annotate` is the orchestrator).
"""
from __future__ import annotations

from pathlib import Path

from rsforge.common.capture_reader import frame_window
from rsforge.common.discovery import discover_frames
from rsforge.fusion.annotate_streams import (_assert_aligned, _pair_by_timestamp,
                                             _read_per_frame, _resolve_streams)
from rsforge.fusion.annotate_targets import _qualified
from rsforge.fusion.camera import target_camera_model
from rsforge.scenecapturecube.api import COMBINED_VIEWS, FACE_NAMES, canvas_size


def _slice(seq, start_frame, count):
    r"""Apply THE frame-slicing rule, in ONE place (plan 2026-08-25 §8).

    ``seq`` is a list whose items lead with a TARGET frame number -- the raster
    path's ``(tf, sf, dt)`` pairs and the metadata/combined paths' ``(tf, jf)``
    joins are both keyed that way. Drop everything below ``start_frame``, then
    take at most ``count`` (the CLI's ``--limit``).

    It is one function because that truncation used to be three copies of one
    rule, one per prepare path, and copies only drift: a rule applied on the
    raster path and forgotten on the metadata path is invisible to any test that
    exercises a single path (the project's dedupe-the-RULE fence).
    ``--start-frame`` doubled that surface, so the copies went first.

    The parameter is ``count``, not ``limit``, so that the plan's own guard --
    ``grep -n "\[:limit\]" annotate*.py`` returning NOTHING -- keeps meaning
    "no site truncates the frame list outside this function". With the helper
    spelling it too, the grep could never distinguish the one legitimate site
    from a fourth copy.
    """
    if start_frame is not None:
        seq = [item for item in seq if item[0] >= start_frame]
    if count is not None:
        seq = seq[:count]
    return seq


class SliceEmptied(ValueError):
    """A slice took away every frame a target had.

    A ``ValueError`` so the router's existing error-vs-skip branch handles it
    unchanged (a NAMED target is a contract and fails the run; a discovered one
    is skipped and reported). It is TYPED because the skip branch would otherwise
    lose the one fact the tree must not lose: under ``--all-targets`` a slice
    that empties everything is routine-looking -- every target skipped, exit 0 --
    and the run would publish an EMPTY tree calling itself ``complete``. The
    router re-raises nothing; it sets the run-level flag that makes the index say
    ``partial``, which is what stops ``--check`` blessing that tree.
    """


def _slice_emptied(start_frame, limit) -> SliceEmptied:
    """Build the failure a slice raises when it leaves a target with no frames.

    Same SHAPE as the existing empty-frame-set failures ("no target frame joins
    TrackedActors on capture_end_ns"): raise, and let the router decide error-vs-skip
    by explicitness.
    """
    flags = []
    if start_frame is not None:
        flags.append(f"--start-frame {start_frame}")
    if limit is not None:
        flags.append(f"--limit {limit}")
    return SliceEmptied(f"no frames left after {' + '.join(flags)} (the frame "
                        "numbers are the TARGET stream's own)")


def _prepare_target(inst, seg_dir, seg_cam, seg_ts, tracking, *, box_source,
                    target_stream, overlay_stream, tolerance_ns, start_frame,
                    limit, write_image, lane_output=None,
                    quiet: bool = True) -> dict:
    """Resolve streams + camera model, probe alignment, ROUTE (spec §5d).

    v1's alignment guard becomes a router: its CHECKS are unchanged; only the
    failure branch moves. aligned -> raster bbox_2d (the accuracy ceiling) +
    metadata box_3d; misaligned -> everything from metadata. Explicit
    ``--box-source raster`` on a misaligned target still fails loud.
    Raises on any failure; the caller decides error-vs-skip by explicitness.
    """
    if inst.kind == "scenecapturecube" and target_stream in COMBINED_VIEWS:
        return _prepare_combined(inst, tracking, target_stream, lane_output,
                                 box_source, tolerance_ns, start_frame, limit)
    d_sub, d_exts, o_sub, o_ext = _resolve_streams(
        inst.path, inst.kind, target_stream, overlay_stream,
        need_overlay=write_image)
    cam, pose_fn = target_camera_model(inst.path, inst.kind, d_sub)
    tgt_frames = discover_frames(inst.path, d_sub, d_exts)
    if not tgt_frames:
        raise ValueError(f"no data frames under {inst.path}/{d_sub} "
                         f"(extensions {d_exts})")
    tgt_win = _read_per_frame(f"reading {_qualified(inst)} timestamps",
                              tgt_frames, lambda f: frame_window(inst.path, f),
                              quiet)
    # THE JOIN KEY is capture_end_ns, the frame's render instant (RS ADR-0034,
    # plan §1 3b) — on the target, the seg stream and TrackedActors alike. For
    # every camera end == start (an instant). A DVS frame is a WINDOW, previous
    # render -> this render: its start is the PREVIOUS tick, so joining on
    # start would pair it with the previous seg raster and the previous
    # TrackedActors pose — the wrong-tick bug the 2026-07-09 box-annotation v2 review
    # found, in a new costume.
    tgt_ts = {tf: w[1] for tf, w in tgt_win.items()}
    tol = 0 if tolerance_ns is None else int(tolerance_ns)
    pairs, seg_skipped = _pair_by_timestamp(seg_ts, tgt_ts, tol)

    aligned, align_reason = False, "no frames paired with the segmentation stream"
    if pairs:
        try:
            _assert_aligned(seg_dir, inst.path, seg_cam, cam, pairs, pose_fn)
            aligned = True
        except ValueError as exc:
            align_reason = str(exc)

    if box_source == "raster":
        if not aligned:
            raise ValueError(
                f"--box-source raster requires an aligned target: {align_reason}")
        path = "raster"
    elif box_source == "metadata":
        if tracking is None:
            raise ValueError("--box-source metadata requires session-level "
                             "TrackedActors/, and this session exports none")
        path = "metadata"
    else:  # auto
        if aligned:
            path = "raster"
        elif tracking is not None:
            path = "metadata"
        else:
            raise ValueError(
                "target is not aligned, and the session exports no "
                f"TrackedActors/ for the metadata path: {align_reason}")

    p = {"inst": inst, "cam": cam, "pose_fn": pose_fn, "path": path,
         "data_sub": d_sub, "overlay_sub": o_sub, "overlay_ext": o_ext,
         "tgt_win": tgt_win,
         "alignment": "identical" if aligned else "misaligned"}

    if path == "raster":
        available = len(pairs)
        pairs = _slice(pairs, start_frame, limit)
        if not pairs:
            raise _slice_emptied(start_frame, limit)
        frames = [tf for tf, _sf, _dt in pairs]
        p.update(pairs=pairs, frames_available=available,
                 sliced=len(pairs) < available,
                 frames_skipped=len(seg_skipped))
        p["joins"] = {tf: (tracking.join(tgt_ts[tf]) if tracking else None)
                      for tf in frames}
    else:
        joined = [(tf, tracking.join(tgt_ts[tf])) for tf in tgt_frames]
        skipped = sum(1 for _tf, jf in joined if jf is None)
        joined = [(tf, jf) for tf, jf in joined if jf is not None]
        if not joined:
            raise ValueError(
                "no target frame joins TrackedActors on capture_end_ns")
        available = len(joined)
        joined = _slice(joined, start_frame, limit)
        if not joined:
            raise _slice_emptied(start_frame, limit)
        frames = [tf for tf, _jf in joined]
        p.update(joined=joined, frames_available=available,
                 sliced=len(joined) < available, frames_skipped=skipped)
        p["joins"] = dict(joined)
    return p


def _prepare_combined(inst, tracking, layout: str, lane_output,
                      box_source: str, tolerance_ns, start_frame, limit) -> dict:
    """Prepare a combined cube view (cross/strip).

    Its pixels are LANE OUTPUT (the first rsforge-generated fusion input —
    hence --lane-output), camera models are the six published face cameras,
    and rows are per-(actor, face), translated by the lane's frozen tile
    layout (scenecapturecube.api, ADR 0003 d.7).
    """
    from rsforge.common.config import load_sensor_config

    if box_source == "raster":
        raise ValueError(f"a combined view ({layout!r}) has no raster path; "
                         "use --box-source auto or metadata")
    if tracking is None:
        raise ValueError(f"annotating {layout!r} needs session-level "
                         "TrackedActors/ (metadata path), and this session "
                         "exports none")
    frames_root = Path(lane_output) / "frames"
    tgt_frames = discover_frames(frames_root, layout, ("png",))
    if not tgt_frames:
        raise ValueError(f"no {layout} frames under {frames_root / layout} — "
                         "was the cube lane run with -o pointing there?")

    cfg = load_sensor_config(inst.path) or {}
    faces = {}
    for f in (cfg.get("faces") or []):
        if isinstance(f, dict) and f.get("subfolder") and f.get("name"):
            faces[f["name"]] = target_camera_model(inst.path,
                                                   "scenecapturecube",
                                                   f["subfolder"])
    missing = [n for n in FACE_NAMES if n not in faces]
    if missing:
        raise ValueError(f"sensor_config declares no face(s) {missing}; the "
                         "combined view needs all six published face cameras")
    face_size = faces[FACE_NAMES[0]][0]["width"]
    w, h = canvas_size(face_size, layout)

    tgt_win = {tf: frame_window(inst.path, tf) for tf in tgt_frames}
    # end, as in _prepare_target (a cube face is an instant: end == start)
    joined = [(tf, tracking.join(tgt_win[tf][1])) for tf in tgt_frames]
    skipped = sum(1 for _tf, jf in joined if jf is None)
    joined = [(tf, jf) for tf, jf in joined if jf is not None]
    if not joined:
        raise ValueError(
            "no combined-view frame joins TrackedActors on capture_end_ns")
    available = len(joined)
    joined = _slice(joined, start_frame, limit)
    if not joined:
        raise _slice_emptied(start_frame, limit)
    frames = [tf for tf, _jf in joined]

    return {"inst": inst, "path": "combined", "layout": layout, "faces": faces,
            "face_size": face_size, "cam": {"width": w, "height": h},
            "pose_fn": None, "data_sub": layout, "overlay_sub": layout,
            "overlay_ext": "png",
            "overlay_src_dir": frames_root / layout,
            "alignment": "misaligned", "joined": joined, "joins": dict(joined),
            "frames_available": available, "sliced": len(joined) < available,
            "frames_skipped": skipped,
            "tgt_win": {tf: tgt_win[tf] for tf in frames}}


def _prepare_all(units, seg_dir, seg_cam, seg_ts, tracking, *, explicit: bool,
                 box_source, tolerance_ns, start_frame, limit, write_image,
                 lane_output, quiet) -> tuple[list, list, bool]:
    """Prepare every work unit: ``(prepared, records, slice_emptied)``.

    A unit that fails to prepare is an ``error`` when the target was named and
    ``skipped`` when it was discovered (``explicit``); either way it lands in
    ``records`` (the index's ``targets``) and not in ``prepared``.
    """
    prepared, records = [], []
    slice_emptied = False
    for inst, t_stream, o_stream in units:
        entry = {"target": _qualified(inst), "actor": inst.actor,
                 "sensor": inst.path.name, "kind": inst.kind,
                 "target_stream": t_stream}
        try:
            p = _prepare_target(inst, seg_dir, seg_cam, seg_ts, tracking,
                                box_source=box_source, target_stream=t_stream,
                                overlay_stream=o_stream,
                                tolerance_ns=tolerance_ns,
                                start_frame=start_frame, limit=limit,
                                write_image=write_image,
                                lane_output=lane_output, quiet=quiet)
        except SliceEmptied as exc:
            # Same error-vs-skip verdict as any other prepare failure -- plus the
            # run-level fact that a SLICE is what emptied it. Without this the
            # discovered case (skip, exit 0) would leave an empty tree whose
            # index said `partial: false`.
            entry.update(status="error" if explicit else "skipped",
                         reason=str(exc))
            slice_emptied = True
            records.append(entry)
            continue
        except ValueError as exc:
            entry.update(status="error" if explicit else "skipped",
                         reason=str(exc))
            records.append(entry)
            continue
        entry.update(status="ok", box_source=p["path"], alignment=p["alignment"],
                     target_stream=p["data_sub"],
                     overlay_stream=p["overlay_sub"] if write_image else None,
                     frames_available=p["frames_available"],
                     frames_processed=len(p.get("pairs") or p.get("joined")),
                     frames_skipped=p["frames_skipped"])
        p["entry"] = entry
        prepared.append(p)
        records.append(entry)
    return prepared, records, slice_emptied
