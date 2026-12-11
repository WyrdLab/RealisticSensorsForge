"""Which frames of which stream: resolution, pairing, alignment, per-frame reads.

Stream resolution, the timestamp pairing, the alignment guard, and the
per-frame reads (timestamps, instance rasters).

Part of ``fuse-annotate`` (:mod:`rsforge.fusion.annotate` is the orchestrator).
"""
from __future__ import annotations

from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from rsforge.common.capture_reader import pose_matrix
from rsforge.common.frame_drops import FrameDecodeError
from rsforge.common.parallel import (READ_THREADS, process_pool,
                                     progress_filter, resolve_workers)
from rsforge.fusion.boxes import decode_instance, instance_bboxes


# Stream resolution: **sensor_config knows the NAMES, `kind` knows the ROLES.**
#
# The annotation itself is stream-agnostic — bbox_2d is image-plane geometry, equally
# valid over raw/, raw_colorized/ and rgb/ (one pixel grid). Two independent choices:
#   * the DATA stream decides WHICH instants get a label. It is the sensor's real
#     output (raw/), because a label is only useful paired with ground-truth data.
#     For the planar RGB camera, rgb/ IS its raw output.
#   * the OVERLAY stream is purely what a human looks at. raw_colorized/ is not a
#     compromise — a float32 EXR cannot be drawn on without colorizing it, and
#     raw_colorized/ is exactly that rendering.
#
# Roles must come from `kind`: config cannot tell them apart (depth declares TWO png
# streams, raw_colorized and an RGB *companion*). But the subfolder must exist and be
# `enabled` in sensor_config, and its file extension is read from the declared
# output_type/format rather than guessed — so a renamed or disabled stream fails loud
# instead of silently finding nothing. (A parked idea: a per-kind raw-stream registry.)
# rgb/ under depth+dvs is an RGB companion, reachable only via explicit override.
_KIND_STREAMS = {   # kind -> (data subfolder, overlay subfolder)
    "scenecapture": ("rgb", "rgb"),
    "depth":        ("raw", "raw_colorized"),
    "thermal":      ("raw", "raw_colorized"),
    "flow":         ("raw", "raw_colorized"),
    "dvs":          ("raw", "raw_colorized"),
    "segmentation": ("raw", "raw_colorized"),
}
_IMAGE_EXTS = ("png", "jpg", "jpeg")


def _declared_streams(cfg: dict) -> dict:
    """Subfolder -> {enabled, output_type, format}, across sensor_config's five shapes.

    Shapes seen in the capture contract: ``outputs: [...]`` (thermal/depth/dvs/flow),
    ``output: {...}`` singular (scenecapture), ``output_subfolders: [...]`` bare list
    (segmentation, no per-stream metadata), and ``output_files: []`` (imu/lidar, no
    frame folders). ``metadata`` is an index, not a data stream.
    """
    declared: dict[str, dict] = {}
    for o in (cfg.get("outputs") or []):
        if isinstance(o, dict) and o.get("subfolder"):
            declared[o["subfolder"]] = {
                "enabled": bool(o.get("enabled", True)),
                "output_type": o.get("output_type", "") or "",
                "format": o.get("format", "") or "",
            }
    single = cfg.get("output")
    if isinstance(single, dict) and single.get("subfolder"):
        declared.setdefault(single["subfolder"], {
            "enabled": bool(single.get("enabled", True)),
            "output_type": single.get("output_type", "") or "",
            "format": single.get("format", "") or "",
        })
    for sub in (cfg.get("output_subfolders") or []):
        declared.setdefault(sub, {"enabled": True, "output_type": "", "format": ""})
    # Fifth shape: the cube camera's faces[] — per-face subfolder + rotation
    # offset; enabled/format live on the sensor-level output{} block (which has
    # base_subfolder, not subfolder, so it contributes no stream of its own).
    base_out = cfg.get("output") if isinstance(cfg.get("output"), dict) else {}
    for f in (cfg.get("faces") or []):
        if isinstance(f, dict) and f.get("subfolder"):
            declared.setdefault(f["subfolder"], {
                "enabled": bool((base_out or {}).get("enabled", True)),
                "output_type": "",
                "format": (base_out or {}).get("format", "") or "",
            })
    declared.pop("metadata", None)
    return declared


def _stream_extensions(info: dict, sensor_dir: Path, sub: str) -> tuple:
    """File extensions for a declared stream, from its output_type/format.

    Falls back to probing the folder when the config carries no per-stream metadata
    (segmentation's bare ``output_subfolders``). Never guesses per sensor kind.
    """
    fmt = (info.get("format") or "").upper()
    ot = (info.get("output_type") or "").upper()
    if "PNG" in fmt:
        return ("png",)
    if "JPEG" in fmt or "JPG" in fmt:
        return ("jpg", "jpeg")
    if "EXR" in ot or "EXR" in fmt:
        return ("exr",)
    if "CSV" in ot:
        return ("csv",)
    folder = Path(sensor_dir) / sub
    found = sorted({p.suffix.lstrip(".").lower()
                    for p in folder.glob("*") if p.is_file()})
    if not found:
        # A missing folder and an empty one are different facts and the reader
        # acts on them differently (trimmed fixture vs disabled output); the
        # message said "empty" for both.
        state = "the folder is empty" if folder.is_dir() else "the folder does not exist"
        raise ValueError(f"cannot determine file type of stream {sub!r} under "
                         f"{sensor_dir}: config declares no output_type/format and "
                         f"{state}")
    return tuple(found)


def _require_stream(declared: dict, sub: str, sensor_dir: Path, role: str) -> dict:
    if sub not in declared:
        raise ValueError(
            f"{Path(sensor_dir).name} does not declare a {role} stream {sub!r}; "
            f"sensor_config declares {sorted(declared)}. Pass --{role.replace(' ', '-')}"
            "-stream to name one.")
    if not declared[sub]["enabled"]:
        raise ValueError(f"{Path(sensor_dir).name} declares stream {sub!r} but it is "
                         "disabled (enabled=false) — no frames were exported")
    return declared[sub]


def _resolve_streams(sensor_dir, kind: str, target_stream: Optional[str] = None,
                     overlay_stream: Optional[str] = None, *,
                     need_overlay: bool = True) -> tuple:
    """(data_sub, data_exts, overlay_sub, overlay_ext) for a target sensor."""
    from rsforge.common.config import load_sensor_config

    if kind not in _KIND_STREAMS and not target_stream:
        extra = (" The cube camera publishes six per-face streams and is not one image "
                 "plane; pass --target-stream/--overlay-stream to annotate a single face."
                 if kind == "scenecapturecube"
                 else " It is not a single-image-plane camera.")
        raise ValueError(
            f"sensor kind {kind!r} has no default annotation streams "
            f"(known: {sorted(_KIND_STREAMS)}).{extra}")

    d_sub, o_sub = _KIND_STREAMS.get(kind, (None, None))
    if target_stream:
        d_sub = target_stream
        o_sub = overlay_stream or target_stream
    if overlay_stream:
        o_sub = overlay_stream

    declared = _declared_streams(load_sensor_config(sensor_dir) or {})
    d_exts = _stream_extensions(_require_stream(declared, d_sub, sensor_dir, "target"),
                                sensor_dir, d_sub)

    o_ext = None
    if need_overlay:
        o_exts = _stream_extensions(
            _require_stream(declared, o_sub, sensor_dir, "overlay"), sensor_dir, o_sub)
        o_ext = next((e for e in o_exts if e in _IMAGE_EXTS), None)
        if o_ext is None:
            raise ValueError(
                f"overlay stream {o_sub!r} of {Path(sensor_dir).name} is {o_exts} — not a "
                "viewable image. Pass --overlay-stream <folder> or --no-image.")
    return d_sub, d_exts, o_sub, o_ext


# ── frame pairing (timestamp join — capture contract §1 caveat 2) ──────────

def _pair_by_timestamp(seg_ts: dict, tgt_ts: dict, tol: int):
    """Join each target frame to the nearest-timestamp seg frame within ``tol``.

    Frame numbers are NOT a valid join key across async camera sensors (contract
    §1 caveat 2: per-sensor start offsets differ, drops are silent). The default
    ``tol=0`` demands an EXACT same-instant match — for one physical camera the
    seg raster and RGB frame share a timestamp, and a non-exact pairing would draw
    a stale raster's boxes on a different-instant image (object motion the
    camera-only alignment guard cannot see). Non-exact target frames are skipped
    and reported, not stale-paired. Returns ``(pairs, skipped)`` where pairs is
    ``[(target_frame, seg_frame, dt_ns)]``.
    """
    pairs, skipped = [], []
    if not tgt_ts:
        return pairs, skipped
    if not seg_ts:
        # Preserved failure: the replaced ``min()`` raised ValueError on an
        # empty seg_ts. run_annotate already fails earlier with a better
        # message; this keeps the function itself from silently returning [].
        raise ValueError("no segmentation frames to pair against")

    # Was ``min(seg_ts, key=...)`` -- a full scan of every seg frame FOR EVERY
    # target frame, i.e. O(N_tgt * N_seg). Measured k = 2.031, projecting to
    # 13.5 minutes on a 100k-frame capture (2026-08-21), spent before the first
    # progress line. Both sides are sorted by construction, so the nearest seg
    # timestamp is one of the two bisect neighbours.
    #
    # TIE-BREAKING is the whole risk of this rewrite. ``min()`` returns the
    # FIRST key achieving the minimum, and seg_ts is built by insertion over
    # ``discover_frames``'s sorted output -- so the old winner was the LOWEST
    # FRAME NUMBER among those tied on |delta|. Selecting on the tuple
    # (|delta|, frame) reproduces that exactly, and does so without depending
    # on dict insertion order the way the old code silently did. Two seg frames
    # can tie by carrying the same timestamp (handled by ``lowest``) or by
    # sitting equidistant either side of the target (handled by comparing both
    # neighbours on the same key).
    lowest: dict[int, int] = {}
    for _f, _ts in seg_ts.items():
        if _ts not in lowest or _f < lowest[_ts]:
            lowest[_ts] = _f
    uts = sorted(lowest)

    for tf in sorted(tgt_ts):
        tt = tgt_ts[tf]
        i = bisect_left(uts, tt)
        best = None                       # (|delta|, seg frame)
        for j in (i - 1, i):
            if 0 <= j < len(uts):
                cand = (abs(uts[j] - tt), lowest[uts[j]])
                if best is None or cand < best:
                    best = cand
        dt, sf = best
        if dt > tol:
            skipped.append({"target_frame": tf,
                            "reason": f"nearest seg dt {dt} ns > tolerance {tol} ns"})
            continue
        pairs.append((tf, sf, dt))
    return pairs, skipped


# ── alignment guard (the property that can fail) ───────────────────────────

_EXTRINSIC_ATOL = 1e-3   # cm / matrix-entry tolerance for "same viewpoint"


def _assert_aligned(seg_dir: Path, tgt_dir: Path, seg_cam: dict, tgt_cam: dict,
                    pairs: Sequence[tuple], tgt_pose_fn=None) -> None:
    """Fail loud unless seg-cam and target-cam are the same viewpoint.

    v1 copies boxes; that is valid ONLY when resolution + intrinsics + the matched
    pair's extrinsics match. A mismatch is not an error in the data — it is the v2
    (metadata-projection) case, which v1 does not handle.
    """
    if (seg_cam["width"], seg_cam["height"]) != (tgt_cam["width"], tgt_cam["height"]):
        raise ValueError(
            f"resolution mismatch: seg {seg_cam['width']}x{seg_cam['height']} vs "
            f"target {tgt_cam['width']}x{tgt_cam['height']}. Cameras are not aligned "
            "— boxes cannot be copied. This is the v2 metadata-projection case.")
    for k in ("fx", "fy", "cx", "cy"):
        if abs(seg_cam[k] - tgt_cam[k]) > 1e-6:
            raise ValueError(
                f"intrinsics mismatch on {k}: seg {seg_cam[k]} vs target {tgt_cam[k]}. "
                "Cameras are not aligned — this is the v2 metadata-projection case.")
    get_pose = tgt_pose_fn or (lambda f: pose_matrix(tgt_dir, f))
    for tf, sf, _dt in pairs:
        if not np.allclose(pose_matrix(seg_dir, sf), get_pose(tf),
                           atol=_EXTRINSIC_ATOL):
            raise ValueError(
                f"extrinsics differ (target frame {tf} vs seg frame {sf}): seg-cam and "
                "target-cam are not the same viewpoint, so a copied box would land on "
                "the wrong pixels. This is the v2 metadata-projection case (project the "
                "actor's world box via common.geometry.project_world_to_rgb), not a v1 "
                "input.")


# ── per-frame reads ────────────────────────────────────────────────────────

#: Source frames decoded ahead of the consumer, per worker.
#: Bounds the memory the prefetch holds: each decoded frame is ~30 small dicts,
#: so a few hundred outstanding is negligible next to the raster data itself.
_DECODE_LOOKAHEAD = 4

#: Below this many source frames, decode serially. A process pool costs more to
#: start than it saves on a handful of frames, and every committed fixture has
#: 3-6 -- so the parallel path is exercised by a test that lowers this, never by
#: the ordinary suite.
_DECODE_MIN_FRAMES = 64


def raster_boxes_worker(path: str) -> list[dict]:
    """Decode one instance raster -> its per-instance 2D boxes.

    Module-level, path in, small list out -- deliberately. This is the ONLY part
    of the raster loop that depends on nothing but the file, which is what makes
    it safe to run in another process: no ``instance_map``, no filters, and
    above all no ``tracking``. SessionTracking on the owner's 68,038-frame
    capture is on the order of a gigabyte, and handing it to workers would
    reintroduce the memory ceiling the bounded overlay queue just removed --
    fork's copy-on-write does not survive CPython touching refcounts.

    Everything downstream of this (the instance_map join, ``keep``, the OBB
    projection) stays in the parent, so no shared state crosses the boundary.

    Parameters
    ----------
    path : str
        A ``raw_instance/NNNNNN.png``.

    Returns
    -------
    list[dict]
        :func:`~rsforge.fusion.boxes.instance_bboxes` of the decoded raster.
    """
    class_ids, instance_ids = decode_instance(Path(path))
    return instance_bboxes(class_ids, instance_ids)


def _decoded_rasters(seg_dir, frames, workers, quiet):
    """Yield ``(source_frame, boxes_or_error)`` in ASCENDING frame order.

    A source frame whose raster will not decode yields the ``FrameDecodeError``
    ITSELF in place of its box list, on both branches -- from the call on the
    sequential one, from ``fut.result()`` on the pool one. Raising instead would
    abandon the run with the overlay queue still full, losing every other frame
    in the chunk to one bad file; the caller turns the error into a named drop
    for every target paired to that source frame and keeps going.

    Order is the contract: the caller emits annotations as it consumes this, so
    yielding out of order would reorder nothing on disk (each frame writes its
    own paths) but would reorder the progress counter and the roster insertion
    order that ``_summary.json`` is built from. Results are therefore taken from
    a FIFO of futures, not as-completed.

    Decoding was measured at 9.96 ms of the 22.5 ms spent per source frame
    (decode 2.14 + box extraction 7.82) -- 44% -- and the annotation pass ran
    single-threaded at 1.09x CPU-to-wall while the rest of the machine idled.
    """
    paths = [str(Path(seg_dir) / "raw_instance" / f"{sf:06d}.png") for sf in frames]
    n = resolve_workers(len(frames), workers)
    if n <= 1 or len(frames) < _DECODE_MIN_FRAMES:
        for sf, path in zip(frames, paths):
            # The except wraps the CALL only, never the yield, so this handler
            # can never catch anything but the decode it is here for.
            try:
                boxes = raster_boxes_worker(path)
            except FrameDecodeError as err:
                boxes = err
            yield sf, boxes
        return
    if not quiet:
        print(f"  decoding rasters with {n} worker{'s' if n != 1 else ''}")
    pairs = iter(zip(frames, paths))
    with process_pool(n) as ex:
        pending = deque()
        for _ in range(n * _DECODE_LOOKAHEAD):
            nxt = next(pairs, None)
            if nxt is None:
                break
            pending.append((nxt[0], ex.submit(raster_boxes_worker, nxt[1])))
        while pending:
            sf, fut = pending.popleft()
            nxt = next(pairs, None)
            if nxt is not None:
                pending.append((nxt[0], ex.submit(raster_boxes_worker, nxt[1])))
            try:
                boxes = fut.result()
            except FrameDecodeError as err:
                boxes = err
            yield sf, boxes


def _read_per_frame(label: str, frames, read, quiet: bool) -> dict:
    """``{frame: read(frame)}`` for every frame, read CONCURRENTLY, IN ORDER.

    ``ThreadPoolExecutor.map`` yields in submission order and re-raises in
    submission order, so this keeps the serial version's two observable
    properties exactly: the returned dict is insertion-ordered by ascending
    frame, and a bad frame raises the same error the lowest-numbered failing
    frame would have raised serially. Both matter -- ``_pair_by_timestamp``
    used to depend on that insertion order for tie-breaking (it no longer does,
    deliberately), and the error a user sees should not change with a thread
    count.

    Progress prints on the same cadence as the annotation loop
    (``progress_filter``), because these phases used to print NOTHING and the
    run was twice reported as a hang.
    """
    frames = list(frames)
    if not frames:
        return {}
    should = None if quiet else progress_filter(len(frames))
    values = []
    with ThreadPoolExecutor(max_workers=min(READ_THREADS, len(frames))) as ex:
        for i, v in enumerate(ex.map(read, frames), 1):
            values.append(v)
            if should is not None and should(i):
                print(f"\r  {label}: {i}/{len(frames)}", end="", flush=True)
    if should is not None:
        print()
    return dict(zip(frames, values))
