"""Shared capture-input access for fusion-tier consumers (Lane Doctrine §6.3).

One home for the per-frame ACCESS layer above ``common.sensor_discovery`` /
``common.discovery``: pose matrices, capture time (the ONE reader of
``capture_start_ns``/``capture_end_ns`` and of the pre-ADR-0034 fields they
replaced), camera models, raw-stream
decoders, depth validity, and the frame-pairing rule
(:func:`pair_frames_by_number`). Fusion lanes read capture input
only through here; sensor lanes keep their own loaders for everything ABOVE the
decode -- but since 2026-08-25 (plan commit 4) every PNG decode goes through
:func:`read_image`, because three private copies of one rule is three chances to
lose a frame quietly. EXR is not in that: depth and thermal decode through their
own OpenEXR loaders, and dvs / lidar / ``.flo`` never reach this module at all.

Conventions this module OWNS (arch review 2026-07-02, silent-corruption vectors):
  * Image loaders return RGB, never BGR — cv2's BGR is inverted here and nowhere else.
  * Depth EXR values are UE planar optical-z CENTIMETRES; thermal EXR values °C.
  * Every PNG read goes through :func:`read_image`, which raises rather than
    returning None (fail loud, doctrine §5) and distinguishes ABSENT from
    UNDECODABLE in the type system.
"""
from __future__ import annotations

import errno
import os
import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np

from rsforge.common.config import load_frame_metadata, load_sensor_config
from rsforge.common.frame_drops import FrameDecodeError, read_with_retry

# NOTE: cv2 is imported INSIDE the image functions, never at module level.
# common.manifest imports this module for the capture-time reader, and
# common/__init__ imports manifest — so a module-level cv2 made every
# ``import rsforge.common...`` need OpenCV, including the rsviewer seam
# (common.sensor_discovery), whose environment has no cv2 (its suite went 30
# red on exactly this, 2026-09-25).

# Half-float max: the depth EXR saturates here for sky / no-hit pixels
# (capture-input contract §3; ~90% of pixels in open scenes). Compare strictly-
# less: a saturated pixel is NOT a surface.
NO_HIT_SATURATION_CM = 65504.0


def pose_matrix(sensor_dir: Union[str, Path], frame: int) -> np.ndarray:
    """Return the frame's capture-time ``transform_matrix_4x4``.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The sensor's output directory (the one holding ``metadata/``).
    frame : int
        The frame number.

    Returns
    -------
    np.ndarray
        The (4, 4) float extrinsic from the frame's metadata, in the capture's
        row-vector convention (UE centimetres).

    Raises
    ------
    ValueError
        If the frame has no metadata, or its metadata has no 16-value
        ``extrinsics.transform_matrix_4x4``.
    AttributeError
        If the metadata's ``extrinsics`` is present but null (not caught).
    FrameDecodeError
        If the metadata file is present but will not decode (from
        :func:`~rsforge.common.config.load_frame_metadata`).
    """  # noqa: DOC503 -- the last two are not raised here; they propagate
    meta = load_frame_metadata(sensor_dir, frame)
    if meta is None:
        raise ValueError(f"no metadata for frame {frame} under {sensor_dir}")
    m = meta.get("extrinsics", {}).get("transform_matrix_4x4")
    if not m or len(m) != 16:
        raise ValueError(f"frame {frame} under {sensor_dir} lacks a 4x4 extrinsic")
    return np.asarray(m, dtype=float).reshape(4, 4)


# ── capture time: THE reader (RS ADR-0034) ─────────────────────────────────
#
# Every per-frame record — sensor metadata, TrackedActors — carries exactly two
# time fields, integer ns of world time. ``capture_end_ns`` is THE JOIN KEY:
# the frame's render instant, the same integer on every sensor and on
# TrackedActors for one frame. ``capture_start_ns`` begins a window: it equals
# end for an instant sensor (and TrackedActors), and is the PREVIOUS render for
# the window sensors (DVS, IMU: previous capture -> this capture). Joining on
# start would put a window sensor one frame early — the wrong-tick bug
# the 2026-07-09 box-annotation v2 review found, in a new costume (plan of
# the thermal host project, docs/plans/2026-09-25-capture-time-fields.md §1 3b).
#
# Captures written before ADR-0034 carry ``timestamp_ns`` / ``world_time`` /
# ``delta_time`` instead ("old data, not old code": the READER tolerates them,
# nothing writes them). :func:`capture_window` is the ONE place those names are
# read — every other module goes through it, so the conversion rule lives once
# (plan §3; a test fails if any other module in src/ names an old key).
#
# The old rule, from the old writer (RS ``SensorTimingTypes.h``
# ``FSensorTimingInfo::FromWorldTime`` at cd1fff2, lines 282-284):
#   FrameStartTimeNs = int64(double(WorldTime) * 1e9)
#   FrameEndTimeNs   = FrameStartTimeNs + int64(double(DeltaTime) * 1e9)
# Sensor metadata stamped ``timestamp_ns = FrameEndTimeNs``; TrackedActors
# stamped ``timestamp_ns = FrameStartTimeNs``. So an old sensor record's render
# instant is ``timestamp_ns - int(delta_time * 1e9)`` — TRUNCATED, as the C++
# cast did. round() is 1 ns early whenever the float32 delta_time sits above
# the integer (0.05 -> 0.05000000074505806 s -> 50000000.745 ns; 0.2 s on real
# RS output, 39/39 frames), and then no old sensor frame joins its
# TrackedActors frame. An old record is converted to an INSTANT (start == end
# == that render instant). Old DVS / IMU records cannot be converted
# faithfully — their data spans a window the old stamp did not describe — so
# they are instants too, best effort, and the note says so.


class CaptureTimeError(ValueError):
    """A record's capture time is present but unusable.

    Either a corrupt new form, or an old form that cannot be converted. A lane
    contains it per frame: the frame gets no manifest row and is a recorded
    drop, never an abort.
    """


# Capture roots (and (root, kind) pairs) whose old-form conversion was already
# announced — once per CAPTURE per process; a worker process announces again.
_OLD_FORM_NOTED: set = set()
# Stream dirs already classified for the note (so the sensor_config read that
# decides the DVS/IMU flag happens once per stream, not once per record).
_OLD_FORM_SEEN: set[str] = set()

# Captures already warned about a camera sensor_config without "projection"
# (the thermal host project's export-contract fixes, 2026-09-25) — once per CAPTURE per process, like the note above.
_NO_PROJECTION_NOTED: set = set()

# Sensor kinds whose ADR-0034 capture window is an interval, not an instant.
# Keyed by the BARE ESensorType name; the lookup's split("::") reads a prefixed
# name ("ESensorType::DVSCamera") and a bare one alike. NOTE: consulted only for
# an old-form record, and old-form records come only from captures that wrote
# the prefixed name. DVSCamera and IMU kept their names when RS moved to bare
# names (cube and depth changed).
_WINDOW_KINDS = {"DVSCamera": "dvs", "IMU": "imu"}


def _is_exact_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _capture_root(source) -> str:
    """Return the capture a stream dir belongs to, as the note's once-key.

    Layout (capture-input §1): ``<root>/[<group>/]<Actor>/<Sensor>`` with
    ``TrackedActors/`` beside the actor dirs. So a sensor dir's grandparent
    and a ``TrackedActors/`` dir's parent are the same directory — the one
    that holds one recording's actors.
    """
    if source is None:
        return "<unnamed record>"
    p = Path(os.path.abspath(str(source)))
    if p.name == "imu_data.csv":
        p = p.parent
    if p.name == "TrackedActors":
        return str(p.parent)
    if (p / "sensor_config.json").is_file():
        return str(p.parent.parent)
    return str(p)


def _note_old_form(source, kind: Optional[str] = None) -> None:
    """Say ONCE per capture that old-form timing was converted.

    And, once per capture per window kind, that DVS/IMU windows could not be
    recovered.
    """
    root = _capture_root(source)
    if root not in _OLD_FORM_NOTED:
        _OLD_FORM_NOTED.add(root)
        print("note: old-form capture timing (timestamp_ns/delta_time) "
              "converted to capture_start_ns/capture_end_ns (RS ADR-0034) — "
              f"{root}", file=sys.stderr)
    if kind and (root, kind) not in _OLD_FORM_NOTED:
        _OLD_FORM_NOTED.add((root, kind))
        print(f"note: old-form {kind.upper()} window NOT recoverable, read as "
              f"an instant (best effort) — {root}", file=sys.stderr)


def _old_form_kind(source) -> Optional[str]:
    """``"dvs"``/``"imu"`` when ``source`` is a DVS/IMU sensor dir, else None."""
    if source is None:
        return None
    cfg = load_sensor_config(source) or {}
    bare = str(cfg.get("sensor_type") or "").split("::")[-1]
    return _WINDOW_KINDS.get(bare)


def capture_window(record: dict, *, tracked_actors: bool = False,
                   source: Union[str, Path, None] = None
                   ) -> Optional[tuple[int, int]]:
    """Return ``(capture_start_ns, capture_end_ns)`` for one per-frame record.

    THE reader for capture time — sensor metadata or a TrackedActors record.
    A record is TrackedActors by SHAPE: ``tracked_actors=True`` (the caller
    read it from ``TrackedActors/``) or an ``actors`` key (only that stream
    carries one). NEVER by a missing ``delta_time`` — old TrackedActors records
    carry ``delta_time`` too, and must not have it subtracted. ``source`` names
    the record's stream dir (sensor dir or ``TrackedActors/``) for the
    once-per-capture old-form note and the DVS/IMU flag.

    * **New form** (RS ADR-0034): both fields, exact integers, start <= end.
      One without the other, a non-integer (a float has already lost the ns
      past 2^53) or start > end is a corrupt record: :class:`CaptureTimeError`.
    * **Old sensor metadata**: an instant at ``timestamp_ns -
      int(delta_time*1e9)`` (truncated, the old writer's own cast — see the
      block comment above). Old DVS/IMU: the same instant, flagged best effort.
    * **Old TrackedActors**: an instant at ``timestamp_ns`` (already the start).
    * **Neither form**: ``None`` — the caller decides absent-vs-fatal.

    Join on ``capture_end_ns`` (index 1), never on start.

    Parameters
    ----------
    record : dict
        One parsed per-frame JSON record.
    tracked_actors : bool
        True when the caller read ``record`` from ``TrackedActors/``. Default
        False; a record with an ``actors`` key is TrackedActors either way.
    source : Union[str, Path, None]
        The record's stream dir, for the old-form note and the DVS/IMU flag.
        Default None (the note then names an unnamed record).

    Returns
    -------
    tuple[int, int] or None
        ``(capture_start_ns, capture_end_ns)``, integer ns of world time; None
        when the record carries neither form.

    Raises
    ------
    CaptureTimeError
        If the new-form fields are not both exact integers, if start is after
        end, or if an old-form sensor record has ``timestamp_ns`` but no
        ``delta_time``.
    ValueError
        If an old-form ``timestamp_ns`` or ``delta_time`` is a string that
        ``int()`` / ``float()`` cannot convert (not caught).
    TypeError
        If either is another non-numeric value, e.g. a list (not caught).
    """  # noqa: DOC503 -- ValueError/TypeError come from int()/float(), not a raise
    if "capture_start_ns" in record or "capture_end_ns" in record:
        start = record.get("capture_start_ns")
        end = record.get("capture_end_ns")
        if not (_is_exact_int(start) and _is_exact_int(end)):
            raise CaptureTimeError(
                f"corrupt capture time {start!r}..{end!r} under {source}: "
                "RS ADR-0034 writes capture_start_ns AND capture_end_ns as "
                "exact integers")
        if start > end:
            raise CaptureTimeError(
                f"corrupt capture time under {source}: capture_start_ns "
                f"{start} is after capture_end_ns {end}")
        return start, end
    ts = record.get("timestamp_ns")
    if ts is None:
        return None
    ts = int(ts)
    if tracked_actors or "actors" in record:
        _note_old_form(source)
        return ts, ts
    dt = record.get("delta_time")
    if dt is None:
        raise CaptureTimeError(
            f"old-form sensor metadata under {source} has timestamp_ns but no "
            "delta_time: its render instant cannot be recovered")
    instant = ts - int(float(dt) * 1e9)
    key = "<unnamed record>" if source is None else os.path.abspath(str(source))
    if key not in _OLD_FORM_SEEN:
        _OLD_FORM_SEEN.add(key)
        _note_old_form(source, _old_form_kind(source))
    return instant, instant


def frame_window(sensor_dir: Union[str, Path], frame: int) -> tuple[int, int]:
    """Return the frame's ``(capture_start_ns, capture_end_ns)``.

    Fails loud: a frame without metadata or without capture time raises.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The sensor's output directory.
    frame : int
        The frame number.

    Returns
    -------
    tuple[int, int]
        Integer ns of world time, read through :func:`capture_window`.

    Raises
    ------
    CaptureTimeError
        If the frame has no metadata or no capture time, or its capture time
        is unusable (from :func:`capture_window`).
    FrameDecodeError
        If the metadata file is present but will not decode (from
        :func:`~rsforge.common.config.load_frame_metadata`).
    """  # noqa: DOC503 -- FrameDecodeError propagates from load_frame_metadata
    meta = load_frame_metadata(sensor_dir, frame)
    win = None if meta is None else capture_window(meta, source=sensor_dir)
    if win is None:
        raise CaptureTimeError(
            f"no capture time for frame {frame} under {sensor_dir}")
    return win


def capture_end_ns(sensor_dir: Union[str, Path], frame: int) -> int:
    """Return the frame's ``capture_end_ns``, its render instant.

    THE join key across sensors and against TrackedActors (RS ADR-0034, plan
    §1 3b). Fails loud: :func:`frame_window`'s :class:`CaptureTimeError`
    propagates when the frame has no usable capture time.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The sensor's output directory.
    frame : int
        The frame number.

    Returns
    -------
    int
        Integer ns of world time.
    """
    return frame_window(sensor_dir, frame)[1]


def imu_csv_windows(table: np.ndarray, sensor_dir: Union[str, Path]
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(capture_start_ns[], capture_end_ns[])`` for an ``imu_data.csv`` table.

    ``table`` is the named-column array ``np.genfromtxt(..., names=True)``
    returns. New form: the ``capture_start_ns,capture_end_ns`` columns (each
    sample a window previous -> this capture). Old form: one ``timestamp_ns``
    column, stamped like the old metadata (render instant + nominal step);
    converted with the sensor's own ``delta_time`` (nominal, so any metadata
    frame carries it) to an INSTANT — the window is not recoverable, and the
    note says so. Unusable time columns raise :class:`CaptureTimeError`.

    Parameters
    ----------
    table : np.ndarray
        The structured array ``np.genfromtxt(..., names=True)`` returns.
    sensor_dir : Union[str, Path]
        The IMU sensor's output directory; its ``metadata/`` supplies
        ``delta_time`` for an old-form table.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Per-row start and end, int64 ns of world time. For an old-form table
        the two are equal (an instant).

    Raises
    ------
    CaptureTimeError
        If only one of the new-form columns is present, a row's start is after
        its end, the table has no time column, or an old-form table has no
        metadata ``delta_time`` to convert with.
    """
    names = table.dtype.names or ()
    if "capture_start_ns" in names or "capture_end_ns" in names:
        if not {"capture_start_ns", "capture_end_ns"} <= set(names):
            raise CaptureTimeError(
                f"imu_data.csv under {sensor_dir} has only one of "
                "capture_start_ns/capture_end_ns")
        start = np.asarray(table["capture_start_ns"], dtype=np.int64)
        end = np.asarray(table["capture_end_ns"], dtype=np.int64)
        bad = np.flatnonzero(start > end)
        if bad.size:
            raise CaptureTimeError(
                f"imu_data.csv under {sensor_dir}: capture_start_ns after "
                f"capture_end_ns on {bad.size} row(s), first data row "
                f"{int(bad[0]) + 1}")
        return start, end
    if "timestamp_ns" not in names:
        raise CaptureTimeError(f"imu_data.csv under {sensor_dir} has no "
                               "capture-time columns")
    meta_dir = Path(sensor_dir) / "metadata"
    dt = None
    for f in sorted(meta_dir.glob("*.json")) if meta_dir.is_dir() else []:
        meta = load_frame_metadata(sensor_dir, int(f.stem)) \
            if f.stem.isdecimal() else None
        if meta and meta.get("delta_time") is not None:
            dt = float(meta["delta_time"])
            break
    if dt is None:
        raise CaptureTimeError(
            f"old-form imu_data.csv under {sensor_dir} (timestamp_ns column) "
            "and no metadata delta_time to recover the render instant from")
    _note_old_form(sensor_dir, "imu")
    instant = np.asarray(table["timestamp_ns"], dtype=np.int64) - int(dt * 1e9)
    return instant, instant.copy()


def camera_model(sensor_dir: Union[str, Path]) -> dict:
    """Read pinhole intrinsics and resolution from ``sensor_config.json``.

    The one reader of them.

    A camera whose ``projection`` is anything but ``"perspective"`` has no pinhole and is refused
    by name: RS writes ``projection`` since the thermal host project's export-contract fixes (2026-09-25), and an
    orthographic camera carries ``"intrinsics": null`` beside an ``ortho`` block. A config without ``projection``
    predates the field and is read as perspective, with a warning ONCE per capture: an ortho
    capture from before then carries pinhole numbers derived from an FOV its render never used,
    and nothing in the file says so.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The camera's output directory.

    Returns
    -------
    dict
        ``fx``, ``fy``, ``cx``, ``cy`` (float, pixels) and ``width``,
        ``height`` (int, pixels).

    Raises
    ------
    ValueError
        If the projection is not perspective, or the config lacks intrinsics
        (or their ``fx``) or a positive resolution.
    KeyError
        If the intrinsics carry ``fx`` but lack ``fy``, ``cx`` or ``cy`` (not
        checked).
    """  # noqa: DOC503 -- the KeyError comes from indexing, not a raise
    cfg = load_sensor_config(sensor_dir) or {}
    projection = cfg.get("projection")
    if projection is None:
        root = _capture_root(sensor_dir)
        if root not in _NO_PROJECTION_NOTED:
            _NO_PROJECTION_NOTED.add(root)
            print("warning: camera sensor_config without \"projection\" (written before RS carried it) "
                  "read as perspective — an orthographic camera from then is "
                  f"indistinguishable — {root}", file=sys.stderr)
    elif projection != "perspective":
        raise ValueError(f"sensor_config under {sensor_dir} describes a camera with {projection} "
                         "projection: no pinhole intrinsics to project with")
    intr = cfg.get("intrinsics")
    if not intr or "fx" not in intr:
        raise ValueError(f"sensor_config under {sensor_dir} lacks intrinsics")
    res = cfg.get("resolution", {})
    w, h = int(res.get("width", 0)), int(res.get("height", 0))
    if w <= 0 or h <= 0:
        raise ValueError(f"sensor_config under {sensor_dir} lacks a valid resolution")
    return {"fx": float(intr["fx"]), "fy": float(intr["fy"]),
            "cx": float(intr["cx"]), "cy": float(intr["cy"]),
            "width": w, "height": h}


def load_exr_channel(path: Union[str, Path], channel: str = "R") -> np.ndarray:
    """Read one EXR channel as a 2-D float32 array.

    Parameters
    ----------
    path : Union[str, Path]
        The EXR file.
    channel : str
        The channel name. Default ``"R"``.

    Returns
    -------
    np.ndarray
        (H, W) float32, in the file's own units: depth is UE planar optical-z
        in centimetres (65504 where nothing was hit), thermal is °C.

    Raises
    ------
    RuntimeError
        If the OpenEXR package is not installed.
    """
    try:
        import Imath
        import OpenEXR
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "OpenEXR is required to read .exr frames but is not installed. "
            "Install it: uv sync --all-extras"
        ) from exc
    exr = OpenEXR.InputFile(str(path))
    dw = exr.header()["dataWindow"]
    w = dw.max.x - dw.min.x + 1
    h = dw.max.y - dw.min.y + 1
    buf = exr.channel(channel, Imath.PixelType(Imath.PixelType.FLOAT))
    return np.frombuffer(buf, dtype=np.float32).reshape(h, w)


def read_image(path: Union[str, Path],
               flags: Optional[int] = None) -> np.ndarray:
    """Decode a capture PNG, the ONE place that is done; never returns None.

    ABSENT != WRONG, expressed in the type system rather than in prose:

      * no file            -> ``FileNotFoundError``. Discovery legitimately
        enumerates a shorter frame set; a caller that walks the directory can
        never hit this, and one that names a frame gets a loud miss.
      * file, no image     -> one retry after a page-cache evict
        (:func:`~rsforge.common.frame_drops.read_with_retry`), then
        :class:`~rsforge.common.frame_drops.FrameDecodeError` carrying ``.path``.

    ``cv2.imread`` collapses those two into a single ``None``, which is how the
    2026-08-10 incident turned a corrupt capture into a slightly shorter one.
    The 2026-08-10 sweep wrapped each *lane*'s private imread; the
    shared loaders here were not in it, so fusion and splat -- which read capture
    frames only through this module -- stayed unprotected until 2026-08-25.

    The retry runs in whichever process calls it, so the ``RECOVERED ...`` line
    prints from workers too (nothing gates it on ``--quiet``: a recovered read is
    evidence of a faulty HOST and is reported even when the run succeeds).

    Parameters
    ----------
    path : Union[str, Path]
        The image file.
    flags : Optional[int]
        ``cv2.imread`` flags. Default None, which means ``cv2.IMREAD_COLOR``.

    Returns
    -------
    np.ndarray
        The image as ``cv2.imread`` returns it with ``flags``: (H, W, 3) BGR
        for the default; with ``IMREAD_UNCHANGED`` also (H, W) for a grayscale
        file or (H, W, 4) BGRA (:func:`load_class_png` relies on the 2-D case).

    Raises
    ------
    FileNotFoundError
        If there is no file at ``path``.
    FrameDecodeError
        If the file is there but does not decode, after one retry.
    """
    path = Path(path)
    if not path.is_file():
        # errno form on purpose: it sets ``.filename``, which is how a handler
        # that never saw the call gets the FILE rather than a sentence about it.
        # A bare FileNotFoundError(message) put the message in the ledger's PATH
        # column -- the same "a path that is not a path" defect as naming a
        # sibling output (SENSA, record_item_failures).
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT),
                                str(path))
    import cv2
    if flags is None:
        flags = cv2.IMREAD_COLOR
    img = read_with_retry(lambda p: cv2.imread(str(p), flags), path)
    if img is None:
        raise FrameDecodeError(f"could not decode image: {path}", path)
    return img


def load_rgb_png(path: Union[str, Path]) -> np.ndarray:
    """Load a PNG as (H, W, 3) uint8 **RGB**; cv2's BGR is inverted here.

    Parameters
    ----------
    path : Union[str, Path]
        The image file.

    Returns
    -------
    np.ndarray
        (H, W, 3) uint8, RGB order. :func:`read_image`'s errors propagate.
    """
    import cv2
    return read_image(path, cv2.IMREAD_COLOR)[:, :, ::-1]


def load_class_png(path: Union[str, Path]) -> np.ndarray:
    """Load a segmentation ``raw/`` PNG as (H, W) uint8 class ids.

    Contract §3: class id is a PNG uint8 in the R channel (grayscale files are
    accepted as-is). cv2 loads BGR(A), so R is index 2.

    Parameters
    ----------
    path : Union[str, Path]
        The ``raw/`` PNG.

    Returns
    -------
    np.ndarray
        (H, W) uint8 class ids. :func:`read_image`'s errors propagate.
    """
    import cv2
    img = read_image(path, cv2.IMREAD_UNCHANGED)
    if img.ndim == 2:
        return img.astype(np.uint8)
    return img[:, :, 2].astype(np.uint8)


def valid_depth_mask(depth_cm: np.ndarray,
                     sensor_cfg: Optional[dict] = None) -> np.ndarray:
    """Mark the depth pixels that are real surface hits.

    Masks non-finite, <= 0, half-float no-hit saturation (>= NO_HIT_SATURATION_CM),
    and — when the sensor_config carries ``depth_config.max_depth`` — anything
    beyond it. The ONE depth-validity policy (arch review: camcam's config-or-1e4
    and the depth lane's 1e7 disagree; neither guards saturation).

    Parameters
    ----------
    depth_cm : np.ndarray
        Depth values, UE planar optical-z in centimetres.
    sensor_cfg : Optional[dict]
        The depth sensor's parsed ``sensor_config.json``. Default None (no
        ``max_depth`` cut).

    Returns
    -------
    np.ndarray
        Boolean mask, the shape of ``depth_cm``; True on a surface hit.
    """
    d = np.asarray(depth_cm)
    mask = np.isfinite(d) & (d > 0) & (d < NO_HIT_SATURATION_CM)
    max_d = float(((sensor_cfg or {}).get("depth_config") or {}).get("max_depth", 0) or 0)
    if max_d > 0:
        mask &= d <= max_d
    return mask


def pair_frames_by_number(ts_a: dict, ts_b: dict,
                          tolerance_ns: int = 0) -> tuple[list, list]:
    """Pair two streams' frames by the owner pairing rule (spec §5).

    Join key = frame number, guard = capture time. Never falls back to
    nearest-timestamp (stale-pose depth is a G3-class silent failure).

    Parameters
    ----------
    ts_a : dict
        Frame number -> ``capture_end_ns`` (the render instant, never the
        start, which is the previous render for a window) for stream A.
    ts_b : dict
        The same for stream B.
    tolerance_ns : int
        The largest capture-time gap a pair may have, in ns. Default 0.

    Returns
    -------
    tuple[list, list]
        ``(paired, skipped)``: ``paired`` is the sorted frame numbers of A
        present in B with ``|ts_a - ts_b| <= tolerance_ns``; ``skipped`` lists
        ``{"frame", "reason"}`` for every other frame of A.
    """
    paired, skipped = [], []
    for f in sorted(ts_a):
        if f not in ts_b:
            skipped.append({"frame": f, "reason": "no partner frame"})
            continue
        dt = abs(int(ts_a[f]) - int(ts_b[f]))
        if dt > tolerance_ns:
            skipped.append({"frame": f,
                            "reason": f"timestamp gap {dt} ns > tolerance {tolerance_ns} ns"})
            continue
        paired.append(f)
    return paired, skipped
