"""Frame manifest for cross-sensor synchronization (Lane Doctrine §5.3).

Each output stream directory gets a ``_frame_manifest.json``. The doctrine row
schema is ``{frame_number, capture_start_ns, capture_end_ns, pose, files[]}``
(RS ADR-0034 capture time; both keys always present, null when the frame has
no capture metadata; ``capture_end_ns`` — the render instant — is the join
key) with camera intrinsics recorded once in the header. The legacy ``frame_map``
field ({frame_number: filename}) is preserved as a superset so existing
consumers (grid-video ``--sync``) keep working until migrated (Phase 4).
"""
import json
import os
import warnings
from pathlib import Path
from typing import Optional, Sequence, Union

import sys

from rsforge.common.capture_reader import CaptureTimeError
from rsforge.common.capture_reader import capture_window as _capture_window
from rsforge.common.config import load_frame_metadata
from rsforge.common.discovery import frame_number_from_stem
from rsforge.common.frame_drops import DropLedger, FrameDecodeError, STAGE_READ

# 3 (RS ADR-0034): rows carry capture_start_ns/capture_end_ns in place of the
# two old time keys.
MANIFEST_SCHEMA_VERSION = 3
MANIFEST_FILENAME = "_frame_manifest.json"


def _ext_match(suffix: str, extensions: Sequence[str]) -> bool:
    """Tell whether ``suffix`` (e.g. ``".png"``) matches one of ``extensions``.

    Accepts extensions with or without a leading dot/star; ``("*",)`` (the
    default) matches any extension.
    """
    norm = {e.lower().lstrip("*").lstrip(".") for e in extensions}
    if not norm or "" in norm:
        return True
    return suffix.lower().lstrip(".") in norm


def build_frame_index(image_dir: Union[str, Path],
                      extensions: Sequence[str] = ("*",),
                      warn_skipped: bool = True) -> dict:
    """Group a stream directory's frame files by numeric frame number.

    Supports the doctrine's ``files[]`` (>=1 artifact per frame). Uses the
    canonical strict rule (``frame_number_from_stem``); a name that contains
    digits but is NOT purely numeric is skipped and (by default) warned about
    loudly, never silently dropped (doctrine §5 fail-loud). Files whose name
    starts with ``_`` (the stream's own manifests and summaries) are skipped.

    Parameters
    ----------
    image_dir : Union[str, Path]
        The stream directory.
    extensions : Sequence[str]
        Extensions to keep, with or without a leading dot or star. Default
        ``("*",)``, any extension.
    warn_skipped : bool
        Warn (``warnings.warn``) about a skipped name that contains digits.
        Default True.

    Returns
    -------
    dict
        ``{frame_number: [filename, ...]}``, filenames sorted; empty when the
        directory does not exist.
    """
    image_dir = Path(image_dir)
    index: dict[int, list[str]] = {}
    if not image_dir.is_dir():
        return index
    for f in sorted(image_dir.iterdir()):
        if not f.is_file() or f.name.startswith("_"):
            continue
        if not _ext_match(f.suffix, extensions):
            continue
        n = frame_number_from_stem(f.stem)
        if n is None:
            if warn_skipped and any(c.isdigit() for c in f.stem):
                warnings.warn(
                    f"skipping non-numeric frame file {f.name!r} in {image_dir} "
                    "(Lane Doctrine §8.0 requires NNNNNN stems)",
                    stacklevel=2,
                )
            continue
        index.setdefault(n, []).append(f.name)
    return index


def make_frame_row(frame_number: int, files: Sequence[str], *,
                   capture_window: Optional[Sequence[int]] = None,
                   pose: Optional[dict] = None) -> dict:
    """Build one Lane Doctrine §5.3 manifest row.

    ``capture_window`` is the frame's ``(capture_start_ns, capture_end_ns)``
    (RS ADR-0034; read through ``capture_reader``) — end == start for an
    instant sensor, a real window for DVS/IMU. ``None`` writes both as null:
    the frame has no capture metadata. ``pose`` is the frame's capture-time
    transform — the metadata ``extrinsics`` block (contract §4).

    Parameters
    ----------
    frame_number : int
        The frame number.
    files : Sequence[str]
        The frame's file names in the stream.
    capture_window : Optional[Sequence[int]]
        ``(capture_start_ns, capture_end_ns)``, integer ns. Default None.
    pose : Optional[dict]
        The metadata ``extrinsics`` block. Default None.

    Returns
    -------
    dict
        ``frame_number``, ``capture_start_ns``, ``capture_end_ns``, ``pose``
        and ``files`` (a list).
    """
    start, end = (None, None) if capture_window is None else capture_window
    return {
        "frame_number": frame_number,
        "capture_start_ns": start,
        "capture_end_ns": end,
        "pose": pose,
        "files": list(files),
    }


def write_frame_manifest_rows(stream_dir: Union[str, Path], sensor_type: str,
                              rows: Sequence[dict],
                              intrinsics: Optional[dict] = None) -> str:
    """Write a doctrine-schema ``_frame_manifest.json`` for one stream.

    Header carries ``schema_version``, ``sensor_type``, ``frame_count``,
    ``intrinsics``; ``frames`` is the row list (§5.3). ``frame_map``
    ({frame_number: first file}) is kept as a superset for legacy readers
    (grid-video ``--sync``, ``make_grid_video.py``).

    Parameters
    ----------
    stream_dir : Union[str, Path]
        The stream directory; it must exist.
    sensor_type : str
        Written to the header as-is.
    rows : Sequence[dict]
        Rows from :func:`make_frame_row`; written sorted by frame number.
    intrinsics : Optional[dict]
        Camera intrinsics for the header. Default None.

    Returns
    -------
    str
        The written manifest's path.
    """
    rows = sorted(rows, key=lambda r: r["frame_number"])
    frame_map = {str(r["frame_number"]): r["files"][0]
                 for r in rows if r.get("files")}
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "sensor_type": sensor_type,
        "frame_count": len(rows),
        "intrinsics": intrinsics,
        "frames": rows,
        "frame_map": frame_map,
    }
    path = os.path.join(str(stream_dir), MANIFEST_FILENAME)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    return path


def build_frame_rows(stream_dir: Union[str, Path],
                     sensor_dir: Union[str, Path],
                     extensions: Sequence[str] = ("*",),
                     metadata_subfolder: str = "metadata",
                     *, dropped: DropLedger) -> list:
    """Build doctrine rows for ``stream_dir``, joining capture metadata.

    Pulls the capture window (``capture_start_ns``/``capture_end_ns``, through
    ``capture_reader.capture_window``) and ``pose`` (the frame's
    ``extrinsics``, capture-time transform — contract §4) from
    ``<sensor_dir>/<metadata_subfolder>/NNNNNN.json``.

    ABSENT != WRONG, and the two outcomes differ (doctrine §5):

    * **Absent** — no metadata file at all. The row is still written with
      capture time and ``pose`` left ``None``, because a lane may legitimately
      have no per-frame metadata.
    * **Present but unusable** — :func:`load_frame_metadata` raises
      ``FrameDecodeError`` after its retry, or the file decodes but its capture
      time is corrupt / unconvertible (``CaptureTimeError``). Either way the
      frame is recorded in ``dropped`` at ``STAGE_READ`` and gets **no row**:
      the row exists to carry the capture time every cross-export join keys on
      (``capture_end_ns``, RS ADR-0034), so a row without one is worse than no
      row — it looks like a frame that has no timestamp rather than one whose
      timestamp could not be read. A corrupt time also prints one warning
      naming the frame and the reason (the ledger holds only the path).
      ``record_unique``, not ``record``: a frame already dropped at READ
      during the lane's collection pass must not be counted twice.

    ``dropped`` is required by signature and has no default. Every caller is a
    lane that already owns a :class:`~rsforge.common.frame_drops.DropLedger` and
    already reports it and exits non-zero on it (ADR 0007); a default would let
    a caller silently keep the old behaviour, which is exactly the shape this
    argument exists to close.

    Parameters
    ----------
    stream_dir : Union[str, Path]
        The stream directory whose frame files make the rows.
    sensor_dir : Union[str, Path]
        The sensor directory holding the capture metadata.
    extensions : Sequence[str]
        Frame-file extensions, as in :func:`build_frame_index`. Default
        ``("*",)``.
    metadata_subfolder : str
        The metadata subfolder of ``sensor_dir``. Default ``"metadata"``.
    dropped : DropLedger
        The lane's ledger; frames with unusable metadata are recorded here.

    Returns
    -------
    list
        Rows from :func:`make_frame_row`, ascending by frame number.
    """
    index = build_frame_index(stream_dir, extensions)
    rows = []
    for n in sorted(index):
        got = frame_time_and_pose(sensor_dir, n, dropped=dropped,
                                  metadata_subfolder=metadata_subfolder)
        if got is None:
            continue
        win, pose = got
        rows.append(make_frame_row(n, index[n], capture_window=win, pose=pose))
    return rows


def frame_time_and_pose(sensor_dir: Union[str, Path], frame: int, *,
                        dropped: DropLedger,
                        metadata_subfolder: str = "metadata"):
    """Return one manifest row's capture window and pose, or None for no row.

    The one per-frame rule every manifest writer shares (build_frame_rows,
    the dvs lane, lidar's sweep-expanding twin), so a corrupt time can never
    abort a lane before its manifest, summary and drop ledger are written.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The sensor directory holding the capture metadata.
    frame : int
        The frame number.
    dropped : DropLedger
        The lane's ledger; an unusable frame is recorded here at
        ``STAGE_READ`` (once per frame).
    metadata_subfolder : str
        The metadata subfolder of ``sensor_dir``. Default ``"metadata"``.

    Returns
    -------
    tuple or None
        ``(capture_window, pose)`` — ``(start_ns, end_ns)`` or None, and the
        ``extrinsics`` block or None; ``(None, None)`` when the metadata is
        ABSENT. None when the frame must get NO row (see
        :func:`build_frame_rows`: metadata present but undecodable, or its
        capture time unusable).
    """
    try:
        meta = load_frame_metadata(sensor_dir, frame, metadata_subfolder)
    except FrameDecodeError as err:
        dropped.record_unique(frame, err.path, STAGE_READ)
        return None
    if not meta:
        return None, None
    try:
        win = _capture_window(meta, source=sensor_dir)
    except CaptureTimeError as err:
        path = os.path.join(str(sensor_dir), metadata_subfolder,
                            f"{frame:06d}.json")
        if dropped.record_unique(frame, path, STAGE_READ):
            print(f"  WARNING: frame {frame}: unusable capture time — {err} "
                  "(no manifest row; recorded as a dropped frame)",
                  file=sys.stderr)
        return None
    return win, meta.get("extrinsics")
