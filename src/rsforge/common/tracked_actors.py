"""Find and read a session's TrackedActors stream -- capture-input, one JSON per frame.

``TrackedActors/`` lives at the sensors' BASE level, next to the actor dirs
(``SensorSystem/TrackedActors`` in the owner capture): ``{frame,
capture_start_ns, capture_end_ns, actors[], removed, properties}``, where
``removed`` is only on a recording that can say "gone" (capture-input §6a,
RS ADR-0054, confirmed on a testbed recording of 2026-11-30). Two readers share this module:
``fusion.actors`` (the ``actors[]`` stream and ``removed``, for boxes; a part
it lists as removed keeps its raster row and pixel box in ``fuse-annotate`` but
gets no projected box) and ``common.context`` (the ``properties`` block). What a reader keeps of a record
is the caller's; finding the directory, reading every file concurrently and the
capture time of each record are here.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional, TextIO, TypeVar, Union

from rsforge.common.capture_reader import capture_window
from rsforge.common.discovery import frame_number_from_stem
from rsforge.common.output_paths import ANALYSIS_DIRNAME
from rsforge.common.sensor_discovery import SENSOR_CONFIG

T = TypeVar("T")


def find_tracked_actors_dir(session_dir: Union[str, Path]) -> Optional[Path]:
    """Find the session's TrackedActors/ directory (exactly one).

    The walk is PRUNED, and every prune is a place TrackedActors cannot be:

    * ``analysis_output/`` -- derived output, never capture input. It is also
      where fuse-annotate's own default ``-o`` writes, so an unpruned walk
      re-enumerated every file every previous run produced. Measured 2026-08-21:
      88% of the series0 tree, and on the owner's 100k-frame capture a bare
      ``find`` over it did not finish in five minutes.
    * a SENSOR dir (one holding ``sensor_config.json``) -- its children are that
      sensor's output streams, never a session-level export. This is the same
      rule ``common.sensor_discovery.discover_sensors`` documents and is pinned
      by ``test_discovery_does_not_descend_below_a_sensor_dir``.
    * ``TrackedActors`` itself -- once found there is nothing below it to search,
      and it holds one file per frame (100k of them on the owner's capture).

    The unpruned ``rglob`` this replaced was O(every entry in the capture) and
    was the second walk in the same stall: pruning discovery's three walks
    (2026-08-21) moved the silence here rather than ending it. Same defect, a
    different costume -- swept only after the owner hit it a second time.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session (or any folder above the sensors).

    Returns
    -------
    Path or None
        The one directory named ``TrackedActors``; None when there is none.

    Raises
    ------
    ValueError
        If more than one is found.
    """
    root = Path(session_dir)
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        if here.name == "TrackedActors":
            hits.append(here)
            dirnames[:] = []
            continue
        if SENSOR_CONFIG in filenames:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d != ANALYSIS_DIRNAME]
    hits = sorted(hits)
    if not hits:
        return None
    if len(hits) > 1:
        raise ValueError(f"multiple TrackedActors dirs under {session_dir}: "
                         f"{[str(h) for h in hits]}")
    return hits[0]


def read_tracked_actors(ta_dir: Union[str, Path],
                        parse: Callable[[dict, int], T], *,
                        progress: Optional[TextIO] = None) -> dict[int, T]:
    """Read every ``NNNNNN.json`` (numeric stem) under ``ta_dir``, concurrently.

    A frame file is one whose stem is a frame number by the canonical rule
    (:func:`~rsforge.common.discovery.frame_number_from_stem`: ``isdecimal``,
    so a stem like ``²`` is not a frame rather than a crash at ``int()``), and
    files are ordered by that NUMBER, never by name: RS pads frame numbers to
    at least six digits, so past 999,999 ``1000000.json`` sorts before
    ``999998.json`` as text.

    Each file is parsed from its BYTES (``json.loads`` detects UTF-8, -16 and
    -32 and skips a BOM): RS wrote a text export as UTF-16LE with a BOM when
    it held a non-ASCII character, until it forced UTF-8 (RS ``090c4430``), and
    reading text would take the platform's default codec (cp1252 on Windows).

    Each record's ``capture_end_ns`` comes through
    :func:`~rsforge.common.capture_reader.capture_window`, which also converts
    pre-ADR-0034 records; ``parse(record, capture_end_ns)`` then keeps what the
    caller needs, in the reading thread, so a caller never holds whole records
    it does not use.

    Parameters
    ----------
    ta_dir : Union[str, Path]
        The ``TrackedActors/`` directory (:func:`find_tracked_actors_dir`).
    parse : Callable[[dict, int], T]
        Called once per file with the parsed record and its
        ``capture_end_ns``; its return value is what the frame maps to.
    progress : Optional[TextIO]
        Where a ``loading TrackedActors: i/N`` progress line is printed; None
        (the default) prints none.

    Returns
    -------
    dict[int, T]
        ``{frame_number: parse(...)}`` in ascending frame-number order, the
        frame number taken from the file's stem; empty when there is no
        numeric-stem JSON file.

    Raises
    ------
    ValueError
        If a record carries no capture time, or ``parse`` raises one (re-raised
        naming the file); a file that is not JSON raises its decode error, also
        a ValueError. With several bad files, the lowest-numbered one's error
        is raised.
    """  # noqa: DOC502 -- raised in the reading thread (_read), not in this body
    # One open+parse per frame -- 68,044 of them on the owner's capture, over
    # NFS at ~1 ms each, and it used to print nothing (2026-08-21: reported as a
    # hang twice). The whole stream must be read even under --limit: it is
    # DELTA-COMPRESSED, so a partial read is silently WRONG rather than merely
    # incomplete. That cost is inherent; what was NOT inherent is paying it one
    # blocking open at a time.
    #
    # Read CONCURRENTLY (see common.parallel.READ_THREADS for the measurement: 19.5x
    # at 16 threads on a high-latency mount). ``map`` yields and re-raises in
    # submission order, so a corrupt frame raises exactly the error the
    # lowest-numbered bad frame raised serially, and ``frames`` is built in
    # ascending order as before.
    from concurrent.futures import ThreadPoolExecutor

    from rsforge.common.parallel import READ_THREADS, progress_filter

    ta_dir = Path(ta_dir)
    numbered = [(n, f) for f in ta_dir.glob("*.json")
                if (n := frame_number_from_stem(f.stem)) is not None]
    numbered.sort(key=lambda nf: nf[0])
    ta_files = [f for _n, f in numbered]

    def _read(path):
        d = json.loads(path.read_bytes())
        win = capture_window(d, tracked_actors=True, source=ta_dir)
        if win is None:
            raise ValueError(f"{path}: TrackedActors record carries no "
                             "capture time")
        try:
            return parse(d, win[1])
        except ValueError as e:
            # The file is what a reader can find; a record's own "frame" may be absent.
            raise ValueError(f"{path}: {e}") from e

    frames: dict[int, T] = {}
    if ta_files:
        should = None if progress is None else progress_filter(len(ta_files))
        with ThreadPoolExecutor(
                max_workers=min(READ_THREADS, len(ta_files))) as ex:
            for i, ((n, _path), rec) in enumerate(
                    zip(numbered, ex.map(_read, ta_files)), 1):
                frames[n] = rec
                if should is not None and should(i):
                    print(f"\r  loading TrackedActors: {i}/{len(ta_files)}",
                          end="", flush=True, file=progress)
        if should is not None:
            print(file=progress)  # close the \r-rewritten line before anything else prints
    return frames
