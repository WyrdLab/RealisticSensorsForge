"""Pack one recording (or its analysis folder) into one MCAP file, unpack it, and check it (``rsforge pack`` ...).

A recording is one session folder the RealisticSensors plugin writes. The
packed file uses the layout ``rs-recording/1``:

* a per-frame file (its name is six or more digits and an extension, the
  digits being the plain six-digit form of the frame number) is one message.
  Its topic is its folder and its extension, ``<folder>.<ext>``
  (``L00_Host/RGB/rgb.png``, ``TrackedActors.json``; ``.<ext>`` for a file at
  the recording's root), its sequence is the frame number, and its log time
  and publish time are that frame's
  ``capture_end_ns``: from the frame's JSON in the sensor's ``metadata/``
  folder; for ``TrackedActors/`` from the frame's own JSON; for
  ``FrameCosts/`` from the ``TrackedActors/`` frame of the same number;
* a topic is read back by its LAST dot (an extension never holds one), so it
  is exactly reversible, a folder with a dot in its name included: the file
  is ``<folder>/<sequence as six or more digits>.<ext>``. A topic holds no
  ``*`` (a general viewer draws no picture from such a topic), and a
  recording with ``*`` in a name is refused;
* a ``.png`` message is a ROS 2 ``sensor_msgs/msg/CompressedImage`` (CDR)
  whose ``data`` is the file's bytes unchanged, so a general MCAP viewer can
  show it; a ``.json`` message is the file's bytes, encoding ``json``; any
  other message is the file's bytes, its encoding the extension;
* the messages lie in three STREAMS, one after another, and a chunk never
  holds messages of two: first the root channel ``TrackedActors.json``
  (``tracked_actors``), in (log time, sequence) order; then every other
  channel whose topic ends in ``.json``, case-sensitive (``json``: each sensor's
  ``metadata.json``, ``FrameCosts.json``, any other per-frame JSON), in (log
  time, topic, sequence) order; then every other message (``other``:
  pictures, depth, points ...), in (log time, topic, sequence) order. Each
  stream's last chunk is closed before the next stream starts; a stream with
  no message is skipped. Channels are registered in sorted topic order. Why:
  an extract needs TrackedActors from the recording's start (it stores
  changes only), and a small per-frame channel over a long range would
  otherwise cost a read of nearly the whole file (measured: one sensor's
  metadata over a 51 GB recording (a 19.4 GB packed file) read 98.6 to
  99.97% of the packed file while every
  chunk held some JSON beside the pictures). A reader finds a stream's
  chunks through the summary's chunk indexes, never by their place in the
  file. What a standard tool makes of this (read in the tools' source by an
  independent reading, not run by us): MCAP's specification sets no rule on
  the order of messages in a file, and indexed readers merge chunks in time
  order through the index; the ``mcap`` command-line tool's ``doctor`` warns
  about messages behind the latest time seen, and its ``sort`` rewrites a
  file in time order (which would undo this arrangement);
* every other file is an attachment, sorted by name, written after the last
  message chunk. A per-frame file with no time is kept as an attachment and
  counted as unstamped; it is never given an invented time;
* one Metadata record, ``rs-recording``, after the attachments: the layout,
  the time base, the counts and ``frame_times`` (``table`` or
  ``inconsistent``); then, unless inconsistent, the frame-to-time table
  ``rs-frames`` (:data:`FRAMES_NAME`), so a frame is found without a scan.
  Nothing in the file depends on a clock, a file
  date, a host name or a path outside the recording, so two packs of one
  recording, and of a plain copy of it, are byte-identical, as long as both
  are written by the same versions of ``mcap`` and ``zstandard`` (``uv.lock``
  pins them; ``pyproject.toml`` does not).

Every message and attachment carries its file's exact bytes, which is what
:func:`check_pack` proves against the folder. A file whose record could
exceed the MCAP reader's record limit (:data:`RECORD_LIMIT`) is refused
before anything is written: the reader could not give it back. The
analysis folder (``analysis_output``, at any depth) is derived output, not
recording: it is left out and counted.

A file packed with any of the six choosing options (:func:`choose`) is a
PART: its Metadata record gains the key ``filter`` (the six term lists as
compact JSON with sorted keys), it carries no session marker, and
:func:`check_pack` compares it with the folder minus exactly what those terms
drop. :func:`extract` gives back chosen sensors inside a time range, as a
folder the lanes read.

A recording's analysis folder (``<recording>/analysis_output``, the derived
output rsforge writes) is packed apart, by :func:`pack_analysis`
(``rsforge pack-analysis``), into ``<recording>.analysis.mcap`` of the layout
``rs-analysis/1``. It follows the rules above, with these changes:

* a file is a message when its name is a frame name (as above), its own
  folder holds a ``_frame_manifest.json`` that reads, exactly one row of it
  lists the file's name in ``files``, and that row's ``capture_end_ns`` is a
  time (for a ``.png`` one whose seconds fit the picture's stamp). Its time
  is that row's ``capture_end_ns``; its sequence is the number in the FILE
  NAME, never the row's ``frame_number`` (they differ: a LiDAR lane's
  ``sweeps/000000.png`` is listed under frame 1). Every other file is an
  attachment, the manifest itself included; one whose name looks like a
  frame's is counted as unstamped. A manifest that does not read, has no
  ``frames`` list or holds a row that is not an object whose ``files`` is a
  list of names gives no time to any file of its folder;
* the topic is ``<folder>.<ext>`` with the folder relative to
  ``analysis_output``, and every path in the file is relative to it;
* two streams: every ``.json`` topic (``json``), then every other (``other``);
  there is no TrackedActors stream;
* the header's library and the one Metadata record, ``rs-analysis``, name
  the layout ``rs-analysis/1``; the record holds the time base (the
  recording's world time, taken from rsforge's frame manifests) and the
  counts; no ``rs-frames`` table, no ``filter``;
* no session marker, in any spelling, at any depth: ``pack-analysis``
  refuses a folder that holds one, ``unpack`` refuses a file that carries
  one and the checker reports one (a folder that holds a marker may be
  deleted as a recording).

:func:`check_analysis` proves an analysis file against its folder through
the checker's code; ``unpack`` tells the layout from the file and gives the
folder back whole or not at all (through ``<folder>.partial``); ``extract``
and ``unpack --recover`` refuse an analysis file. ``pack-analysis`` refuses
an existing file unless ``--replace``, which puts the new file in place only
when it is whole, and replaces only a file that reads from its front as an
analysis file. An output inside the recording is refused once links and
``..`` are resolved.

``pack --delete-source`` (:mod:`rsforge.sensor_tools.pack_delete`) deletes
the recording's files once the packed file is checked against the folder
and in place: exactly the files the file carries, one by one, the session
marker first, each looked at again just before it goes, through its
opened folder (POSIX) or its own opened handle (Windows), and deleted
through the same (a change stops it there), then the folders that held
them once they are empty. It never
deletes an analysis folder or what it holds, a folder that was empty
before, a file that was not there at the walk, or the packed file. It is
refused with a choosing option, with ``--dry-run``, for a recording argument
that is a link and for a folder without a session marker. There is no
undo.

A file that was cut off (a copy that stopped, a full disk, a crash) is a
PREFIX of the recording layout above: no summary, no footer, so ``unpack``, ``extract``
and the checker refuse it. :func:`recover` (``unpack --recover``) reads it
from the front, record by record, and gives back every whole file before the
first record that is cut off or fails its CRC: a chunk only whole and with a
matching CRC, an attachment likewise. It never writes the session marker. In
this layout a cut inside the ``tracked_actors`` stream gives TrackedActors
files only; a cut inside the ``json`` stream gives every TrackedActors file
and no file of the ``other`` stream; a cut inside the ``other`` stream gives
every TrackedActors and every JSON file of the recording and the other
files only up to the cut; a cut anywhere in the messages gives no
attachment at all. A chunk cut off cannot be read to tell its stream, so the
recovery report says every place the stop may lie.

Usage:
    uv run rsforge pack <recording> [-o/--out FILE] [--compression zstd|none] [--verify] [--delete-source]
                        [--actors T] [--exclude-actors T] [--sensors T] [--exclude-sensors T]
                        [--outputs T] [--exclude-outputs T] [--dry-run]
    uv run rsforge pack-analysis <recording> [-o/--out FILE] [--compression zstd|none] [--verify] [--replace]
    uv run rsforge unpack <file> <folder> [--recover]
    uv run rsforge extract <file> <folder> [--start-s S] [--end-s S] [--start-frame N] [--end-frame N]
                           [the six options] [--dry-run]
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import inspect
import json
import os
import re
import shutil
import stat
import struct
import sys
import time
import zlib
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, Iterable, Mapping, Optional, Sequence, Union

import zstandard
from mcap.data_stream import ReadDataStream
from mcap.exceptions import McapError
from mcap.opcode import Opcode
from mcap.reader import NonSeekingReader, SeekingReader, make_reader
from mcap.records import Attachment, Channel, Chunk, Message, Schema
from mcap.stream_reader import StreamReader, breakup_chunk
from mcap.writer import CompressionType, IndexType, Writer

from rsforge.common.manifest import MANIFEST_FILENAME
from rsforge.common.output_paths import ANALYSIS_DIRNAME

#: The layout name, in the file's Metadata record. A reader refuses any other.
LAYOUT = "rs-recording/1"
#: The plugin's session marker at the recording's root. ``unpack`` writes it last.
SESSION_MARKER = ".rs_session"


def _marker_spellings(names: Iterable[str]) -> list[str]:
    """Return the names at the root that ARE the session marker where case folds and trailing dots go.

    On Windows a name is compared with its case folded and its trailing dots
    and spaces dropped; the marker's own spelling is included.
    """
    return [n for n in names if "/" not in n and n.casefold().rstrip(". ") == SESSION_MARKER.casefold()]
#: The root channel whose messages have chunks of their own, written first (see the module docstring).
TRACKED_ACTORS_TOPIC = "TrackedActors.json"
#: The name of the Metadata record of the layout, the time base and the counts.
METADATA_NAME = "rs-recording"
#: The name of the frame-to-time table, the Metadata record after ``rs-recording``:
#: ``{"<frame number>": "<capture_end_ns>"}`` for every frame number a message carries
#: as its sequence, in ascending frame order. Not a file of the recording: unpack never
#: writes it. Absent when two messages of one frame number carry different times
#: (``frame_times`` in ``rs-recording`` then says ``inconsistent``).
FRAMES_NAME = "rs-frames"
#: What the message times are. NOTE: there is no start time of any kind in the
#: file; the plugin writes none, and a file date would make two packs differ.
TIME_BASE = "world time in nanoseconds (capture_end_ns); it restarts when a world loads"
#: The layout of a packed analysis folder (:func:`pack_analysis`), in its header and its Metadata record.
#: A file of one layout is never read as the other.
ANALYSIS_LAYOUT = "rs-analysis/1"
#: The name of an analysis file's one Metadata record: the layout, the time base and the counts.
ANALYSIS_METADATA_NAME = "rs-analysis"
#: What an analysis file's message times are.
ANALYSIS_TIME_BASE = ("the recording's world time in nanoseconds (capture_end_ns), taken from the rows of "
                      "rsforge's frame manifests (_frame_manifest.json); it restarts when a world loads")
#: Why ``extract`` and ``unpack --recover`` refuse an analysis file.
NOT_A_RECORDING = (f"this is an analysis file (layout {ANALYSIS_LAYOUT}), not a recording: unpack it whole "
                   f"with 'rsforge unpack'")
# Measured on a 51 GB recording against 1 MiB: file 2% smaller, summary 0.80 against 5.49 MB, faster to open.
# On a small recording a short extract reads MORE than at 1 MiB, as one chunk is a large share of the file
# (a 135 MB packed file: the last two frames of one sensor read 2.5 MB at 1 MiB, 8.2 MB at 16 MiB).
CHUNK_SIZE = 16 * 1024 * 1024
#: The three streams of messages, in the order the file holds them; a chunk never holds two
#: (see the module docstring and :func:`_stream`).
STREAMS = ("tracked_actors", "json", "other")
#: In a recovery report's ``stop_in``: the stop lies after the message chunks (in the attachments or later).
AFTER_MESSAGES = "after_messages"

COMPRESSION = {"zstd": CompressionType.ZSTD, "none": CompressionType.NONE}

PICTURE_SCHEMA = "sensor_msgs/msg/CompressedImage"
# The ROS 2 message definition with its dependencies, in the concatenated form
# MCAP's ros2msg schema encoding uses.
PICTURE_MSGDEF = ("std_msgs/Header header\nstring format\nuint8[] data\n"
                  + "=" * 80 + "\nMSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n"
                  + "=" * 80 + "\nMSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n").encode()
_CDR_LE = b"\x00\x01\x00\x00"   # CDR encapsulation header: plain CDR, little-endian

# [0-9], not \d: \d also matches non-ASCII digits, which int() reads and the
# plain six-digit form would not give back.
_FRAME_NAME = re.compile(r"([0-9]{6,})\.([A-Za-z0-9_]+)")
_MEDIA_TYPES = {"json": "application/json", "csv": "text/csv", "png": "image/png"}
_UINT32_MAX = 0xFFFFFFFF
_INT32_MAX = 0x7FFFFFFF


class PackError(RuntimeError):
    """A refusal or a failed check, said plainly."""


# ---- the picture envelope: a CDR CompressedImage whose data is the file ----------------------------------------

def _cdr_string(body: bytearray, text: str) -> None:
    """Append a CDR string (aligned length incl. the NUL, bytes, NUL)."""
    body += b"\0" * (-len(body) % 4)
    raw = text.encode("utf-8") + b"\0"
    body += struct.pack("<I", len(raw)) + raw


def wrap_picture(data: bytes, time_ns: int, frame_id: str) -> bytes:
    """Wrap a PNG file's bytes, unchanged, in a ROS 2 ``CompressedImage`` message.

    Parameters
    ----------
    data : bytes
        The PNG file's bytes.
    time_ns : int
        The header stamp in nanoseconds (the message's log time).
    frame_id : str
        The header's ``frame_id``: the sensor's path inside the recording.

    Returns
    -------
    bytes
        The CDR-encoded message; its last ``len(data)`` bytes are ``data``.

    Raises
    ------
    PackError
        When the time does not fit the message's stamp or the file is 4 GiB or
        more.
    """
    sec, nanosec = divmod(time_ns, 10**9)
    if not 0 <= sec <= _INT32_MAX or len(data) > _UINT32_MAX:
        raise PackError("a picture whose time or size does not fit a CompressedImage")
    # CDR aligns to the start of the body, after the 4-byte encapsulation header.
    body = bytearray(struct.pack("<iI", sec, nanosec))
    _cdr_string(body, frame_id)
    _cdr_string(body, "png")
    body += b"\0" * (-len(body) % 4)
    body += struct.pack("<I", len(data))
    return b"".join((_CDR_LE, body, data))


def unwrap_picture(message: bytes) -> bytes:
    """Return the PNG bytes a :func:`wrap_picture` message carries.

    Parameters
    ----------
    message : bytes
        The CDR-encoded ``CompressedImage``.

    Returns
    -------
    bytes
        The ``data`` field, which is the file's bytes.

    Raises
    ------
    PackError
        When the message is not one this layout writes, or its lengths do not
        add up to its size.
    """
    if message[:4] != _CDR_LE:
        raise PackError("a picture message that is not little-endian CDR")
    body = memoryview(message)[4:]
    try:
        pos = 8                                  # the stamp
        for _ in range(2):                       # frame_id, format
            pos += -pos % 4
            (size,) = struct.unpack_from("<I", body, pos)
            pos += 4 + size
        pos += -pos % 4
        (size,) = struct.unpack_from("<I", body, pos)
    except struct.error as e:
        raise PackError(f"a picture message cut short: {e}") from None
    if pos + 4 + size != len(body):
        raise PackError("a picture message whose length does not match its content")
    return bytes(body[pos + 4:])


# ---- choosing what goes in: one function for pack, extract and the checker -------------------------------------
# A sensor is a folder that directly holds sensor_config.json, at any depth
# (never a fixed depth: the HDF5 converter's fixed depth silently loses
# FrameCosts). Its host is its parent path. An output is a direct subfolder of
# a sensor other than metadata/; anything deeper belongs to that output. A
# file in no sensor folder is OUTSIDE and always comes along. This code is
# shared by the packer and the checker, so a bug in it is invisible to
# --verify: its tests compare with hand-written file lists.

#: The six choosing options, as typed without their dashes (the HDF5 converter's names).
FILTER_OPTIONS = ("actors", "exclude-actors", "sensors", "exclude-sensors", "outputs", "exclude-outputs")
#: The file that makes a folder a sensor.
SENSOR_CONFIG = "sensor_config.json"
#: A sensor's per-frame times; it always comes along with its sensor.
METADATA_FOLDER = "metadata"


def parse_terms(text: Optional[Union[str, Sequence[str]]]) -> list[str]:
    """Split comma-separated choosing terms; empty pieces are dropped.

    Parameters
    ----------
    text : Optional[Union[str, Sequence[str]]]
        One comma-separated string, several of them (a repeated option), or
        None.

    Returns
    -------
    list[str]
        The terms in the order given, each stripped of surrounding spaces.
    """
    if text is None:
        return []
    pieces = [text] if isinstance(text, str) else list(text)
    return [t.strip() for piece in pieces for t in piece.split(",") if t.strip()]


def _part_matches(name: str, pattern: str) -> bool:
    """Whether one path part matches one term part: ``*`` is any run of characters.

    Every other character is literal (not fnmatch: ``?`` and ``[`` are
    ordinary characters in a folder name).
    """
    return re.fullmatch(".*".join(re.escape(piece) for piece in pattern.split("*")), name, re.DOTALL) is not None


def _term_matches(term: str, path: str) -> bool:
    """Whether ``term``'s '/'-parts match ``path``'s LAST parts, part by part, case-sensitive."""
    want = term.split("/")
    have = path.split("/") if path else []
    return len(want) <= len(have) and all(_part_matches(h, w) for h, w in zip(have[len(have) - len(want):], want))


def _parent(path: str) -> str:
    return path.rpartition("/")[0]


class Choice:
    """What one set of choosing terms keeps of one recording's files.

    Made by :func:`choose`, which also refuses bad terms.

    Parameters
    ----------
    sensors : Iterable[str]
        The recording's sensor folders (none inside another).
    terms : Mapping[str, list[str]]
        The six term lists, keyed by :data:`FILTER_OPTIONS`.
    """

    def __init__(self, sensors: Iterable[str], terms: Mapping[str, list[str]]):
        self.sensors = tuple(sorted(sensors))
        self.terms = {k: list(terms[k]) for k in FILTER_OPTIONS}

        def any_match(option: str, path: str) -> bool:
            return any(_term_matches(t, path) for t in self.terms[option])
        self._any = any_match
        self.kept_sensors = frozenset(
            s for s in self.sensors
            if (not self.terms["actors"] or any_match("actors", _parent(s)))
            and (not self.terms["sensors"] or any_match("sensors", s))
            and not any_match("exclude-actors", _parent(s))
            and not any_match("exclude-sensors", s))
        self._sensor_set = frozenset(self.sensors)

    @property
    def filtered(self) -> bool:
        """Whether any term is given: a pack made with one is a part.

        Returns
        -------
        bool
            True when at least one of the six lists is not empty.
        """
        return any(self.terms[k] for k in FILTER_OPTIONS)

    def place(self, rel: str) -> tuple[Optional[str], Optional[str]]:
        """Return the sensor a file lies in and the part of that sensor.

        Parameters
        ----------
        rel : str
            A recording-relative '/' path.

        Returns
        -------
        tuple[Optional[str], Optional[str]]
            ``(sensor, output)``: ``(None, None)`` for a file outside every
            sensor; ``(sensor, None)`` for a file directly in the sensor
            folder; ``(sensor, "metadata")`` or ``(sensor, <output>)``
            otherwise.
        """
        parts = rel.split("/")
        for i in range(1, len(parts)):
            sensor = "/".join(parts[:i])
            if sensor in self._sensor_set:
                return sensor, (parts[i] if i < len(parts) - 1 else None)
        return None, None

    def keeps(self, rel: str) -> bool:
        """Whether the terms keep a file (the session marker is the caller's rule).

        Parameters
        ----------
        rel : str
            A recording-relative '/' path.

        Returns
        -------
        bool
            True for a file outside every sensor; for a kept sensor's own
            files and its ``metadata/``; and for a kept sensor's output that
            ``--outputs`` (if given) matches and ``--exclude-outputs`` does
            not.
        """
        sensor, output = self.place(rel)
        if sensor is None:
            return True
        if sensor not in self.kept_sensors:
            return False
        if output is None or output == METADATA_FOLDER:
            return True
        path = f"{sensor}/{output}"
        return ((not self.terms["outputs"] or self._any("outputs", path))
                and not self._any("exclude-outputs", path))


def _sensors_of(paths: Iterable[str]) -> list[str]:
    """Every folder that directly holds sensor_config.json and lies in no other such folder (never the root)."""
    found = sorted({_parent(p) for p in paths if p.rpartition("/")[2] == SENSOR_CONFIG and "/" in p})
    outer: list[str] = []
    for s in found:                        # sorted: an enclosing folder comes before what it holds
        if not any(s.startswith(o + "/") for o in outer):
            outer.append(s)
    return outer


def normal_terms(terms: Optional[Mapping[str, Union[str, Sequence[str]]]]) -> dict[str, list[str]]:
    """Return the six term lists, every key present, each value parsed by :func:`parse_terms`.

    Parameters
    ----------
    terms : Optional[Mapping[str, Union[str, Sequence[str]]]]
        Some of :data:`FILTER_OPTIONS` mapped to a comma-separated string or
        a list of terms; None means no term at all.

    Returns
    -------
    dict[str, list[str]]
        All six keys, in :data:`FILTER_OPTIONS` order.

    Raises
    ------
    PackError
        When a key is not one of the six options.
    """
    terms = dict(terms or {})
    unknown = sorted(set(terms) - set(FILTER_OPTIONS))
    if unknown:
        raise PackError(f"unknown choosing options {unknown}; the six are {list(FILTER_OPTIONS)}")
    return {k: parse_terms(terms.get(k)) for k in FILTER_OPTIONS}


def choose(paths: Iterable[str], terms: Optional[Mapping[str, Union[str, Sequence[str]]]]) -> Choice:
    """Resolve the six choosing options against one recording's files.

    A term is one or more path parts joined by '/'; it matches an item when
    its parts match the item's LAST parts, part by part, case-sensitive, with
    ``*`` allowed inside a part (the only special character). The item is ``<host>`` for ``--actors`` and
    ``--exclude-actors``, ``<host>/<sensor>`` for ``--sensors`` and
    ``--exclude-sensors``, ``<host>/<sensor>/<output>`` for ``--outputs`` and
    ``--exclude-outputs``. An empty include list means everything; an exclude
    wins over an include; a sensor is dropped only by actor and sensor terms,
    an output only by output terms. A kept sensor's ``metadata/`` and its own
    files, and everything outside every sensor, always come along.

    Parameters
    ----------
    paths : Iterable[str]
        Every recording-relative '/' path of the recording (from a folder walk,
        or a packed file's attachment names and one file per topic).
    terms : Optional[Mapping[str, Union[str, Sequence[str]]]]
        The six options, as for :func:`normal_terms`.

    Returns
    -------
    Choice
        What the terms keep.

    Raises
    ------
    PackError
        When ``--exclude-outputs`` holds a term that names or would match a
        ``metadata`` folder (it holds the times), or a term of any option
        matches nothing in this recording (a typo must not quietly make a
        smaller file), or an option is unknown.
    """
    paths = list(paths)
    terms = normal_terms(terms)
    for term in terms["exclude-outputs"]:
        if _part_matches(METADATA_FOLDER, term.split("/")[-1]):
            raise PackError(f"--exclude-outputs {term}: a sensor's {METADATA_FOLDER}/ folder always comes "
                            f"along (it holds the frame times) and cannot be excluded")
    sensors = _sensors_of(paths)
    choice = Choice(sensors, terms)
    outputs: set[str] = set()
    for rel in paths:
        sensor, output = choice.place(rel)
        if output is not None:
            outputs.add(f"{sensor}/{output}")
    items = {"actors": {_parent(s) for s in sensors}, "sensors": set(sensors), "outputs": outputs}
    unmatched = [f"--{option} {term}" for option in FILTER_OPTIONS for term in terms[option]
                 if not any(_term_matches(term, item) for item in items[option.replace("exclude-", "")])]
    if unmatched:
        raise PackError(f"a term that matches nothing in this recording: {', '.join(unmatched)}")
    return choice


def _filter_json(terms: Mapping[str, list[str]]) -> str:
    """Return the ``filter`` value of a part's Metadata record: sorted keys, compact, lists in the order given."""
    return json.dumps({k: list(terms[k]) for k in FILTER_OPTIONS}, sort_keys=True, separators=(",", ":"))


def _filter_from(value: str) -> dict[str, list[str]]:
    """Read a ``filter`` value back; refuse one this layout does not write."""
    try:
        terms = json.loads(value)
    except ValueError:
        terms = None
    if (not isinstance(terms, dict) or set(terms) != set(FILTER_OPTIONS)
            or not all(isinstance(v, list) and all(isinstance(t, str) for t in v) for v in terms.values())):
        raise PackError(f"a filter this layout does not write: {value!r}")
    return {k: terms[k] for k in FILTER_OPTIONS}


def _group(choice: Choice, rel: str) -> tuple[str, str]:
    """Return the report's (sensor, part) of a file: outside files go under '(outside)' by their folder."""
    sensor, output = choice.place(rel)
    if sensor is None:
        return "(outside)", _parent(rel) or "(root)"
    return sensor, output or "(sensor files)"


def _tally(rows: Iterable[tuple[str, str, int]]) -> dict:
    """``{sensor: {part: [files, bytes]}}`` from (sensor, part, size) rows, sorted."""
    out: dict[str, dict[str, list[int]]] = {}
    for sensor, part, size in rows:
        cell = out.setdefault(sensor, {}).setdefault(part, [0, 0])
        cell[0] += 1
        cell[1] += size
    return {s: dict(sorted(parts.items())) for s, parts in sorted(out.items())}


# ---- packing ---------------------------------------------------------------------------------------------------

def _is_link(st: os.stat_result) -> bool:
    """Whether a no-follow stat is a link of any kind: a symbolic link, or on Windows any reparse point.

    A junction is a reparse point that is not a symbolic link; ``DirEntry.is_junction`` and
    ``os.path.isjunction`` exist only from Python 3.12, while ``st_file_attributes`` is there on Windows on
    every supported Python. A delete that followed a junction would delete files outside the recording.
    """
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _walk(root: Path, leave_out: Optional[str] = ANALYSIS_DIRNAME,
          where: str = "the recording") -> tuple[list[str], int, dict[str, int], list[str]]:
    """Every file under ``root`` as a '/' path, sorted; how many files ``leave_out`` folders hold; sizes; empty folders.

    A folder named ``leave_out``, at any depth, is not walked; its files are
    only counted. None walks every folder. ``where`` names ``root`` in a
    refusal. A folder that cannot be listed is a refusal, and so is a link
    of any kind (:func:`_is_link`, a junction included). The empty folders
    (no entry at all; ``leave_out`` folders and what they hold aside) are
    '/' paths, sorted: a packed file does not carry them.
    """
    files: list[str] = []
    sizes: dict[str, int] = {}
    empty: list[str] = []
    left_out = 0
    stack = [""]
    while stack:
        rel = stack.pop()
        try:
            with os.scandir(root / rel if rel else root) as listing:
                entries = list(listing)
        except OSError as e:
            raise PackError(f"cannot read the folder {rel or '.'} of {where}: {e.strerror or e}; nothing was "
                            f"written") from None
        if rel and not entries:
            empty.append(rel)
        for entry in entries:
            path = f"{rel}/{entry.name}" if rel else entry.name
            try:
                path.encode("utf-8")
            except UnicodeEncodeError:
                raise PackError(f"a name that is not UTF-8: {path!r}") from None
            if "*" in entry.name:      # a topic never holds one; the plugin never writes one
                raise PackError(f"a name holding '*': {path}")
            try:
                st = entry.stat(follow_symlinks=False)     # free on Windows: from the listing
            except OSError as e:
                raise PackError(f"cannot read {path} in {where}: {e.strerror or e}; nothing was "
                                f"written") from None
            if entry.is_symlink() or _is_link(st):
                raise PackError(f"a link inside {where}: {path}")
            if entry.is_dir(follow_symlinks=False):
                if entry.name == leave_out:
                    left_out += sum(len(names) for _, _, names in os.walk(entry.path))
                else:
                    stack.append(path)
            elif entry.is_file(follow_symlinks=False):
                files.append(path)
                sizes[path] = st.st_size
            else:
                raise PackError(f"neither a file nor a folder: {path}")
    return sorted(files), left_out, sizes, sorted(empty)


def _time_source(folder: str, digits: str) -> str:
    """Return the recording path of the JSON whose ``capture_end_ns`` stamps frame ``digits`` of ``folder``."""
    sensor, _, kind = folder.rpartition("/")
    name = f"{digits}.json"
    if kind == "TrackedActors":
        return f"{folder}/{name}"
    other = "TrackedActors" if kind == "FrameCosts" else "metadata"
    return f"{sensor}/{other}/{name}" if sensor else f"{other}/{name}"


def _capture_end_ns(root: Path, rel: str, cache: dict[str, Optional[int]]) -> Optional[int]:
    """``capture_end_ns`` of the JSON at ``rel``, or None when it is missing, unreadable or not a time."""
    if rel not in cache:
        value = None
        try:
            with open(root / rel, "rb") as f:
                doc = json.load(f)
            value = doc.get("capture_end_ns") if isinstance(doc, dict) else None
        except (OSError, ValueError):
            pass
        cache[rel] = value if _is_time(value) else None
    return cache[rel]


def _is_time(value: object) -> bool:
    """Whether a JSON value is a time a message can carry: an integer (not a bool) in [0, 2**64)."""
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 1 << 64


def _frame_name(name: str) -> Optional[tuple[str, str]]:
    """Return a per-frame file name's digits and extension; None when the name is not one a sequence rebuilds."""
    m = _FRAME_NAME.fullmatch(name)
    if m is None:
        return None
    digits, ext = m.groups()
    number = int(digits)
    # A name the reader could not rebuild from the sequence keeps its bytes as an attachment.
    if digits != f"{number:06d}" or number > _UINT32_MAX:
        return None
    return digits, ext


def _fits_the_stamp(t: Optional[int], ext: str) -> bool:
    """Whether a time can stamp a file of this extension: a picture's seconds must fit its stamp."""
    return t is not None and not (ext == "png" and t // 10**9 > _INT32_MAX)


def _frame_time(root: Path, rel: str, cache: dict[str, Optional[int]]) -> Optional[int]:
    """Return the time a per-frame file is stamped with; None for no per-frame file or no time."""
    folder, _, name = rel.rpartition("/")
    parsed = _frame_name(name)
    if parsed is None:
        return None
    digits, ext = parsed
    t = _capture_end_ns(root, _time_source(folder, digits), cache)
    return t if _fits_the_stamp(t, ext) else None


def _topic(folder: str, ext: str) -> str:
    return f"{folder}.{ext}"            # the root's files: ".<ext>"


def _stream(topic: str) -> int:
    """Return the stream (an index into :data:`STREAMS`) a topic's messages are written in.

    ``json`` is every topic but TrackedActors that ends in ``.json``, case-sensitive (a ``.JSON`` file is
    ``other``).
    """
    if topic == TRACKED_ACTORS_TOPIC:
        return 0
    return 1 if topic.endswith(".json") else 2


def _stream_key(stream: int, t: int, topic: str, sequence: int) -> tuple:
    """Return a message's order key in its stream: (log time, sequence) for TrackedActors, else with the topic."""
    return (t, sequence) if stream == 0 else (t, topic, sequence)


def _recording_root(recording: Union[str, os.PathLike]) -> Path:
    """Return the recording folder as the system resolves the argument: ``realpath`` of the argument as given.

    ``abspath`` first would fold ``..`` away before links are followed, so
    ``<link>/../Rec`` would name another folder than the one the system
    opens. An empty argument (an unset shell variable) is refused: it would
    name the current folder.
    """
    if os.fspath(recording) == "":
        raise PackError("the recording argument is empty (an unset variable?): it would name the current folder; "
                        "nothing was written")
    return Path(os.path.realpath(recording))


def _inside(path: Path, folder: Path) -> bool:
    return os.path.normcase(str(path)).startswith(os.path.normcase(str(folder)) + os.sep)


def _inside_resolved(path: Path, folder: Path) -> bool:
    """Whether ``path`` lies inside ``folder`` once both are resolved: links, ``..``, the case the system reports.

    A path written through a link to the folder, or with ``..``, is inside
    it all the same; the part of ``path`` that does not exist yet is kept
    as written.
    """
    return _inside(Path(os.path.realpath(path)), Path(os.path.realpath(folder)))


def _open_output(path: Path, mode: str) -> BinaryIO:
    """Open the temporary output file; a folder that does not exist or cannot be written is a plain refusal."""
    try:
        return open(path, mode)
    except FileExistsError:
        raise PackError(f"{path} exists (left by a run that was stopped?); delete it; nothing was "
                        f"written") from None
    except OSError as e:
        raise PackError(f"cannot write {path}: {e.strerror or e}; nothing was written") from None


def _read_input(root: Path, rel: str) -> bytes:
    """Read one file to be packed; a file that cannot be read is a plain refusal naming it."""
    try:
        return (root / rel).read_bytes()
    except OSError as e:
        raise PackError(f"cannot read {rel}: {e.strerror or e}; nothing was written") from None


def _media_type(rel: str) -> str:
    return _MEDIA_TYPES.get(rel.rpartition(".")[2], "application/octet-stream")


# Ref: mcap's Python reader refuses any record whose length field exceeds its ``record_size_limit``
# (``StreamReader.records`` in ``mcap/stream_reader.py``; the default is ``4 * 2**30`` there and for the
# ``SeekingReader`` and ``NonSeekingReader`` that ``make_reader`` builds, in ``mcap/reader.py``, mcap 1.6).
# Used only when the installed reader does not say.
_RECORD_LIMIT_FALLBACK = 4 * 2**30


def _reader_record_limit() -> int:
    """Return the installed mcap reader's record limit: the least default of its ``record_size_limit``."""
    limits = []
    for function in (SeekingReader.__init__, NonSeekingReader.__init__, StreamReader.__init__):
        try:
            default = inspect.signature(function).parameters["record_size_limit"].default
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(default, int) and not isinstance(default, bool):
            limits.append(default)
    return min(limits, default=_RECORD_LIMIT_FALLBACK)


#: The largest record length (the record's length field) the reader gives back; a file whose record could
#: exceed it is refused by :func:`pack` before anything is written.
RECORD_LIMIT = _reader_record_limit()
# What a message's chunk record holds besides the file's bytes and up to CHUNK_SIZE of other messages: the
# chunk's fields, the message record's head, the picture envelope, channel and schema records. Far more than
# they take; the bound only has to be safe.
_MESSAGE_OVERHEAD = 1 << 20


def _record_length_bound(rel: str, size: int, message: bool) -> int:
    """Return the most the length field of the record carrying a file of ``size`` bytes can be.

    An attachment's exactly (its times, name, media type, data length, data
    and CRC). A message's chunk: the chunk may already hold up to
    :data:`CHUNK_SIZE` of other messages, and zstd may grow incompressible
    data by under 1/256 (``ZSTD_COMPRESSBOUND`` in ``zstd.h``; 1/128 here).
    """
    if not message:
        return 8 + 8 + 4 + len(rel.encode()) + 4 + len(_media_type(rel).encode()) + 8 + size + 4
    content = CHUNK_SIZE + size + _MESSAGE_OVERHEAD
    return content + content // 128


# HACK: the last rename of a written file or folder is retried. Measured on Windows Python, in a size run on
# two made-up recordings: the rename of an extract's `<folder>.partial` was refused with "[WinError 5] Access is
# denied" in 7 of 15 extracts (2 of the 7 on the smaller recording), and so was the one recovery's; the same
# rename 0.02 to 1.9 s later succeeded every time. The cause is not known (another process holding a
# just-written file open for a moment is the guess). Remove this when the cause is found and cured. The target
# is checked before every attempt, and os.rename never replaces an existing target on Windows; on POSIX a
# target made between that check and the rename is still replaced (a file, or an empty folder).
#: How long a final rename refused with PermissionError is retried, in seconds.
RENAME_RETRY_S = 10.0
_RENAME_SLEEP_S = 0.1


def _rename_into_place(source: Path, target: Path) -> int:
    """Rename ``source`` to ``target`` (os.rename); retry a PermissionError with short sleeps.

    It is retried for up to :data:`RENAME_RETRY_S`. Before every attempt
    the target must not exist (FileExistsError if it appeared). Returns how
    many retries it took (0: the first try). Raises the last PermissionError
    when the time is up, and any other error at once.
    """
    deadline = time.monotonic() + RENAME_RETRY_S
    retries = 0
    while True:
        if os.path.lexists(target):
            raise FileExistsError(errno.EEXIST, "it appeared while this was written", str(target))
        try:
            os.rename(source, target)
            return retries
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
        retries += 1
        time.sleep(_RENAME_SLEEP_S)


def _frame_table(pairs: Iterable[tuple[int, int]]) -> tuple[dict[str, str], Optional[int]]:
    """Return the ``rs-frames`` map of (frame number, time) pairs, ascending; and the lowest frame with two times."""
    times: dict[int, int] = {}
    clash = None
    for number, t in pairs:
        if times.setdefault(number, t) != t and (clash is None or number < clash):
            clash = number
    return {str(n): str(times[n]) for n in sorted(times)}, clash


def _split(files: Iterable[str], time_of) -> tuple[list[tuple], list[str], int]:
    """Split files into messages, attachments and the count of unstamped files, in the order given.

    ``time_of(rel)`` gives a per-frame file's time, None for none. A message
    is ``(time, topic, sequence, ext, rel)``; a file without a time is an
    attachment, counted as unstamped when its name looks like a frame's.
    """
    messages, attachments, unstamped = [], [], 0
    for rel in files:
        t = time_of(rel)
        if t is None:
            attachments.append(rel)
            unstamped += _FRAME_NAME.fullmatch(rel.rpartition("/")[2]) is not None
            continue
        folder, _, name = rel.rpartition("/")
        digits, ext = _FRAME_NAME.fullmatch(name).groups()
        messages.append((t, _topic(folder, ext), int(digits), ext, rel))
    return messages, attachments, unstamped


def _too_large(messages: list[tuple], attachments: list[str], sizes: dict[str, int]) -> list[dict]:
    """Each file whose record could exceed the reader's record limit: ``file``, ``bytes``, ``as``."""
    # A record the reader would refuse makes a file it cannot give back: refused before anything is written.
    return [{"file": rel, "bytes": sizes[rel], "as": "message" if message else "attachment"}
            for rel, message in [(m[4], True) for m in messages] + [(rel, False) for rel in attachments]
            if _record_length_bound(rel, sizes[rel], message) > RECORD_LIMIT]


def _too_large_text(too_large: list[dict]) -> str:
    """Return the refusal text of a pack that holds files :func:`_too_large` lists, naming the first."""
    first = too_large[0]
    return (f"{first['file']} is {first['bytes']} bytes: as a{'n' if first['as'] == 'attachment' else ''} "
            f"{first['as']} its record could exceed the {RECORD_LIMIT}-byte record limit of the MCAP "
            f"reader, which could then not give it back ({len(too_large)} such files); nothing was written")


def _write_packed(f: BinaryIO, root: Path, messages: list, attachments: list[str], compression: str, library: str,
                  stream_of, records: list[tuple[str, dict]]) -> None:
    """Write a packed file's records into ``f``: messages by stream, then attachments, then Metadata records.

    ``messages`` are ``(time, topic, sequence, ext, rel)`` sorted by (time,
    topic, sequence); ``stream_of(topic)`` gives a topic's stream, an index
    into :data:`STREAMS`; ``attachments`` are sorted paths; every file is read
    from ``root`` as it is written. ``records`` are the Metadata records, in
    order.
    """
    writer = Writer(f, chunk_size=CHUNK_SIZE, compression=COMPRESSION[compression],
                    index_types=IndexType.ALL, enable_data_crcs=True)
    writer.start(profile="", library=library)
    has_pictures = any(m[3] == "png" for m in messages)
    schema = writer.register_schema(PICTURE_SCHEMA, "ros2msg", PICTURE_MSGDEF) if has_pictures else 0
    channels = {}
    for topic, ext in sorted({(m[1], m[3]) for m in messages}):
        channels[topic] = (writer.register_channel(topic, "cdr", schema) if ext == "png"
                           else writer.register_channel(topic, ext, 0))
    streams: list[list] = [[], [], []]
    for m in messages:
        streams[stream_of(m[1])].append(m)
    streams[0].sort(key=lambda m: _stream_key(0, m[0], m[1], m[2]))     # the others are sorted already
    for stream in streams:
        if not stream:
            continue
        for t, topic, number, ext, rel in stream:
            data = _read_input(root, rel)
            if ext == "png":
                data = wrap_picture(data, t, rel.rpartition("/")[0].rpartition("/")[0])
            writer.add_message(channels[topic], log_time=t, data=data, publish_time=t, sequence=number)
        # Closes the stream's last chunk: a chunk never holds two streams, and
        # mcap would otherwise hold the open chunk until finish(), after the
        # attachments and the metadata.
        writer.flush()
    for rel in attachments:
        writer.add_attachment(create_time=0, log_time=0, name=rel, media_type=_media_type(rel),
                              data=_read_input(root, rel))
    for name, values in records:
        writer.add_metadata(name, values)
    writer.finish()


def pack(recording: Union[str, os.PathLike], out: Optional[Union[str, os.PathLike]] = None,
         compression: str = "zstd", verify: bool = False,
         terms: Optional[Mapping[str, Union[str, Sequence[str]]]] = None, dry_run: bool = False,
         delete_source: bool = False) -> dict:
    """Write a recording into one MCAP file of layout ``rs-recording/1``.

    The file is written to ``<out>.partial`` and renamed when complete (after
    the check, with ``verify``). Without ``delete_source`` nothing in the
    recording is changed or deleted. With any choosing term the file is a
    PART (see the module's docstring); without one its bytes are exactly
    those of a whole pack.

    Parameters
    ----------
    recording : Union[str, os.PathLike]
        The recording's folder, resolved as the system resolves it
        (``realpath`` of the argument as given: links, then ``..``); an
        empty argument is refused.
    out : Optional[Union[str, os.PathLike]]
        The file to write; default ``<recording>.mcap`` beside the resolved
        folder. Its temporary ``<out>.partial`` is created new: one that
        exists, of any kind, is refused.
    compression : str
        ``"zstd"`` (the default) or ``"none"`` (for debugging).
    verify : bool
        Read the written file back with :func:`check_pack` before it is
        renamed, and require its ``filter`` to be the terms of this call; a
        failure leaves the ``.partial`` file and raises.
    terms : Optional[Mapping[str, Union[str, Sequence[str]]]]
        The six choosing options (:func:`choose`); None or all empty packs
        the whole recording.
    dry_run : bool
        Report what would go in and what is left out, per sensor and output
        with file counts and bytes, and the files whose record could exceed
        the reader's record limit; write nothing (not even the ``.partial``
        file).
    delete_source : bool
        After the file is checked (as with ``verify``, which this turns on)
        and in place, delete the recording's files it carries, one by one,
        the session marker first, then the folders that held them once they
        are empty (:mod:`rsforge.sensor_tools.pack_delete`). Never deleted:
        analysis folders and all they hold, folders that were empty before,
        files that were not there at the walk. There is no undo.

    Returns
    -------
    dict
        The report: ``file``, ``messages``, ``attachments`` (unstamped files
        included), ``unstamped``, ``left_out`` (files in analysis folders),
        ``empty_folders`` (folders with no entry at all, analysis folders
        aside: the file does not carry them), ``bytes`` (the file's size),
        ``frame_times`` (``table`` or ``inconsistent``), ``frames`` (frame numbers the messages carry),
        ``inconsistent_frame`` (the lowest frame number whose messages carry
        two times; only then), ``rename_retries`` (how often the last
        rename was retried, see :data:`RENAME_RETRY_S`), with ``verify``
        ``verified``, and for a part ``filter`` (the terms) and
        ``filtered_out`` (files the terms and the marker rule left out). A dry
        run reports ``dry_run``, ``filter``,
        ``in`` and ``out`` (``{sensor: {output: [files, bytes]}}``, outside
        files under ``(outside)`` by folder), ``files_in``, ``bytes_in``,
        ``left_out``, ``empty_folders``,
        ``too_large`` (each file a pack would refuse: ``file``, ``bytes``,
        ``as`` message or attachment) and ``record_limit``. With
        ``delete_source`` also ``deleted_files``, ``deleted_bytes``,
        ``already_gone``, ``kept`` and ``source_removed``
        (:func:`rsforge.sensor_tools.pack_delete.delete_recording`).

    Raises
    ------
    PackError
        When the recording argument is empty, the output or its
        ``.partial`` exists, the output lies inside the recording (once
        links and ``..`` are resolved), its folder does not exist or cannot
        be written, the file cannot be written or flushed (the ``.partial``
        is removed), the check cannot read the recording (the ``.partial``
        is left),
        the recording holds a link, a name that is not UTF-8, a file or
        folder that cannot be read (no file is left then) or no file, a
        choosing term is
        refused (:func:`choose`), ``verify`` is asked and the dependency
        ``mcap-ros2-support`` cannot be imported (a broken install; refused
        before anything is written), a file's record could exceed the MCAP
        reader's record limit (:data:`RECORD_LIMIT`; refused before anything
        is written, naming the file and its size), the check fails or the
        file's ``filter`` (or its absence) is not the terms of this call, or
        the last rename fails (retried while it is refused for want of
        permission, then the ``.partial`` file is left and named). With
        ``delete_source``: a choosing term, ``dry_run``, a recording argument
        that is a link or a junction, no session marker, or on POSIX a
        parent folder the delete cannot open (all before
        anything is written), and every refusal above, delete nothing; when
        deleting began and stopped early, a ``DeleteStopped`` (a
        ``PackError``) carries the report.
    """
    root = _recording_root(recording)
    if delete_source:
        # NOTE: the delete code lives in a module of its own, which holds no tree removal (a test reads it).
        from rsforge.sensor_tools import pack_delete
        pack_delete.refuse_early(recording, terms, dry_run)
        verify = True                   # nothing is deleted before the packed file is proven
    if not root.is_dir():
        raise PackError(f"not a folder: {root}")
    if compression not in COMPRESSION:
        raise PackError(f"unknown compression {compression!r}; one of {sorted(COMPRESSION)}")
    if verify:
        _decoder_factory()          # refuse before anything is written, not after
    out = Path(os.path.abspath(out)) if out is not None else root.with_name(root.name + ".mcap")
    if out.exists():
        raise PackError(f"{out} exists")
    if _inside_resolved(out, root):
        raise PackError(f"{out} is inside the recording")
    files, left_out, sizes, empty = _walk(root)
    if not files:
        raise PackError(f"no file in {root}")
    if delete_source:
        seen = pack_delete.prepare(root, files, sizes)
    choice = choose(files, terms)
    if choice.filtered:
        # A part never carries the session marker: its unpacked folder must
        # never look like a recording the plugin may delete.
        kept = [rel for rel in files if rel != SESSION_MARKER and choice.keeps(rel)]
    else:
        kept = files
    cache: dict[str, Optional[int]] = {}
    messages, attachments, unstamped = _split(kept, lambda rel: _frame_time(root, rel, cache))
    too_large = _too_large(messages, attachments, sizes)
    if dry_run:
        kept_set = set(kept)
        rows = [(rel in kept_set, *_group(choice, rel), sizes[rel]) for rel in files]
        return {"dry_run": True, "file": str(out), "filter": choice.terms if choice.filtered else None,
                "in": _tally(r[1:] for r in rows if r[0]), "out": _tally(r[1:] for r in rows if not r[0]),
                "files_in": len(kept), "bytes_in": sum(r[3] for r in rows if r[0]), "left_out": left_out,
                "empty_folders": len(empty), "too_large": too_large, "record_limit": RECORD_LIMIT}
    if not kept:
        raise PackError(f"the terms leave no file of {root}")
    if too_large:
        raise PackError(_too_large_text(too_large))
    filtered_out = len(files) - len(kept)
    messages.sort()
    table, clash = _frame_table((number, t) for t, _, number, _, _ in messages)

    metadata = {"layout": LAYOUT, "time_base": TIME_BASE, "messages": str(len(messages)),
                "attachments": str(len(attachments)), "unstamped": str(unstamped),
                "frame_times": "table" if clash is None else "inconsistent"}
    if choice.filtered:
        metadata["filter"] = _filter_json(choice.terms)
    records = [(METADATA_NAME, metadata)] + ([(FRAMES_NAME, table)] if clash is None else [])
    partial = out.with_name(out.name + ".partial")
    f = _open_output(partial, "xb")     # never through a stale .partial (a link could point into the recording)
    try:
        with f:
            _write_packed(f, root, messages, attachments, compression, LAYOUT, _stream, records)
            f.flush()
            os.fsync(f.fileno())
    except PackError as e:             # an input that cannot be read: no file is left
        raise PackError(f"{e}{_remove_partial(partial)}") from None
    except OSError as e:               # writing or flushing the file (a full disk): no file is left
        raise PackError(f"the packed file could not be written or flushed ({e.strerror or e}); nothing was "
                        f"deleted{_remove_partial(partial) or f', and {partial} was removed'}") from None

    report = {"file": str(out), "messages": len(messages), "attachments": len(attachments),
              "unstamped": unstamped, "left_out": left_out, "empty_folders": len(empty),
              "bytes": partial.stat().st_size,
              "frame_times": "table" if clash is None else "inconsistent", "frames": len(table)}
    if clash is not None:
        report["inconsistent_frame"] = clash
    if choice.filtered:
        report.update(filter=choice.terms, filtered_out=filtered_out)
    if verify:
        try:
            check, proven = _check_pack(root, partial)
        except OSError as e:           # a file of the recording vanished or became unreadable during the check
            raise PackError(f"the check could not read the recording ({e.strerror or e}: {e.filename}); the file "
                            f"that was not proven is left at {partial}; nothing was deleted") from None
        if check["problems"]:
            raise PackError(f"the check failed ({len(check['problems'])} problems, first "
                            f"{check['problems'][:5]}); the file that failed is left at {partial}")
        # The check compares the file with ITS OWN filter; this compares that
        # filter with the terms of this call, read again from the file.
        asked = normal_terms(terms)
        with open(partial, "rb") as f:
            written = _layout_metadata(make_reader(f)).get("filter")
        if (_filter_from(written) if written is not None else None) != (asked if any(asked.values()) else None):
            raise PackError(f"the file's filter {written!r} is not the one asked for ({asked}); the file that "
                            f"failed is left at {partial}")
        report["verified"] = True
    if delete_source:
        written = pack_delete.note_written(partial)     # the file just written, flushed and checked
    try:
        report["rename_retries"] = _rename_into_place(partial, out)
    except FileExistsError:
        raise PackError(f"{out} appeared while packing; the new file is left at {partial}") from None
    except OSError as e:
        raise PackError(f"the packed file could not be renamed into place ({e}); it is left at {partial}") from None
    if delete_source:
        pack_delete.delete_recording(root, out, written, files, proven, seen, empty, report)
    return report


# ---- packing an analysis folder --------------------------------------------------------------------------------

def _analysis_stream(topic: str) -> int:
    """Return the stream (an index into :data:`STREAMS`) of an analysis file's topic: ``json`` or ``other``.

    An analysis file has no TrackedActors stream: a ``TrackedActors.json``
    topic there is an ordinary JSON one.
    """
    return 1 if topic.endswith(".json") else 2


def _manifest_listing(root: Path, folder: str, cache: dict) -> Optional[dict[str, list]]:
    """Return ``{file name: [capture_end_ns of each row that lists it]}`` from a folder's frame manifest.

    None when the folder holds no ``_frame_manifest.json``, or it does not
    parse, has no ``frames`` list, or holds a row that is not an object
    whose ``files`` is a list of names: then no file of the folder has a
    time. A row that lists a name twice counts once.
    """
    if folder not in cache:
        listing = None
        try:
            with open(root / folder / MANIFEST_FILENAME, "rb") as f:
                doc = json.load(f)
        except (OSError, ValueError, RecursionError):
            doc = None
        rows = doc.get("frames") if isinstance(doc, dict) else None
        if isinstance(rows, list) and all(isinstance(row, dict) and isinstance(row.get("files"), list)
                                          and all(isinstance(n, str) for n in row["files"]) for row in rows):
            listing = {}
            for row in rows:
                for name in set(row["files"]):
                    listing.setdefault(name, []).append(row.get("capture_end_ns"))
        cache[folder] = listing
    return cache[folder]


def _analysis_time(root: Path, rel: str, cache: dict) -> Optional[int]:
    """Return the time an analysis file is stamped with; None for an attachment.

    A file has a time when its name is a frame name (:func:`_frame_name`),
    its folder's frame manifest reads, exactly one row of it lists the
    file's name, and that row's ``capture_end_ns`` is a time
    (:func:`_is_time`; a picture's seconds must fit its stamp). The time is
    that row's; the sequence is the file name's number, never the row's
    ``frame_number``.
    """
    folder, _, name = rel.rpartition("/")
    parsed = _frame_name(name)
    if parsed is None:
        return None
    listing = _manifest_listing(root, folder, cache)
    times = listing.get(name, []) if listing is not None else []
    if len(times) != 1 or not _is_time(times[0]):
        return None
    return times[0] if _fits_the_stamp(times[0], parsed[1]) else None


def _retried(attempt) -> int:
    """Run ``attempt()``; retry a PermissionError with short sleeps for up to :data:`RENAME_RETRY_S`.

    Returns how many retries it took. Raises the last PermissionError when
    the time is up, and any other error at once. See the HACK note above
    :data:`RENAME_RETRY_S`.
    """
    deadline = time.monotonic() + RENAME_RETRY_S
    retries = 0
    while True:
        try:
            attempt()
            return retries
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
        retries += 1
        time.sleep(_RENAME_SLEEP_S)


def _replace_into_place(source: Path, target: Path) -> int:
    """Put ``source`` in place of ``target`` (os.replace, which replaces an existing file); retried as :func:`_retried`.

    The one place a packed file replaces another, and only with
    ``pack-analysis --replace``; :func:`_rename_into_place` never replaces.
    """
    return _retried(lambda: os.replace(source, target))


def _replaceable(out: Path) -> None:
    """Refuse to replace ``out`` unless it reads, from its front, as an analysis file this packer wrote.

    The front is the MCAP magic and a whole header record whose profile is
    empty and whose library is :data:`ANALYSIS_LAYOUT`: what this packer
    writes first, so a cut-off analysis file can still be replaced. A link,
    a folder, a packed recording or any other file is refused.
    """
    if os.path.islink(out) or getattr(out, "is_junction", lambda: False)():
        raise PackError(f"{out} is a link: --replace replaces only an analysis file; nothing was written")
    if not out.is_file():
        raise PackError(f"{out} exists and is not a file: --replace replaces only an analysis file; nothing "
                        f"was written")
    library = None
    try:
        with open(out, "rb") as f:
            front = _Front(f, os.fstat(f.fileno()).st_size)
            if front.read(len(_MAGIC)) == _MAGIC and front.head()[0] == Opcode.HEADER:
                profile, library = front.text(), front.text()
                front.done()
                library = library if profile == b"" else None
    except (OSError, _Stop):
        library = None
    if library != ANALYSIS_LAYOUT.encode():
        raise PackError(f"{out} is not an analysis file ({ANALYSIS_LAYOUT}): --replace never replaces a packed "
                        f"recording or any other file; it is left as it was and nothing was written")


def pack_analysis(recording: Union[str, os.PathLike], out: Optional[Union[str, os.PathLike]] = None,
                  compression: str = "zstd", verify: bool = False, replace: bool = False) -> dict:
    """Write a recording's analysis folder into one MCAP file of layout ``rs-analysis/1``.

    Only ``<recording>/analysis_output`` is read, every file of it; nothing
    outside it, and nothing in it is changed. The file is written under a
    temporary name, ``<out>.partial``, beside the target, and put in place
    only when it is whole (and checked, with ``verify``). Any failure removes
    the temporary file and leaves the target as it was. See the module
    docstring for the layout.

    Parameters
    ----------
    recording : Union[str, os.PathLike]
        The recording's folder; its ``analysis_output`` is packed.
    out : Optional[Union[str, os.PathLike]]
        The file to write; default ``<recording>.analysis.mcap`` beside the
        recording's folder.
    compression : str
        ``"zstd"`` (the default) or ``"none"`` (for debugging).
    verify : bool
        Check the written file with :func:`check_analysis` before it is put
        in place.
    replace : bool
        Replace an existing file at ``out`` (only when the new one is whole,
        and checked with ``verify``), and only when that file reads from its
        front as an analysis file of this packer (a cut-off one too); any
        other file, a folder or a link is refused. Without it an existing
        file is refused and nothing is ever overwritten.

    Returns
    -------
    dict
        The report: ``file``, ``bytes`` (the file's size), ``messages``,
        ``attachments`` (unstamped files included), ``unstamped`` (files
        whose name looks like a frame's and that got no time), ``channels``
        (``{topic: messages}``), ``rename_retries`` (how often putting the
        file in place was retried, see :data:`RENAME_RETRY_S`), with
        ``verify`` ``verified``, and with ``replace`` ``replaced`` (whether
        a file was replaced).

    Raises
    ------
    PackError
        When the recording is not a folder, it holds no ``analysis_output``
        folder (or that is a link), the folder holds no file, a link, a name
        holding ``*`` or a name that is not UTF-8, a session marker in any
        spelling at any depth, a file or folder that cannot be read, a
        file's record could exceed the MCAP reader's record limit; the
        output exists (without ``replace``) or is not an analysis file (with
        it), lies inside the recording once links and ``..`` are resolved,
        its folder does not exist or cannot be written, or its temporary
        file exists; ``verify`` is asked and ``mcap-ros2-support`` cannot be
        imported; the check fails; or the file cannot be put in place.
        Nothing is left behind then.
    """
    if os.fspath(recording) == "":
        raise PackError("the recording argument is empty (an unset variable?): it would name the current folder; "
                        "nothing was written")
    root = Path(os.path.abspath(recording))
    if not root.is_dir():
        raise PackError(f"not a folder: {root}")
    folder = root / ANALYSIS_DIRNAME
    if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():      # Python 3.12+
        raise PackError(f"{folder} is a link: only the folder itself is packed")
    if not folder.is_dir():
        raise PackError(f"no {ANALYSIS_DIRNAME} folder in {root}")
    if compression not in COMPRESSION:
        raise PackError(f"unknown compression {compression!r}; one of {sorted(COMPRESSION)}")
    if verify:
        _decoder_factory()          # refuse before anything is written, not after
    out = Path(os.path.abspath(out)) if out is not None else root.with_name(root.name + ".analysis.mcap")
    if _inside_resolved(out, root):
        raise PackError(f"{out} is inside the recording")
    if os.path.lexists(out):
        if not replace:
            raise PackError(f"{out} exists (--replace replaces it)")
        _replaceable(out)
    files, _, sizes, _ = _walk(folder, leave_out=None, where="the analysis folder")
    if not files:
        raise PackError(f"no file in {folder}")
    markers = [rel for rel in files if _marker_spellings([rel.rpartition("/")[2]])]
    if markers:
        raise PackError(f"a session marker in the analysis folder: {markers[0]} ({len(markers)} such files); an "
                        f"analysis file never carries one (a folder that holds one may be deleted as a "
                        f"recording); nothing was written")
    cache: dict[str, Optional[dict]] = {}
    messages, attachments, unstamped = _split(files, lambda rel: _analysis_time(folder, rel, cache))
    too_large = _too_large(messages, attachments, sizes)
    if too_large:
        raise PackError(_too_large_text(too_large))
    messages.sort()
    metadata = {"layout": ANALYSIS_LAYOUT, "time_base": ANALYSIS_TIME_BASE, "messages": str(len(messages)),
                "attachments": str(len(attachments)), "unstamped": str(unstamped)}

    partial = out.with_name(out.name + ".partial")
    f = _open_output(partial, "xb")
    placed = False
    try:
        with f:
            _write_packed(f, folder, messages, attachments, compression, ANALYSIS_LAYOUT, _analysis_stream,
                          [(ANALYSIS_METADATA_NAME, metadata)])
            f.flush()
            os.fsync(f.fileno())
        channels: dict[str, int] = {}
        for m in messages:
            channels[m[1]] = channels.get(m[1], 0) + 1
        report = {"file": str(out), "bytes": partial.stat().st_size, "messages": len(messages),
                  "attachments": len(attachments), "unstamped": unstamped,
                  "channels": dict(sorted(channels.items()))}
        if verify:
            check = check_analysis(root, partial)
            if check["problems"]:
                raise PackError(f"the check failed ({len(check['problems'])} problems, first "
                                f"{check['problems'][:5]}); nothing was put in place")
            report["verified"] = True
        try:
            if replace:
                report["replaced"] = os.path.lexists(out)
                if report["replaced"]:
                    _replaceable(out)          # read again: it may have changed while this was written
                report["rename_retries"] = _replace_into_place(partial, out)
            else:
                report["rename_retries"] = _rename_into_place(partial, out)
            placed = True
        except FileExistsError:
            raise PackError(f"{out} appeared while packing; nothing was put in place") from None
        except OSError as e:
            raise PackError(f"the packed file could not be put in place ({e}); nothing was put in "
                            f"place") from None
    except PackError as e:
        raise PackError(f"{e}{_remove_partial(partial)}") from None
    finally:
        if not placed:                  # any other error, an interrupt included; a no-op after the above
            _remove_partial(partial)
    return report


def _remove_partial(partial: Path) -> str:
    """Remove a temporary file (a refused removal is retried); return '' or the words to add to a refusal."""
    try:
        _retried(lambda: os.unlink(partial))
    except FileNotFoundError:
        pass
    except OSError as e:
        return f"; and the temporary file {partial} could not be removed ({e})"
    return ""


# ---- unpacking -------------------------------------------------------------------------------------------------

def _metadata_names_problem(summary) -> Optional[str]:
    """Refusal text when the file's Metadata records are not ``rs-recording`` alone or followed by ``rs-frames``."""
    names = [index.name for index in summary.metadata_indexes]
    if names in ([METADATA_NAME], [METADATA_NAME, FRAMES_NAME]):
        return None
    if _is_analysis(summary):
        return f"an analysis file (layout {ANALYSIS_LAYOUT}), not a packed recording"
    return f"metadata records this layout does not write: {names}"


def _analysis_names_problem(summary) -> Optional[str]:
    """Refusal text when the file's Metadata records are not ``rs-analysis`` alone."""
    if _is_analysis(summary):
        return None
    names = [index.name for index in summary.metadata_indexes]
    if names in ([METADATA_NAME], [METADATA_NAME, FRAMES_NAME]):
        return f"a packed recording (layout {LAYOUT}), not an analysis file"
    return f"metadata records the layout {ANALYSIS_LAYOUT} does not write: {names}"


def _is_analysis(summary) -> bool:
    """Whether the file's Metadata records say it is an analysis file: ``rs-analysis`` and nothing else."""
    return [index.name for index in summary.metadata_indexes] == [ANALYSIS_METADATA_NAME]


def _file_layout(reader) -> tuple[str, dict]:
    """Return the file's layout and its layout Metadata record, told from the file; refuse any other layout."""
    if not _is_analysis(reader.get_summary()):
        return LAYOUT, _layout_metadata(reader)
    found = next((r.metadata for r in reader.iter_metadata() if r.name == ANALYSIS_METADATA_NAME), None)
    if found is None or found.get("layout") != ANALYSIS_LAYOUT:
        raise PackError(f"not a {ANALYSIS_LAYOUT} file (layout {found.get('layout') if found else None!r})")
    return ANALYSIS_LAYOUT, found


def _layout_metadata(reader) -> dict:
    """Return the file's ``rs-recording`` metadata; refuse a file of another layout or with other metadata records.

    An analysis file is refused with :data:`NOT_A_RECORDING`.
    """
    if _is_analysis(reader.get_summary()):
        raise PackError(NOT_A_RECORDING)
    found = None
    for record in reader.iter_metadata():
        if record.name == METADATA_NAME:
            found = record.metadata
    if found is None or found.get("layout") != LAYOUT:
        raise PackError(f"not a {LAYOUT} file (layout {found.get('layout') if found else None!r})")
    problem = _metadata_names_problem(reader.get_summary())
    if problem:
        raise PackError(problem)
    return found


_EXTENSION = re.compile(r"[A-Za-z0-9_]+")


def _parse_topic(topic: str) -> tuple[str, str]:
    """Split a topic ``<folder>.<ext>`` at its last dot; refuse one this layout does not write."""
    folder, dot, ext = topic.rpartition(".")
    if not dot or _EXTENSION.fullmatch(ext) is None or "*" in topic or topic.startswith("/"):
        raise PackError(f"a topic this layout does not write: {topic!r}")
    return folder, ext


def _channel_problems(summary) -> list[str]:
    """Check every channel's topic and that its encoding and schema fit its extension.

    ``png``: the CompressedImage schema (ros2msg) and the cdr encoding;
    ``json``: the json encoding and no schema; anything else: the encoding
    equal to the extension and no schema.
    """
    problems = []
    for channel in summary.channels.values():
        try:
            _, ext = _parse_topic(channel.topic)
        except PackError as e:
            problems.append(str(e))
            continue
        schema = summary.schemas.get(channel.schema_id)
        if ext == "png":
            ok = (channel.message_encoding == "cdr" and schema is not None
                  and schema.name == PICTURE_SCHEMA and schema.encoding == "ros2msg")
        else:
            ok = channel.schema_id == 0 and channel.message_encoding == ext
        if not ok:
            problems.append(f"the channel {channel.topic!r} disagrees with its extension")
    return problems


def _frame_path(topic: str, sequence: int) -> str:
    """Return the recording path a message on ``topic`` with ``sequence`` came from."""
    folder, ext = _parse_topic(topic)
    name = f"{sequence:06d}.{ext}"
    return f"{folder}/{name}" if folder else name


# On Windows a backslash also separates and a colon names a drive or a stream.
_WINDOWS_SEPARATORS = ("\\", ":") if os.name == "nt" else ()


def _create(folder: Path, rel: str, data: bytes) -> None:
    """Write a NEW file at ``rel`` inside ``folder``; refuses a path that would leave it."""
    parts = rel.split("/")
    if any(p in ("", ".", "..") or any(c in p for c in _WINDOWS_SEPARATORS) for p in parts):
        raise PackError(f"a path that would leave the folder: {rel!r}")
    target = folder.joinpath(*parts)
    if not _inside(Path(os.path.abspath(target)), folder):
        raise PackError(f"a path that would leave the folder: {rel!r}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(target, "xb") as f:
            f.write(data)
    except FileExistsError:
        raise PackError(f"two files of one name (or names that differ only by case here): {rel!r}") from None


# What reading a damaged file raises, from mcap's reader or from our own reads:
# McapError (bad magic, a record cut short: EndOfFile), ValueError (a chunk CRC,
# CRCValidationError; a name that is not UTF-8), EOFError, struct.error,
# zstandard.ZstdError (a chunk that does not decompress), MemoryError and
# OverflowError (a damaged length asks for an impossible read), OSError (a
# seek or read outside the file) and KeyError (a record naming a channel the
# summary does not hold: mcap's reader looks it up). Caught around READING the
# packed file only, never around writing the output, so a full disk still says
# what it is.
_DAMAGE = (McapError, ValueError, EOFError, struct.error, zstandard.ZstdError,
           MemoryError, OverflowError, OSError, KeyError)


def _open_packed(packed: Union[str, os.PathLike]):
    """Open a packed file for reading; a file that cannot be opened is a plain refusal."""
    try:
        return open(packed, "rb")
    except OSError as e:
        raise PackError(f"cannot open {packed}: {e.strerror or e}") from None

_MAGIC = b"\x89MCAP0\r\n"
_FOOTER_SIZE = 1 + 8 + 8 + 8 + 4          # opcode, length, summary start, summary offset start, CRC
_DATA_END_SIZE = 1 + 8 + 4                 # opcode, length, data section CRC
_NOT_PACKED = "cut off or not a packed recording (no MCAP footer and end magic where they belong)"


def _crc_of_range(f, start: int, end: int, crc: int = 0) -> int:
    """Return zlib.crc32 of the file's bytes in [start, end), read in 1 MiB blocks, continuing from ``crc``."""
    f.seek(start)
    left = end - start
    while left > 0:
        block = f.read(min(left, 1 << 20))
        if not block:
            raise PackError(_NOT_PACKED)
        crc = zlib.crc32(block, crc)
        left -= len(block)
    return crc


def _frame(f) -> tuple[int, int]:
    """Check both magics, the footer and the summary's CRC; return the DataEnd offset and its stored CRC.

    The summary CRC covers the summary section and the footer up to its CRC
    field (opcode, length, summary start, summary offset start), as mcap's
    writer computes it in ``finish()``. mcap's reader never checks it.
    """
    size = f.seek(0, os.SEEK_END)
    if size < 8 + _DATA_END_SIZE + _FOOTER_SIZE + 8:
        raise PackError(_NOT_PACKED)
    footer_at = size - 8 - _FOOTER_SIZE
    f.seek(0)
    head = f.read(8)
    f.seek(footer_at)
    tail = f.read(_FOOTER_SIZE + 8)
    if (head != _MAGIC or tail[-8:] != _MAGIC or tail[0] != Opcode.FOOTER
            or struct.unpack_from("<Q", tail, 1)[0] != _FOOTER_SIZE - 9):
        raise PackError(_NOT_PACKED)
    summary_start, _, stored = struct.unpack_from("<QQI", tail, 9)
    if summary_start == 0:
        raise PackError("a file without a summary: it cannot be checked")
    if not 8 + _DATA_END_SIZE <= summary_start <= footer_at:
        raise PackError(_NOT_PACKED)
    if _crc_of_range(f, summary_start, footer_at + _FOOTER_SIZE - 4) != stored:
        raise PackError("the file is damaged: its summary fails its CRC")
    data_end = summary_start - _DATA_END_SIZE
    f.seek(data_end)
    record = f.read(_DATA_END_SIZE)
    if record[0] != Opcode.DATA_END or struct.unpack_from("<Q", record, 1)[0] != 4:
        raise PackError(_NOT_PACKED)
    return data_end, struct.unpack_from("<I", record, 9)[0]


def _record_head_agrees(f, opcode: int, offset: int, length: int, data_end: int) -> bool:
    """Return whether the record at ``offset`` has ``opcode`` and a length field of ``length`` - 9, inside the data."""
    if offset < 8 or length < 9 or offset + length > data_end:
        return False
    f.seek(offset)
    head = f.read(9)
    return len(head) == 9 and head[0] == opcode and struct.unpack_from("<Q", head, 1)[0] == length - 9


def _index_problems(f, summary, data_end: int, attachment_crcs: bool = True,
                    chunks=None, attachments=None) -> list[str]:
    """Check what the (CRC-checked) summary points at, before anything is read through it.

    The statistics' counts must match the indexes; every chunk, attachment and
    metadata record must lie inside the data section with its own opcode and
    length field agreeing with its index; every attachment's CRC must match
    (mcap's reader skips it: zlib.crc32 over the record after its opcode and
    length and before its 4-byte CRC field, as mcap's writer computes it);
    ``check_pack`` checks those CRCs with its own code and passes False.
    ``chunks`` and ``attachments`` (lists of indexes) narrow the record checks
    to the records that will be read (``extract``); None means every one.
    """
    if summary is None or summary.statistics is None:
        return ["a summary without statistics"]
    stats = summary.statistics
    problems = []
    if (len(summary.chunk_indexes) != stats.chunk_count
            or len(summary.attachment_indexes) != stats.attachment_count
            or len(summary.metadata_indexes) != stats.metadata_count):
        problems.append("the summary's indexes do not match its statistics")
    for index in (summary.chunk_indexes if chunks is None else chunks):
        if not _record_head_agrees(f, Opcode.CHUNK, index.chunk_start_offset, index.chunk_length, data_end):
            problems.append(f"the chunk at {index.chunk_start_offset} disagrees with its index")
    for index in summary.metadata_indexes:
        if not _record_head_agrees(f, Opcode.METADATA, index.offset, index.length, data_end):
            problems.append(f"the metadata record at {index.offset} disagrees with its index")
    for index in (summary.attachment_indexes if attachments is None else attachments):
        if not _record_head_agrees(f, Opcode.ATTACHMENT, index.offset, index.length, data_end):
            problems.append(f"the attachment {index.name!r} disagrees with its index")
            continue
        if not attachment_crcs:
            continue
        end = index.offset + index.length
        f.seek(end - 4)
        (stored,) = struct.unpack("<I", f.read(4))
        if _crc_of_range(f, index.offset + 9, end - 4) != stored:
            problems.append(f"the attachment {index.name!r} fails its CRC")
    return problems


def unpack(packed: Union[str, os.PathLike], folder: Union[str, os.PathLike]) -> dict:
    """Give back the whole recording, or the whole analysis folder, a packed file holds, every file byte for byte.

    The layout is told from the file (its Metadata records), never from its
    name: a recording (``rs-recording/1``) or an analysis folder
    (``rs-analysis/1``, see :func:`pack_analysis`; it has no filter and
    never carries a session marker: one in any spelling, at any depth, is
    refused before anything is written). An analysis folder is written into
    ``<folder>.partial`` and renamed into place only when every file is
    written (a rename refused for want of permission is retried for up to
    :data:`RENAME_RETRY_S`); any refusal or error removes it, so nothing is
    left. Before anything is written: both magics and the footer, the summary's
    CRC, what the summary's indexes point at (each chunk's and attachment's
    own opcode and length, each attachment's CRC) and the metadata's counts
    against the summary's statistics. Each chunk's CRC is checked as it is
    read. The session marker is written last, only when every other file is
    written and every check passed, so a folder left by a refusal never looks
    like a whole recording.

    The data section's CRC is NOT checked here: that would read the whole file
    twice (``check_pack`` and ``pack --verify`` check it). TODO(pack): the size
    run decides whether unpack checks it too.

    Parameters
    ----------
    packed : Union[str, os.PathLike]
        A file of layout ``rs-recording/1`` or ``rs-analysis/1``.
    folder : Union[str, os.PathLike]
        Where the recording or the analysis folder is written: a new or
        empty folder.

    Returns
    -------
    dict
        ``files``, ``messages`` and ``attachments`` written; for a part (a
        file packed with choosing terms, which holds no session marker) also
        ``part``: True and ``filter``: its terms; for an analysis file also
        ``layout``: ``rs-analysis/1`` and ``rename_retries``.

    Raises
    ------
    PackError
        When the folder is not empty, the file cannot be opened, is cut off,
        damaged or of another layout, its filter is not one this layout
        writes, it holds a session marker under another spelling than
        ``.rs_session`` (or any marker, in a part), a topic
        does not parse as ``<folder>.<ext>`` or its channel disagrees with its
        extension, or a path in it would leave the folder; for an analysis
        file also when it carries a session marker, ``<folder>.partial``
        exists or cannot be made, or the last rename fails. A refusal
        before writing says nothing was written; one part-way through a
        recording says how many files were written and that no session
        marker was; one part-way through an analysis file says nothing was
        written (or where the files are left, if they could not be removed).
    """
    dest = Path(os.path.abspath(folder))
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise PackError(f"{dest} is not an empty folder")
    with _open_packed(packed) as f:
        try:
            data_end, _ = _frame(f)
            f.seek(0)
            reader = make_reader(f, validate_crcs=True)      # checks each chunk's CRC as it reads it
            summary = reader.get_summary()
            damage = _index_problems(f, summary, data_end)
            layout, meta = _file_layout(reader) if not damage else (LAYOUT, {})
        except PackError as e:
            raise PackError(f"{e}; nothing was written") from None
        except _DAMAGE as e:
            raise PackError(f"the file is damaged ({type(e).__name__}: {e}); nothing was written") from None
        if damage:
            raise PackError(f"the file is damaged: {'; '.join(damage[:3])}; nothing was written")
        analysis = layout == ANALYSIS_LAYOUT
        foreign = _channel_problems(summary)
        if foreign:
            raise PackError(f"{'; '.join(foreign[:3])}; nothing was written")
        stats = summary.statistics
        if (meta.get("messages"), meta.get("attachments")) != (str(stats.message_count),
                                                                str(stats.attachment_count)):
            raise PackError(f"its metadata says {meta.get('messages')} messages and {meta.get('attachments')} "
                            f"attachments, its summary {stats.message_count} and {stats.attachment_count}; "
                            f"nothing was written")
        part = None
        if not analysis:                 # an analysis file knows no filter and no session marker
            try:
                part = _filter_from(meta["filter"]) if "filter" in meta else None
            except PackError as e:
                raise PackError(f"{e}; nothing was written") from None
            spellings = _marker_spellings(i.name for i in summary.attachment_indexes)
            if part is not None and spellings:
                raise PackError(f"a session marker ({spellings[0]!r}) in a part; nothing was written")
            others = [n for n in spellings if n != SESSION_MARKER]
            if others:
                raise PackError(f"a session marker under another spelling ({others[0]!r}); nothing was written")
        else:
            markers = [i.name for i in summary.attachment_indexes if _marker_spellings([i.name.rpartition("/")[2]])]
            if markers:
                raise PackError(f"a session marker in an analysis file ({markers[0]!r}): a folder that holds one "
                                f"may be deleted as a recording; nothing was written")
            partial = dest.with_name(dest.name + ".partial")
            if os.path.lexists(partial):
                raise PackError(f"{partial} exists (an earlier unpack that was stopped?); nothing was written")

        counts = {"messages": 0, "attachments": 0}

        def refuse(why: str) -> None:
            if analysis:                 # the caller removes the .partial folder and says so
                raise PackError(why)
            raise PackError(f"{why}; {counts['messages'] + counts['attachments']} files were written to "
                            f"{dest} and no session marker: that folder is not a whole recording")

        def damaged(e: BaseException) -> None:
            refuse(f"the file is damaged ({type(e).__name__}: {e})")

        # Writes every file into ``target``; a recording's session marker last.
        def fill(target: Path) -> None:
            def write(rel: str, data: bytes, kind: str) -> None:
                try:
                    _create(target, rel, data)     # a refusal; an OSError of the disk is not caught
                except PackError as e:
                    refuse(str(e))
                counts[kind] += 1

            messages = reader.iter_messages()
            while True:
                try:
                    schema, channel, message = next(messages)
                except StopIteration:
                    break
                except _DAMAGE as e:
                    damaged(e)
                try:
                    if schema is not None and schema.name != PICTURE_SCHEMA:
                        raise PackError(f"a schema this layout does not write: {schema.name!r}")
                    data = unwrap_picture(message.data) if schema is not None else message.data
                    rel = _frame_path(channel.topic, message.sequence)
                except PackError as e:
                    refuse(str(e))
                write(rel, data, "messages")
            marker = None
            attachments = reader.iter_attachments()
            while True:
                try:
                    attachment = next(attachments)
                except StopIteration:
                    break
                except _DAMAGE as e:
                    damaged(e)
                if not analysis and attachment.name == SESSION_MARKER and marker is None:
                    marker = attachment.data          # held back: written last
                else:
                    write(attachment.name, attachment.data, "attachments")
            held = 0 if marker is None else 1
            if (str(counts["messages"]), str(counts["attachments"] + held)) != (meta.get("messages"),
                                                                                  meta.get("attachments")):
                refuse(f"the file holds {counts['messages']} messages and {counts['attachments'] + held} "
                       f"attachments; its metadata says {meta.get('messages')} and {meta.get('attachments')}")
            if marker is not None:
                write(SESSION_MARKER, marker, "attachments")

        rename_retries = None
        if not analysis:
            dest.mkdir(parents=True, exist_ok=True)
            fill(dest)
        else:
            # All or nothing: an analysis tree has no marker to tell a part from a whole, so it is written
            # into <folder>.partial and renamed into place only when every file is written and checked.
            try:
                partial.mkdir(parents=True)
            except FileExistsError:
                raise PackError(f"{partial} exists (an earlier unpack that was stopped?); nothing was "
                                f"written") from None
            except OSError as e:
                raise PackError(f"cannot write {partial}: {e.strerror or e}; nothing was written") from None
            done = False
            try:
                fill(partial)
                try:
                    if dest.exists():
                        dest.rmdir()                   # empty, as checked at the start
                    rename_retries = _rename_into_place(partial, dest)
                except FileExistsError:
                    raise PackError(f"{dest} appeared while unpacking") from None
                except OSError as e:
                    raise PackError(f"the unpacked folder could not be renamed into place ({e})") from None
                done = True
            except PackError as e:
                raise PackError(f"{e}; {_remove_tree(partial)}") from None
            finally:
                if not done:                           # any other error, an interrupt included
                    _remove_tree(partial)
    report = {"files": counts["messages"] + counts["attachments"], **counts}
    if part is not None:
        report.update(part=True, filter=part)
    if analysis:
        report.update(layout=ANALYSIS_LAYOUT, rename_retries=rename_retries)
    return report


def _remove_tree(folder: Path) -> str:
    """Remove a ``.partial`` folder this run made (a refused removal is retried); say what is left."""
    try:
        _retried(lambda: shutil.rmtree(folder))
    except FileNotFoundError:
        pass
    except OSError as e:
        return f"the files written are left at {folder}, which could not be removed ({e})"
    return "nothing was written"


# ---- recovering a file that was cut off ------------------------------------------------------------------------
# A file is written front to back, so a copy that stopped, a full disk or a
# crash leaves a PREFIX of it, without the summary and the footer that unpack
# and extract need. recover reads the file from the front, one record at a
# time, with our own framing: a record is taken only when its 9-byte head
# (opcode, length) and every byte its length declares lie inside the file.
# mcap's StreamReader is not used for the framing: at a cut it raises
# EndOfFile or struct.error alike, between two records as well as inside one,
# so its errors cannot tell a clean prefix from a record cut in two.

#: Why reading from the front stopped: the report's ``stopped.reason``.
RECOVER_STOPS = {
    "end-of-file": "the file ends between two records (a clean cut)",
    "cut-inside-record": "the file ends inside a record (or a damaged length points past its end)",
    "crc": "a chunk or an attachment fails its CRC",
    "no-crc": "a chunk whose stored CRC is 0, which cannot be proven; this layout's packer always stores one, "
              "but a real CRC is 0 for about one chunk in four thousand million, and the reading stops there too",
    "unreadable": "a record whose fields do not add up to its length, or that does not decompress or parse",
    "unexpected-record": "a record this layout does not write there (in the data section, or inside a chunk)",
    "foreign": "a chunk compressed in a way this layout does not write, or a channel or schema id defined "
               "again with different content",
    "too-large": "a record too large to read into memory here",
    "read-error": "reading the file failed",
    "data-end": "the end of the data section: every record of it was read",
}


class _Stop(Exception):
    """Reading from the front stops here: not an error, the report's stopping point.

    Parameters
    ----------
    offset : int
        Where the record that is not taken starts (the file's size at a clean
        cut).
    reason : str
        A key of :data:`RECOVER_STOPS`.
    detail : str
        What was found there, in words.
    """

    def __init__(self, offset: int, reason: str, detail: str):
        super().__init__(detail)
        self.offset, self.reason, self.detail = offset, reason, detail


class _Front:
    """A packed file read from its first byte on, with the running CRC of every byte read (the data section's).

    Parameters
    ----------
    f : BinaryIO
        The packed file, open for reading at its first byte.
    size : int
        The file's size in bytes.
    """

    def __init__(self, f: BinaryIO, size: int):
        self.f, self.size, self.offset, self.crc = f, size, 0, 0
        self.record = 0                       # where the record being read starts
        self.end = size                       # where it ends

    def read(self, n: int) -> bytes:
        try:
            data = self.f.read(n)
        except OSError as e:
            raise _Stop(self.record, "read-error", f"reading at {self.offset}: {e.strerror or e}") from None
        except (MemoryError, OverflowError) as e:
            raise _Stop(self.record, "too-large", f"the record at {self.record} asks for {n} bytes at once "
                                                  f"({type(e).__name__})") from None
        if len(data) != n:
            raise _Stop(self.record, "read-error", f"a short read at {self.offset}: the file changed while read")
        self.crc = zlib.crc32(data, self.crc)
        self.offset += n
        return data

    def head(self) -> tuple[int, int]:
        """Read the next record's head, once the whole record is proven to lie inside the file.

        Returns
        -------
        tuple[int, int]
            The record's opcode and length.

        Raises
        ------
        _Stop
            At the end of the file (between two records: a clean cut), or
            when the head or the length it declares runs past the end.
        """
        self.record = start = self.offset
        if start == self.size:
            raise _Stop(start, "end-of-file", f"the file ends at {start}, between two records")
        if start + 9 > self.size:
            raise _Stop(start, "cut-inside-record", f"the file ends {self.size - start} bytes into the head "
                                                    f"of the record at {start}")
        head = self.read(9)
        opcode, length = head[0], struct.unpack_from("<Q", head, 1)[0]
        if length > self.size - start - 9:
            raise _Stop(start, "cut-inside-record", f"the record at {start} (opcode {opcode}) declares {length} "
                                                    f"bytes; the file ends {self.size - start - 9} bytes into it")
        self.end = start + 9 + length
        return opcode, length

    def take(self, n: int) -> bytes:
        """Read the next ``n`` bytes of the current record.

        Parameters
        ----------
        n : int
            How many bytes the field holds.

        Returns
        -------
        bytes
            The field's bytes.

        Raises
        ------
        _Stop
            When the field runs past the record's end, or the read fails.
        """
        if n > self.end - self.offset:
            raise _Stop(self.record, "unreadable", f"a field of the record at {self.record} runs past its end")
        return self.read(n)

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def text(self) -> bytes:
        return self.take(self.u32())

    def done(self) -> None:
        """Require that the fields read fill the record's length exactly.

        Raises
        ------
        _Stop
            When they do not.
        """
        if self.offset != self.end:
            raise _Stop(self.record, "unreadable", f"the fields of the record at {self.record} do not fill "
                                                   f"its length")


def _decode(raw: bytes, what: str) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise PackError(f"{what} that is not UTF-8: {raw!r}") from None


def _string_map(raw: bytes) -> dict[str, str]:
    """Read a Metadata record's map (length-prefixed key and value strings); refuse one that runs short."""
    values, pos = {}, 0
    while pos < len(raw):
        pair = []
        for _ in range(2):
            (n,) = struct.unpack_from("<I", raw, pos)
            if pos + 4 + n > len(raw):
                raise ValueError("a string runs past the map's end")
            pair.append(raw[pos + 4:pos + 4 + n].decode("utf-8"))
            pos += 4 + n
        values[pair[0]] = pair[1]
    return values


_IN_A_CHUNK = {Opcode.SCHEMA: Schema, Opcode.CHANNEL: Channel, Opcode.MESSAGE: Message}


def _chunk_records(start: int, compression: bytes, size: int, crc: int, data: bytes) -> list:
    """Decompress a chunk, prove its CRC and read its records; only schemas, channels and messages belong in one."""
    try:
        raw = zstandard.decompress(data, max_output_size=size) if compression == b"zstd" else data
    except MemoryError:
        raise _Stop(start, "too-large", f"the chunk at {start} does not decompress in memory") from None
    except Exception as e:                  # any decoder's own error (zstandard's, a RuntimeError): damage
        raise _Stop(start, "unreadable", f"the chunk at {start} does not decompress: {type(e).__name__}: {e}") \
            from None
    if zlib.crc32(raw) != crc:
        raise _Stop(start, "crc", f"the chunk at {start} fails its CRC")
    if len(raw) != size:
        raise _Stop(start, "unreadable", f"the chunk at {start} holds {len(raw)} bytes; its head says {size}")
    records, pos = [], 0
    while pos < len(raw):
        if pos + 9 > len(raw):
            raise _Stop(start, "unreadable", f"the chunk at {start} ends inside a record's head")
        opcode, (length,) = raw[pos], struct.unpack_from("<Q", raw, pos + 1)
        if opcode not in _IN_A_CHUNK:
            raise _Stop(start, "unexpected-record", f"the chunk at {start} holds a record of opcode {opcode}; "
                                                    f"only schemas, channels and messages belong in a chunk")
        body = raw[pos + 9:pos + 9 + length]
        try:
            if len(body) != length:
                raise ValueError("it runs past the chunk's end")
            stream = ReadDataStream(BytesIO(body))
            record = (Message.read(stream, length) if opcode == Opcode.MESSAGE
                      else _IN_A_CHUNK[opcode].read(stream))
            if stream.count != length:
                raise ValueError("its fields do not fill its length")
        except Exception as e:              # mcap's readers raise struct.error, EndOfFile, UnicodeDecodeError ...
            raise _Stop(start, "unreadable", f"a record of opcode {opcode} at {pos} inside the chunk at {start}: "
                                             f"{type(e).__name__}: {e}") from None
        records.append(record)
        pos += 9 + length
    return records


def _front_records(front: _Front):
    """Yield what the data section holds, record by record from the current offset, as it is proven.

    Yields ``("chunk", start, records)`` (the records inside a chunk whose
    CRC matches), ``("attachment", Attachment)`` (one whose CRC matches) and
    ``("metadata", name, map)``. Ends by raising :class:`_Stop`. A file that
    is foreign rather than damaged (a CRC-proven name that is not UTF-8)
    raises PackError.
    """
    while True:
        crc_before = front.crc
        opcode, length = front.head()
        start = front.record
        if opcode == Opcode.CHUNK:
            fields = [front.u64(), front.u64(), front.u64(), front.u32()]   # start, end, size, CRC
            compression = front.text()
            data = front.take(front.u64())
            front.done()
            if fields[3] == 0:
                raise _Stop(start, "no-crc", f"the chunk at {start} stores no CRC")
            if compression not in (b"zstd", b""):
                raise _Stop(start, "foreign", f"the chunk at {start} is compressed as {compression[:40]!r}; this "
                                              f"layout writes zstd or nothing")
            yield ("chunk", start, _chunk_records(start, compression, fields[2], fields[3], data))
        elif opcode == Opcode.ATTACHMENT:
            times = front.take(16)                               # log time, create time
            name, media = front.text(), front.text()
            data = front.take(front.u64())
            (stored,) = struct.unpack("<I", front.take(4))
            front.done()
            # The CRC of the record after its head and before its CRC field, as mcap's writer computes it.
            crc = zlib.crc32(times)
            for piece in (struct.pack("<I", len(name)), name, struct.pack("<I", len(media)), media,
                          struct.pack("<Q", len(data)), data):
                crc = zlib.crc32(piece, crc)
            if crc != stored:
                raise _Stop(start, "crc", f"the attachment at {start} fails its CRC")
            log_time, create_time = struct.unpack("<QQ", times)
            yield ("attachment", Attachment(log_time=log_time, create_time=create_time,
                                            name=_decode(name, "an attachment name"),
                                            media_type=_decode(media, "a media type"), data=data))
        elif opcode == Opcode.METADATA:
            name = front.text()
            pairs = front.take(front.u32())
            front.done()
            try:
                yield ("metadata", name.decode("utf-8"), _string_map(pairs))
            except (ValueError, struct.error) as e:          # UnicodeDecodeError is a ValueError
                raise _Stop(start, "unreadable", f"the metadata record at {start}: {type(e).__name__}: {e}") from None
        elif opcode == Opcode.MESSAGE_INDEX:
            front.take(2)
            front.take(front.u32())
            front.done()
        elif opcode == Opcode.DATA_END:
            (stored,) = struct.unpack("<I", front.take(4))
            front.done()
            raise _Stop(start, "data-end", "the data section's CRC " + (
                "matches" if stored == crc_before else "is not stored" if stored == 0 else
                "FAILS: a byte that no chunk or attachment CRC covers is damaged (the header, a metadata record, "
                "a message index, a chunk's head fields, or any record's opcode and length); every file given "
                "back came from a record whose own CRC matches"))
        else:
            raise _Stop(start, "unexpected-record", f"the record at {start} has opcode {opcode}, which this "
                                                    f"layout does not write in the data section")


def recover(packed: Union[str, os.PathLike], folder: Union[str, os.PathLike]) -> dict:
    """Give back every whole file of a packed file that was cut off or damaged, read from its front.

    The file is read record by record from its first byte, without its
    summary or footer, and the reading stops at the first record that is not
    whole or fails a check: a chunk is given back only whole and only when its
    CRC matches (a chunk that stores no CRC stops the reading), an attachment
    only whole and only when its CRC matches. Each message becomes its file
    as :func:`unpack` writes it. Every whole file before the stopping point is
    written, those of the last time group too. On a file that is not cut off
    it gives back everything but the session marker, or what lies before the
    first damage. Inside a chunk only schemas, channels and messages belong;
    anything else, a compression this layout does not write, or a channel or
    schema id defined again with other content stops the reading at that
    chunk, before any of its files is written.

    The messages lie in three streams one after another (``tracked_actors``,
    ``json``, ``other``: see the module docstring). A chunk that is cut off
    cannot be read to tell its stream, but the layout bounds where the stop
    lies: after the last whole chunk of stream g it lies in g, in a later
    stream (a stream with no message is skipped) or after the message
    chunks; the first byte of the record it stopped at, when it reads, says
    whether that record is a chunk or not. The report gives exactly that
    (``last_whole_stream``, ``stop_in``), and per stream what came back. A
    stream is said to have come back whole only when every place the stop
    may lie is after it: a stop in the ``other`` stream leaves every
    TrackedActors and JSON file (each sensor's metadata, FrameCosts); a stop
    known to lie after the ``tracked_actors`` stream but perhaps inside the
    ``json`` one leaves every TrackedActors file and says the JSON files
    may be cut.

    What the report can KNOW of the last time group, computed WITHIN the
    stream of the last message given back (the order argument holds only
    inside one stream): there the messages lie in (log time, topic,
    sequence) order, so a channel of that stream seen earlier that sorts
    after the last message given back, and has no message at its time, MAY
    have lost it to the stop; one that sorts before it has none at that
    time. What it CANNOT know: a channel with no earlier message in what was
    given back cannot be named, so while the group is not whole any channel
    of the stream that sorts after the last message given back may be
    missing at that time, listed or not (the report says so in a note and in
    ``may_miss_unseen_channels``). Once the message chunks are known to have
    ended (an attachment, a Metadata record or DataEnd was read, or the
    record the reading stopped at is one), the group is whole.

    It NEVER writes the session marker, even when the marker's attachment is
    whole: a recovered folder is not proven to be a whole recording, and the
    plugin must never take it for one. It writes into ``<folder>.partial``
    beside the target and renames that to ``<folder>`` when done (a rename
    refused for want of permission is retried for up to
    :data:`RENAME_RETRY_S`); a refusal part-way leaves the ``.partial``
    folder and names it. A cut in the message chunks gives no attachment (no
    ``sensor_config.json``, no whole-recording file).

    Parameters
    ----------
    packed : Union[str, os.PathLike]
        A file of layout ``rs-recording/1``, whole, cut off or damaged.
    folder : Union[str, os.PathLike]
        Where the files are written: a new or empty folder.

    Returns
    -------
    dict
        ``file``, ``folder``, ``file_bytes``; ``stopped``: ``offset`` (where
        the record that was not taken starts; the file's size at a clean
        cut), ``reason`` (a key of :data:`RECOVER_STOPS`) and ``detail``;
        ``everything_but_the_marker`` (True when the end of the data section
        was reached, so no record of it was left behind, and ``complete`` is
        true); ``files``,
        ``messages`` and ``attachments`` written; ``marker_left_out`` (the
        marker's attachment was read and not written); ``reached``
        (``attachments``, ``rs_recording``, ``data_end``: whether the reading
        got that far); ``stated`` (the counts the ``rs-recording`` record
        states, None when it was not reached); ``complete`` (whether the
        messages written and the attachments read, the marker counted, equal
        those counts; for a part, complete for that part; None when it was
        not reached); ``part`` (whether that record says the file is a part;
        None when it was not reached) and ``filter`` (a part's terms);
        ``channels`` (per topic: ``frames``, ``first`` and ``last`` frame
        number); ``last_whole_stream`` (the stream of the last whole message
        chunk given back; None for none); ``stop_in`` (every place the stop
        may lie: stream names and :data:`AFTER_MESSAGES`); ``streams`` (per
        stream: ``messages`` given back, ``whole``: True when the stop is
        known to lie after the stream, and the last message given back,
        ``last_frame``, ``last_time_ns`` and ``last_time_s``, None when none
        came back); ``last_time_group`` (None when no message was given
        back), computed within the stream of the last message given back:
        ``stream``, ``time_ns``, ``time_s``, ``frames`` (the frame numbers
        at that time), ``last_topic`` (the topic of the last message given
        back), ``whole`` (the message chunks are known to have ended before
        the stop),
        ``in_order`` (False when the messages given back are not in the
        layout's order, each stream in its own and the streams one after
        another: then ``order_problem`` says where, and the streams and the
        group's lists cannot be trusted), ``has`` (the stream's channels with
        a message at that time), ``may_be_cut`` (the stream's channels seen
        earlier that sort after ``last_topic`` and have none at that time:
        the stop may have taken theirs; empty when ``whole``),
        ``not_at_this_time`` (the stream's channels seen earlier that have
        none at that time, and the stop did not take it) and
        ``may_miss_unseen_channels`` (True whenever the group is not whole
        and its stream is not ``tracked_actors``, which has one channel: a
        channel never seen before in what was given back cannot be listed,
        and any channel of the stream that sorts after ``last_topic`` may be
        missing at that time); ``rename_retries`` (how often the last rename
        was retried); ``notes`` (what the stopping point means, in words:
        where the stop may lie, which streams came back whole and which may
        be cut, each with its count and its last message given back; every
        note holds for every place the stop may lie).

    Raises
    ------
    PackError
        When the folder is not empty or ``<folder>.partial`` exists, the file
        cannot be opened, does not start with the MCAP magic and a whole
        header whose library is this layout's (an analysis file is refused
        with :data:`NOT_A_RECORDING`), holds no whole record beyond
        the header, or gives back no file at all (nothing is written then);
        or when it is foreign rather than damaged: a topic or a name that
        does not parse or would leave the folder, a channel that disagrees
        with its extension, a schema this layout does not write, a message on
        a channel the file has not defined, a session marker under another
        spelling, or two files of one name (a refusal part-way says how many
        files were written to the ``.partial`` folder); or when the last
        rename fails (retried while refused for want of permission; the
        ``.partial`` folder is left and named). An error while writing the
        output, such as a full disk, is not caught.
    """
    dest = Path(os.path.abspath(folder))
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise PackError(f"{dest} is not an empty folder")
    partial = dest.with_name(dest.name + ".partial")
    if os.path.lexists(partial):
        raise PackError(f"{partial} exists (an earlier recovery that was refused part-way?); nothing was written")
    counts = {"messages": 0, "attachments": 0}

    def refuse(why: str) -> None:
        written = counts["messages"] + counts["attachments"]
        if written:
            raise PackError(f"{why}; {written} files were written to {partial} and no session marker: that "
                            f"folder is not a whole recovery")
        raise PackError(f"{why}; nothing was written")

    with _open_packed(packed) as f:
        try:
            size = f.seek(0, os.SEEK_END)
            f.seek(0)
        except OSError as e:
            raise PackError(f"cannot read {packed}: {e.strerror or e}") from None
        front = _Front(f, size)
        try:
            if size < len(_MAGIC) or front.read(len(_MAGIC)) != _MAGIC:
                raise PackError("not a packed recording: no MCAP magic at its start")
            if front.head()[0] != Opcode.HEADER:
                raise PackError("not a packed recording: no header after the magic")
            front.text()                        # the profile
            library = front.text()
            front.done()
        except _Stop as stop:
            if stop.reason == "read-error":
                raise PackError(f"cannot read {packed}: {stop.detail}; nothing was written") from None
            raise PackError(f"not a packed recording: its header does not read ({stop.detail}); "
                            f"nothing was written") from None
        except PackError as e:
            raise PackError(f"{e}; nothing was written") from None
        if library == ANALYSIS_LAYOUT.encode():
            raise PackError(f"{NOT_A_RECORDING}; nothing was written")
        if library != LAYOUT.encode():
            raise PackError(f"not a {LAYOUT} file (its header's library is {library[:80]!r}); nothing was written")
        records = _front_records(front)
        try:
            first = next(records)               # the first record beyond the header, proven
        except _Stop as stop:
            if stop.reason in ("end-of-file", "cut-inside-record"):
                raise PackError(f"the file holds no whole record beyond its header ({stop.detail}); "
                                f"nothing was written") from None
            raise PackError(f"no file can be given back ({stop.detail}); nothing was written") from None
        except PackError as e:
            raise PackError(f"{e}; nothing was written") from None

        channels: dict[int, Channel] = {}
        schemas: dict[int, Schema] = {}
        frames: dict[str, set[int]] = {}
        # The last time group, within the stream of the last message given back: the order argument holds
        # only inside one stream (each in its own order; the streams one after another).
        last_stream: Optional[int] = None                     # the stream of the last message given back
        last_key: dict[int, tuple] = {}                       # stream -> its last message's order key
        last_message: dict[int, tuple[int, str]] = {}         # stream -> (log time, topic) of that message
        group: dict[str, set[int]] = {}                       # topic -> frame numbers at the last time
        seen: dict[int, set[str]] = {0: set(), 1: set(), 2: set()}     # per stream, every topic so far
        disorder: Optional[str] = None
        last_whole: Optional[int] = None                      # the stream of the last whole chunk given back
        given: dict[int, list] = {0: [0, None], 1: [0, None], 2: [0, None]}   # stream -> [messages, (frame, time)]
        meta: Optional[dict] = None
        marker_left_out = False
        reached_attachments = reached_metadata = False

        def check_channel(channel: Channel) -> None:
            problems = _channel_problems(SimpleNamespace(channels={channel.id: channel}, schemas=schemas))
            if problems:
                refuse(problems[0])

        def write(rel: str, data: bytes, kind: str) -> None:
            try:
                _create(partial, rel, data)    # a refusal; an OSError of the disk is not caught
            except PackError as e:
                refuse(str(e))
            counts[kind] += 1

        # A stop when the chunk defines a channel or schema id again with other content; checked before any
        # file of the chunk is written.
        def redefined(start: int, records: list) -> Optional[_Stop]:
            books = {Channel: dict(channels), Schema: dict(schemas)}
            for record in records:
                book = books.get(type(record))
                if book is not None and book.setdefault(record.id, record) != record:
                    kind = type(record).__name__.lower()
                    return _Stop(start, "foreign", f"the chunk at {start} defines {kind} {record.id} again with "
                                                   f"different content")
            return None

        item = first
        stop: Optional[_Stop] = None
        while True:
            if item[0] == "chunk":
                stop = redefined(item[1], item[2])
                if stop is not None:
                    break
                chunk_streams: set[int] = set()
                for record in item[2]:
                    if isinstance(record, Schema):
                        schemas[record.id] = record
                    elif isinstance(record, Channel):
                        check_channel(record)
                        channels[record.id] = record
                    else:
                        channel = channels.get(record.channel_id)
                        if channel is None:
                            refuse(f"a message on channel {record.channel_id}, which the file has not defined")
                        schema = schemas.get(channel.schema_id) if channel.schema_id else None
                        try:
                            if schema is not None and schema.name != PICTURE_SCHEMA:
                                raise PackError(f"a schema this layout does not write: {schema.name!r}")
                            data = unwrap_picture(record.data) if schema is not None else record.data
                            rel = _frame_path(channel.topic, record.sequence)
                        except PackError as e:
                            refuse(str(e))
                        write(rel, data, "messages")
                        frames.setdefault(channel.topic, set()).add(record.sequence)
                        s, t, topic = _stream(channel.topic), record.log_time, channel.topic
                        key = _stream_key(s, t, topic, record.sequence)
                        if disorder is None and last_stream is not None and s < last_stream:
                            disorder = (f"{topic} frame {record.sequence} ({STREAMS[s]} stream) follows a message "
                                        f"of the {STREAMS[last_stream]} stream")
                        elif disorder is None and s in last_key and key < last_key[s]:
                            before = last_message[s]
                            disorder = (f"{topic} frame {record.sequence} at {t} ns follows {before[1]} frame "
                                        f"{last_key[s][-1]} at {before[0]} ns")
                        if s != last_stream or t != last_message[s][0]:
                            group = {}
                        group.setdefault(topic, set()).add(record.sequence)
                        seen[s].add(topic)
                        last_key[s], last_message[s], last_stream = key, (t, topic), s
                        given[s][0] += 1
                        given[s][1] = (record.sequence, t)
                        chunk_streams.add(s)
                if chunk_streams:
                    last_whole = max(chunk_streams)
            elif item[0] == "attachment":
                reached_attachments = True
                attachment = item[1]
                spellings = _marker_spellings([attachment.name])
                if attachment.name == SESSION_MARKER:
                    marker_left_out = True        # never written: see the docstring
                elif spellings:
                    refuse(f"a session marker under another spelling ({spellings[0]!r})")
                else:
                    write(attachment.name, attachment.data, "attachments")
            elif item[0] == "metadata":
                reached_metadata = True
                if item[1] == METADATA_NAME and meta is None:
                    meta = item[2]
            try:
                item = next(records)
            except _Stop as e:
                stop = e
                break
            except PackError as e:
                refuse(str(e))
        # The record the reading stopped at: its opcode, when its first byte lies in the file and reads.
        stopped_opcode = None
        if stop.reason != "data-end" and stop.offset < size:
            try:
                f.seek(stop.offset)
                head = f.read(1)
                stopped_opcode = head[0] if len(head) == 1 else None
            except (OSError, ValueError, MemoryError, OverflowError):
                pass

    written = counts["messages"] + counts["attachments"]
    if not written:
        refuse(f"no file can be given back (reading stopped at {stop.offset}: {stop.detail})")
    try:
        if dest.exists():
            dest.rmdir()                       # empty, as checked at the start
        rename_retries = _rename_into_place(partial, dest)
    except FileExistsError:
        raise PackError(f"{dest} appeared while recovering; the recovered files are left at {partial}") from None
    except OSError as e:
        raise PackError(f"the recovered files could not be renamed into place ({e}); they are left at "
                        f"{partial}") from None

    whole = stop.reason == "data-end"
    notes = [f"reading stopped at byte {stop.offset} of {size}: {RECOVER_STOPS[stop.reason]}"]
    stated = complete = part = terms = None
    if meta is not None:
        stated = {"messages": meta.get("messages"), "attachments": meta.get("attachments")}
        read = (str(counts["messages"]), str(counts["attachments"] + marker_left_out))
        complete = read == (stated["messages"], stated["attachments"])
        part = "filter" in meta
        if part:
            try:
                terms = _filter_from(meta["filter"])
            except PackError as e:
                notes.append(f"the file says it is a part, but {e}")
            notes.append("the file is a PART (packed with choosing terms): complete means complete for this part")
    if whole:
        notes.append("the whole data section was read: every file but the session marker was given back"
                     if complete else "the whole data section was read, but the counts written do not equal "
                                      "the counts the file states")
    else:
        notes.append("only what lies before the stopping point was given back")
    if not reached_attachments:
        notes.append("no attachment was reached: no sensor_config.json, instance map, session marker or "
                     "whole-recording file (such as imu_data.csv) was given back")
    # Where the stop lies. A chunk cut off cannot be read to tell its stream, but the layout bounds it: after
    # the last whole chunk of stream g the stop lies in g or in a later stream (an empty stream is skipped),
    # or after the message chunks; the stopped record's opcode, when it reads, rules out one or the other.
    possible = [STREAMS[k] for k in range(0 if last_whole is None else last_whole, len(STREAMS))]
    if reached_attachments or reached_metadata or whole or stopped_opcode in (
            Opcode.ATTACHMENT, Opcode.METADATA, Opcode.DATA_END):
        stop_in = [AFTER_MESSAGES]
    elif stopped_opcode == Opcode.CHUNK:
        stop_in = possible
    else:
        stop_in = possible + [AFTER_MESSAGES]
    ended = stop_in == [AFTER_MESSAGES]
    first_possible = min(([*STREAMS, AFTER_MESSAGES].index(where) for where in stop_in))
    streams = {}
    for k, name in enumerate(STREAMS):
        n, last = given[k]
        streams[name] = {"messages": n, "whole": k < first_possible,
                         "last_frame": last[0] if last else None, "last_time_ns": last[1] if last else None,
                         "last_time_s": _seconds(last[1]) if last else None}
    if disorder is not None:
        notes.append(f"the messages given back are not in the layout's order ({disorder}): what the report says "
                     f"of the streams and of the last time group cannot be trusted")
    where = " or ".join("after the message chunks" if w == AFTER_MESSAGES else f"in the {w} stream"
                        for w in stop_in)
    notes.append((f"the last whole message chunk read is of the {STREAMS[last_whole]} stream" if last_whole is not None
                  else "no whole message chunk was read") + f"; the stop lies {where}")
    for name, about in streams.items():
        last = (f"; the last given back is frame {about['last_frame']} at {about['last_time_s']} s"
                if about["messages"] else "")
        if about["whole"]:
            notes.append(f"the {name} stream came back whole: {about['messages']} files" + last)
        elif name in stop_in:
            notes.append(f"the {name} stream may be cut: {about['messages']} files came back" + last)
    last_group = None
    if last_stream is not None:
        t, last_topic = last_message[last_stream]
        others = sorted(seen[last_stream] - set(group))
        last_group = {"stream": STREAMS[last_stream], "time_ns": t, "time_s": _seconds(t),
                      "frames": sorted(set().union(*group.values())),
                      "last_topic": last_topic, "whole": ended, "in_order": disorder is None,
                      "has": sorted(group),
                      "may_be_cut": [] if ended else [c for c in others if c > last_topic],
                      "not_at_this_time": [c for c in others if ended or c <= last_topic],
                      # The TrackedActors stream has one channel: none can be unseen.
                      "may_miss_unseen_channels": not ended and last_stream != 0}
        at = f"the last time group of the {STREAMS[last_stream]} stream (at {_seconds(t)} s, frames " \
             f"{last_group['frames']})"
        if disorder is not None:
            last_group["order_problem"] = disorder
        if ended:
            notes.append(f"the message chunks ended before the stopping point, so {at} is whole: the channels "
                         f"in not_at_this_time have no message at that time")
        elif last_stream == 0:
            notes.append(f"{at} may not be whole (the stop may lie inside its stream): a TrackedActors file of a "
                         f"later frame at that time may be missing")
        else:
            notes.append(
                f"{at} may not be whole (the stop may lie inside its stream). A channel of that stream with no "
                f"earlier message in what was given back cannot be named, so ANY channel of it that sorts after the "
                f"last message given back ({last_topic}) may be missing at that time, listed in may_be_cut or not"
                + ("; each channel in may_be_cut was seen earlier, sorts after it and has no message at that "
                   "time: the stop may have taken it, or it has none" if last_group["may_be_cut"] else "")
                + ("; each channel in not_at_this_time sorts before it, so it has no message at that time"
                   if last_group["not_at_this_time"] else ""))
    return {"file": os.path.abspath(packed), "folder": str(dest), "file_bytes": size,
            "stopped": {"offset": stop.offset, "reason": stop.reason, "detail": stop.detail},
            "everything_but_the_marker": whole and bool(complete),
            "files": written, **counts, "marker_left_out": marker_left_out,
            "reached": {"attachments": reached_attachments, "rs_recording": meta is not None, "data_end": whole},
            "stated": stated, "complete": complete, "part": part, "filter": terms,
            "channels": {topic: {"frames": len(numbers), "first": min(numbers), "last": max(numbers)}
                         for topic, numbers in sorted(frames.items())},
            "last_whole_stream": None if last_whole is None else STREAMS[last_whole], "stop_in": stop_in,
            "streams": streams, "last_time_group": last_group,
            "rename_retries": rename_retries, "notes": notes}


# ---- extracting ------------------------------------------------------------------------------------------------

def _seconds(ns: Optional[int]) -> Optional[str]:
    """Write a time in nanoseconds as exact seconds with nine decimals (the form --start-s / --end-s take)."""
    return None if ns is None else f"{'-' if ns < 0 else ''}{abs(ns) // 10**9}.{abs(ns) % 10**9:09d}"


def _to_ns(seconds: Optional[Union[str, int, float, Decimal]], rounding: str) -> Optional[int]:
    """Seconds (read exactly, as decimal text) to whole nanoseconds, rounded inward to keep the range inclusive."""
    if seconds is None:
        return None
    try:
        value = Decimal(str(seconds).strip()) * 10**9
        if not value.is_finite():
            raise InvalidOperation
    except InvalidOperation:
        raise PackError(f"not a time in seconds: {seconds!r}") from None
    return int(value.to_integral_value(rounding=rounding))


def _chunks_read(summary, topics: Iterable[str], start_ns: Optional[int], end_ns: Optional[int]) -> list:
    """Return the chunk indexes mcap's reader reads for ``topics`` in [start_ns, end_ns] (its rule, ends inclusive)."""
    ids = {c.id for c in summary.channels.values() if c.topic in set(topics)}
    if not ids:
        return []
    return [c for c in summary.chunk_indexes
            if (start_ns is None or c.message_end_time >= start_ns)
            and (end_ns is None or c.message_start_time <= end_ns)
            and (not c.message_index_offsets or ids & set(c.message_index_offsets))]


def _frame_window(reader, meta: dict, start_frame: Optional[int],
                  end_frame: Optional[int]) -> tuple[dict[int, int], list[int], int, int, Optional[int]]:
    """Read the ``rs-frames`` table and say where a frame range's messages lie; refuse when it cannot.

    Returns the table, the table's frames inside the range, the window (the
    least and greatest time of those frames) and the end of the TrackedActors
    read (the greatest time of the table's frames at or before the end
    frame; None for an open end). The table only says WHERE TO LOOK: the
    caller keeps a message by its sequence and checks the table against the
    messages it reads (the table has no CRC of its own).
    """
    if meta.get("frame_times") != "table":
        why = ("two messages of one frame number carry different times" if meta.get("frame_times") == "inconsistent"
               else "it has no frame_times")
        raise PackError(f"this file has no frame table ({why}); give the range in seconds (--start-s / --end-s); "
                        f"nothing was written")
    try:
        record = next(r.metadata for r in reader.iter_metadata() if r.name == FRAMES_NAME)
        table = {int(n): int(t) for n, t in record.items()}
    except (StopIteration, ValueError, *_DAMAGE) as e:
        raise PackError(f"the file's {FRAMES_NAME} table cannot be read ({type(e).__name__}: {e}); "
                        f"nothing was written") from None
    inside = sorted(n for n in table if (start_frame is None or n >= start_frame)
                    and (end_frame is None or n <= end_frame))
    if not inside:
        held = f"frames {min(table)} to {max(table)} ({len(table)} frames)" if table else "no frame"
        raise PackError(f"no frame of the file lies in frames {start_frame} to {end_frame} (None: open); "
                        f"the file holds {held}; nothing was written")
    times = [table[n] for n in inside]
    ta_end = None if end_frame is None else max(t for n, t in table.items() if n <= end_frame)
    return table, inside, min(times), max(times), ta_end


def extract(packed: Union[str, os.PathLike], folder: Union[str, os.PathLike],
            terms: Optional[Mapping[str, Union[str, Sequence[str]]]] = None,
            start_s: Optional[Union[str, int, float, Decimal]] = None,
            end_s: Optional[Union[str, int, float, Decimal]] = None, dry_run: bool = False,
            start_frame: Optional[int] = None, end_frame: Optional[int] = None) -> dict:
    """Give back chosen sensors of a packed file inside a time or frame range, as a folder the lanes read.

    A range in seconds is in the file's own time base (world time,
    ``capture_end_ns`` / 1e9), both ends inclusive, each optional: a
    per-frame file comes out when its TIME lies in it. A range in frame
    numbers, both ends inclusive, each optional, keeps a per-frame file by its
    frame NUMBER (its message's sequence); the file's ``rs-frames`` table only
    says where to look (the least and greatest time of its frames in the
    range), and a frame the table lists in the range that no message read
    in that window carries (TrackedActors' when it holds every such frame,
    else every topic's), or a message read whose time differs from the
    table's, is refused: the table disagrees with the messages. Per-frame files of the
    chosen sensors and outputs come out with their ``metadata/`` frames;
    ``TrackedActors/`` comes out from the recording's START to the range's end
    (it stores changes only, so a cut start would place actors wrongly): up
    to the end time, or with a frame range every frame number up to the end
    frame; ``FrameCosts/`` and every other per-frame file outside the sensors
    are cut to the range. The chosen sensors' own files and every file
    outside the sensors (attachments in the packed file) come out WHOLE and
    are listed so. No session marker is ever written: an extract is never a
    recording the plugin may delete.

    It writes into ``<folder>.partial`` beside the target and renames that to
    ``<folder>`` only when everything is written (a rename refused for want
    of permission is retried for up to :data:`RENAME_RETRY_S`); a refusal
    part-way leaves the ``.partial`` folder and names it.

    What it reads: the summary and the metadata; the chosen attachments; the
    TrackedActors chunks up to the range's end; and the chunks that hold a
    message of a chosen topic in the range. With a frame range the table is
    checked against the TrackedActors messages in its window when they hold
    every frame it lists in the range; only when they do not is every chunk
    in the window read, for the check above. No chunk before the range that
    holds no TrackedActors message is read, and with a range in seconds, no
    range, or a frame range whose frames TrackedActors holds, an extract of
    JSON outputs only (``--outputs metadata``) reads no chunk of the
    ``other`` stream.
    Every chunk is found through the summary's chunk indexes (they name each
    chunk's channels), never by its place in the file: the streams' chunks
    may lie anywhere, and the read stays small as long as no chunk holds
    messages of two streams (the layout's rule; a file that breaks it still
    extracts correctly, reading more). Checked before anything is written: both magics and the footer,
    the summary's CRC, the metadata and the counts, and the record head of
    every chunk and attachment it reads and each such attachment's CRC. Each
    chunk's CRC is checked as it is read, except a chunk whose stored CRC is 0
    (mcap's reader skips those; ``pack`` always stores one). NOT checked
    here: the head of a chunk it does not read, and the data section's CRC
    (both need a read of the whole file; ``check_pack`` does them).

    Parameters
    ----------
    packed : Union[str, os.PathLike]
        A file of layout ``rs-recording/1``, whole or a part.
    folder : Union[str, os.PathLike]
        Where the extract ends up: a new or empty folder.
    terms : Optional[Mapping[str, Union[str, Sequence[str]]]]
        The six choosing options (:func:`choose`), resolved against what the
        file holds.
    start_s : Optional[Union[str, int, float, Decimal]]
        The range's first time in seconds, inclusive; None: from the start.
    end_s : Optional[Union[str, int, float, Decimal]]
        The range's last time in seconds, inclusive; None: to the end.
    dry_run : bool
        Read and report what would come out; write nothing, make no folder.
    start_frame : Optional[int]
        The range's first frame number, inclusive; not with ``start_s`` or
        ``end_s``.
    end_frame : Optional[int]
        The range's last frame number, inclusive; not with ``start_s`` or
        ``end_s``.

    Returns
    -------
    dict
        ``file_time_s`` (the file's first and last message time),
        ``range_s`` (with a frame range: the table's window),
        ``range_frames`` (the frame range asked, or None), ``came_out`` (the
        first and last frame number and time of the files cut to the range:
        ``{"frames": [..], "times_s": [..]}``), ``frames`` (per chosen
        sensor, how many frames came out, zero included), ``per_sensor``
        (per chosen sensor, ``frames`` and ``times_s``: its first and last
        frame number and time that came out, None for zero frames), ``out``
        (``{sensor: {output: [files, bytes]}}``, outside files under
        ``(outside)`` by folder), ``whole_not_cut_to_the_range`` (the files
        that came out whole), ``left_out`` (topics with their message count in
        the whole file, and attachments, the terms dropped; the marker is
        always left out), ``files``, ``bytes``, ``dry_run``,
        ``rename_retries`` (how often the last rename was retried; 0 for a
        dry run) and, for a part, ``part``: its terms.

    Raises
    ------
    PackError
        When the range is not a time or starts after it ends, frames and
        seconds are given together, a frame range meets a file without a
        frame table, no frame of its table, or a table that disagrees with
        the messages, the folder is not empty or ``<folder>.partial`` exists,
        the file cannot be opened, is cut off, damaged or of another layout
        (an analysis file is refused with :data:`NOT_A_RECORDING`), holds a
        session marker under another spelling (or any marker, in a part), a
        choosing term is refused (:func:`choose`), no frame of any
        chosen sensor lies in the range (nothing is written then), a path
        in the file would leave the folder, or the last rename fails
        (retried while refused for want of permission). A refusal part-way
        says how many files were written to the ``.partial`` folder.
    """
    by_frame = start_frame is not None or end_frame is not None
    if by_frame and (start_s is not None or end_s is not None):
        raise PackError("a range in frames or in seconds, not both; nothing was written")
    start_ns, end_ns = _to_ns(start_s, ROUND_CEILING), _to_ns(end_s, ROUND_FLOOR)
    if start_ns is not None and end_ns is not None and start_ns > end_ns:
        raise PackError(f"the range starts after it ends ({start_s} > {end_s}); nothing was written")
    if by_frame and start_frame is not None and end_frame is not None and start_frame > end_frame:
        raise PackError(f"the range starts after it ends (frame {start_frame} > {end_frame}); nothing was written")
    dest = Path(os.path.abspath(folder))
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise PackError(f"{dest} is not an empty folder")
    partial = dest.with_name(dest.name + ".partial")
    if os.path.lexists(partial):
        raise PackError(f"{partial} exists (an earlier extract that was refused part-way?); nothing was written")
    with _open_packed(packed) as f:
        try:
            data_end, _ = _frame(f)
            f.seek(0)
            reader = make_reader(f, validate_crcs=True)      # checks each chunk's CRC as it reads it
            summary = reader.get_summary()
            damage = _index_problems(f, summary, data_end, chunks=[], attachments=[])
            meta = _layout_metadata(reader) if not damage else {}
        except PackError as e:
            raise PackError(f"{e}; nothing was written") from None
        except _DAMAGE as e:
            raise PackError(f"the file is damaged ({type(e).__name__}: {e}); nothing was written") from None
        if damage:
            raise PackError(f"the file is damaged: {'; '.join(damage[:3])}; nothing was written")
        foreign = _channel_problems(summary)
        if foreign:
            raise PackError(f"{'; '.join(foreign[:3])}; nothing was written")
        stats = summary.statistics
        if (meta.get("messages"), meta.get("attachments")) != (str(stats.message_count),
                                                                str(stats.attachment_count)):
            raise PackError(f"its metadata says {meta.get('messages')} messages and {meta.get('attachments')} "
                            f"attachments, its summary {stats.message_count} and {stats.attachment_count}; "
                            f"nothing was written")
        try:
            part = _filter_from(meta["filter"]) if "filter" in meta else None
        except PackError as e:
            raise PackError(f"{e}; nothing was written") from None
        spellings = _marker_spellings(i.name for i in summary.attachment_indexes)
        if part is not None and spellings:
            raise PackError(f"a session marker ({spellings[0]!r}) in a part; nothing was written")
        others = [n for n in spellings if n != SESSION_MARKER]
        if others:
            raise PackError(f"a session marker under another spelling ({others[0]!r}); nothing was written")
        file_time = ([_seconds(stats.message_start_time), _seconds(stats.message_end_time)]
                     if stats.message_count else None)
        table: dict[int, int] = {}
        listed: list[int] = []
        ta_end = end_ns
        if by_frame:
            table, listed, start_ns, end_ns, ta_end = _frame_window(reader, meta, start_frame, end_frame)

        def in_frames(sequence: int) -> bool:
            return (start_frame is None or sequence >= start_frame) and (end_frame is None or sequence <= end_frame)

        # What the file holds, as recording paths: its attachments, and one stand-in file per topic.
        stand_ins = {_frame_path(c.topic, 0): c for c in summary.channels.values()}
        choice = choose([i.name for i in summary.attachment_indexes] + list(stand_ins), terms)
        sensor_topics: dict[str, str] = {}          # topic -> its sensor
        outside_cut: list[str] = []
        from_start: list[str] = []
        dropped_topics: dict[str, int] = {}
        for stand_in, channel in sorted(stand_ins.items(), key=lambda kv: kv[1].topic):
            sensor, _ = choice.place(stand_in)
            if not choice.keeps(stand_in):
                dropped_topics[channel.topic] = stats.channel_message_counts.get(channel.id, 0)
            elif sensor is not None:
                sensor_topics[channel.topic] = sensor
            elif _parent(stand_in).rpartition("/")[2] == "TrackedActors":
                from_start.append(channel.topic)
            else:
                outside_cut.append(channel.topic)
        chosen = [i for i in summary.attachment_indexes if i.name != SESSION_MARKER and choice.keeps(i.name)]
        chosen_names = {i.name for i in chosen}
        dropped_attachments = sorted(i.name for i in summary.attachment_indexes if i.name not in chosen_names)
        in_range = list(sensor_topics) + outside_cut
        checked: set[int] = set()

        # Refuses, before anything is written, a chunk or attachment that disagrees with its index.
        def check_heads(chunks: list, attachments: list) -> None:
            chunks = [c for c in chunks if c.chunk_start_offset not in checked]
            try:
                damage = _index_problems(f, summary, data_end, chunks=chunks, attachments=attachments)
            except _DAMAGE as e:
                damage = [f"{type(e).__name__}: {e}"]
            if damage:
                raise PackError(f"the file is damaged: {'; '.join(damage[:3])}; nothing was written")
            checked.update(c.chunk_start_offset for c in chunks)

        check_heads(_chunks_read(summary, from_start, None, ta_end), chosen)

        rows: list[tuple[str, str, int]] = []
        written = 0

        def refuse(why: str) -> None:
            if written:
                raise PackError(f"{why}; {written} files were written to {partial}, which is not a whole extract")
            raise PackError(f"{why}; nothing was written")

        def put(rel: str, data: bytes) -> None:
            nonlocal written
            if not dry_run:
                try:
                    _create(partial, rel, data)    # a refusal; an OSError of the disk is not caught
                except PackError as e:
                    refuse(str(e))
                written += 1
            rows.append((*_group(choice, rel), len(data)))

        def messages(topics: list[str], lo: Optional[int], hi: Optional[int]):
            if not topics:
                return
            records = reader.iter_messages(topics=topics, starting_at=lo, ending_at=hi)
            while True:
                try:
                    schema, channel, message = next(records)
                except StopIteration:
                    return
                except _DAMAGE as e:
                    refuse(f"the file is damaged ({type(e).__name__}: {e})")
                if by_frame and table.get(message.sequence, message.log_time) != message.log_time:
                    refuse(f"the frame table disagrees with the messages (frame {message.sequence}: the table "
                           f"says {table[message.sequence]}, a message on {channel.topic} {message.log_time})")
                try:
                    if schema is not None and schema.name != PICTURE_SCHEMA:
                        raise PackError(f"a schema this layout does not write: {schema.name!r}")
                    data = unwrap_picture(message.data) if schema is not None else message.data
                    rel = _frame_path(channel.topic, message.sequence)
                except PackError as e:
                    refuse(str(e))
                yield channel.topic, message.sequence, rel, data, message.log_time

        # With a frame range the table says where to look, and is checked against the messages read. TrackedActors
        # has one message per frame and is read anyway: when it holds every frame the table lists in the range,
        # the table is checked against it and only the chosen channels' chunks are read. Otherwise every topic in
        # the window is read, so each listed frame is looked for in every message there.
        seen: set[int] = set()
        window_topics = in_range
        if by_frame:
            ta_frames = {sequence for _, sequence, *_ in messages(from_start, start_ns, end_ns) if in_frames(sequence)}
            if set(listed) <= ta_frames:
                seen = ta_frames
            else:
                window_topics = sorted(c.topic for c in summary.channels.values())
        check_heads(_chunks_read(summary, window_topics, start_ns, end_ns), [])

        # The range: outside files wait until a chosen sensor's frame is found, so a
        # range holding none writes nothing at all.
        spans: dict[str, list[list[int]]] = {s: [] for s in sorted(choice.kept_sensors)}
        frames: dict[str, set[int]] = {s: set() for s in sorted(choice.kept_sensors)}
        waiting: Optional[list[tuple[str, bytes]]] = []
        came: list[list[int]] = []                 # [[first, last] frame, [first, last] time] cut to the range

        def widen(span: list[list[int]], sequence: int, t: int) -> list[list[int]]:
            return ([[min(span[0][0], sequence), max(span[0][1], sequence)], [min(span[1][0], t), max(span[1][1], t)]]
                    if span else [[sequence, sequence], [t, t]])

        for topic, sequence, rel, data, t in messages(window_topics, start_ns, end_ns):
            if by_frame:
                if not in_frames(sequence):
                    continue
                seen.add(sequence)
                if topic not in sensor_topics and topic not in outside_cut:
                    continue                         # read for the check only
            came = widen(came, sequence, t)
            if topic in sensor_topics:
                sensor = sensor_topics[topic]
                frames[sensor].add(sequence)
                spans[sensor] = widen(spans[sensor], sequence, t)
                if waiting is not None:
                    for held in waiting:
                        put(*held)
                    waiting = None
                put(rel, data)
            elif waiting is not None:
                waiting.append((rel, data))
            else:
                put(rel, data)
        unseen = [n for n in listed if n not in seen]
        if unseen:
            refuse(f"the frame table disagrees with the messages (it lists frame {unseen[0]} at {table[unseen[0]]}, "
                   f"and no message in the window {start_ns} to {end_ns} carries that frame)")
        if waiting is not None:
            raise PackError(f"no frame of any chosen sensor ({len(choice.kept_sensors)}) lies in the range "
                            f"{_seconds(start_ns)} to {_seconds(end_ns)} s (None: open); the file's messages "
                            f"run from {file_time[0] if file_time else None} to "
                            f"{file_time[1] if file_time else None} s; nothing was written")
        whole = []
        for index in chosen:
            try:
                f.seek(index.offset)
                record = next(StreamReader(f, skip_magic=True).records)
            except _DAMAGE as e:
                refuse(f"the file is damaged ({type(e).__name__}: {e})")
            if not isinstance(record, Attachment) or record.name != index.name:
                refuse(f"the attachment {index.name!r} disagrees with its index")
            put(record.name, record.data)
            whole.append(record.name)
        for _, sequence, rel, data, _ in messages(from_start, None, ta_end):
            if not by_frame or end_frame is None or sequence <= end_frame:
                put(rel, data)

    rename_retries = 0
    if not dry_run:
        try:
            if dest.exists():
                dest.rmdir()                       # empty, as checked at the start
            rename_retries = _rename_into_place(partial, dest)
        except FileExistsError:
            raise PackError(f"{dest} appeared while extracting; the extract is left at {partial}") from None
        except OSError as e:
            raise PackError(f"the whole extract could not be renamed into place ({e}); it is left at "
                            f"{partial}") from None
    report = {"file_time_s": file_time, "range_s": [_seconds(start_ns), _seconds(end_ns)],
              "range_frames": [start_frame, end_frame] if by_frame else None,
              "came_out": {"frames": came[0], "times_s": [_seconds(t) for t in came[1]]},
              "frames": {s: len(v) for s, v in frames.items()},
              "per_sensor": {s: {"frames": span[0] if span else None,
                                 "times_s": [_seconds(t) for t in span[1]] if span else None}
                             for s, span in spans.items()},
              "out": _tally(rows), "whole_not_cut_to_the_range": whole,
              "left_out": {"topics": dropped_topics, "attachments": dropped_attachments},
              "files": len(rows), "bytes": sum(r[2] for r in rows), "dry_run": dry_run,
              "rename_retries": rename_retries}
    if part is not None:
        report["part"] = part
    return report


# ---- the checker -----------------------------------------------------------------------------------------------
# Written apart from the packer on purpose. It walks the folder, reads the
# times, rebuilds the paths, walks the file's records and checks attachment CRCs
# with its own code, and decodes pictures with the third-party ROS 2 decoder
# (mcap-ros2-support), not with unwrap_picture. What it shares with the packer:
# the constants above, among them the picture's schema text (PICTURE_MSGDEF),
# which the decoder reads from the file; a wrong schema written by the packer is
# therefore decoded by that same wrong schema, and only the checks on the
# decoded fields (format, stamp, frame_id, bytes) stand against it.


def _decoder_factory():
    """Return mcap-ros2-support's DecoderFactory; refuse when that dependency cannot be imported."""
    try:
        from mcap_ros2.decoder import DecoderFactory
    except ImportError:
        raise PackError("the check's decoder, mcap-ros2-support (a dependency of rsforge), cannot be "
                        "imported: the install is broken; reinstall rsforge") from None
    return DecoderFactory()


class _CrcReader:
    """The packed file read once front to back, keeping the CRC of its bytes in [0, ``end``) on the way.

    The data section's CRC then costs no read of its own (mcap's writer: the
    magic and every record up to DataEnd). Every read must go through it, in
    order, from offset 0.

    Parameters
    ----------
    f : BinaryIO
        The packed file, at offset 0.
    end : int
        Where the data section ends (DataEnd's offset).
    """

    def __init__(self, f: BinaryIO, end: int):
        self._f, self._end, self.at, self.crc = f, end, 0, 0

    def read(self, n: int = -1) -> bytes:
        data = self._f.read(n)
        if self.at < self._end:
            self.crc = zlib.crc32(memoryview(data)[:self._end - self.at], self.crc)
        self.at += len(data)
        return data

    def data_crc(self) -> int:
        """Return the data section's CRC; what the walk left unread before ``end`` (a damaged file) is read now.

        Returns
        -------
        int
            zlib.crc32 of the file's bytes in [0, ``end``).
        """
        return _crc_of_range(self._f, self.at, self._end, self.crc) if self.at < self._end else self.crc


class _PlacedStreamReader(StreamReader):
    """mcap's StreamReader that also tells where the record it read last starts (``start``, its opcode's offset).

    The count of bytes read since the stream's start is the offset when the
    reader starts at offset 0 (it reads the magic). NOTE: this hooks
    StreamReader._read_record of mcap 1.6.0. If a later mcap does not call
    it, ``start`` stays None: no chunk is taken during the walk, every
    listed chunk is read again through the index after it, and the verdicts
    stay what they were at the cost of a second read. If it calls it with
    other arguments, the check raises TypeError. If the count stops being
    the offset, chunks would be matched with the wrong index entries; a
    test holds that every chunk's ``start`` is its index's offset.

    Attributes
    ----------
    start : Optional[int]
        The offset of the record read last; None before the first.
    """

    start: Optional[int] = None

    def _read_record(self, opcode: int, length: int):
        self.start = self._stream.count - 9          # past the opcode (1) and the length (8)
        return super()._read_record(opcode, length)


def _record_order(f, problems: list[list[str]], data_end: int, stream_of=_stream, reading=None):
    """Check the order of the file's records as they lie in it, and each attachment's CRC; yield each chunk read.

    Top-level records are walked by hand (opcode, 8-byte length, body) up to
    DataEnd: no Chunk after the first Attachment (``chunk-order``),
    attachments sorted by name (``attachment-order``), a matching CRC per
    attachment (``crc``). mcap's StreamReader then gives the chunks in file
    order: no chunk holds messages of two streams (``shared-chunk``, naming
    the chunk by its offset; a topic's stream is ``stream_of(topic)``); the streams' chunks in the order
    ``tracked_actors``, ``json``, ``other`` (``chunk-order``); within each
    stream the messages in its order, (log time, sequence) for TrackedActors
    and (log time, topic, sequence) for the others (``message-order``);
    channel ids in sorted topic order (``channel-order``). A chunk that does
    not read back is ``crc``.

    A generator: each chunk that reads back is yielded, as (its offset, its
    records), so the caller checks its messages on the same decompressed
    chunk; an error of the caller's is never taken for damage of the file.
    The second read goes through ``reading`` (a :class:`_CrcReader`, or
    None for a plain read), from offset 0.
    """
    offset = 8                                  # past the magic
    names: list[str] = []
    chunk_offsets: list[int] = []
    seen_attachment = chunk_after = False
    while offset < data_end:
        f.seek(offset)
        head = f.read(9)
        length = struct.unpack("<Q", head[1:])[0] if len(head) == 9 else data_end
        if offset + 9 + length > data_end:
            problems.append(["crc", f"the record at {offset} runs past the data section"])
            return                              # nothing after it can be read safely
        opcode = head[0]
        if opcode == Opcode.CHUNK:
            chunk_offsets.append(offset)
        offset += 9 + length
        if opcode == Opcode.CHUNK and seen_attachment:
            chunk_after = True
        if opcode == Opcode.ATTACHMENT:
            seen_attachment = True
            body = f.read(length)
            if len(body) != length or length < 24:
                problems.append(["crc", "an attachment record cut short"])
                return
            (size,) = struct.unpack_from("<I", body, 16)          # after log_time, create_time
            name = body[20:20 + size].decode("utf-8", "replace")
            names.append(name)
            if struct.unpack_from("<I", body, length - 4)[0] != zlib.crc32(body[:-4]):
                problems.append(["crc", name])
    if chunk_after:
        problems.append(["chunk-order", "a message chunk after the first attachment"])
    problems += [["attachment-order", b] for a, b in zip(names, names[1:]) if b < a]

    f.seek(0)
    topics: dict[int, str] = {}
    last: dict[int, Optional[tuple]] = {0: None, 1: None, 2: None}     # per stream, its last message's key
    latest = None                                                       # the latest stream of a chunk so far
    late: dict[tuple[int, int], int] = {}       # (stream, a later stream before it) -> the first such chunk
    chunk = 0
    try:
        reader = _PlacedStreamReader(f if reading is None else reading, emit_chunks=True, validate_crcs=True)
        for record in reader.records:
            if isinstance(record, Channel):
                topics[record.id] = record.topic
            if not isinstance(record, Chunk):
                continue
            start = reader.start
            at = chunk_offsets[chunk] if chunk < len(chunk_offsets) else None
            chunk += 1
            kinds = set()
            inner_records = breakup_chunk(record, validate_crc=True)
            for inner in inner_records:
                if isinstance(inner, Channel):
                    topics[inner.id] = inner.topic
                elif isinstance(inner, Message):
                    topic = topics.get(inner.channel_id, "")
                    stream = stream_of(topic)
                    kinds.add(stream)
                    key = _stream_key(stream, inner.log_time, topic, inner.sequence)
                    if last[stream] is not None and key < last[stream]:
                        problems.append(["message-order", f"{topic} {inner.sequence}"])
                    last[stream] = key
            if len(kinds) > 1:
                problems.append(["shared-chunk", f"the chunk at {at} holds messages of the streams "
                                                 f"{', '.join(STREAMS[k] for k in sorted(kinds))}"])
            if kinds and latest is not None and min(kinds) < latest:
                late.setdefault((min(kinds), latest), at)
            if kinds:
                latest = max(kinds) if latest is None else max(latest, max(kinds))
            yield start, inner_records
            del inner_records, record     # a chunk's bytes are not kept while the next one is read
    except _DAMAGE as e:
        problems.append(["crc", f"reading the records: {type(e).__name__}: {e}"])
    by_id = [topics[i] for i in sorted(topics)]
    if by_id != sorted(by_id):
        problems.append(["channel-order", "channel ids are not in sorted topic order"])
    problems += [["chunk-order", f"the chunk at {at} ({STREAMS[early]}) comes after a chunk of the "
                                 f"{STREAMS[later]} stream"] for (early, later), at in sorted(late.items())]


def _expected_time(rel: str, on_disk: dict[str, str], sources: dict[str, Optional[int]]) -> Optional[int]:
    """Return the time the layout gives the file at ``rel``, read from the folder; None for no time.

    ``sources`` caches each time-source JSON's ``capture_end_ns`` (None when
    it is missing, unreadable or not a time) for one check: a frame's JSON
    is opened once, not once per file of that frame.
    """
    parts = rel.split("/")
    m = re.fullmatch(r"([0-9]+)\.([A-Za-z0-9_]+)", parts[-1])
    if m is None or len(m[1]) < 6 or m[1] != "%06d" % int(m[1]) or int(m[1]) > _UINT32_MAX:
        return None
    kind = parts[-2] if len(parts) >= 2 else ""
    sensor = parts[:-2]
    if kind == "TrackedActors":
        source = parts[:-1] + [m[1] + ".json"]
    elif kind == "FrameCosts":
        source = sensor + ["TrackedActors", m[1] + ".json"]
    else:
        source = sensor + ["metadata", m[1] + ".json"]
    source_rel = "/".join(source)
    if source_rel not in sources:
        sources[source_rel] = _source_time(on_disk.get(source_rel))
    t = sources[source_rel]
    if t is None:
        return None
    if m[2] == "png" and t // 1_000_000_000 > _INT32_MAX:
        return None
    return t


def _source_time(path: Optional[str]) -> Optional[int]:
    """Return ``capture_end_ns`` of the JSON at ``path``: an integer in [0, 2**64), else None (no file, no time)."""
    if path is None:
        return None
    try:
        with open(path, "rb") as f:
            t = json.loads(f.read()).get("capture_end_ns")
    except (OSError, ValueError, AttributeError):
        return None
    if type(t) is not int or t < 0 or t >= 2**64:
        return None
    return t


# NOTE: Windows' path functions rewrite some names: a trailing dot or space is dropped, and a device name
# (AUX, NUL, COM1, ...) names the device. The check's '/' paths were made by os.path.relpath, which rewrites
# them so (or raises); a name that Windows could rewrite, and every path below it, is still made that way
# there, so the check's answers stay what they were. relpath rewrites only a path's last name: a folder's name
# is kept inside the paths below it. The pattern takes more names than Windows rewrites; for those relpath
# changes nothing.
_WINDOWS_REWRITES = re.compile(r"(?i)(?:CON|PRN|AUX|NUL|COM|LPT).*|.*[. ]", re.DOTALL) if os.name == "nt" else None


def _disk_files(root: str, leave_out: Optional[str]) -> tuple[dict[str, str], list[list[str]]]:
    """Every file under ``root`` as {'/' path: its path}, folders named ``leave_out`` aside; a problem per link.

    The walk is :func:`os.walk`'s, top down, taken from the listing alone: an
    entry is a folder when ``DirEntry.is_dir()`` says so (a link to a folder
    too), a folder named ``leave_out`` is not entered at any depth, a link
    (``DirEntry.is_symlink()``; on Windows also any other reparse point, a
    junction included, read from the listing's own no-follow stat with
    :func:`_is_link`) is reported and never entered, and a folder
    that cannot be listed is passed over. A link is reported even inside a
    folder that can be listed but not searched (there ``os.path.islink``
    could not tell, and the old walk took the entry for a file, then missing). No
    second stat, no membership test in a list and no ``relpath`` per file:
    the '/' path is the names joined. On Windows, a name Windows could
    rewrite, and every path below a folder so named, still goes through
    ``relpath`` on the whole path, which rewrites only the path's last name.
    """
    problems: list[list[str]] = []
    on_disk: dict[str, str] = {}
    rewrites = _WINDOWS_REWRITES
    windows = os.name == "nt"
    # The root's own name counts too: relpath rewrites it in ``root`` but not inside a path below it.
    stack = [(root, "", rewrites is not None and any(rewrites.fullmatch(name) for name in re.split(r"[\\/]", root)
                                                     if name not in ("", ".", "..")))]
    while stack:
        top, rel_top, below_rewrite = stack.pop()
        folders: list[os.DirEntry] = []
        files: list[os.DirEntry] = []
        try:
            with os.scandir(top) as listing:
                for entry in listing:
                    try:
                        is_dir = entry.is_dir()
                    except OSError:
                        is_dir = False
                    (folders if is_dir else files).append(entry)
        except OSError:                 # as os.walk without onerror: the folder is passed over
            continue
        folders = [entry for entry in folders if entry.name != leave_out]
        walk_into = []
        for entry, is_dir in [(e, True) for e in folders] + [(e, False) for e in files]:
            rewritten = below_rewrite or (rewrites is not None and rewrites.fullmatch(entry.name) is not None)
            if rewritten:
                rel = os.path.relpath(entry.path, root).replace(os.sep, "/")
            else:
                rel = f"{rel_top}/{entry.name}" if rel_top else entry.name
            try:
                link = entry.is_symlink() or (windows and _is_link(entry.stat(follow_symlinks=False)))
            except OSError:
                link = False
            if link:
                problems.append(["link", rel])
            elif is_dir:
                walk_into.append((entry.path, rel, rewritten))
            else:
                on_disk[rel] = entry.path
        stack.extend(reversed(walk_into))
    return on_disk, problems


def _read_back(packed: Union[str, os.PathLike], decoders, expected_time, stream_of, names_problem,
               problems: list[list[str]]) -> SimpleNamespace:
    """Read a packed file back for a checker; append what is wrong with it to ``problems``.

    The file's framing, its data section's CRC, what its summary points at,
    the order of its records (:func:`_record_order`, streams by
    ``stream_of``), its Metadata record names (``names_problem(summary)``: a
    text refuses the file), each channel's topic, each message's picture
    envelope and time (``expected_time(rel)``), each attachment (a file
    ``expected_time`` gives a time must not be one). Returns ``carried``
    ({path: sha256}), ``pictures`` (decoded), ``messages``, ``attachments``,
    ``meta_records`` ({name: map}) and ``library`` (the header's; None when
    it cannot be read).

    The data section is read once, front to back: its CRC, the order checks
    and the messages come from the same read and the same decompressed
    chunks, in file order. The messages are those of the chunks the
    summary's chunk index lists, as many times as it lists each (as mcap's
    indexed reader gives them); a listed chunk that read did not reach as a
    record of its own is read through the index after it. A message whose
    channel or schema the summary lacks, or a listed chunk that does not
    read, ends the messages: those not read yet show missing. A file whose
    index lists no chunk is read by mcap's reader as before.
    """
    carried: dict[str, str] = {}

    def carry(rel: str, data: bytes) -> None:
        if rel in carried:
            problems.append(["twice", rel])
        carried[rel] = hashlib.sha256(data).hexdigest()

    counts = SimpleNamespace(pictures=0, messages=0)
    attachments = 0
    library = None
    foreign: set[int] = set()

    def check_message(schema, channel, message) -> None:
        counts.messages += 1
        if channel.id in foreign:          # its files then show missing
            return
        folder, _, ext = channel.topic.rpartition(".")
        name = "%06d.%s" % (message.sequence, ext)
        rel = folder + "/" + name if folder else name
        data = message.data
        decoder = (decoders.decoder_for(channel.message_encoding, schema)
                   if schema is not None else None)
        if schema is not None and decoder is None:
            problems.append(["picture", rel])
        elif decoder is not None:
            try:
                decoded = decoder(message.data)
                data = bytes(decoded.data)
                stamp = decoded.header.stamp.sec * 1_000_000_000 + decoded.header.stamp.nanosec
                good = (decoded.format == "png" and stamp == message.log_time and rel.endswith(".png")
                        and decoded.header.frame_id == "/".join(rel.split("/")[:-2]))
            except Exception:   # the decoder's own errors: a message it cannot read is the finding
                good = False
            counts.pictures += good
            if not good:
                problems.append(["picture", rel])
        elif rel.endswith(".png"):
            problems.append(["picture", rel])
        if (message.publish_time != message.log_time
                or expected_time(rel) != message.log_time):
            problems.append(["time", rel])
        carry(rel, data)

    with _open_packed(packed) as f:
        data_end, data_crc = _frame(f)          # cut off, no summary, summary CRC: a refusal
        crc_at = len(problems)                  # where the data section's CRC problem goes
        try:
            f.seek(0)
            reader = make_reader(f, validate_crcs=True)
            unsafe = _index_problems(f, reader.get_summary(), data_end, attachment_crcs=False)
        except _DAMAGE as e:
            unsafe = [f"{type(e).__name__}: {e}"]
        problems += [["crc", u] for u in unsafe]
        if not unsafe:
            refusal = names_problem(reader.get_summary())
            if refusal:
                raise PackError(f"{refusal}: it is not checked")
            try:
                library = reader.get_header().library
            except _DAMAGE:
                library = None
        try:
            meta_records = {r.name: r.metadata for r in reader.iter_metadata()} if not unsafe else {}
        except _DAMAGE as e:
            problems.append(["crc", f"the metadata: {type(e).__name__}: {e}"])
            meta_records = {}
        # Nothing is read through an index that disagrees with its record: every file then shows missing.
        if not unsafe:
            summary = reader.get_summary()
            for channel in summary.channels.values():
                folder, dot, ext = channel.topic.rpartition(".")
                schema = summary.schemas.get(channel.schema_id)
                if ext == "png":
                    fits = (channel.message_encoding == "cdr" and schema is not None
                            and schema.name == PICTURE_SCHEMA and schema.encoding == "ros2msg")
                else:
                    fits = channel.schema_id == 0 and channel.message_encoding == ext
                if (not dot or "*" in channel.topic or channel.topic.startswith("/")
                        or re.fullmatch(r"[A-Za-z0-9_]+", ext) is None or not fits):
                    problems.append(["topic", channel.topic])
                    foreign.add(channel.id)
        if unsafe:
            found_crc = _crc_of_range(f, 0, data_end)
        else:
            listed: dict[int, int] = {}         # a listed chunk's offset -> how many times the index lists it
            for index in summary.chunk_indexes:
                listed[index.chunk_start_offset] = listed.get(index.chunk_start_offset, 0) + 1
            done: set[int] = set()
            stopped = False

            def take(offset: int, records: list) -> bool:
                """Check the messages of the listed chunk at ``offset``; False when they end the messages."""
                done.add(offset)
                try:   # as mcap's indexed reader: every message's channel and schema, before any message
                    found = [(None if channel.schema_id == 0 else summary.schemas[channel.schema_id], channel, r)
                             for r in records if isinstance(r, Message)
                             for channel in (summary.channels[r.channel_id],)]
                except KeyError as e:
                    problems.append(["crc", f"a chunk: {type(e).__name__}: {e}"])
                    return False
                for _ in range(listed[offset]):
                    for schema, channel, message in found:
                        check_message(schema, channel, message)
                return True

            reading = _CrcReader(f, data_end)
            for offset, records in _record_order(f, problems, data_end, stream_of, reading):
                if not stopped and offset in listed and offset not in done:
                    stopped = not take(offset, records)
                del records                     # not kept while the next chunk is read
            found_crc = reading.data_crc()
            if summary.chunk_indexes:
                for index in summary.chunk_indexes:     # listed chunks the walk did not reach (a damaged file)
                    if stopped:
                        break
                    if index.chunk_start_offset in done:
                        continue
                    try:
                        f.seek(index.chunk_start_offset + 1 + 8)
                        records = breakup_chunk(Chunk.read(ReadDataStream(f)), validate_crc=True)
                    except _DAMAGE as e:     # the messages after it are then reported missing
                        problems.append(["crc", f"a chunk: {type(e).__name__}: {e}"])
                        break
                    stopped = not take(index.chunk_start_offset, records)
            else:                               # no chunk listed: mcap's reader reads the file as it lies
                records_iter = reader.iter_messages()
                while True:
                    try:
                        schema, channel, message = next(records_iter)
                    except StopIteration:
                        break
                    except _DAMAGE as e:     # the messages after it are then reported missing
                        problems.append(["crc", f"a chunk: {type(e).__name__}: {e}"])
                        break
                    check_message(schema, channel, message)
        if found_crc != data_crc:
            problems.insert(crc_at, ["crc", "the data section"])
        try:
            for attachment in (reader.iter_attachments() if not unsafe else ()):
                if expected_time(attachment.name) is not None:
                    problems.append(["time", attachment.name])
                carry(attachment.name, attachment.data)
                attachments += 1
        except _DAMAGE as e:
            problems.append(["crc", f"an attachment: {type(e).__name__}: {e}"])
    return SimpleNamespace(carried=carried, pictures=counts.pictures, messages=counts.messages,
                           attachments=attachments, meta_records=meta_records, library=library)


def _compare(expected: dict[str, str], carried: dict[str, str], problems: list[list[str]]) -> None:
    """Append ``missing`` and ``bytes`` per expected file, and ``extra`` per file carried but not expected."""
    for rel, path in sorted(expected.items()):
        if rel not in carried:
            problems.append(["missing", rel])
            continue
        with open(path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != carried[rel]:
                problems.append(["bytes", rel])
    problems.extend(["extra", rel] for rel in sorted(carried) if rel not in expected)


def check_pack(recording: Union[str, os.PathLike], packed: Union[str, os.PathLike]) -> dict:
    """Prove a packed file against its recording's folder.

    Every file of the recording (analysis folders aside) must be carried
    exactly once with the same sha256; each message's log and publish time
    must equal the time read again from the folder's JSON, and a file the
    layout gives a time must not be carried as an attachment; pictures are
    unwrapped by the third-party ROS 2 decoder (``mcap-ros2-support``), whose
    header stamp, format and ``frame_id`` are checked too; the metadata's
    layout, time base and counts must match the file. The file's records, in
    the order they lie in it, must follow the layout: every message chunk
    before the first attachment, attachments sorted by name, no chunk
    holding messages of two streams, the streams' chunks in the order
    ``tracked_actors``, ``json``, ``other``, TrackedActors messages in (log
    time, sequence) order and each other stream's in (log time, topic,
    sequence) order, channel ids in sorted topic order; each
    chunk's, each attachment's and the data section's CRC must match (mcap's
    reader does not check a chunk whose stored CRC is 0; this layout's writer
    always stores one). A file that is cut off, has trailing bytes, has no
    summary or whose summary fails its CRC is refused, not checked.

    A part (its metadata holds ``filter``) is compared with the folder minus
    exactly what those terms drop (:func:`choose`) and minus the session
    marker; a file without the key is compared with the whole folder.

    Parameters
    ----------
    recording : Union[str, os.PathLike]
        The recording's folder.
    packed : Union[str, os.PathLike]
        The packed file.

    Returns
    -------
    dict
        ``files`` (on disk), ``carried``, ``pictures`` (decoded) and
        ``problems``: a list of ``[kind, path]``, empty when the file passes.
        The kinds: ``bytes``, ``missing``, ``extra`` (carried but not
        expected: not on disk, or dropped by the file's filter), ``twice``,
        ``time``, ``picture``, ``link``, ``metadata``, ``crc``,
        ``chunk-order`` (a chunk after an attachment, or a stream's chunk
        after a later stream's), ``shared-chunk`` (a chunk holding messages
        of two streams, named by its offset), ``attachment-order``,
        ``message-order``,
        ``channel-order``, ``topic`` (a topic that does not parse as
        ``<folder>.<ext>``, holds ``*``, or whose channel disagrees with its
        extension), ``filter`` (a filter this layout does not write, or one
        whose terms this folder refuses; the whole folder is then expected),
        ``frames`` (the ``rs-frames`` table or ``frame_times`` disagrees
        with the table derived again from the folder's JSON: missing,
        extra, or different).
        ``filtered_out`` counts the files on disk the filter leaves out
        (0 for a whole file). When the
        dependency ``mcap-ros2-support`` cannot be imported (a broken install),
        or the file is cut off, has trailing bytes, has no summary or a
        summary that fails its CRC, or holds a Metadata record other than
        ``rs-recording`` and then ``rs-frames``, or the folder or the file
        cannot be found, nothing is checked: a ``PackError`` says so.

    Raises
    ------
    PackError
        When nothing is checked, for the reasons above.
    """  # noqa: DOC502 -- raised by _check_pack
    return _check_pack(recording, packed)[0]


def _check_pack(recording: Union[str, os.PathLike], packed: Union[str, os.PathLike]) -> tuple[dict, set[str]]:
    """Return :func:`check_pack`'s report and the paths the file carries (each message's file, each attachment's).

    When the report holds no problem, those paths are exactly the files of
    the folder the file was compared with. ``pack --delete-source`` deletes
    no file outside them.
    """
    decoders = _decoder_factory()
    root = os.path.abspath(recording)
    if not os.path.isdir(root):
        raise PackError(f"not a folder: {root}; it is not checked")
    on_disk, problems = _disk_files(root, ANALYSIS_DIRNAME)
    times: dict[str, Optional[int]] = {}
    sources: dict[str, Optional[int]] = {}

    def expected_time(rel: str) -> Optional[int]:
        if rel not in times:
            times[rel] = _expected_time(rel, on_disk, sources)
        return times[rel]

    back = _read_back(packed, decoders, expected_time, _stream, _metadata_names_problem, problems)
    meta_records = back.meta_records
    meta = meta_records.get(METADATA_NAME, {})
    if (meta.get("layout") != LAYOUT or meta.get("time_base") != TIME_BASE
            or meta.get("messages") != str(back.messages) or meta.get("attachments") != str(back.attachments)):
        problems.append(["metadata", METADATA_NAME])
    expected = on_disk
    if "filter" in meta:
        try:
            choice = choose(on_disk, _filter_from(meta["filter"]))
            expected = {rel: path for rel, path in on_disk.items() if rel != SESSION_MARKER and choice.keeps(rel)}
        except PackError as e:
            problems.append(["filter", str(e)])
    _compare(expected, back.carried, problems)
    # The frame-to-time table, derived again from the FOLDER's JSON (the files
    # this file should carry as messages), never from the file's messages.
    table, clash = _frame_table((int(rel.rpartition("/")[2].partition(".")[0]), t)
                                for rel in sorted(expected) if (t := expected_time(rel)) is not None)
    mode = "table" if clash is None else "inconsistent"
    if meta.get("frame_times") != mode:
        problems.append(["frames", f"frame_times says {meta.get('frame_times')!r}, the folder gives {mode!r}"])
    if clash is None and FRAMES_NAME not in meta_records:
        problems.append(["frames", f"no {FRAMES_NAME} record"])
    elif clash is not None and FRAMES_NAME in meta_records:
        problems.append(["frames", f"a {FRAMES_NAME} record, but frame {clash} carries two times"])
    elif clash is None and list(meta_records[FRAMES_NAME].items()) != list(table.items()):
        wrong = next((n for n in table if meta_records[FRAMES_NAME].get(n) != table[n]), None)
        problems.append(["frames", f"the {FRAMES_NAME} record differs from the folder "
                                   f"(first at frame {wrong}, or in its entries or order)"])
    return {"files": len(on_disk), "carried": len(back.carried), "pictures": back.pictures,
            "filtered_out": len(on_disk) - len(expected), "problems": problems}, set(back.carried)


def _expected_analysis_time(rel: str, on_disk: dict[str, str], manifests: dict[str, Optional[dict]]) -> Optional[int]:
    """Return the time the analysis layout gives the file at ``rel``, read from its folder's manifest; None for none.

    Written apart from the packer's :func:`_analysis_time` on purpose (see
    above): a frame name whose digits rebuild it, a manifest that reads with
    a ``frames`` list of objects whose ``files`` are lists of names, exactly
    one row listing the name, an integer ``capture_end_ns`` in [0, 2**64),
    and for a picture seconds that fit its stamp. ``manifests`` caches, per
    folder for one check, its manifest indexed once: {name: (how many rows
    list it, the first such row)}, None when the manifest does not read.
    """
    folder, _, name = rel.rpartition("/")
    m = re.fullmatch(r"([0-9]+)\.([A-Za-z0-9_]+)", name)
    if m is None or len(m[1]) < 6 or m[1] != "%06d" % int(m[1]) or int(m[1]) > _UINT32_MAX:
        return None
    if folder not in manifests:
        manifests[folder] = None
        path = on_disk.get(f"{folder}/{MANIFEST_FILENAME}" if folder else MANIFEST_FILENAME)
        if path is not None:
            try:
                with open(path, "rb") as f:
                    rows = json.loads(f.read()).get("frames")
            except (OSError, ValueError, AttributeError, RecursionError):
                rows = None
            if type(rows) is list and all(type(row) is dict and type(row.get("files")) is list
                                          and all(type(n) is str for n in row["files"]) for row in rows):
                index: dict[str, tuple[int, dict]] = {}
                for row in rows:
                    for listed in set(row["files"]):        # a row lists a name once, however often it repeats it
                        count, first = index.get(listed, (0, row))
                        index[listed] = (count + 1, first)
                manifests[folder] = index
    index = manifests[folder]
    count, row = index.get(name, (0, None)) if index is not None else (0, None)
    if count != 1:
        return None
    t = row.get("capture_end_ns")
    if type(t) is not int or t < 0 or t >= 2**64:
        return None
    if m[2] == "png" and t // 1_000_000_000 > _INT32_MAX:
        return None
    return t


def check_analysis(recording: Union[str, os.PathLike], packed: Union[str, os.PathLike]) -> dict:
    """Prove an analysis file (layout ``rs-analysis/1``) against the recording's ``analysis_output`` folder.

    The same checks as :func:`check_pack`, through the same code, with the
    analysis layout's rules: every file of the folder carried exactly once
    with the same sha256 and nothing extra; each message's log and publish
    time equal to ``capture_end_ns`` of the one manifest row that lists its
    file, read again from the folder, and no such file carried as an
    attachment; pictures decoded by ``mcap-ros2-support``; the record order
    with two streams, ``json`` then ``other`` (no TrackedActors stream); every
    CRC. The header's library must be ``rs-analysis/1``, and the one Metadata
    record ``rs-analysis`` must hold exactly the layout, the time base and
    the counts of messages, attachments and unstamped files (those whose
    name looks like a frame's and that have no time, counted again from the
    folder).

    Parameters
    ----------
    recording : Union[str, os.PathLike]
        The recording's folder; only its ``analysis_output`` is read.
    packed : Union[str, os.PathLike]
        The analysis file.

    Returns
    -------
    dict
        ``files`` (in the folder), ``carried``, ``pictures`` (decoded) and
        ``problems``: a list of ``[kind, path]``, empty when the file passes;
        the kinds are :func:`check_pack`'s, without ``filter`` and
        ``frames``, and ``marker``: a file the analysis file carries whose
        name is a session marker in any spelling, at any depth (it never
        carries one).

    Raises
    ------
    PackError
        When nothing is checked: the recording or its ``analysis_output`` is
        not a folder (or that is a link), the decoder cannot be imported, the
        file cannot be found, is cut off, has trailing bytes, has no summary
        or a summary that fails its CRC, or its Metadata records are not
        ``rs-analysis`` alone (a packed recording is refused so).
    """
    decoders = _decoder_factory()
    root = os.path.abspath(recording)
    folder = os.path.join(root, ANALYSIS_DIRNAME)
    if not os.path.isdir(root) or os.path.islink(folder) or not os.path.isdir(folder):
        raise PackError(f"no {ANALYSIS_DIRNAME} folder in {root}; it is not checked")
    on_disk, problems = _disk_files(folder, None)
    times: dict[str, Optional[int]] = {}
    manifests: dict[str, Optional[dict]] = {}

    def expected_time(rel: str) -> Optional[int]:
        if rel not in times:
            times[rel] = _expected_analysis_time(rel, on_disk, manifests)
        return times[rel]

    back = _read_back(packed, decoders, expected_time, _analysis_stream, _analysis_names_problem, problems)
    unstamped = sum(1 for rel in on_disk if expected_time(rel) is None
                    and re.fullmatch(r"[0-9]{6,}\.[A-Za-z0-9_]+", rel.rpartition("/")[2]))
    want = {"layout": ANALYSIS_LAYOUT, "time_base": ANALYSIS_TIME_BASE, "messages": str(back.messages),
            "attachments": str(back.attachments), "unstamped": str(unstamped)}
    if back.meta_records.get(ANALYSIS_METADATA_NAME) != want:
        problems.append(["metadata", ANALYSIS_METADATA_NAME])
    if back.library != ANALYSIS_LAYOUT:
        problems.append(["metadata", f"the header's library is {back.library!r}"])
    problems.extend(["marker", rel] for rel in sorted(back.carried)
                    if _marker_spellings([rel.rpartition("/")[2]]))
    _compare(on_disk, back.carried, problems)
    return {"files": len(on_disk), "carried": len(back.carried), "pictures": back.pictures, "problems": problems}


# ---- command lines ---------------------------------------------------------------------------------------------

def _add_choosing_options(ap: argparse.ArgumentParser) -> None:
    """Add the six choosing options and --dry-run, shared by pack and extract."""
    group = ap.add_argument_group(
        "choosing what goes in",
        "Each option takes comma-separated terms (repeat it to add more). A term is one or more path "
        "parts joined by '/', matched against the LAST parts of <host> (actors), <host>/<sensor> "
        "(sensors) or <host>/<sensor>/<output> (outputs), case-sensitive, '*' allowed in a part: "
        "--exclude-outputs raw drops every output named raw, --exclude-outputs LiDAR/raw only "
        "that sensor's. An exclude wins over an include; an empty include means everything. A kept "
        "sensor's metadata/ and its own files, TrackedActors, FrameCosts and the root's files always "
        "come along; excluding metadata, or a term that matches nothing, is refused. A file packed "
        "with any of these is a PART: it says so and carries no session marker.")
    for option in FILTER_OPTIONS:
        group.add_argument(f"--{option}", action="append", default=None, metavar="TERMS")
    group.add_argument("--dry-run", action="store_true",
                       help="print what would go in and what is left out, per sensor and output with "
                            "file counts and bytes; write nothing")


def _terms_of(args: argparse.Namespace) -> dict[str, list[str]]:
    return {option: parse_terms(getattr(args, option.replace("-", "_"))) for option in FILTER_OPTIONS}


def main_pack():
    """``rsforge pack``: write a recording into one MCAP file and print the report as JSON.

    A refusal or a failed check prints ``refused: <reason>`` on stderr and
    exits 1.
    """
    ap = argparse.ArgumentParser(
        prog="rsforge pack",
        description="Write one recording folder into one MCAP file (layout rs-recording/1): "
                    "per-frame files as messages at their capture_end_ns on the topic "
                    "<folder>.<ext>, every other file as an "
                    "attachment. The recording is not changed. Analysis folders are left out and "
                    "counted. Prints one JSON report.")
    ap.add_argument("recording", help="the recording's folder")
    ap.add_argument("-o", "--out", default=None,
                    help="the file to write (default: <recording>.mcap beside the folder); "
                         "refused when it exists")
    ap.add_argument("--compression", choices=sorted(COMPRESSION), default="zstd",
                    help="zstd (default) or none, for debugging")
    ap.add_argument("--verify", action="store_true",
                    help="read the file back and check it against the folder before it is "
                         "renamed into place")
    ap.add_argument("--delete-source", action="store_true",
                    help="THERE IS NO UNDO. After the file is checked against the folder (always, as "
                         "--verify) and in place, delete the recording's files it carries, one by one, "
                         "the session marker first, then each folder that held them once it is empty (the "
                         "recording folder too). Never deleted: analysis_output folders and all they hold, "
                         "folders that were empty before, files that were not there when packing began. A "
                         "file that changed, became a link or cannot be deleted stops it there: it and every "
                         "later file stay, exit 1. Refused with a choosing option, --dry-run, a recording "
                         "that is a link, or one without a session marker")
    _add_choosing_options(ap)
    args = ap.parse_args()
    try:
        report = pack(args.recording, args.out, args.compression, args.verify, _terms_of(args), args.dry_run,
                      args.delete_source)
    except PackError as e:
        stopped = getattr(e, "report", None)
        if stopped is not None:         # deleting began and stopped: the report says where and why
            print(json.dumps(stopped))
            print(f"stopped: {e}", file=sys.stderr)
        else:
            print(f"refused: {e}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(report))


def main_pack_analysis():
    """``rsforge pack-analysis``: write a recording's analysis folder into one MCAP file; print the report as JSON.

    A refusal or a failed check prints ``refused: <reason>`` on stderr and
    exits 1.
    """
    ap = argparse.ArgumentParser(
        prog="rsforge pack-analysis",
        description="Write a recording's analysis folder (<recording>/analysis_output, and nothing "
                    "else) into one MCAP file (layout rs-analysis/1): a file a frame manifest lists "
                    "as a message at that row's capture_end_ns on the topic <folder>.<ext>, every "
                    "other file as an attachment. The folder is not changed. 'rsforge unpack' gives "
                    "it back whole. Prints one JSON report.")
    ap.add_argument("recording", help="the recording's folder (its analysis_output is packed)")
    ap.add_argument("-o", "--out", default=None,
                    help="the file to write (default: <recording>.analysis.mcap beside the folder); "
                         "refused when it exists, unless --replace")
    ap.add_argument("--compression", choices=sorted(COMPRESSION), default="zstd",
                    help="zstd (default) or none, for debugging")
    ap.add_argument("--verify", action="store_true",
                    help="read the file back and check it against the folder before it is put in place")
    ap.add_argument("--replace", action="store_true",
                    help="replace an existing file, only once the new one is whole (and checked, with "
                         "--verify); a failed run leaves the old file as it was")
    args = ap.parse_args()
    try:
        report = pack_analysis(args.recording, args.out, args.compression, args.verify, args.replace)
    except PackError as e:
        print(f"refused: {e}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(report))


def main_unpack():
    """``rsforge unpack``: give back the whole recording a packed file holds; print the counts as JSON.

    With ``--recover``: give back every whole file of a file that was cut off
    (:func:`recover`) and print its report. A refusal prints ``refused: <reason>`` on stderr and exits 1.
    """
    ap = argparse.ArgumentParser(
        prog="rsforge unpack",
        description="Write every file of a packed recording (layout rs-recording/1) back into "
                    "a new or empty folder, byte for byte, the session marker included; or every "
                    "file of a packed analysis folder (layout rs-analysis/1, told from the file). "
                    "With --recover, give back every whole file of a recording file that was cut off "
                    "or damaged.")
    ap.add_argument("file", help="the packed file")
    ap.add_argument("folder", help="a new or empty folder")
    ap.add_argument("--recover", action="store_true",
                    help="read a recording file from its front, record by record, without its summary "
                         "or footer, and give back every whole file before the first record that is cut "
                         "off or fails its CRC; never the session marker; an analysis file is refused. "
                         "Written into "
                         "<folder>.partial, renamed when done. Prints where and why the reading "
                         "stopped, the counts, the frames per channel and the last time group.")
    args = ap.parse_args()
    try:
        report = recover(args.file, args.folder) if args.recover else unpack(args.file, args.folder)
    except PackError as e:
        print(f"refused: {e}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(report))


def main_extract():
    """``rsforge extract``: give back chosen sensors in a time or frame range as a folder; print the report as JSON.

    A refusal prints ``refused: <reason>`` on stderr and exits 1.
    """
    ap = argparse.ArgumentParser(
        prog="rsforge extract",
        description="Write chosen sensors of a packed recording (layout rs-recording/1, whole or a "
                    "part) inside a time or frame range into a new or empty folder that rsforge's "
                    "lanes read. TrackedActors comes out from the recording's start to the range's "
                    "end; FrameCosts and other per-frame files are cut to the range; whole-recording "
                    "files come out whole and are listed so. No session marker is written. Prints, "
                    "per sensor, how many frames came out (zero included), and the file's first and "
                    "last message time.")
    ap.add_argument("file", help="the packed file")
    ap.add_argument("folder", help="a new or empty folder")
    ap.add_argument("--start-s", default=None, metavar="SECONDS",
                    help="first time, inclusive, in seconds of the file's time base (capture_end_ns / 1e9)")
    ap.add_argument("--end-s", default=None, metavar="SECONDS", help="last time, inclusive, in seconds")
    ap.add_argument("--start-frame", type=int, default=None, metavar="N",
                    help="first frame number, inclusive (through the file's frame table; not with seconds)")
    ap.add_argument("--end-frame", type=int, default=None, metavar="N",
                    help="last frame number, inclusive (not with seconds)")
    _add_choosing_options(ap)
    args = ap.parse_args()
    try:
        report = extract(args.file, args.folder, _terms_of(args), args.start_s, args.end_s, args.dry_run,
                         args.start_frame, args.end_frame)
    except PackError as e:
        print(f"refused: {e}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(report))
