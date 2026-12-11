#!/usr/bin/env python3
"""
Create a grid video from analysis results.

Usage:
    uv run rsforge grid-video grid_config.json
    uv run rsforge grid-video grid_config.json --sync
    uv run rsforge grid-video grid_config.json --duration 15 --fps 60

Cell paths in the config are resolved relative to the config file's directory.
CLI flags override config values.

Cell format in config:
    ["path/to/frames/", "Label"]
    ["path/to/frames/", "Label", rowspan, colspan]
    ["path/to/frames/", "Label", rowspan, colspan, "path/to/manifest.json"]
    ["path/to/frames/", "Label", rowspan, colspan, "path/to/manifest.json", rotate]

    rowspan/colspan default to 1 if omitted.
    rotate is 0 / 90 / 180 / 270 (counter-clockwise); defaults to the
    top-level "rotate" field if omitted, else 0.
    Cells are placed left-to-right, top-to-bottom, automatically skipping
    slots occupied by earlier spanning cells.

For a 3x3 grid with a 2-wide panorama:
    cells[0]  cells[1]  cells[2]
    [   cells[3] (2x1)  ] cells[4]
    cells[5]  cells[6]  cells[7]

Each cell path should point directly at a directory of frame images.
With --sync, frames are synchronized by logical frame number across cells.
Resolution order per cell:
    1. Manifest JSON (explicit 5th field, or _frame_manifest.json in cell dir)
    2. metadata/ sibling folder (raw sensor data) + image files
    3. Numeric filenames (fallback)

Holes. A cell's frame is one of three things, never one black rectangle:
PRESENT, ABSENT (no file, or -- under --sync -- a frame number this cell's map
does not carry at all) and UNREADABLE (present but will not decode; the
evict-and-retry has already happened inside common.capture_reader.read_image).
Absent and unreadable are counted per cell and printed in the closing summary.
An unreadable frame always fails the run; absent fails only past --max-missing.

Black and grey mean different things, and that is the point:
  * BLACK is a deliberate blank -- a cell with "path": null, or a cell that
    named a path, found NO frames, and was allowed through with
    --allow-empty-cells. Neither has a hole; there is nothing there to miss.
  * GREY (48,48,48) with text is a HOLE in a cell that otherwise has frames:
    "no frame NNNNNN" for absent, "unreadable NNNNNN" for a failed decode.
Until 2026-08-25 both were black and so were indistinguishable (I064).

    --fill-missing     --sync composites the UNION of the cells' frame numbers
                       instead of the intersection, and a frame a cell lacks
                       renders a dark-grey "no frame NNNNNN" placeholder.
                       Absent frames are counted against the union either way,
                       so the default (intersection) still says what narrowed it.
    --max-missing N    fail when any one cell is missing more than N frames.
                       Off by default ON PURPOSE: run-all starts each camera
                       lane at its sensor's first frame on disk plus the
                       sensor's declared warmup_frames (thermal and flow skip
                       their first frame, RGB and DVS keep it), so cross-cell
                       absence is routine and a default of 0 would fail every
                       ordinary run-all grid video. Unreadable frames are NOT
                       covered by this threshold -- those always fail.

Threads. Whole video frames are built on a pool of threads (-w N; by default
half the CPUs this process may use, at most MAX_AUTO_WORKERS) and written in
order by the main thread, which also counts the holes. The video, the
--save-frames images, the hole counts and the exit code are the same for any
worker count; -w 1 builds every frame on the main thread. How many frames are
in flight at once, and how many cell images are cached, follow from
FRAME_MEMORY_BUDGET, so a large grid gets fewer frames in flight, not more
memory.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    print("Error: opencv-python required. pip install opencv-python")
    sys.exit(1)

from rsforge.common.capture_reader import read_image
from rsforge.common.frame_drops import FrameDecodeError
from rsforge.common.parallel import resolve_workers


DEFAULTS = {
    "output":            "overview.mp4",
    "save_frames":       False,
    "allow_empty_cells": False,
    "grid":              "3x3",
    "cell":              "640x480",
    "duration":          None,
    "fps":               30,
    "rotate":            0,
    "crf":               23,
    "x264_preset":       "veryfast",
    "cells":             [],
}

#: libx264's preset names, fastest first. ``x264_preset`` must be one of them.
X264_PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast",
                "medium", "slow", "slower", "veryslow", "placebo")

# Accepted rotation values — maps degrees to cv2.rotate flags.
# 0 means no rotation; None signals "not rotated" in cache keys.
_ROTATE_FLAGS = {
    90:  cv2.ROTATE_90_COUNTERCLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_CLOCKWISE,
}


def _normalize_rotate(value, label_for_warning=""):
    """Accept 0/90/180/270; anything else is a warning and falls back to 0."""
    try:
        v = int(value) % 360
    except (TypeError, ValueError):
        v = 0
    if v not in (0, 90, 180, 270):
        src = f" for '{label_for_warning}'" if label_for_warning else ""
        print(f"  Warning: invalid rotate={value}{src}; using 0")
        return 0
    return v


# ============================================================================
# Video Writer (ffmpeg pipe with cv2 fallback)
# ============================================================================


class FFmpegWriter:
    """Pipe raw BGR frames to ffmpeg for multi-threaded H.264 encoding.

    ``exe`` is started at construction (libx264 at ``preset`` and ``crf``,
    yuv420p, overwriting ``output``) as a separate program; ``Popen`` raises
    ``OSError`` when it cannot start.

    Parameters
    ----------
    output : str
        The video file written.
    fps : float
        Frame rate.
    width : int
        Frame width, pixels.
    height : int
        Frame height, pixels.
    preset : str
        The libx264 preset, one of ``X264_PRESETS``.
    crf : int
        The libx264 constant rate factor, 0 to 51 (higher is smaller).
    exe : str
        The ffmpeg binary run, the one on PATH.
    """

    def __init__(self, output: str, fps: float, width: int, height: int, *,
                 preset: str, crf: int, exe: str):
        self.output = output
        self.width = width
        self.height = height
        self.proc = subprocess.Popen([
            exe, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "pipe:0",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-threads", "0",
            output,
        ], stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        """Send one frame to ffmpeg.

        Parameters
        ----------
        frame : np.ndarray
            (height, width, 3) uint8 BGR.
        """
        self.proc.stdin.write(frame.tobytes())

    def release(self):
        """Close ffmpeg's input and wait; a non-zero exit is printed, not raised."""
        self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            print(f"  Warning: ffmpeg exited with code {rc}")


def ensure_output_dir(output: str):
    """Create the directory the video will be written into, parents included.

    Only ever creates; never deletes or overwrites, and ``exist_ok`` makes it
    idempotent. A bare filename resolves to the cwd, which already exists, so
    that case is a no-op. The two failures that survive -- a path component
    that is an existing FILE, and an unwritable parent -- are reported the way
    a failed writer is, rather than as a traceback.

    Parameters
    ----------
    output : str
        The video path; its parent folder is created (exit 1 on failure).
    """
    parent = os.path.dirname(os.path.abspath(output))
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as exc:
        print(f"Error: could not create output directory {parent}: {exc}")
        sys.exit(1)


def open_video_writer(output: str, fps: float, width: int, height: int, *,
                      preset: str, crf: int):
    """Open a video writer: ffmpeg (multi-threaded H.264), else cv2 (mp4v).

    ffmpeg is tried when it is on PATH and starts; otherwise a single-threaded
    ``cv2.VideoWriter``, which ignores ``preset`` and ``crf``, and the note
    returned is a Warning saying why and what that costs.

    Parameters
    ----------
    output : str
        The video file written.
    fps : float
        Frame rate.
    width : int
        Frame width, pixels.
    height : int
        Frame height, pixels.
    preset : str
        The libx264 preset, one of ``X264_PRESETS``.
    crf : int
        The libx264 constant rate factor, 0 to 51.

    Returns
    -------
    tuple
        ``(writer, encoder, note)``: an :class:`FFmpegWriter` or a
        ``cv2.VideoWriter``; ``ffmpeg/libx264`` or ``cv2/mp4v``; and the line
        the caller prints once under its ``Writing ...`` line -- the
        Warning -- or ``None``.
        ``(None, None, None)`` when cv2 cannot open the file either.
    """
    exe = shutil.which("ffmpeg")
    if exe:
        try:
            w = FFmpegWriter(output, fps, width, height, preset=preset, crf=crf,
                             exe=exe)
            return w, "ffmpeg/libx264", None
        except OSError as exc:
            reason = f"ffmpeg ({exe}) failed to start ({exc})"
    else:
        reason = "no ffmpeg was found on PATH"

    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        return None, None, None
    return writer, "cv2/mp4v", fallback_warning(reason)


def fallback_warning(reason: str):
    """Word the Warning printed when the cv2 fallback writer writes the video.

    Parameters
    ----------
    reason : str
        Why ffmpeg was not used: none was found, or it failed to start.

    Returns
    -------
    str
        One line in the module's ``  Warning: ...`` form.
    """
    return (f"  Warning: {reason}, so the video is written with cv2/mp4v: "
            "single-threaded, several times larger than ffmpeg/libx264 at "
            "its defaults, and --crf / --x264-preset do nothing. To get "
            "ffmpeg, install it and put it on PATH.")


# ============================================================================
# Config Loading
# ============================================================================

def load_config(path: str):
    """Load JSON config and resolve cell paths relative to the config file.

    Cell array format: [path, label, rowspan, colspan, manifest_path, rotate]
    All fields after path are optional. Rotate defaults to the top-level
    "rotate" field (which itself defaults to 0).

    A cell that is not a list is read as a bare path (or null). A rowspan or
    colspan of 0 or null reads as 1. ``output`` is resolved against the
    config's folder too, and is ``overview.mp4`` there when absent.

    Parameters
    ----------
    path : str
        The JSON config file.

    Returns
    -------
    dict
        ``DEFAULTS`` updated with the config; ``cells`` is a list of
        ``(path, label, rowspan, colspan, manifest_path, rotate)`` tuples.
    """
    with open(path) as f:
        cfg = json.load(f)

    config_dir = os.path.dirname(os.path.abspath(path))
    default_rotate = _normalize_rotate(cfg.get("rotate", 0), "top-level")

    resolved = []
    for entry in cfg.get("cells", []):
        rotate = default_rotate
        if isinstance(entry, list):
            cell_path     = entry[0] if len(entry) >= 1 else None
            label         = entry[1] if len(entry) >= 2 else ""
            rowspan       = entry[2] if len(entry) >= 3 else 1
            colspan       = entry[3] if len(entry) >= 4 else 1
            manifest_path = entry[4] if len(entry) >= 5 else None
            if len(entry) >= 6 and entry[5] is not None:
                rotate = _normalize_rotate(entry[5], label or str(cell_path))
        else:
            cell_path, label, rowspan, colspan, manifest_path = entry, "", 1, 1, None

        # Ensure ints
        rowspan = int(rowspan) if rowspan else 1
        colspan = int(colspan) if colspan else 1

        if cell_path is not None and not os.path.isabs(cell_path):
            cell_path = os.path.normpath(os.path.join(config_dir, cell_path))
        if manifest_path is not None and not os.path.isabs(manifest_path):
            manifest_path = os.path.normpath(os.path.join(config_dir, manifest_path))

        resolved.append((cell_path, label, rowspan, colspan, manifest_path, rotate))
    cfg["cells"] = resolved

    out = cfg.get("output", DEFAULTS["output"])
    if not os.path.isabs(out):
        cfg["output"] = os.path.normpath(os.path.join(config_dir, out))

    return {**DEFAULTS, **cfg}


# ============================================================================
# Grid Placement
# ============================================================================

def find_starved_cells(cell_counts: list[tuple[int, str | None, int]]):
    """Cells that asked for frames and got none.

    ``cell_counts`` is a list of ``(cell_index, path, n_frames)``.

    A cell with ``path is None`` is a deliberately blank grid slot — the config
    asked for nothing there, and a 2x2 holding three sensors is a legitimate
    layout, not a fault. A cell that NAMES a path and resolves to zero frames is
    the accident: the directory is missing or empty, usually because the
    analysis that fills it never ran or failed.

    Both render identically — a black cell — which is why this distinction has
    to be made here rather than by looking at the finished video. grid-video
    otherwise reports ``(empty)`` and exits 0, so a capture whose analysis
    silently produced nothing yields a plausible-looking video that is mostly
    black. That is worse than no video: it looks like a result.

    Parameters
    ----------
    cell_counts : list[tuple[int, str | None, int]]
        ``(cell_index, path, n_frames)`` per placed cell.

    Returns
    -------
    list
        ``(cell_index, path)`` of each cell that named a path and has no
        frame.
    """
    return [(ci, path) for ci, path, n in cell_counts if path is not None and n == 0]


def place_cells(cell_defs: list[tuple], rows: int, cols: int):
    """Place cells into a grid, respecting colspan/rowspan.

    Returns list of (index, row, col, colspan, rowspan) placements.
    Uses a 2D occupation grid; cells auto-advance past occupied slots.
    A cell that fits nowhere is warned about and left out.

    Parameters
    ----------
    cell_defs : list[tuple]
        The cells, as :func:`load_config` gives them (rowspan at index 2,
        colspan at 3).
    rows : int
        Grid rows.
    cols : int
        Grid columns.

    Returns
    -------
    list
        ``(index, row, col, colspan, rowspan)`` per placed cell, ``index``
        into ``cell_defs``.
    """
    occupied = [[False] * cols for _ in range(rows)]
    placements = []

    for i, cell in enumerate(cell_defs):
        # cell is (path, label, rowspan, colspan, manifest, rotate)
        rowspan, colspan = cell[2], cell[3]
        placed = False
        for r in range(rows):
            for c in range(cols):
                if occupied[r][c]:
                    continue
                if r + rowspan > rows or c + colspan > cols:
                    continue
                # Check all cells in the span are free
                fits = all(
                    not occupied[r + dr][c + dc]
                    for dr in range(rowspan)
                    for dc in range(colspan)
                )
                if fits:
                    for dr in range(rowspan):
                        for dc in range(colspan):
                            occupied[r + dr][c + dc] = True
                    placements.append((i, r, c, colspan, rowspan))
                    placed = True
                    break
            if placed:
                break
        if not placed:
            label = cell_defs[i][1] or cell_defs[i][0] or f"cell {i}"
            print(f"  Warning: '{label}' ({colspan}x{rowspan}) "
                  f"doesn't fit in remaining grid space, skipped")

    return placements


# ============================================================================
# Frame Resolution (for --sync mode)
# ============================================================================

def _load_manifest(cell_dir, manifest_path=None):
    """Load _frame_manifest.json. Returns {frame_num: abs_path} or None."""
    candidates = []
    if manifest_path:
        candidates.append(manifest_path)
    candidates.append(os.path.join(cell_dir, "_frame_manifest.json"))

    for mpath in candidates:
        if not os.path.isfile(mpath):
            # FIXME: an explicit manifest_path that does not exist is skipped
            # silently and the cell falls back to its own manifest or files.
            continue
        try:
            with open(mpath) as f:
                manifest = json.load(f)
            # FIXME: only JSONDecodeError/IOError are caught, so a manifest that
            # parses but is the wrong shape (a list: AttributeError here; a
            # non-integer frame key: ValueError at int(k)) aborts the run.
            frame_map = manifest.get("frame_map", {})
            manifest_dir = os.path.dirname(os.path.abspath(mpath))
            resolved = {}
            for k, v in frame_map.items():
                abs_path = os.path.normpath(os.path.join(manifest_dir, v))
                if os.path.isfile(abs_path):
                    resolved[int(k)] = abs_path
            return resolved if resolved else None
        except (json.JSONDecodeError, IOError):
            continue
    return None


def _resolve_from_metadata(cell_dir):
    """Check for a metadata/ sibling folder. Returns set of frame numbers."""
    parent = os.path.dirname(cell_dir.rstrip("/\\"))
    meta_dir = os.path.join(parent, "metadata")
    if not os.path.isdir(meta_dir):
        return None
    frame_nums = set()
    for f in os.listdir(meta_dir):
        if f.endswith(".json"):
            digits = "".join(c for c in os.path.splitext(f)[0] if c.isdigit())
            if digits:
                frame_nums.add(int(digits))
    return frame_nums if frame_nums else None


def _resolve_from_files(image_dir):
    """Extract frame numbers from image filenames. Returns {frame_num: abs_path}."""
    if not os.path.isdir(image_dir):
        return {}
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    result = {}
    for f in os.listdir(image_dir):
        if f.startswith("_"):
            continue
        ext = os.path.splitext(f)[1].lower()
        if ext not in exts:
            continue
        digits = "".join(c for c in os.path.splitext(f)[0] if c.isdigit())
        if digits:
            result[int(digits)] = os.path.join(image_dir, f)
    return result


def resolve_sync_frames(cell_dir: str, manifest_path: str | None = None):
    """Resolve frame number -> image path mapping for a cell.

    Tried in order: the first manifest that exists and parses
    (``manifest_path``, then ``_frame_manifest.json`` in the cell folder),
    keeping the entries whose file exists; the frame numbers of a sibling
    ``metadata/`` folder's JSON files that have an image here; then the
    cell's own image files. Outside a manifest a frame number is the digits
    of a file's stem.

    A manifest that parses but is not the expected shape (not an object, a
    non-integer frame key) raises, ``AttributeError`` or ``ValueError``; an
    explicit ``manifest_path`` that does not exist is skipped without a word.

    Parameters
    ----------
    cell_dir : str
        The cell's folder of frame images.
    manifest_path : str | None
        An explicit manifest. Default None.

    Returns
    -------
    tuple
        ``(frame_map, source)``: ``{frame_number: image_path}`` and
        ``manifest``, ``metadata`` or ``files``.
    """
    frame_map = _load_manifest(cell_dir, manifest_path)
    if frame_map:
        return frame_map, "manifest"

    meta_frames = _resolve_from_metadata(cell_dir)
    if meta_frames:
        file_map = _resolve_from_files(cell_dir)
        result = {fn: file_map[fn] for fn in meta_frames if fn in file_map}
        if result:
            return result, "metadata"

    return _resolve_from_files(cell_dir), "files"


def compute_frame_set(frame_maps: dict, fill_missing: bool = False):
    """Compute the frame numbers to composite, and what each cell is missing.

    ``frame_maps`` is ``{cell_key: {frame_num: path} or None}``; only the
    animated synced cells carry a map. Returns
    ``(frames_sorted_or_None, {cell_key: set_of_absent_frame_numbers})``.

    Default is the INTERSECTION — every composited frame exists in every synced
    cell, which is the alignment guarantee --sync is for. ``fill_missing``
    makes it the union, and the caller renders a placeholder where a cell has
    no frame.

    Absence is measured against the UNION in BOTH modes, deliberately. Under
    the default the missing frames are never rendered, so the count is the only
    thing that tells the operator the set was narrowed and by whom — measuring
    against the intersection would report 0 exactly when the answer matters.

    Parameters
    ----------
    frame_maps : dict
        ``{cell_key: {frame_number: path} or None}``.
    fill_missing : bool
        Composite the union instead of the intersection. Default False.

    Returns
    -------
    tuple
        ``(frames, absent)``: the sorted frame numbers (None when no cell has
        a map) and ``{cell_key: absent frame numbers}``.
    """
    keyed = {k: set(fm.keys()) for k, fm in frame_maps.items() if fm}
    if not keyed:
        return None, {}
    union = set.union(*keyed.values())
    frames = sorted(union if fill_missing else set.intersection(*keyed.values()))
    return frames, {k: union - nums for k, nums in keyed.items()}


# ============================================================================
# Unsync'd Frame Discovery (original behavior)
# ============================================================================

def discover_frames(path: str | None):
    """List a cell's frame images, in file-name order (no ``--sync``).

    Parameters
    ----------
    path : str | None
        A folder, or a single image (a static cell); None for a blank cell.

    Returns
    -------
    list[str]
        The folder's png/jpg/jpeg/bmp/tiff files, sorted; ``[path]`` for a
        file; ``[]`` for None.
    """
    if path is None:
        return []
    path = path.rstrip("/\\")
    if os.path.isfile(path):
        return [path]
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(path, ext)))
    return sorted(files)


# ============================================================================
# Rendering Helpers
# ============================================================================

# The placeholder ground. NOT black: black is exactly what an unreadable frame
# produced before 2026-08-25 (I064) and what a genuinely dark frame produces
# now, and a hole the operator cannot see is the failure being fixed here.
HOLE_BGR = (48, 48, 48)


def hole_placeholder(text: str, cell_w: int, cell_h: int):
    """Draw a dark-grey cell carrying ``text`` — a hole you can see and name.

    Parameters
    ----------
    text : str
        The text, centred.
    cell_w : int
        Cell width, pixels.
    cell_h : int
        Cell height, pixels.

    Returns
    -------
    np.ndarray
        (cell_h, cell_w, 3) uint8 BGR, ``HOLE_BGR`` ground.
    """
    canvas = np.full((cell_h, cell_w, 3), HOLE_BGR, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.35, cell_w / 1400)
    thickness = max(1, int(cell_w / 700))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(2, (cell_w - tw) // 2)
    y = (cell_h + th) // 2
    cv2.putText(canvas, text, (x, y), font, scale, (200, 200, 200), thickness,
                cv2.LINE_AA)
    return canvas


def frame_label(filepath: str | None, frame_numbers: list[int] | None = None,
                index: int = 0):
    """Name this frame, in a placeholder and as a tally key.

    ``--sync`` gives a cell real logical frame numbers and they are used. Without
    it a cell plays its own files in order, and the list POSITION is not a frame
    number -- printing ``no frame 000000`` for source index 0 invents one, which
    is the same species of plausible-looking wrong answer as the black cell this
    module stopped rendering. Name the FILE instead, and mark a bare index as an
    index when there is no file to name.

    Parameters
    ----------
    filepath : str | None
        The frame's image, or None.
    frame_numbers : list[int] | None
        The cell's ``--sync`` frame numbers, aligned with its frames. Default
        None.
    index : int
        The frame's position in the cell. Default 0.

    Returns
    -------
    int or str
        ``frame_numbers[index]`` when there are frame numbers, else the
        file's stem, else ``#<index>``.
    """
    if frame_numbers:
        return frame_numbers[index]
    if filepath:
        return os.path.splitext(os.path.basename(filepath))[0]
    return f"#{index}"


def load_and_resize(filepath: str | Path | None, cell_w: int, cell_h: int,
                    rotate: int = 0, frame_number: int | str | None = None):
    """Render one cell image. Returns ``(image, status)``.

    ``status`` is ``"ok"``, ``"absent"`` (``filepath`` is None, or names no
    file) or ``"unreadable"`` (present, would not decode — ``read_image`` has
    already retried once after a page-cache evict). Both holes render the
    placeholder rather than the black rectangle all three states shared until
    2026-08-25, and both are counted by the caller.

    A present image is rotated, scaled to fit (aspect kept) and centred on
    black.

    Parameters
    ----------
    filepath : str | Path | None
        The frame's image.
    cell_w : int
        Cell width, pixels.
    cell_h : int
        Cell height, pixels.
    rotate : int
        Counter-clockwise degrees: 0, 90, 180 or 270. Default 0.
    frame_number : int | str | None
        The placeholder's label: an int is printed zero-padded to 6 digits,
        a str (a stem or ``#index``) as given. Default None.

    Returns
    -------
    tuple
        ``(image, status)``: (cell_h, cell_w, 3) uint8 BGR, and ``ok``,
        ``absent`` or ``unreadable``.
    """
    if frame_number is None:
        suffix = ""
    elif isinstance(frame_number, int):
        suffix = f" {frame_number:06d}"
    else:
        # A file stem or an index marker (see frame_label) -- printed as given,
        # never zero-padded into something that reads like a frame number.
        suffix = f" {frame_number}"
    if filepath is None:
        return hole_placeholder(f"no frame{suffix}", cell_w, cell_h), "absent"
    try:
        img = read_image(filepath)
    except FileNotFoundError:
        return hole_placeholder(f"no frame{suffix}", cell_w, cell_h), "absent"
    except FrameDecodeError:
        return hole_placeholder(f"unreadable{suffix}", cell_w, cell_h), "unreadable"
    # Rotate first so scale-to-fit is computed on the rotated dimensions.
    flag = _ROTATE_FLAGS.get(rotate)
    if flag is not None:
        img = cv2.rotate(img, flag)
    h, w = img.shape[:2]
    scale = min(cell_w / w, cell_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    y0, x0 = (cell_h - new_h) // 2, (cell_w - new_w) // 2
    canvas[y0:y0+new_h, x0:x0+new_w] = resized
    return canvas, "ok"


def print_hole_summary(tallies: list[tuple[int, str, int, int]],
                       reads_done: bool = True,
                       notes: dict[int, str] | None = None):
    """One line per cell: what it was missing and what it could not read.

    ``tallies`` is a list of ``(cell_index, label, absent, unreadable)``.
    Printed unconditionally — a run of zeros is the evidence that the run was
    clean, and the operator should not have to infer it from silence. Cells
    that named no path are not in ``tallies`` at all: a deliberately blank slot
    asked for no frames and so can be missing none, and "absent 0" against it
    is noise that teaches the reader to skim the block.

    ``reads_done=False`` (``--check``, which resolves frame sets and reads no
    frames) prints ``unreadable unknown`` rather than ``unreadable 0`` — the
    zero would be a claim about a decode that never happened.

    ``notes`` is ``{cell_index: text}`` printed INSTEAD of the counts, for a
    cell whose state the counts would misdescribe — a starved cell rendered
    black under ``--allow-empty-cells`` has nothing in it to be absent.

    Parameters
    ----------
    tallies : list[tuple[int, str, int, int]]
        ``(cell_index, label, absent, unreadable)`` per cell; empty prints
        nothing.
    reads_done : bool
        False when no frame was read (``--check``). Default True.
    notes : dict[int, str] | None
        Per-cell text replacing the counts. Default None.

    Returns
    -------
    None
        Nothing; the summary is printed.
    """
    if not tallies:
        return
    unknown = "" if reads_done else "; --check reads no frames, so unreadable is unknown"
    print(f"\nFrame holes (absent = not in this cell; unreadable = would not "
          f"decode{unknown}):")
    notes = notes or {}
    for ci, label, absent, unreadable in tallies:
        lbl = f' "{label}"' if label else ""
        if ci in notes:
            print(f"  Cell {ci}{lbl}: {notes[ci]}")
            continue
        seen = unreadable if reads_done else "unknown"
        print(f"  Cell {ci}{lbl}: absent {absent}, unreadable {seen}")


def hole_exit_code(tallies: list[tuple[int, str, int, int]],
                   max_missing: int | None = None):
    """0 or 1, from the tallies ``print_hole_summary`` prints.

    An UNREADABLE frame always fails: the file was there and the host would not
    give it up, which is a fault to look at whatever its count.

    ABSENT has no default threshold on purpose. ``run-all`` starts each camera
    lane at its sensor's first frame plus its declared ``warmup_frames``
    (sensor_config.json, RS ADR-0034 "Coverage": thermal 1 in Material mode
    (stencil 0), flow 1, RGB/DVS/depth 0, segmentation 0-1 by session),
    so cells start at different frames and cross-cell absence is routine in an
    ordinary run-all grid video; a default of 0 would exit 1 on them. It is always printed; it fails only past an opt-in ``--max-missing N``.

    Parameters
    ----------
    tallies : list[tuple[int, str, int, int]]
        ``(cell_index, label, absent, unreadable)`` per cell.
    max_missing : int | None
        The most absent frames one cell may have; None for no limit.
        Default None.

    Returns
    -------
    int
        1 when any cell has an unreadable frame or more than
        ``max_missing`` absent ones, else 0.
    """
    if any(u for _, _, _, u in tallies):
        return 1
    if max_missing is not None and any(a > max_missing for _, _, a, _ in tallies):
        return 1
    return 0


def draw_label(img: np.ndarray, text: str, cell_w: int):
    """Draw ``text`` bottom-left on a black box, in place; empty text draws nothing.

    Parameters
    ----------
    img : np.ndarray
        The cell image, BGR, modified in place.
    text : str
        The label.
    cell_w : int
        The cell width, pixels, which sets the font scale.

    Returns
    -------
    None
        Nothing; ``img`` is drawn on.
    """
    if not text:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.4, cell_w / 1200)
    thickness = max(1, int(cell_w / 500))
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    y, x = img.shape[0] - pad, pad
    cv2.rectangle(img, (x - 2, y - th - pad), (x + tw + pad, y + baseline + 2),
                  (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thickness,
                cv2.LINE_AA)


# ============================================================================
# Frame Pipeline (frames built on threads, written in order)
# ============================================================================

#: Bytes grid-video may hold in frames in flight and cached cell images
#: together. At 1 GiB an ordinary grid -- a 3x3 of 640x480 cells, an 8.3 MB
#: frame -- reaches the full look-ahead of ``MAX_AUTO_WORKERS`` workers (48
#: frames in flight and 49 images of every cell cached, about 0.8 GB), and a
#: workstation or a modest cluster allocation keeps most of its memory for the
#: work beside it. A larger canvas gets fewer frames in flight, never more
#: memory. The floor is one frame on the main thread and two cached images
#: per animated cell, kept even past the budget (see plan_frame_pipeline).
FRAME_MEMORY_BUDGET = 1 << 30

#: The most threads the automatic worker count picks. A downstream measurement
#: (reported to us, not measured here) found the single writer (the encoder
#: pipe, fed in order from the main thread) the limit past about 16 threads.
MAX_AUTO_WORKERS = 16

#: Frames in flight per worker: enough that a slow frame does not leave the
#: other workers idle while the writer waits for it.
LOOKAHEAD_PER_WORKER = 3

# NOTE: OpenCV's own thread count is left at its default. cv2.resize may fan
# out under each worker; the downstream measurement of the threaded build was
# taken that way, and nothing here shows that changing it helps.


def grid_workers(n_frames: int, requested: int | None = None):
    """Choose the worker-thread count for ``grid-video``, before the memory budget.

    The same rule as rsforge's other ``-w`` options
    (:func:`~rsforge.common.parallel.resolve_workers`: half the CPUs this
    process may use, capped by the item count), and the automatic count is
    also capped at ``MAX_AUTO_WORKERS``. An explicit count is honoured (it is
    still capped by the frame count).

    Parameters
    ----------
    n_frames : int
        The number of video frames.
    requested : int | None
        ``-w N``; None for the automatic count. Default None.

    Returns
    -------
    int
        The worker count, >= 1.
    """
    if requested is not None:
        return resolve_workers(n_frames, requested)
    return min(MAX_AUTO_WORKERS, resolve_workers(n_frames))


def plan_frame_pipeline(workers: int, canvas_bytes: int, round_bytes: int,
                        fixed_bytes: int = 0):
    """Fit the workers, the frames in flight and the cell caches to the budget.

    Memory held is ``fixed_bytes + in_flight * canvas_bytes + cache_per_cell
    * round_bytes`` with ``cache_per_cell = in_flight + 1``: every animated
    cell caches (:class:`_SourceCache`) one image per frame in flight, plus
    one. The frames in flight need at most ``in_flight`` source images of a
    cell, the cache evicts only images no later frame needs, and a second
    request for an image being loaded waits for that load, so each source
    image is loaded once, at any worker count, in sequential playback and
    under a ``--duration`` that resamples (one source frame on several video
    frames). ``in_flight`` is the largest count that keeps that inside
    ``FRAME_MEMORY_BUDGET``, at most ``LOOKAHEAD_PER_WORKER * workers``, at
    least 1; the workers are cut to ``in_flight`` (a worker with no frame to
    build is no use), and one worker means one frame in flight, built on the
    main thread.

    The floor is one frame in flight and two cached images per animated
    cell, kept even when they exceed the budget: when ``fixed_bytes +
    canvas_bytes + 2 * round_bytes`` is over it (for a grid of animated
    cells, a frame over a third of the budget).

    Parameters
    ----------
    workers : int
        The workers asked for (:func:`grid_workers`).
    canvas_bytes : int
        One video frame, bytes.
    round_bytes : int
        One image of every animated cell, bytes (at most ``canvas_bytes``).
    fixed_bytes : int
        Memory held for the whole run (the static cells' images). Default 0.

    Returns
    -------
    tuple
        ``(workers, in_flight, cache_per_cell)``.

    Raises
    ------
    ValueError
        If ``canvas_bytes`` is not positive: an empty frame has no size to
        plan for.
    """
    if canvas_bytes <= 0:
        raise ValueError(f"canvas_bytes must be > 0, got {canvas_bytes}")
    room = FRAME_MEMORY_BUDGET - fixed_bytes - round_bytes
    by_budget = room // (canvas_bytes + round_bytes) if room > 0 else 1
    in_flight = max(1, min(LOOKAHEAD_PER_WORKER * max(1, workers), by_budget))
    workers = max(1, min(workers, in_flight))
    if workers == 1:
        in_flight = 1
    return workers, in_flight, in_flight + 1


class _SourceCache:
    """One animated cell's labelled images, by source index; one load each.

    ``functools.lru_cache`` lets two threads that miss the same key both run
    the load, and video frames that share a source frame (a resampling
    ``--duration``) are built at the same moment, so it loaded a source
    image up to once per worker. Here the first request for an index holds
    a ``Future`` for it under the lock and loads it; a second request waits
    on that ``Future``. A load that raises takes its index out of the cache
    (the next request loads again) and raises in every waiter.

    At most ``maxsize`` images are held. Eviction drops the SMALLEST source
    index, not the least recently used: frames are built in a window that
    only moves forward and a cell's source index never falls as the frame
    index rises, so an index below every frame in flight is never asked for
    again, while a least-recently-used one may still be (a later frame can
    finish before an earlier one).

    Parameters
    ----------
    load : Callable[[int], object]
        Loads the image for a source index.
    maxsize : int
        The most images held.
    """

    def __init__(self, load: Callable[[int], object], maxsize: int):
        self._load = load
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._entries: dict[int, Future] = {}

    def get(self, index: int):
        """Return the cached ``load(index)``, loading it once.

        Parameters
        ----------
        index : int
            The source frame's position in the cell's frame list.

        Returns
        -------
        object
            What ``load(index)`` returned. When it raised, that exception is
            raised here instead, in every caller that waited for it.
        """
        with self._lock:
            found = self._entries.get(index)
            owner = found is None
            future: Future = Future() if found is None else found
            if owner:
                self._entries[index] = future
                while len(self._entries) > self._maxsize:
                    del self._entries[min(self._entries)]
        if owner:
            try:
                future.set_result(self._load(index))
            except BaseException as exc:
                with self._lock:
                    if self._entries.get(index) is future:
                        del self._entries[index]
                future.set_exception(exc)
        return future.result()


def compose_in_order(compose: Callable[[int], object], n_frames: int,
                     workers: int, in_flight: int,
                     emit: Callable[[int, object], None]):
    """Build frames ``0 .. n_frames-1`` and hand each to ``emit`` in frame order.

    With one worker every frame is built inline, on the calling thread. With
    more, frames are submitted in order to a thread pool, at most
    ``in_flight`` of them at once, and taken back in order, so ``emit`` (and
    everything it does: the writer, the tallies, the progress line) runs on
    the calling thread, in frame order, whatever order the frames finish in.

    When building a frame raises, the frames before it have been emitted, the
    frames still queued are cancelled, the ones running are waited for, and
    the error propagates: no thread is left running.

    Parameters
    ----------
    compose : Callable[[int], object]
        Builds one frame from its index; must not write shared state.
    n_frames : int
        The number of frames.
    workers : int
        Worker threads; 1 (or fewer) builds inline.
    in_flight : int
        The most frames submitted and not yet emitted; at least 1.
    emit : Callable[[int, object], None]
        Called as ``emit(index, frame)``, in index order.

    Returns
    -------
    None
        Nothing; every frame has gone to ``emit``.

    Raises
    ------
    ValueError
        If ``in_flight`` is below 1: no frame could be in flight.
    """
    if in_flight < 1:
        raise ValueError(f"in_flight must be >= 1, got {in_flight}")
    if workers <= 1:
        for fi in range(n_frames):
            emit(fi, compose(fi))
        return

    pool = ThreadPoolExecutor(max_workers=workers,
                              thread_name_prefix="grid-video")
    try:
        pending: deque[tuple[int, Future]] = deque()
        next_fi = 0
        while next_fi < n_frames and len(pending) < in_flight:
            pending.append((next_fi, pool.submit(compose, next_fi)))
            next_fi += 1
        while pending:
            fi, future = pending.popleft()
            emit(fi, future.result())
            # The future holds the frame; drop it before the next one is
            # submitted, so at most in_flight frames are alive at once.
            del future
            if next_fi < n_frames:
                pending.append((next_fi, pool.submit(compose, next_fi)))
                next_fi += 1
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


# ============================================================================
# Main
# ============================================================================

def main():
    """Run ``rsforge grid-video``: composite analysis frames into one grid video.

    A flag error exits 2 through argparse (``--max-missing`` below 0,
    ``--fill-missing`` without ``--sync``, a ``--rotate`` outside the
    choices, a grid or cell size below 1x1, a crf outside 0 to 51 or a
    preset not in ``X264_PRESETS``, from the flags or the config). Exits 1 when no config is given or it is not a file, a cell
    named a path and found no frame (unless ``--allow-empty-cells``), no
    common frame under ``--sync``, a writer will not open, or the hole check
    (:func:`hole_exit_code`) fails after the video is written. ``--check``
    resolves and reports without rendering; it exits 1 on a starved cell and
    past ``--max-missing`` (it reads no frame, so never for an unreadable
    one).
    """
    parser = argparse.ArgumentParser(
        description="Create grid video from analysis results.")
    parser.add_argument("config", nargs="?", help="Path to JSON config file")
    parser.add_argument("--config-file", dest="config_alt",
                        help="Alternate way to specify config file")
    parser.add_argument("-o", "--output", help="Output video path")
    parser.add_argument("--grid", help="ROWSxCOLS")
    parser.add_argument("--cell", help="WxH per cell")
    parser.add_argument("--duration", type=float,
                        help="Video duration in seconds (default: auto from longest cell / fps)")
    parser.add_argument("--fps", type=int)
    parser.add_argument("--sync", action="store_true",
                        help="Synchronize cells by logical frame number")
    parser.add_argument("--save-frames", action="store_true",
                        help="Also save individual grid frames as images")
    parser.add_argument("--allow-empty-cells", action="store_true",
                        help="Render cells that named a path but found no "
                             "frames as black, instead of failing")
    parser.add_argument("--fill-missing", action="store_true",
                        help="--sync composites the UNION of the cells' frame "
                             "numbers instead of the intersection; a frame a "
                             "cell lacks renders a grey 'no frame' placeholder")
    parser.add_argument("--max-missing", type=int, default=None,
                        help="Fail when any one cell is missing more than N "
                             "frames. Off by default: run-all starts each camera "
                             "lane at its sensor's first frame plus its declared "
                             "warmup_frames, so some absence is routine. "
                             "Unreadable frames always fail regardless.")
    parser.add_argument("--check", action="store_true",
                        help="Resolve cells, report, and exit without "
                             "rendering. Exits 1 if any cell is starved.")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270],
                        help="Rotate every cell by this many degrees (CCW). "
                             "Overrides config rotate fields.")
    parser.add_argument("-w", "--workers", type=int, default=None, metavar="N",
                        help="Threads that build the video frames (default: "
                             "half the CPUs this process may use, at most "
                             f"{MAX_AUTO_WORKERS}; fewer when a large grid's "
                             "frames would not fit the memory budget). 1 builds "
                             "them on the main thread. The video is the same "
                             "for any count.")
    parser.add_argument("--crf", type=int, default=None, metavar="N",
                        help="libx264 constant rate factor, 0 (lossless) to 51; "
                             "higher is smaller and softer (default: "
                             f"{DEFAULTS['crf']}). Overrides config crf. "
                             "Ignored by the cv2/mp4v fallback writer.")
    parser.add_argument("--x264-preset", default=None, metavar="NAME",
                        help="libx264 preset, one of "
                             f"{', '.join(X264_PRESETS)}; it trades encode "
                             "time against file size, and which is smallest "
                             "depends on the content (--crf is the size and "
                             "quality setting) "
                             f"(default: {DEFAULTS['x264_preset']}). Overrides "
                             "config x264_preset. Ignored by the cv2/mp4v "
                             "fallback writer.")
    args = parser.parse_args()

    # Usage errors raise BEFORE any per-cell handling. A negative --max-missing
    # is the loud one: ``0 > -1`` would fail every run, including a spotless one.
    if args.max_missing is not None and args.max_missing < 0:
        parser.error("--max-missing must be >= 0 (a negative limit fails every "
                     "run, including a clean one)")
    if args.fill_missing and not args.sync:
        parser.error("--fill-missing needs --sync: unsync mode has no frame "
                     "numbers to fill")

    config_path = args.config or args.config_alt
    if not config_path:
        print("Error: config file required. "
              "Usage: uv run rsforge grid-video grid_config.json")
        sys.exit(1)

    if not os.path.isfile(config_path):
        print(f"Error: config file not found: {config_path}")
        sys.exit(1)

    cfg = load_config(config_path)

    # CLI overrides
    output   = args.output   or cfg["output"]
    grid     = args.grid     or cfg["grid"]
    cell     = args.cell     or cfg["cell"]
    duration = args.duration if args.duration is not None else cfg["duration"]
    fps      = args.fps      if args.fps is not None      else cfg["fps"]
    allow_empty_cells = args.allow_empty_cells or cfg.get("allow_empty_cells", False)
    crf      = args.crf      if args.crf is not None      else cfg["crf"]
    x264_preset = (args.x264_preset if args.x264_preset is not None
                   else cfg["x264_preset"])

    # The encoder settings are refused here, before any cell is resolved or
    # frame read: ffmpeg would otherwise refuse them only once the writer
    # starts, after every frame list has been built.
    if isinstance(crf, bool) or not isinstance(crf, int) or not 0 <= crf <= 51:
        parser.error(f"crf must be a whole number from 0 to 51, got {crf!r}")
    if x264_preset not in X264_PRESETS:
        parser.error(f"x264 preset must be one of {', '.join(X264_PRESETS)}; "
                     f"got {x264_preset!r}")

    rows, cols = map(int, grid.lower().split("x"))
    cell_w, cell_h = map(int, cell.lower().split("x"))
    if min(rows, cols, cell_w, cell_h) < 1:
        parser.error(f"grid {grid} and cell {cell} must both be at least 1x1: "
                     "an empty video frame has nothing to show")

    cell_defs = cfg["cells"]

    # CLI --rotate overrides every cell's rotate setting.
    if args.rotate is not None:
        cli_rot = _normalize_rotate(args.rotate, "--rotate")
        cell_defs = [tuple(list(c[:5]) + [cli_rot]) for c in cell_defs]

    # ── Place cells into grid ───────────────────────────────────────────
    placements = place_cells(cell_defs, rows, cols)

    # ── Resolve frames for each placed cell ─────────────────────────────
    # (cell_index, path, n_frames) for every placed cell — the input to the
    # starved-cell check below. Built in both modes so the check is one rule.
    cell_counts = []

    if args.sync:
        print("Sync mode: resolving frame numbers...")
        cell_frame_maps = {}
        static_cells = {}

        for pi, (ci, row, col, cspan, rspan) in enumerate(placements):
            path, label, _, _, manifest_path, _rotate = cell_defs[ci]
            span_str = ""
            if cspan > 1 or rspan > 1:
                span_str = f" [{cspan}x{rspan}]"

            if path is None:
                cell_frame_maps[pi] = None
                cell_counts.append((ci, None, 0))
                print(f"  Cell {ci} @({row},{col}){span_str}: (empty)")
                continue

            if os.path.isfile(path):
                cell_frame_maps[pi] = None
                static_cells[pi] = path
                cell_counts.append((ci, path, 1))
                lbl = f' "{label}"' if label else ""
                print(f"  Cell {ci} @({row},{col}){span_str}: static{lbl}")
                continue

            fmap, src = resolve_sync_frames(path, manifest_path)

            if len(fmap) <= 1:
                cell_frame_maps[pi] = None
                if fmap:
                    static_cells[pi] = list(fmap.values())[0]
                cell_counts.append((ci, path, len(fmap)))
                lbl = f' "{label}"' if label else ""
                print(f"  Cell {ci} @({row},{col}){span_str}: "
                      f"static ({src}){lbl}")
                continue

            cell_frame_maps[pi] = fmap
            cell_counts.append((ci, path, len(fmap)))
            lbl = f' "{label}"' if label else ""
            print(f"  Cell {ci} @({row},{col}){span_str}: "
                  f"{len(fmap)} frames ({src}){lbl}")

        # Compute the frame set, and what each cell is missing from the union.
        common_frames, absent_by_pi = compute_frame_set(cell_frame_maps,
                                                        args.fill_missing)
        if common_frames is not None:
            if not common_frames:
                for pi, fm in cell_frame_maps.items():
                    if fm:
                        nums = sorted(fm.keys())
                        ci = placements[pi][0]
                        print(f"  Cell {ci}: frames {nums[0]}-{nums[-1]}")
                print("No common frames across synced cells.")
                sys.exit(1)
            kind = "All frames (fill-missing)" if args.fill_missing else "Common frames"
            print(f"\n  {kind}: {len(common_frames)} "
                  f"(range {common_frames[0]}-{common_frames[-1]})")

        cells = []
        for pi, (ci, row, col, cspan, rspan) in enumerate(placements):
            label = cell_defs[ci][1]
            rotate = cell_defs[ci][5]
            common = {"index": ci, "label": label, "row": row, "col": col,
                      "colspan": cspan, "rowspan": rspan, "rotate": rotate,
                      # Absence is already known from the frame SETS; the
                      # render loop adds the frames that vanish between
                      # resolution and read, and every unreadable one. Sets
                      # keyed by frame number, so a cell whose source frame is
                      # composited into several video frames counts once.
                      "absent": set(absent_by_pi.get(pi, ())),
                      "unreadable": set()}
            if pi in static_cells:
                cells.append({**common, "frames": [static_cells[pi]],
                              "frame_numbers": None})
            elif cell_frame_maps.get(pi) and common_frames:
                fm = cell_frame_maps[pi]
                cells.append({**common,
                              "frames": [fm.get(fn) for fn in common_frames],
                              "frame_numbers": common_frames})
            else:
                cells.append({**common, "frames": [], "frame_numbers": None})

        # Auto-duration: match longest cell at native fps
        if duration is None:
            max_src = max((len(c["frames"]) for c in cells), default=0)
            duration = max_src / max(fps, 1)
            if duration <= 0:
                duration = 1.0
            print(f"\n  Auto duration: {max_src} frames / {fps} fps = {duration:.2f}s")

        total_frames_video = int(duration * fps)
        fps_actual = fps

    # ── Unsync mode ─────────────────────────────────────────────────────
    else:
        cells = []
        for pi, (ci, row, col, cspan, rspan) in enumerate(placements):
            path, label, _, _, manifest_path, rotate = cell_defs[ci]
            frames = discover_frames(path)
            n = len(frames)
            kind = "empty" if n == 0 else "static" if n == 1 else f"{n} frames"
            src = path or "(empty)"
            span_str = ""
            if cspan > 1 or rspan > 1:
                span_str = f" [{cspan}x{rspan}]"
            lbl = f' "{label}"' if label else ""
            rot_str = f" rot={rotate}" if rotate else ""
            print(f"  Cell {ci} @({row},{col}){span_str}{rot_str}: {kind}{lbl} <- {src}")
            cell_counts.append((ci, path, n))
            # No logical frame numbers without --sync: a cell plays its own
            # files in order, so a hole is reported by position.
            cells.append({"index": ci, "frames": frames, "frame_numbers": None,
                          "label": label, "row": row, "col": col,
                          "colspan": cspan, "rowspan": rspan,
                          "rotate": rotate,
                          "absent": set(), "unreadable": set()})

        # Auto-duration: match longest cell at native fps
        if duration is None:
            max_src = max((len(c["frames"]) for c in cells), default=0)
            duration = max_src / max(fps, 1)
            if duration <= 0:
                duration = 1.0
            print(f"\n  Auto duration: {max_src} frames / {fps} fps = {duration:.2f}s")

        total_frames_video = int(duration * fps)
        fps_actual = fps

    # ── Starved cells ───────────────────────────────────────────────────
    # Before anything is written. A cell that named a path and found no frames
    # renders black, and without this the run still exits 0.
    starved = find_starved_cells(cell_counts)
    if starved:
        print(f"\nError: {len(starved)} cell(s) named a path but found no frames:")
        for ci, path in starved:
            print(f"  Cell {ci}: {path}")
        if not allow_empty_cells:
            print("\nThe video would render these cells black. Run the analysis "
                  "that fills them,\nor pass --allow-empty-cells (or set "
                  '"allow_empty_cells": true in the config)\nif the blank cells '
                  "are intended.")
            sys.exit(1)
        print("  ...rendering them black anyway (allow_empty_cells).")

    # ── The hole tallies, built once and read twice ─────────────────────
    # --check and the closing summary report the same rows; only --check's
    # `unreadable` column is unknowable, because it reads no frames.
    starved_ci = {ci for ci, _ in starved}

    def build_tallies():
        rows, notes = [], {}
        for c in cells:
            ci = c["index"]
            if cell_defs[ci][0] is None:
                continue    # a blank slot asked for no frames; it misses none
            if ci in starved_ci:
                notes[ci] = "starved — rendered black (--allow-empty-cells)"
            rows.append((ci, c["label"],
                         len(c["absent"]), len(c["unreadable"])))
        return rows, notes

    if args.check:
        print(f"\nCheck only: {len(cell_counts)} cell(s) resolved, "
              f"{len(starved)} starved. Nothing rendered.")
        # --check knows the frame SETS, so it knows absence -- and --max-missing
        # is exactly the question a pre-flight check is asked. Accepting the
        # flag here and ignoring it was a silent pass on a run that would fail.
        tallies, notes = build_tallies()
        print_hole_summary(tallies, reads_done=False, notes=notes)
        code = hole_exit_code(tallies, max_missing=args.max_missing)
        if code:
            sys.exit(code)
        return

    # ── Video writer ────────────────────────────────────────────────────
    # Create the output's parent directory first. Neither encoder does it, and
    # the two disagree about saying so: cv2 reports a closed writer (caught
    # below), but ffmpeg's Popen SUCCEEDS -- the binary exists, it is ffmpeg
    # that then exits 1 on the missing directory -- so open_video_writer hands
    # back a live-looking writer and the first write() dies on a broken pipe,
    # after every frame has already been scanned.
    ensure_output_dir(output)

    vid_w, vid_h = cell_w * cols, cell_h * rows
    writer, encoder, writer_note = open_video_writer(
        output, fps_actual, vid_w, vid_h, preset=x264_preset, crf=crf)
    if writer is None:
        print(f"Error: could not open video writer for {output}")
        sys.exit(1)

    # Optional frame output directory
    frames_dir = None
    if args.save_frames or cfg.get("save_frames", False):
        base = os.path.splitext(output)[0]
        frames_dir = base + "_frames"
        os.makedirs(frames_dir, exist_ok=True)

    vid_duration = total_frames_video / max(fps_actual, 1)
    print(f"\nGrid: {rows}x{cols}  Cell: {cell_w}x{cell_h}  "
          f"Duration: {vid_duration:.1f}s  FPS: {fps_actual}")

    # ── Pre-label static cells, a source cache for each animated cell ───
    # Static/single-frame cells are loaded once. Each animated cell has its
    # own cache of labelled cell images (_SourceCache: each source loaded
    # once, the smallest source index dropped first), sized by
    # plan_frame_pipeline so that the frames in flight and the caches stay
    # inside FRAME_MEMORY_BUDGET.
    def _tally(cell, status, key):
        """Record one hole against a cell, idempotently.

        Keyed by frame number (or path, for a static cell) so the cache and
        the frame resampling — one source frame can land on many video frames —
        cannot inflate the count.
        """
        if status != "ok":
            cell[status].add(key)

    static_images = {}  # cell index -> pre-loaded numpy array
    animated_cells = 0
    round_bytes = 0     # one image of every animated cell

    for i, c in enumerate(cells):
        w = cell_w * c["colspan"]
        h = cell_h * c["rowspan"]
        n = len(c["frames"])
        if n <= 1:
            if n == 0:
                static_images[i] = np.zeros((h, w, 3), dtype=np.uint8)
            else:
                fp = c["frames"][0]
                key = frame_label(fp, c["frame_numbers"], 0)
                img, status = load_and_resize(fp, w, h, c["rotate"], key)
                _tally(c, status, key)
                draw_label(img, c["label"], w)
                static_images[i] = img
        else:
            animated_cells += 1
            round_bytes += w * h * 3

    workers, in_flight, cache_per_cell = plan_frame_pipeline(
        grid_workers(total_frames_video, args.workers),
        canvas_bytes=vid_w * vid_h * 3, round_bytes=round_bytes,
        fixed_bytes=sum(img.nbytes for img in static_images.values()))

    def _cell_cache(c):
        """Make the cache of one animated cell's labelled images."""
        w = cell_w * c["colspan"]
        h = cell_h * c["rowspan"]

        def load(src_idx):
            filepath = c["frames"][src_idx]
            fnum = frame_label(filepath, c["frame_numbers"], src_idx)
            img, status = load_and_resize(filepath, w, h, c["rotate"], fnum)
            draw_label(img, c["label"], w)
            return img, status

        return _SourceCache(load, cache_per_cell)

    caches = {i: _cell_cache(c)
              for i, c in enumerate(cells) if i not in static_images}

    def _compose(fi):
        """Build video frame ``fi``: ``(canvas, holes)``.

        ``holes`` lists ``(cell position in cells, status, key)`` for every
        cell image that was not ``ok``. Nothing shared is written here: the
        caller counts the holes, so a frame is one unit of work whatever the
        grid holds (spans, static cells, any number of cells).
        """
        t = fi / max(total_frames_video, 1)
        canvas = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
        holes = []

        for i, c in enumerate(cells):
            row = c["row"]
            col = c["col"]
            w = cell_w * c["colspan"]
            h = cell_h * c["rowspan"]
            n = len(c["frames"])

            if i in static_images:
                cell_img = static_images[i]
            else:
                src_idx = min(int(t * n), n - 1)
                filepath = c["frames"][src_idx]
                fnum = frame_label(filepath, c["frame_numbers"], src_idx)
                cell_img, status = caches[i].get(src_idx)
                if status != "ok":
                    holes.append((i, status, fnum))

            y0, x0 = row * cell_h, col * cell_w
            canvas[y0:y0+h, x0:x0+w] = cell_img

        return canvas, holes

    print(f"Writing {total_frames_video} frames ({vid_w}x{vid_h}), "
          f"{animated_cells} animated cells, workers={workers}, "
          f"look-ahead={in_flight}, cache={cache_per_cell} per animated cell, "
          f"encoder={encoder}...")
    if writer_note:
        print(writer_note)

    def _emit(fi, frame):
        """Count frame ``fi``'s holes and write it; frames arrive in order."""
        canvas, holes = frame
        for i, status, key in holes:
            _tally(cells[i], status, key)

        writer.write(canvas)
        if frames_dir is not None:
            cv2.imwrite(os.path.join(frames_dir, f"{fi:06d}.png"), canvas)
        if (fi + 1) % max(1, fps_actual) == 0 or fi == total_frames_video - 1:
            print(f"  {fi+1}/{total_frames_video} "
                  f"({100*(fi+1)//total_frames_video}%)", end="\r")

    # A frame that raises stops the run: the frames before it have been
    # written; compose_in_order shuts its pool down first (queued frames
    # cancelled, running ones waited for), then the writer is closed here, so
    # the video holds those frames; then the error propagates.
    try:
        compose_in_order(_compose, total_frames_video, workers, in_flight, _emit)
    finally:
        writer.release()
    size_mb = os.path.getsize(output) / (1024 * 1024)
    print(f"\nDone: {output} ({size_mb:.1f} MB)")
    if frames_dir is not None:
        print(f"Frames: {frames_dir}/ ({total_frames_video} images)")

    # ── Holes ───────────────────────────────────────────────────────────
    # After the write, never instead of it: the counts are about honesty, not
    # about withholding output. An operator with a mostly-good video and a
    # named hole is better off than one with neither.
    tallies, notes = build_tallies()
    print_hole_summary(tallies, notes=notes)
    code = hole_exit_code(tallies, max_missing=args.max_missing)
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
