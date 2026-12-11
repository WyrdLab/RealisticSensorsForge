"""Data loading, frame discovery, and processed data resolution."""
import argparse
import glob
import json
import numpy as np
import os
import types
import warnings
from pathlib import Path

from rsforge.common import (  # noqa: F401 (re-export for callers)
    load_sensor_config, load_frame_metadata,
)
from rsforge.common.discovery import discover_frames_multi, filter_frame_range
from rsforge.common.frame_drops import DropLedger, FrameDecodeError, STAGE_READ


# ============================================================================
# Constants
# ============================================================================

CSV_COLUMNS = [
    'x', 'y', 'z', 'nx', 'ny', 'nz', 'intensity', 'incidence_angle',
    'class_id', 'instance_id', 'channel_id', 'r', 'g', 'b', 'a'
]

OUTPUT_DIR = 'analysis'   # default output root when -o not specified
PROCESSED_SUBDIR = 'processed'
PROCESSING_MANIFEST = 'processing.json'


# ============================================================================
# File Loaders
# ============================================================================

def load_bin(filepath: str):
    """Read a KITTI ``.bin`` point cloud.

    Parameters
    ----------
    filepath : str
        The ``.bin`` file.

    Returns
    -------
    np.ndarray
        (N, 4) float32: x, y, z, intensity. A file whose size is not a multiple
        of 16 bytes raises ValueError from the reshape, not FrameDecodeError
        (the FIXME below).
    """
    # FIXME: a truncated .bin (size not a multiple of 16 bytes) raises a bare
    # ValueError from reshape, not FrameDecodeError, so run_analyze's
    # FrameDecodeError guard does not catch it and the whole step aborts.
    return np.fromfile(filepath, dtype=np.float32).reshape(-1, 4)


def load_labels(filepath: str):
    """Read a SemanticKITTI ``.label`` file.

    Parameters
    ----------
    filepath : str
        The ``.label`` file.

    Returns
    -------
    np.ndarray
        (N,) uint32, one per point: the lower 16 bits are the semantic (class)
        id, the upper 16 the instance id.
    """
    return np.fromfile(filepath, dtype=np.uint32)


def load_csv(filepath: str | Path):
    """Read a LiDAR CSV point cloud as columns.

    Raises :class:`FrameDecodeError` when the file is PRESENT but is not a
    readable point cloud: unparseable bytes, an empty file, or a header with no
    data rows. ABSENT != WRONG -- discovery never offers a file that is not
    there, so everything that reaches here is meant to be readable.

    The header-only case raises for the same reason the unparseable one does. It
    used to come back as a legal zero-point frame: the lane wrote an empty .npz,
    reported "0 points", and exited 0. A silently short output stream that is
    indistinguishable from a complete one is precisely the 2026-08-10 shape
    ``common.frame_drops`` exists to close.

    RESIDUAL, named and NOT closed here: a CSV truncated MID-ROW still parses and
    simply yields fewer points. CSV carries no row count and no checksum, so
    nothing on this side can tell a short file from a short frame. Closing it
    would take a length or a digest written by the capture (a parked idea, C++ side).

    With pandas the column names come from the file's header; without it they
    are :data:`CSV_COLUMNS`, by position.

    Parameters
    ----------
    filepath : str | Path
        The CSV file: a header line, then one row per point.

    Returns
    -------
    dict
        ``{column name: np.ndarray}``, one value per point.

    Raises
    ------
    FrameDecodeError
        If the file is present but does not parse, or is empty or holds no
        point rows (with or without pandas).
    """
    try:
        import pandas as pd
    except ImportError:
        pd = None

    if pd is not None:
        try:
            df = pd.read_csv(filepath)
        except (pd.errors.ParserError, pd.errors.EmptyDataError,
                UnicodeDecodeError, ValueError) as e:
            raise FrameDecodeError(
                f"{filepath} exists but will not parse as CSV: {e}", filepath) from e
        data = {col: df[col].values for col in df.columns}
    else:
        try:
            with warnings.catch_warnings():
                # NOTE: loadtxt only warns on an empty or header-only file; the
                # zero-row check below turns that into the FrameDecodeError the
                # pandas path gives.
                warnings.filterwarnings(
                    'ignore', message='loadtxt: input contained no data')
                rows = np.loadtxt(filepath, delimiter=',', skiprows=1, ndmin=2)
        except (ValueError, UnicodeDecodeError) as e:
            raise FrameDecodeError(
                f"{filepath} exists but will not parse as CSV: {e}", filepath) from e
        if rows.shape[0] == 0:
            raise FrameDecodeError(
                f"{filepath} exists but holds no point rows", filepath)
        data = {col: rows[:, i] for i, col in enumerate(CSV_COLUMNS)}

    if not data or len(next(iter(data.values()))) == 0:
        raise FrameDecodeError(
            f"{filepath} exists but holds no point rows", filepath)
    return data


def load_csv_structured(filepath: str):
    """Read a LiDAR CSV as a NumPy structured array (for cross-validation).

    A file whose bytes or rows will not parse (a ValueError or
    UnicodeDecodeError from genfromtxt) raises :class:`FrameDecodeError`, as
    in :func:`load_csv`, for the same reason: this is the reader ``load_frame``
    uses, so a file that is present and undecodable must surface as a FRAME
    fault its caller can record, not as a raw codec error escaping from three
    frames down. Unlike :func:`load_csv` it does not reject a header-only file,
    a one-row file comes back 0-d, and a 0-byte file raises a bare IndexError
    (the FIXME below).

    Parameters
    ----------
    filepath : str
        The CSV file.

    Returns
    -------
    np.ndarray
        Structured, one field per header column; shape (N,), but () for a
        one-row file and (0,) for a header-only one.

    Raises
    ------
    FrameDecodeError
        If genfromtxt raises ValueError or UnicodeDecodeError (e.g. undecodable
        bytes); a 0-byte file raises IndexError instead.
    """
    # FIXME: np.genfromtxt returns a 0-d array for a one-row file, and
    # analyze.verify_bin_vs_csv and print_unit_stats call len() on it
    # (TypeError); a header-only file returns shape (0,) and no FrameDecodeError;
    # a 0-byte file raises a bare IndexError from genfromtxt(names=True), which
    # run_analyze's FrameDecodeError guard does not catch, so the step aborts.
    try:
        return np.genfromtxt(filepath, delimiter=',', names=True)
    except (ValueError, UnicodeDecodeError) as e:
        raise FrameDecodeError(
            f"{filepath} exists but will not parse as CSV: {e}", filepath) from e


def load_npz(filepath: str):
    """Read a processed ``.npz`` frame.

    Parameters
    ----------
    filepath : str
        The ``.npz`` file.

    Returns
    -------
    dict
        ``{array name: np.ndarray}``, every array read into memory.
    """
    with np.load(filepath) as f:
        return dict(f)


# ============================================================================
# Frame Discovery
# ============================================================================

def discover_frames(base_path: str):
    """List the frame numbers under ``raw/``.

    Parameters
    ----------
    base_path : str
        The LiDAR sensor folder.

    Returns
    -------
    list[int]
        Sorted, de-duplicated frame numbers of the files in ``raw/``, any
        extension (``.bin`` and ``.csv`` alike); empty when it is absent.
    """
    return discover_frames_multi(base_path, ['raw'])


def discover_csv_frames(base_path: str):
    """List the CSV frames in ``raw/``.

    Parameters
    ----------
    base_path : str
        The LiDAR sensor folder.

    Returns
    -------
    list[tuple[int, str]]
        ``(frame number, path)`` for each ``raw/*.csv`` whose stem is an
        integer, in path order; empty when ``raw/`` is absent.
    """
    csv_dir = os.path.join(base_path, 'raw')
    if not os.path.isdir(csv_dir):
        return []
    frames = []
    for f in sorted(glob.glob(os.path.join(csv_dir, '*.csv'))):
        try:
            frames.append((int(Path(f).stem), f))
        except ValueError:
            pass
    return frames


def scope_frames(frames: list[tuple[int, str]],
                 args: argparse.Namespace | types.SimpleNamespace):
    """Narrow a discovered ``(frame, path)`` list to this invocation's range.

    ONE spelling of ``--start-frame/--end-frame/--max-frames`` for the whole
    lane. It has to be one, because the lane's steps must agree on WHICH source
    frames a run is responsible for: until 2026-08-25 the process step filtered
    and the analyze step's sweep grouping did not, so a run scoped away from a
    corrupt frame still read it, recorded a drop, and exited non-zero on a run
    that was complete. A drop report about a frame the run never asked for is a
    false alarm, and a false alarm is worse than no alarm.

    Parameters
    ----------
    frames : list[tuple[int, str]]
        ``(frame number, path)`` pairs, as :func:`discover_csv_frames` gives.
    args : argparse.Namespace | types.SimpleNamespace
        The step's arguments. ``start_frame`` and ``end_frame`` (inclusive)
        and ``max_frames`` (the first N after the range cut) are read when
        present; an absent or None one does not narrow.

    Returns
    -------
    list[tuple[int, str]]
        The kept pairs, in input order.
    """
    keep = set(filter_frame_range(
        sorted(fn for fn, _ in frames),
        getattr(args, 'start_frame', None), getattr(args, 'end_frame', None),
        getattr(args, 'max_frames', None) or 0))
    return [(fn, fp) for fn, fp in frames if fn in keep]


def scoped_csv_frames(base_path: str, args: argparse.Namespace | types.SimpleNamespace):
    """List the SOURCE frames this invocation is responsible for.

    Discover, then scope.

    The lane's unit of accounting. Sweeps and processed .npz files are DERIVED --
    a 4-frame capture is 2 sweeps -- so they can never be the denominator of a
    drop report or the domain of a manifest join.

    Parameters
    ----------
    base_path : str
        The LiDAR sensor folder.
    args : argparse.Namespace | types.SimpleNamespace
        The step's arguments, as in :func:`scope_frames`.

    Returns
    -------
    list[tuple[int, str]]
        ``(frame number, CSV path)`` pairs of ``raw/``, scoped.
    """
    return scope_frames(discover_csv_frames(base_path), args)


def discover_processed_frames(output_dir: str):
    """List the processed ``.npz`` files.

    Parameters
    ----------
    output_dir : str
        The analysis output root (``processed/`` is under it).

    Returns
    -------
    list[tuple[int, str]]
        ``(id, path)`` per ``processed/*.npz``, in path order: the frame
        number of ``NNNNNN.npz`` or the sweep id of ``sweep_NNNNNN.npz``; a
        stem that is neither is skipped. Empty when ``processed/`` is absent.
    """
    proc_dir = os.path.join(output_dir, PROCESSED_SUBDIR)
    if not os.path.isdir(proc_dir):
        return []
    frames = []
    for f in sorted(glob.glob(os.path.join(proc_dir, '*.npz'))):
        stem = Path(f).stem
        # Handle both "000042" (frame) and "sweep_000003" (sweep)
        name = stem.replace('sweep_', '')
        try:
            frames.append((int(name), f))
        except ValueError:
            pass
    return frames


# ============================================================================
# Data Source Resolution
# ============================================================================

def resolve_data_source(base_path: str, output_dir: str | None = None,
                        prefer_raw: bool = False):
    """Decide whether a step reads raw or processed data.

    Processed data is chosen whenever the process step's manifest exists; the
    ``.npz`` files themselves are not checked.

    Parameters
    ----------
    base_path : str
        The LiDAR sensor folder.
    output_dir : str | None
        The analysis output root. Default None, ``<base_path>/analysis``.
    prefer_raw : bool
        Read raw even when processed data exists. Default False.

    Returns
    -------
    tuple
        ``("processed", manifest dict)`` when
        ``<output_dir>/processed/processing.json`` exists and ``prefer_raw`` is
        false; otherwise ``("raw", None)``.
    """
    if prefer_raw:
        return 'raw', None

    if output_dir is None:
        output_dir = os.path.join(base_path, OUTPUT_DIR)

    manifest_path = os.path.join(output_dir, PROCESSED_SUBDIR, PROCESSING_MANIFEST)
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            info = json.load(f)
        return 'processed', info

    return 'raw', None


# ============================================================================
# Frame Loading (unified)
# ============================================================================

def load_frame(base_path: str, frame_num: int):
    """Load what exists of one raw frame: bin, labels, CSV, metadata.

    RAISES :class:`FrameDecodeError` when the frame's metadata file exists and
    will not decode. It is not caught here on purpose: this is the lane's shared
    raw loader and the right answer differs per caller. A caller holding a
    :class:`~rsforge.common.frame_drops.DropLedger` records the frame at
    ``STAGE_READ`` and carries on without it (``analyze.run_analyze``,
    ``analyze.plot_summary``); a caller naming ONE frame lets it raise, because a
    named target is a contract; the interactive viewer lets it raise because
    there is nobody to report to but the person looking at it. A CSV whose
    bytes will not decode raises the same way, but a 0-byte CSV (IndexError)
    or a ``.bin`` whose size is not a multiple of 16 bytes (ValueError) raises
    a bare error those callers do not catch (the FIXMEs at :func:`load_bin` and
    :func:`load_csv_structured`).

    Parameters
    ----------
    base_path : str
        The LiDAR sensor folder.
    frame_num : int
        The frame number.

    Returns
    -------
    dict
        Always ``frame``; then, each only when its file exists, ``points``
        ((N, 4) float32 from ``raw/NNNNNN.bin``), ``labels`` ((N,) uint32 from
        ``raw_labeled/NNNNNN.label``), ``csv`` (structured, from
        ``raw/NNNNNN.csv``) and ``metadata`` (``metadata/NNNNNN.json``).

    Raises
    ------
    FrameDecodeError
        If the metadata, or the CSV's bytes, are present and do not decode.
    """  # noqa: DOC502 -- both propagate from the readers
    fname = f"{frame_num:06d}"
    result = {'frame': frame_num}

    p = os.path.join(base_path, 'raw', f'{fname}.bin')
    if os.path.exists(p):
        result['points'] = load_bin(p)

    p = os.path.join(base_path, 'raw_labeled', f'{fname}.label')
    if os.path.exists(p):
        result['labels'] = load_labels(p)

    p = os.path.join(base_path, 'raw', f'{fname}.csv')
    if os.path.exists(p):
        result['csv'] = load_csv_structured(p)

    meta = load_frame_metadata(base_path, frame_num)
    if meta is not None:
        result['metadata'] = meta

    return result


def load_processed_frame(npz_path: str):
    """Load a processed ``.npz`` in the shape :func:`load_frame` gives.

    Parameters
    ----------
    npz_path : str
        The ``.npz`` file (``NNNNNN.npz`` or ``sweep_NNNNNN.npz``).

    Returns
    -------
    dict
        ``frame`` (the stem's number: a frame number or a sweep id),
        ``points`` ((N, 4) float32: x, y, z and ``intensity``, zeros when the
        file has none), ``labels`` ((N,) uint32 from ``class_id``) when present
        and ``colors`` ((N, 3) uint8 from ``r``, ``g``, ``b``) when ``r`` is.
        No ``metadata``.
    """
    data = load_npz(npz_path)
    result = {'frame': int(Path(npz_path).stem.replace('sweep_', ''))}

    # Pack into (N,4) for compatibility with viewer
    xyz = np.column_stack([data['x'], data['y'], data['z']])
    intensity = data.get('intensity', np.zeros(len(data['x']), dtype=np.float32))
    result['points'] = np.column_stack([xyz, intensity]).astype(np.float32)

    # Labels from class_id
    if 'class_id' in data:
        result['labels'] = data['class_id'].astype(np.uint32)

    # RGB colors (from colorization)
    if 'r' in data:
        result['colors'] = np.column_stack([
            data['r'], data['g'], data['b']
        ]).astype(np.uint8)

    return result


# ============================================================================
# Sweep Grouping
# ============================================================================

def group_frames_by_sweep(base_path: str, frames: list[tuple[int, str]], *,
                          dropped: DropLedger):
    """Group ``(frame, path)`` pairs by the sweep id in their metadata.

    ``dropped`` is REQUIRED and keyword-only, exactly as in
    ``common.manifest.build_frame_rows``: this reads every SOURCE frame's
    metadata, and until 2026-08-25 it did so with no guard at all, so one
    undecodable JSON tracebacked out of both the process step and the analyze
    step's manifest join. A caller with no ledger has to make one; there is no
    silent path.

    A frame whose metadata is PRESENT and will not decode is recorded at
    ``STAGE_READ`` and is EXCLUDED from every sweep -- a frame whose sweep_id
    cannot be read cannot be placed, and bucketing it into sweep 0 (what the
    unguarded ``if meta:`` did for every falsey meta) merges its points into a
    sweep it does not belong to. ABSENT metadata is still sweep 0: ABSENT !=
    WRONG, and that is the behaviour every existing capture relies on.

    Parameters
    ----------
    base_path : str
        The LiDAR sensor folder.
    frames : list[tuple[int, str]]
        ``(frame number, path)`` pairs.
    dropped : DropLedger
        Where an undecodable metadata file is recorded (``record_unique``).

    Returns
    -------
    dict
        ``{sweep id: [(frame, path), ...]}``, input order within each sweep;
        the id is the metadata's ``lidar.sweep_id``, 0 when the metadata or
        that key is absent.
    """
    sweeps = {}
    for fn, fp in frames:
        try:
            meta = load_frame_metadata(base_path, fn)
        except FrameDecodeError as err:
            dropped.record_unique(fn, err.path, STAGE_READ)
            continue
        sweep_id = 0
        if meta:
            sweep_id = meta.get('lidar', {}).get('sweep_id', 0)
        sweeps.setdefault(sweep_id, []).append((fn, fp))
    return sweeps
