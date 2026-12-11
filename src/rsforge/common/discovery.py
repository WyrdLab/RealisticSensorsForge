"""Frame discovery and subfolder detection utilities."""
import os
from glob import glob
from pathlib import Path
from typing import Optional, Sequence, Union


def frame_number_from_stem(stem: str) -> Optional[int]:
    """Apply the canonical frame-file rule (Lane Doctrine §8.0, ADR 0001) to a stem.

    A frame file's stem MUST be purely numeric (``000042``), per the
    capture-input contract (§1: ``NNNNNN.<ext>``, 6-digit zero-padded).
    This is the SINGLE definition shared by ``discover_frames`` (capture
    input) and ``build_frame_index`` (lane output) so the
    two can never drift apart again.

    The predicate is ``isdecimal``, not ``isdigit``: the two disagree on
    characters like superscript two, where ``isdigit()`` is True but ``int()``
    raises ValueError -- so a file named ``²².png`` crashed every
    caller instead of being ignored as "not a frame". ``isdecimal`` is exactly
    the set ``int()`` converts (it stays True for the fullwidth digits, which
    ``int()`` accepts). Identical to the old behaviour for ASCII stems.

    Parameters
    ----------
    stem : str
        A file name without its extension.

    Returns
    -------
    int or None
        The frame number, or None when the stem is not a frame file's.
    """
    return int(stem) if stem.isdecimal() else None


def discover_frames(sensor_dir: Union[str, Path],
                    subfolder: str,
                    extensions: Sequence[str] = ("*",)) -> list[int]:
    """Find frame numbers by scanning a subfolder for numbered files.

    Looks for files whose stem is a frame number by
    :func:`frame_number_from_stem` (e.g. ``000042.exr``).

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The sensor's output directory.
    subfolder : str
        The subfolder to scan (e.g. ``"raw"``, ``"events"``).
    extensions : Sequence[str]
        File extensions to match, without the dot (e.g. ``("exr",)``), as
        glob patterns. Default ``("*",)``, any extension.

    Returns
    -------
    list[int]
        Sorted, de-duplicated frame numbers; empty when the subfolder does not
        exist.
    """
    d = os.path.join(str(sensor_dir), subfolder)
    if not os.path.isdir(d):
        return []

    files = []
    for ext in extensions:
        files.extend(glob(os.path.join(d, f"*.{ext}")))

    frames = []
    for f in files:
        n = frame_number_from_stem(Path(f).stem)
        if n is not None:
            frames.append(n)
    return sorted(set(frames))


def discover_frames_multi(sensor_dir: Union[str, Path],
                          subfolders: Sequence[str],
                          extensions: Sequence[str] = ("*",)) -> list[int]:
    """Try several subfolders; return the frames of the first that has any.

    Useful when a sensor may output to different subfolder names.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The sensor's output directory.
    subfolders : Sequence[str]
        Subfolders to try, in priority order.
    extensions : Sequence[str]
        File extensions to match, as in :func:`discover_frames`. Default
        ``("*",)``.

    Returns
    -------
    list[int]
        Sorted frame numbers from the first subfolder with any; empty when
        none has.
    """
    for sub in subfolders:
        frames = discover_frames(sensor_dir, sub, extensions)
        if frames:
            return frames
    return []


def filter_frame_range(frames: list[int],
                       start: Optional[int] = None,
                       end: Optional[int] = None,
                       max_count: int = 0) -> list[int]:
    """Filter a sorted frame list by range and count.

    Parameters
    ----------
    frames : list[int]
        Sorted frame numbers.
    start : Optional[int]
        Smallest frame number kept (inclusive). Default None, no lower bound.
    end : Optional[int]
        Largest frame number kept (inclusive). Default None, no upper bound.
    max_count : int
        Most frames returned, the first ones after the range cut. Default 0,
        no limit.

    Returns
    -------
    list[int]
        The kept frames, in input order. The same list object as ``frames``
        when neither ``start`` nor ``end`` is given and ``max_count`` is 0;
        otherwise a new list (a slice copy even when ``max_count`` exceeds the
        length).
    """
    result = frames
    if start is not None:
        result = [f for f in result if f >= start]
    if end is not None:
        result = [f for f in result if f <= end]
    if max_count > 0:
        result = result[:max_count]
    return result
