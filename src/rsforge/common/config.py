"""Sensor configuration and per-frame metadata loading."""
import contextlib
import json
import os
from pathlib import Path
from typing import Optional, Union

from rsforge.common.frame_drops import FrameDecodeError, read_with_retry

#: Active metadata cache, or None when caching is OFF -- which is the default and
#: the state every caller outside a :func:`metadata_cache` block sees. Installed
#: only by that context manager.
_METADATA_CACHE: Optional[dict] = None


@contextlib.contextmanager
def metadata_cache():
    """Memoize :func:`load_frame_metadata` by ``(sensor_dir, subfolder, frame)`` for this block.

    **Opt-in, and scoped.** The cache is OFF unless a caller wraps its work in
    this block, so every other consumer of ``load_frame_metadata`` -- the lanes,
    ``capture_reader`` elsewhere, the tests -- keeps byte-for-byte today's
    behaviour, re-reading the file on every call. The cache cannot be active
    outside such a block: it is installed on entry and cleared in a ``finally``,
    so an exception mid-run leaves no stale state behind.

    WHY. ``fuse-annotate``'s alignment guard reads each frame's metadata across
    four phases (join, prepare, guard, annotate), measured 2026-08-18 at **6
    opens per frame per (seg, target) pair against a floor of 2** -- 3.00x. The
    redundancy is CROSS-PHASE, so no local fold reaches it; two of the six sites
    reach metadata only through ``camera.py``'s ``pose_fn`` lambdas. Caching at
    this definition site intercepts all six with no contract change anywhere,
    because every binding site imported this same function object. On the 9p
    mount a file open measured 5.5 ms (vs 0.1 ms on ext4), so the open count --
    not the parsing -- is what the ~18 s fixed cost on a 447-frame capture was
    made of; the projected saving there is ~9.8 s.

    Nesting re-uses the outer cache rather than shadowing it, so an inner block
    cannot silently halve the outer one's hit rate.

    Yields
    ------
    dict
        The active cache, metadata path -> parsed dict (or None for an absent
        file). Callers need not touch it; it is yielded for inspection.
    """  # noqa: DOC405 -- the bare return only skips a nested block's setup
    global _METADATA_CACHE
    if _METADATA_CACHE is not None:      # already inside a block: reuse it
        yield _METADATA_CACHE
        return
    _METADATA_CACHE = {}
    try:
        yield _METADATA_CACHE
    finally:
        _METADATA_CACHE = None


def load_sensor_config(sensor_dir: Union[str, Path]) -> Optional[dict]:
    """Load ``sensor_config.json`` from a sensor output directory.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The sensor's output directory.

    Returns
    -------
    dict or None
        The parsed JSON; None when the file is absent, unreadable (OSError)
        or not valid UTF-8 JSON (no retry, unlike
        :func:`load_frame_metadata`).
    """
    path = os.path.join(str(sensor_dir), "sensor_config.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    # ValueError, not JSONDecodeError: bytes that fail the UTF-8 decode raise
    # UnicodeDecodeError, also a ValueError, and are just as unreadable.
    except (ValueError, OSError):
        return None


def _load_json(path: Path) -> Optional[dict]:
    """Parse ``path`` once; return None when it did not decode.

    The single-attempt loader :func:`read_with_retry` drives, so it must return
    None rather than raise -- None is how a loader says "evict the page and try
    again". Every decision about what a None MEANS is the caller's.
    """
    # ValueError, not JSONDecodeError: the file is opened in TEXT mode (the
    # locale encoding: no encoding= is passed), so the single-flipped-bit shape
    # this path exists for (the 2026-08-10 incident) can fail in the text decode -- a
    # UnicodeDecodeError, raised before the parser is reached.
    # Both are ValueError subclasses; catching only the narrow one let the real
    # corruption escape past the retry.
    try:
        with open(path) as f:
            return json.load(f)
    except (ValueError, OSError):
        return None


def load_frame_metadata(sensor_dir: Union[str, Path], frame: int,
                        metadata_subfolder: str = "metadata") -> Optional[dict]:
    """Load per-frame metadata JSON.

    Inside a :func:`metadata_cache` block the result is memoised by path.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The sensor's output directory.
    frame : int
        The frame number (the file is ``{frame:06d}.json``).
    metadata_subfolder : str
        The subfolder holding the metadata files. Default ``"metadata"``.

    Returns
    -------
    dict or None
        The parsed JSON, or None when the file does not exist.

    Raises
    ------
    FrameDecodeError
        If the file EXISTS but did not decode as JSON, even after one retry
        past the OS page cache. ABSENT != WRONG (doctrine §5).
    """
    path = os.path.join(str(sensor_dir), metadata_subfolder, f"{frame:06d}.json")

    # Cache lookup, when a caller opted in via metadata_cache(). The path IS the
    # resolved (sensor_dir, frame, subfolder) triple, so it is the key. The only
    # None that ever reaches the cache is ABSENT -- a frame with no metadata
    # file, which is legitimate and cheap to memoise; the fail-loud behaviour of
    # pose_matrix / frame_window is unchanged, they still raise off
    # that None. A file that is PRESENT and will not decode raises below and is
    # NEVER cached: a poisoned page is a property of one read, not of the file
    # (the 2026-08-10 incident), so memoising the failure would condemn the frame for the whole
    # run and the retry that exists to recover it would never run again.
    #
    # The dict is handed out as-is, NOT copied: every consumer reads it
    # (`meta.get(...)`) and none mutates it. That is a contract, not an
    # observation -- a consumer that starts mutating must copy first, or it will
    # corrupt every later reader in the same block.
    #
    # RETENTION: entries live for the whole block. A parsed metadata dict is
    # ~3 KB (fixture JSONs are ~690 bytes on disk), so a 27,900-frame capture
    # across 2 sensor dirs holds ~170 MB -- accepted 2026-08-18 as three orders
    # of magnitude under the batch-holding incident that forced dvs's summary to
    # stream (~195 GB). A very-large-capture session revisits this
    # with a cap or a per-frame restructuring.
    cache = _METADATA_CACHE
    if cache is not None and path in cache:
        return cache[path]

    if not os.path.exists(path):
        meta = None
    else:
        meta = read_with_retry(_load_json, path)
        if meta is None:
            raise FrameDecodeError(
                f"{path} exists but will not decode as JSON", path)

    if cache is not None:
        cache[path] = meta
    return meta
