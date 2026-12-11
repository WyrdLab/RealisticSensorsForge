"""Read TrackedActors' ``properties`` block and the declared context it carries.

Every TrackedActors frame RS writes since RS ADR-0047 carries ``properties``:
``properties.rs.context`` holds the values declared for the capture (a flat
map of string to string, ``{}`` when nothing is declared), and each Property
Tracker of the project writes ``properties.<tracker name>`` beside ``rs``.
Older captures carry no ``properties`` (no trackers) or ``properties`` with
trackers only, and no ``rs`` -- unless a tracker was named exactly ``rs``,
which RS allowed before ADR-0047: its object then sits at ``properties.rs``
without a ``context`` key, and reads as no context too.

THE READING RULE: each frame is read as written; NOTHING CARRIES FORWARD.
That is the opposite of ``actors[]``, which is delta-compressed (an omitted
actor record means unchanged, capture-input §6a). A frame without
``properties`` has an empty block, and a frame without ``properties.rs`` has
no context: neither borrows from the frame before it.

Each frame carries its ``capture_end_ns`` (RS ADR-0034), the instant every
sensor of the frame shares: that is the key to join on. Frame numbers order
the frames and judge gaps (a missing number ends a stretch), but they count
captures from whenever recording started, so they join nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, TextIO, Union

from rsforge.common.tracked_actors import (find_tracked_actors_dir,
                                           read_tracked_actors)

#: The entry RS reserves inside ``properties`` (RS ADR-0047 decision 2). Python
#: compares keys with case; RS refuses a tracker named ``rs`` in any case, so
#: the exact spelling is the only one a capture can carry.
RS_ENTRY = "rs"


@dataclass(frozen=True)
class FrameProperties:
    """One TrackedActors frame's ``properties`` block, as written.

    Attributes
    ----------
    frame : int
        The frame number (the file's stem).
    capture_end_ns : int
        The frame's render instant, the join key (RS ADR-0034).
    properties : dict
        The ``properties`` block exactly as the frame wrote it; ``{}`` when
        the frame has none.
    """

    frame: int
    capture_end_ns: int
    properties: dict

    @property
    def context(self) -> Optional[dict[str, str]]:
        """The frame's declared context, ``properties.rs.context``.

        Returns
        -------
        dict[str, str] or None
            The declared values; ``{}`` when the frame declares nothing, None
            when the frame has no ``properties.rs``, or an ``rs`` object
            without a ``context`` key (a capture from before RS ADR-0047, the
            second from a tracker named ``rs``: no context, not an error).

        Raises
        ------
        ValueError
            If ``rs`` is present but is not an object, its ``context`` is
            present but is not an object, or a context value is not a string:
            neither RS nor a tracker writes those, so the frame is corrupt and
            no reading of it is guessed.
        """
        if RS_ENTRY not in self.properties:
            return None
        rs = self.properties[RS_ENTRY]
        if not isinstance(rs, dict):
            raise ValueError(
                f"TrackedActors frame {self.frame}: properties.rs is not an "
                f"object ({type(rs).__name__})")
        if "context" not in rs:
            return None     # an old capture's tracker named rs (capture-input §6c)
        ctx = rs["context"]
        if not isinstance(ctx, dict):
            raise ValueError(
                f"TrackedActors frame {self.frame}: properties.rs.context is "
                f"not an object ({type(ctx).__name__}; RS ADR-0047 writes a "
                "flat map of string to string)")
        bad = {k: v for k, v in ctx.items() if not isinstance(v, str)}
        if bad:
            raise ValueError(
                f"TrackedActors frame {self.frame}: context values must be "
                f"strings (RS ADR-0047 decision 4), got {bad!r}")
        return ctx


@dataclass(frozen=True)
class ContextStretch:
    """A run of consecutive frames in which one context key holds one value.

    Attributes
    ----------
    key : str
        The context key.
    value : str
        The value it holds over the whole stretch.
    first_frame : int
        The stretch's first frame number.
    last_frame : int
        The stretch's last frame number (inclusive).
    first_capture_end_ns : int
        ``capture_end_ns`` of the first frame.
    last_capture_end_ns : int
        ``capture_end_ns`` of the last frame.
    """

    key: str
    value: str
    first_frame: int
    last_frame: int
    first_capture_end_ns: int
    last_capture_end_ns: int


def read_properties(session_dir: Union[str, Path], *,
                    progress: Optional[TextIO] = None) -> list[FrameProperties]:
    """Read every TrackedActors frame's ``properties`` block, in frame order.

    Each frame's block is its own (the reading rule above): a frame without
    ``properties`` gives ``{}``. Every frame is checked as it is read, so a
    frame whose ``properties.rs`` is malformed raises here, naming it.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session; searched by
        :func:`~rsforge.common.tracked_actors.find_tracked_actors_dir`.
    progress : Optional[TextIO]
        Where a ``loading TrackedActors: i/N`` progress line is printed; None
        (the default) prints none.

    Returns
    -------
    list[FrameProperties]
        One entry per TrackedActors file, ascending by frame number; empty
        when the session has no TrackedActors directory or it holds no
        numeric-stem JSON file.

    Raises
    ------
    ValueError
        If a record carries no capture time, is not JSON, its ``properties``
        is not an object, or its ``properties.rs`` is malformed
        (:attr:`FrameProperties.context`).
    """  # noqa: DOC502 -- raised by _parse, read_tracked_actors and .context
    ta_dir = find_tracked_actors_dir(session_dir)
    if ta_dir is None:
        return []

    def _parse(record, end_ns):
        props = record.get("properties", {})
        if not isinstance(props, dict):
            # read_tracked_actors names the file (the record's "frame" may be absent).
            raise ValueError(
                f"properties is not an object ({type(props).__name__})")
        return end_ns, props

    frames = read_tracked_actors(ta_dir, _parse, progress=progress)
    out = [FrameProperties(n, end_ns, props)
           for n, (end_ns, props) in frames.items()]
    for fp in out:
        _ = fp.context      # checks the frame now, naming it if corrupt
    return out


def context_stretches(frames: Sequence[FrameProperties]) -> list[ContextStretch]:
    """Split declared context into stretches: one key, one value, consecutive frames.

    A stretch ends where its key's value changes, where the key is absent,
    and at a missing frame number: an export can be skipped, so a gap in frame
    numbers ends the stretch rather than bridging it (nothing is known about a
    frame that was not written). A frame with no context (an old capture)
    holds no key, so a capture with no ``properties.rs`` anywhere gives no
    stretches.

    Parameters
    ----------
    frames : Sequence[FrameProperties]
        The frames, ascending by frame number (:func:`read_properties`).

    Returns
    -------
    list[ContextStretch]
        Every stretch, ordered by first frame, then key; empty when no frame
        declares anything.

    Raises
    ------
    ValueError
        If the frame numbers are not strictly ascending, or a frame's
        ``properties.rs`` is malformed.
    """
    done: list[ContextStretch] = []
    # key -> (value, first FrameProperties, last FrameProperties)
    open_: dict[str, tuple[str, FrameProperties, FrameProperties]] = {}
    prev: Optional[FrameProperties] = None

    def _close(key: str) -> None:
        value, first, last = open_.pop(key)
        done.append(ContextStretch(key, value, first.frame, last.frame,
                                   first.capture_end_ns, last.capture_end_ns))

    for fp in frames:
        if prev is not None and fp.frame <= prev.frame:
            raise ValueError(
                f"TrackedActors frames out of order: {fp.frame} after "
                f"{prev.frame}")
        ctx = fp.context or {}
        gap = prev is not None and fp.frame != prev.frame + 1
        for key in list(open_):
            if gap or ctx.get(key) != open_[key][0]:
                _close(key)
        for key, value in ctx.items():
            if key in open_:
                open_[key] = (value, open_[key][1], fp)
            else:
                open_[key] = (value, fp, fp)
        prev = fp
    for key in list(open_):
        _close(key)
    done.sort(key=lambda s: (s.first_frame, s.key))
    return done
