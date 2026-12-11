"""Windowing utilities for continuous event streams.

Splits continuous DVS event streams into discrete analysis windows.
Supports both fixed-time and fixed-count windowing strategies.

Literature references:
- Most ML pipelines use fixed-time windows matching target frame rate
- Some papers (e.g., EST, MatrixLSTM) use fixed-count for balanced batches
- Windows are typically treated independently (no cross-window state)
"""

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Iterator
import numpy as np

from rsforge.dvs.core.events import EventBatch


class WindowMode(Enum):
    """Windowing strategy for continuous event streams.

    Attributes
    ----------
    FIXED_TIME
        Windows of one duration (value ``"time"``).
    FIXED_COUNT
        Windows of one event count (value ``"count"``).
    """

    FIXED_TIME = "time"    # Fixed duration windows (e.g., 33.3ms for 30fps)
    FIXED_COUNT = "count"  # Fixed event count per window


@dataclass
class WindowConfig:
    """How to cut an event stream into windows.

    Attributes
    ----------
    mode : WindowMode
        Fixed time or fixed count. Default ``WindowMode.FIXED_TIME``.
    window_time_us : float
        Window duration in microseconds (time mode). Default 33333.0, about
        30 fps.
    window_count : int
        Events per window (count mode). Default 10000.
    overlap_fraction : float
        Share of a window the next one overlaps: the step is
        ``window * (1 - overlap_fraction)``, and a step that comes out <= 0
        becomes a whole window. Default 0.0.
    min_events : int
        Windows with fewer events are skipped (their index is still used up).
        Default 1.
    """

    mode: WindowMode = WindowMode.FIXED_TIME
    window_time_us: float = 33333.0  # 33.3ms default (~30fps)
    window_count: int = 10000        # 10k events default
    overlap_fraction: float = 0.0    # 0 = no overlap, 0.5 = 50% overlap
    min_events: int = 1              # Skip windows with fewer events
    
    @classmethod
    def from_fps(cls, fps: float) -> 'WindowConfig':
        """Make a time-mode config whose window is one frame at ``fps``.

        Parameters
        ----------
        fps : float
            Frames per second.

        Returns
        -------
        WindowConfig
            ``window_time_us = 1e6 / fps``; other fields default.
        """
        return cls(
            mode=WindowMode.FIXED_TIME,
            window_time_us=1_000_000.0 / fps,
        )
    
    @classmethod
    def from_time_ms(cls, ms: float) -> 'WindowConfig':
        """Make a time-mode config from a window duration.

        Parameters
        ----------
        ms : float
            Window duration, milliseconds.

        Returns
        -------
        WindowConfig
            ``window_time_us = ms * 1000``; other fields default.
        """
        return cls(
            mode=WindowMode.FIXED_TIME,
            window_time_us=ms * 1000.0,
        )
    
    @classmethod
    def from_count(cls, count: int) -> 'WindowConfig':
        """Make a count-mode config.

        Parameters
        ----------
        count : int
            Events per window.

        Returns
        -------
        WindowConfig
            ``window_count = count``; other fields default.
        """
        return cls(
            mode=WindowMode.FIXED_COUNT,
            window_count=count,
        )


def split_into_windows(
    events: EventBatch,
    config: WindowConfig,
) -> List[EventBatch]:
    """Split a loaded event stream into windows.

    Time mode: window ``i`` holds the events in ``[t_min + i * step,
    t_min + i * step + window)``, for every start before the last timestamp
    (the events are stably sorted first if they are not in time order).
    Count mode: window ``i`` holds events ``[i * step, i * step + count)`` in
    array order, the last one possibly short. Either way a window under
    ``min_events`` is skipped, and each window's ``frame_number`` is its
    index ``i``, counting skipped ones; its size is the input's, its capture
    window 0.

    NOTE: in time mode windows start only before the last timestamp, so an
    input whose events all share one timestamp gives NO window (`dvs window`
    then writes none and exits 0), and without overlap the events at the
    last timestamp are in no window when it falls exactly on a window
    boundary (see the FIXME in ``_split_by_time``).

    Parameters
    ----------
    events : EventBatch
        The whole stream.
    config : WindowConfig
        How to window it.

    Returns
    -------
    List[EventBatch]
        The kept windows, in order; empty for an empty input.
    """
    if events.num_events == 0:
        return []
    
    if config.mode == WindowMode.FIXED_TIME:
        return _split_by_time(events, config)
    else:
        return _split_by_count(events, config)


def _split_by_time(events: EventBatch, config: WindowConfig) -> List[EventBatch]:
    """Split events into fixed-duration time windows.

    Uses np.searchsorted on the (assumed-sorted) timestamp array so each
    window is an O(log N) slice lookup instead of an O(N) boolean mask. For
    recordings that yield hundreds of thousands of windows this is the
    difference between seconds and hours.
    """
    windows: List[EventBatch] = []

    t = events.t
    if t.size == 0:
        return windows

    # Ensure timestamps are monotonically non-decreasing; searchsorted demands
    # that. Callers normally pre-sort, but we defend cheaply here.
    if not np.all(np.diff(t) >= 0):
        order = np.argsort(t, kind='stable')
        t = t[order]
        x_all = events.x[order]
        y_all = events.y[order]
        p_all = events.p[order]
    else:
        x_all, y_all, p_all = events.x, events.y, events.p

    t_min = int(t[0])
    t_max = int(t[-1])

    window_ns = int(config.window_time_us * 1000)
    step_ns = int(window_ns * (1.0 - config.overlap_fraction))
    if step_ns <= 0:
        step_ns = window_ns

    # Precompute window boundaries.
    # FIXME: starts stop BEFORE t_max. With no overlap (window == step) and
    # t_max - t_min a multiple of step_ns, no window reaches the events AT
    # t_max and they are dropped from every window (t = 0, 10, 20 ms with
    # 10 ms windows: 3 events in, 2 out); with overlap > 0 the last window
    # reaches past t_max and keeps them. An input of one timestamp gives no
    # window at all. stream_windows reproduces it on purpose, and the quirk
    # itself is pinned by
    # tests/test_windowing.py::test_stream_windows_reproduces_the_t_max_boundary_drop,
    # which must change with the fix; iterate_windows has the same
    # `start < t_max` loop.
    starts = np.arange(t_min, t_max, step_ns, dtype=np.int64)
    if starts.size == 0:
        return windows
    ends = starts + window_ns

    # For non-overlapping windows, all starts/ends can be resolved with two
    # searchsorted calls. For overlapping windows this is still O(W log N)
    # which is negligible.
    start_idx = np.searchsorted(t, starts, side='left')
    end_idx = np.searchsorted(t, ends, side='left')

    min_events = int(config.min_events)
    for i in range(starts.size):
        a, b = int(start_idx[i]), int(end_idx[i])
        if (b - a) < min_events:
            continue
        windows.append(EventBatch(
            x=x_all[a:b].copy(),
            y=y_all[a:b].copy(),
            t=t[a:b].copy(),
            p=p_all[a:b].copy(),
            width=events.width,
            height=events.height,
            frame_number=i,
        ))
    return windows


def _split_by_count(events: EventBatch, config: WindowConfig) -> List[EventBatch]:
    """Split events into fixed-count windows."""
    windows = []
    
    n_events = events.num_events
    window_size = config.window_count
    step_size = int(window_size * (1.0 - config.overlap_fraction))
    
    if step_size <= 0:
        step_size = window_size
    
    start_idx = 0
    frame_num = 0
    
    while start_idx < n_events:
        end_idx = min(start_idx + window_size, n_events)
        
        if (end_idx - start_idx) >= config.min_events:
            window = EventBatch(
                x=events.x[start_idx:end_idx].copy(),
                y=events.y[start_idx:end_idx].copy(),
                t=events.t[start_idx:end_idx].copy(),
                p=events.p[start_idx:end_idx].copy(),
                width=events.width,
                height=events.height,
                frame_number=frame_num,
            )
            windows.append(window)
        
        start_idx += step_size
        frame_num += 1
    
    return windows


def iterate_windows(
    events: EventBatch,
    config: WindowConfig,
) -> Iterator[EventBatch]:
    """Yield the windows :func:`split_into_windows` would return, one at a time.

    Only one window is held at a time, but the input stream is still loaded
    whole. The windows are the same, except that time mode does not sort:
    each window takes its events by mask, in input order.

    Parameters
    ----------
    events : EventBatch
        The whole stream.
    config : WindowConfig
        How to window it.

    Yields
    ------
    EventBatch
        Each kept window, in order.
    """
    if events.num_events == 0:
        return
    
    if config.mode == WindowMode.FIXED_TIME:
        yield from _iterate_by_time(events, config)
    else:
        yield from _iterate_by_count(events, config)


def _iterate_by_time(events: EventBatch, config: WindowConfig) -> Iterator[EventBatch]:
    """Yield fixed-duration time windows."""
    t = events.t
    t_min = t.min()
    t_max = t.max()
    
    window_ns = int(config.window_time_us * 1000)
    step_ns = int(window_ns * (1.0 - config.overlap_fraction))
    if step_ns <= 0:
        step_ns = window_ns
    
    window_start = t_min
    frame_num = 0
    
    while window_start < t_max:
        window_end = window_start + window_ns
        mask = (t >= window_start) & (t < window_end)
        count = np.sum(mask)
        
        if count >= config.min_events:
            yield EventBatch(
                x=events.x[mask].copy(),
                y=events.y[mask].copy(),
                t=events.t[mask].copy(),
                p=events.p[mask].copy(),
                width=events.width,
                height=events.height,
                frame_number=frame_num,
            )
        
        window_start += step_ns
        frame_num += 1


def _iterate_by_count(events: EventBatch, config: WindowConfig) -> Iterator[EventBatch]:
    """Yield fixed-count windows."""
    n_events = events.num_events
    window_size = config.window_count
    step_size = int(window_size * (1.0 - config.overlap_fraction))
    if step_size <= 0:
        step_size = window_size
    
    start_idx = 0
    frame_num = 0
    
    while start_idx < n_events:
        end_idx = min(start_idx + window_size, n_events)
        
        if (end_idx - start_idx) >= config.min_events:
            yield EventBatch(
                x=events.x[start_idx:end_idx].copy(),
                y=events.y[start_idx:end_idx].copy(),
                t=events.t[start_idx:end_idx].copy(),
                p=events.p[start_idx:end_idx].copy(),
                width=events.width,
                height=events.height,
                frame_number=frame_num,
            )
        
        start_idx += step_size
        frame_num += 1


def estimate_window_count(events: EventBatch, config: WindowConfig) -> int:
    """Estimate how many windows a split would make, without splitting.

    Time mode: ``ceil(duration / step)``; count mode: ``ceil(events / step)``.
    Skipped windows are counted, and the answer is at least 1 for a
    non-empty input even when the split makes none.

    Parameters
    ----------
    events : EventBatch
        The whole stream.
    config : WindowConfig
        How it would be windowed.

    Returns
    -------
    int
        The estimate; 0 for an empty input.
    """
    if events.num_events == 0:
        return 0
    
    if config.mode == WindowMode.FIXED_TIME:
        duration_ns = events.t.max() - events.t.min()
        window_ns = config.window_time_us * 1000
        step_ns = window_ns * (1.0 - config.overlap_fraction)
        if step_ns <= 0:
            step_ns = window_ns
        return max(1, int(np.ceil(duration_ns / step_ns)))
    else:
        step_size = int(config.window_count * (1.0 - config.overlap_fraction))
        if step_size <= 0:
            step_size = config.window_count
        return max(1, int(np.ceil(events.num_events / step_size)))


def detect_continuous_data(events: EventBatch, threshold_ms: float = 100.0) -> bool:
    """Guess whether events span many frames rather than one.

    A single frame typically spans under 50 ms, so a span of events longer
    than ``threshold_ms`` is taken as continuous.

    Parameters
    ----------
    events : EventBatch
        The events.
    threshold_ms : float
        The span, ms, above which the data counts as continuous. Default
        100.0.

    Returns
    -------
    bool
        Whether last minus first timestamp exceeds ``threshold_ms``; False
        for no events.
    """
    if events.num_events == 0:
        return False
    
    duration_ns = events.t.max() - events.t.min()
    duration_ms = duration_ns / 1e6
    
    return duration_ms > threshold_ms


# ===========================================================================
# Streaming windowing
# ===========================================================================
#
# split_into_windows() and iterate_windows() both take a fully-loaded
# EventBatch: the caller must already hold the entire recording in memory (13
# bytes/event, plus an int64 index and reindexed copies if it was sorted).
# That is unbounded in the length of the recording, which is the one thing a
# continuous stream has no limit on.
#
# stream_windows() consumes chunks instead and retains only the events that a
# not-yet-emitted window could still claim — one window's span, not the
# recording. It is REQUIRED to agree with split_into_windows() event-for-event
# on the same input; test_stream_windows_matches_split_into_windows pins that
# across both modes, both overlap settings, the min_events filter, and the
# exact-boundary t_max case.
#
# The one thing it cannot reproduce is a global sort. split_into_windows is
# normally handed the output of load_continuous(sort_by_time=True), which
# orders the whole stream at once. A stream can only be checked, not sorted, so
# a backward timestamp jump raises rather than silently emitting different
# windows.


class NonMonotonicStreamError(ValueError):
    """Raised when a streamed input's timestamps go backwards.

    Windowing a stream assumes time order: a window is emitted once the reader
    has passed its end, and an event arriving after that can no longer be
    placed. The in-memory path sorts first and so has no such requirement.
    """


def _emit_window(buf_x, buf_y, buf_t, buf_p, lo, hi, width, height,
                 frame_number, min_events):
    """Slice [lo, hi) out of the retained buffer, or None if under min_events."""
    if (hi - lo) < min_events:
        return None
    return EventBatch(
        x=buf_x[lo:hi].copy(),
        y=buf_y[lo:hi].copy(),
        t=buf_t[lo:hi].copy(),
        p=buf_p[lo:hi].copy(),
        width=width,
        height=height,
        frame_number=frame_number,
    )


def stream_windows(
    chunks: Iterable[EventBatch],
    config: WindowConfig,
    width: int,
    height: int,
) -> Iterator[EventBatch]:
    """Window an ordered stream of EventBatch chunks without holding it all.

    Retains only the events a window not yet emitted can still claim. The
    windows are exactly :func:`split_into_windows`'s on the concatenated
    input, except that nothing is sorted: a backward step raises instead.
    Windows already yielded before the step stay yielded.

    Parameters
    ----------
    chunks : Iterable[EventBatch]
        The chunks, in time order (e.g. from
        :func:`rsforge.dvs.io.continuous.iter_event_chunks`); empty chunks are
        skipped.
    config : WindowConfig
        How to window, as for :func:`split_into_windows`.
    width : int
        Sensor width stamped on each window -- passed explicitly because
        load_continuous stamps its ARGUMENTS on the batch it returns, not
        whatever a per-file header said.
    height : int
        Sensor height stamped on each window, likewise.

    Yields
    ------
    EventBatch
        Each kept window, in order.

    Raises
    ------
    NonMonotonicStreamError
        On a timestamp step backwards, inside a chunk or between chunks.
    """  # noqa: DOC502 -- raised by _stream_by_time / _stream_by_count
    if config.mode == WindowMode.FIXED_TIME:
        yield from _stream_by_time(chunks, config, width, height)
    else:
        yield from _stream_by_count(chunks, config, width, height)


def _stream_by_time(chunks, config, width, height) -> Iterator[EventBatch]:
    window_ns = int(config.window_time_us * 1000)
    step_ns = int(window_ns * (1.0 - config.overlap_fraction))
    if step_ns <= 0:
        step_ns = window_ns
    min_events = int(config.min_events)

    bx = by = bt = bp = None      # retained buffer
    t_min = None
    t_max = None
    idx = 0                       # next window index to consider

    for chunk in chunks:
        if chunk.num_events == 0:
            continue
        ct = chunk.t
        if not np.all(np.diff(ct) >= 0):
            raise NonMonotonicStreamError(
                "timestamps go backwards inside a chunk of the input stream")
        if t_max is not None and int(ct[0]) < t_max:
            raise NonMonotonicStreamError(
                f"timestamps go backwards across the input stream: an event at "
                f"{int(ct[0])} ns follows one at {t_max} ns")
        t_max = int(ct[-1])

        bx = chunk.x if bx is None else np.concatenate([bx, chunk.x])
        by = chunk.y if by is None else np.concatenate([by, chunk.y])
        bt = ct if bt is None else np.concatenate([bt, ct])
        bp = chunk.p if bp is None else np.concatenate([bp, chunk.p])
        if t_min is None:
            t_min = int(bt[0])

        # A window is final once an event at or past its end has arrived.
        while True:
            w_start = t_min + idx * step_ns
            w_end = w_start + window_ns
            if t_max < w_end:
                break
            lo = int(np.searchsorted(bt, w_start, side='left'))
            hi = int(np.searchsorted(bt, w_end, side='left'))
            out = _emit_window(bx, by, bt, bp, lo, hi, width, height,
                               idx, min_events)
            if out is not None:
                yield out
            idx += 1
            # Retain only what the NEXT window can still claim.
            keep = int(np.searchsorted(bt, t_min + idx * step_ns, side='left'))
            if keep:
                bx, by, bt, bp = bx[keep:], by[keep:], bt[keep:], bp[keep:]

    if t_min is None:
        return

    # Tail: split_into_windows generates starts with np.arange(t_min, t_max,
    # step), so a window starting exactly AT t_max is never produced — even
    # though events at t_max exist. Reproduced here by the strict `<`.
    while t_min + idx * step_ns < t_max:
        w_start = t_min + idx * step_ns
        w_end = w_start + window_ns
        lo = int(np.searchsorted(bt, w_start, side='left'))
        hi = int(np.searchsorted(bt, w_end, side='left'))
        out = _emit_window(bx, by, bt, bp, lo, hi, width, height,
                           idx, min_events)
        if out is not None:
            yield out
        idx += 1
        keep = int(np.searchsorted(bt, t_min + idx * step_ns, side='left'))
        if keep:
            bx, by, bt, bp = bx[keep:], by[keep:], bt[keep:], bp[keep:]


def _stream_by_count(chunks, config, width, height) -> Iterator[EventBatch]:
    size = int(config.window_count)
    step = int(size * (1.0 - config.overlap_fraction))
    if step <= 0:
        step = size
    min_events = int(config.min_events)

    bx = by = bt = bp = None
    base = 0        # global index of buffer position 0
    total = 0       # events seen so far
    idx = 0
    t_max = None

    for chunk in chunks:
        if chunk.num_events == 0:
            continue
        ct = chunk.t
        if not np.all(np.diff(ct) >= 0):
            raise NonMonotonicStreamError(
                "timestamps go backwards inside a chunk of the input stream")
        if t_max is not None and int(ct[0]) < t_max:
            raise NonMonotonicStreamError(
                f"timestamps go backwards across the input stream: an event at "
                f"{int(ct[0])} ns follows one at {t_max} ns")
        t_max = int(ct[-1])

        bx = chunk.x if bx is None else np.concatenate([bx, chunk.x])
        by = chunk.y if by is None else np.concatenate([by, chunk.y])
        bt = ct if bt is None else np.concatenate([bt, ct])
        bp = chunk.p if bp is None else np.concatenate([bp, chunk.p])
        total += int(chunk.num_events)

        # Window idx spans global [idx*step, idx*step + size); final once every
        # one of those events has been read.
        while idx * step + size <= total:
            lo = idx * step - base
            hi = lo + size
            out = _emit_window(bx, by, bt, bp, lo, hi, width, height,
                               idx, min_events)
            if out is not None:
                yield out
            idx += 1
            keep = (idx * step) - base
            if keep > 0:
                bx, by, bt, bp = bx[keep:], by[keep:], bt[keep:], bp[keep:]
                base += keep

    if bt is None:
        return

    # Tail: the loop above needs a FULL window; the final partial one is kept
    # by split_into_windows whenever it clears min_events.
    while idx * step < total:
        lo = idx * step - base
        hi = min(lo + size, total - base)
        out = _emit_window(bx, by, bt, bp, lo, hi, width, height,
                           idx, min_events)
        if out is not None:
            yield out
        idx += 1
        keep = (idx * step) - base
        if keep > 0 and keep <= len(bt):
            bx, by, bt, bp = bx[keep:], by[keep:], bt[keep:], bp[keep:]
            base += keep
