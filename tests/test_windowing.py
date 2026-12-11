"""Tests for rsforge.dvs.core.windowing.

Covers the searchsorted-based _split_by_time implementation: correctness
against a straightforward reference, min_events filtering, overlap handling,
and fixed-count mode.
"""

import numpy as np

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.windowing import (
    WindowConfig, WindowMode, split_into_windows,
)


def _make_batch(n=10_000, duration_ns=10 * 1_000_000_000, seed=1):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(0, duration_ns, size=n)).astype(np.int64)
    x = rng.integers(0, 320, size=n, dtype=np.uint16)
    y = rng.integers(0, 320, size=n, dtype=np.uint16)
    p = rng.integers(0, 2, size=n, dtype=np.uint8)
    return EventBatch(x=x, y=y, t=t, p=p, width=320, height=320, frame_number=-1)


def _reference_split_by_time(events: EventBatch, config: WindowConfig):
    """Naive mask-based reference — matches the pre-optimization behavior."""
    window_ns = int(config.window_time_us * 1000)
    step_ns = int(window_ns * (1.0 - config.overlap_fraction)) or window_ns
    t_min, t_max = int(events.t.min()), int(events.t.max())
    out = []
    start = t_min
    while start < t_max:
        mask = (events.t >= start) & (events.t < start + window_ns)
        if int(mask.sum()) >= int(config.min_events):
            out.append(int(mask.sum()))
        start += step_ns
    return out


class TestSplitByTime:
    def test_matches_reference_no_overlap(self):
        batch = _make_batch()
        config = WindowConfig.from_fps(30.0)
        windows = split_into_windows(batch, config)
        ref_counts = _reference_split_by_time(batch, config)
        assert [w.num_events for w in windows] == ref_counts

    def test_matches_reference_with_overlap(self):
        batch = _make_batch()
        config = WindowConfig.from_fps(30.0)
        config.overlap_fraction = 0.5
        windows = split_into_windows(batch, config)
        ref_counts = _reference_split_by_time(batch, config)
        assert [w.num_events for w in windows] == ref_counts

    def test_min_events_filter_excludes_sparse_windows(self):
        batch = _make_batch(n=500, duration_ns=5 * 1_000_000_000)
        config = WindowConfig.from_fps(60.0)
        config.min_events = 20
        windows = split_into_windows(batch, config)
        assert all(w.num_events >= 20 for w in windows)

    def test_per_window_slice_integrity(self):
        """Every event emitted in a window must match its original index range."""
        batch = _make_batch(n=2000)
        config = WindowConfig.from_fps(30.0)
        for w in split_into_windows(batch, config):
            # Every timestamp inside the window must fall within [start, end).
            t0, t1 = int(w.t.min()), int(w.t.max())
            window_ns = int(config.window_time_us * 1000)
            assert t1 - t0 < window_ns

    def test_empty_batch(self):
        empty = EventBatch(
            x=np.array([], dtype=np.uint16),
            y=np.array([], dtype=np.uint16),
            t=np.array([], dtype=np.int64),
            p=np.array([], dtype=np.uint8),
            width=320, height=320, frame_number=-1,
        )
        assert split_into_windows(empty, WindowConfig.from_fps(30.0)) == []

    def test_large_time_span_completes_fast(self):
        """
        Regression: with a 14 000-second span at 40 fps the naive implementation
        did ~560 000 O(N) scans and took hours. The searchsorted version must
        handle this in well under a second.
        """
        import time
        n = 200_000
        t = np.sort(np.random.default_rng(0).integers(
            0, 14_000 * 1_000_000_000, size=n)).astype(np.int64)
        batch = EventBatch(
            x=np.zeros(n, dtype=np.uint16),
            y=np.zeros(n, dtype=np.uint16),
            t=t,
            p=np.zeros(n, dtype=np.uint8),
            width=320, height=320, frame_number=-1,
        )
        config = WindowConfig.from_fps(40.0)
        start = time.perf_counter()
        windows = split_into_windows(batch, config)
        elapsed = time.perf_counter() - start
        # Generous bound; on dev machines this runs in <1s.
        assert elapsed < 10.0, f"split_into_windows too slow: {elapsed:.1f}s"
        # Sanity: at least some windows should have survived min_events=1.
        assert len(windows) > 0


class TestSplitByCount:
    def test_basic(self):
        batch = _make_batch(n=2500)
        config = WindowConfig.from_count(500)
        windows = split_into_windows(batch, config)
        assert len(windows) == 5
        assert all(w.num_events == 500 for w in windows)

    def test_mode_flag_set(self):
        config = WindowConfig.from_count(100)
        assert config.mode == WindowMode.FIXED_COUNT


# ===========================================================================
# Streaming windowing
# ===========================================================================
#
# stream_windows() exists so windowing a continuous recording does not need the
# whole recording in memory. It is only useful if it agrees with
# split_into_windows() exactly, so that is what these pin — across both modes,
# with and without overlap, with min_events filtering, across chunk boundaries,
# and on the exact-boundary tail case where split_into_windows drops events
# sitting precisely at t_max.

def _chunks_of(batch, n_chunks):
    """Split a batch into n ordered chunks, as a streaming reader would."""
    bounds = np.linspace(0, batch.num_events, n_chunks + 1).astype(int)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            yield EventBatch(
                x=batch.x[a:b], y=batch.y[a:b], t=batch.t[a:b], p=batch.p[a:b],
                width=batch.width, height=batch.height, frame_number=-1)


def _assert_same_windows(streamed, expected):
    assert len(streamed) == len(expected), (
        f"window count differs: streamed {len(streamed)} vs "
        f"split_into_windows {len(expected)}")
    for i, (a, b) in enumerate(zip(streamed, expected)):
        assert a.frame_number == b.frame_number, f"window {i}: frame_number"
        assert np.array_equal(a.t, b.t), f"window {i}: timestamps"
        assert np.array_equal(a.x, b.x), f"window {i}: x"
        assert np.array_equal(a.y, b.y), f"window {i}: y"
        assert np.array_equal(a.p, b.p), f"window {i}: p"


_STREAM_CASES = [
    ("time-no-overlap", WindowConfig.from_fps(30.0), 0.0, 1),
    ("time-overlap-50", WindowConfig.from_fps(30.0), 0.5, 1),
    ("time-no-overlap-chunked", WindowConfig.from_fps(30.0), 0.0, 7),
    ("time-overlap-50-chunked", WindowConfig.from_fps(30.0), 0.5, 7),
    ("time-fine-windows", WindowConfig.from_time_ms(1.0), 0.0, 5),
    ("count-no-overlap", WindowConfig.from_count(700), 0.0, 1),
    ("count-overlap-50", WindowConfig.from_count(700), 0.5, 6),
    ("count-chunked", WindowConfig.from_count(333), 0.0, 11),
]


def test_stream_windows_matches_split_into_windows():
    from rsforge.dvs.core.windowing import stream_windows

    batch = _make_batch(n=10_000, duration_ns=2 * 1_000_000_000, seed=5)

    for label, base, overlap, n_chunks in _STREAM_CASES:
        config = WindowConfig(mode=base.mode,
                              window_time_us=base.window_time_us,
                              window_count=base.window_count)
        config.overlap_fraction = overlap
        config.min_events = 1

        expected = split_into_windows(batch, config)
        streamed = list(stream_windows(_chunks_of(batch, n_chunks), config,
                                       batch.width, batch.height))
        try:
            _assert_same_windows(streamed, expected)
        except AssertionError as e:
            raise AssertionError(f"[{label}] {e}") from None
        # Guard the guard: a case that produced no windows would pass trivially.
        assert len(expected) > 1, f"[{label}] fixture produced {len(expected)} windows"


def test_stream_windows_matches_with_min_events_filtering():
    # A sparse stream so many windows fall under min_events and are SKIPPED —
    # the emitted list is then not a simple 1:1 with window indices, which is
    # exactly where an off-by-one in the streaming index would show.
    from rsforge.dvs.core.windowing import stream_windows

    rng = np.random.default_rng(9)
    # Clustered in time: long empty gaps between bursts.
    t = np.sort(np.concatenate([
        rng.integers(0, 5_000_000, 400),
        rng.integers(900_000_000, 905_000_000, 400),
        rng.integers(1_800_000_000, 1_805_000_000, 400),
    ])).astype(np.int64)
    n = t.size
    batch = EventBatch(
        x=rng.integers(0, 320, n, dtype=np.uint16),
        y=rng.integers(0, 320, n, dtype=np.uint16),
        t=t, p=rng.integers(0, 2, n, dtype=np.uint8),
        width=320, height=320, frame_number=-1)

    config = WindowConfig.from_fps(30.0)
    config.min_events = 50

    expected = split_into_windows(batch, config)
    streamed = list(stream_windows(_chunks_of(batch, 5), config, 320, 320))
    _assert_same_windows(streamed, expected)
    # The filter must actually be biting, or this pins nothing.
    total_slots = int((t[-1] - t[0]) / (config.window_time_us * 1000))
    assert len(expected) < total_slots, "min_events filtered nothing"
    assert len(expected) > 0


def test_stream_windows_reproduces_the_t_max_boundary_drop():
    # split_into_windows builds starts with np.arange(t_min, t_max, step), so a
    # window starting exactly AT t_max is never generated and events sitting on
    # that boundary are dropped. Streaming must drop them too, or the two
    # disagree on the tail of every recording that ends on a boundary.
    from rsforge.dvs.core.windowing import stream_windows

    step_ns = 1_000_000
    # Last event lands exactly on a window start.
    t = np.array([0, 500_000, step_ns, step_ns + 10, 3 * step_ns],
                 dtype=np.int64)
    n = t.size
    batch = EventBatch(
        x=np.arange(n, dtype=np.uint16), y=np.arange(n, dtype=np.uint16),
        t=t, p=np.zeros(n, dtype=np.uint8), width=8, height=8, frame_number=-1)

    config = WindowConfig.from_time_ms(1.0)
    config.min_events = 1

    expected = split_into_windows(batch, config)
    streamed = list(stream_windows(_chunks_of(batch, 3), config, 8, 8))
    _assert_same_windows(streamed, expected)
    # Pin the quirk itself: the event at t_max is in NO emitted window.
    assert not any(int(t[-1]) in w.t.tolist() for w in expected)


def test_stream_windows_raises_on_backward_timestamps():
    import pytest
    from rsforge.dvs.core.windowing import (
        NonMonotonicStreamError, stream_windows,
    )

    a = _make_batch(n=500, duration_ns=1_000_000_000, seed=1)
    b = _make_batch(n=500, duration_ns=1_000_000_000, seed=2)  # restarts at ~0

    config = WindowConfig.from_fps(30.0)
    config.min_events = 1

    with pytest.raises(NonMonotonicStreamError):
        list(stream_windows(iter([a, b]), config, 320, 320))
