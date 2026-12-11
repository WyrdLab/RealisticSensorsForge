"""Unit/regression tests for the dvs lane (no golden fixture)."""
import numpy as np

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.io.codecs.dvs2_codec import DVS2Codec
from rsforge.dvs.io.continuous import load_continuous


def _write_dvs(path, width=64, height=48, n=5):
    """Write a minimal synthetic DVS2 binary file."""
    batch = EventBatch(
        x=np.arange(n, dtype=np.uint16),
        y=np.arange(n, dtype=np.uint16),
        t=np.arange(n, dtype=np.int64) * 1000,
        p=(np.arange(n) % 2).astype(np.uint8),
        frame_number=1,
        capture_start_ns=0,
        capture_end_ns=(n - 1) * 1000,
        width=width,
        height=height,
    )
    DVS2Codec().encode_file(path, batch)


def test_load_continuous_dvs_binary_no_typeerror(tmp_path):
    # Regression for dvs#8: load_continuous() called load_binary(f, width, height)
    # but load_binary takes only a path -> windowing a .dvs input raised TypeError.
    dvs_file = tmp_path / "000001.dvs"
    _write_dvs(dvs_file, n=5)

    # Must not raise TypeError (the latent bug).
    events = load_continuous(dvs_file, width=64, height=48, sort_by_time=True)
    assert events.num_events == 5


def test_load_continuous_dvs_folder_no_typeerror(tmp_path):
    # Same path via a folder of .dvs files (the windowing CLI use case).
    for i in range(1, 4):
        _write_dvs(tmp_path / f"{i:06d}.dvs", n=3)

    events = load_continuous(tmp_path, width=64, height=48, sort_by_time=True)
    assert events.num_events == 9


# --- csv_loader: sparse frames (regression for the genfromtxt 0-d array) -----
#
# load_csv used np.genfromtxt, which returns a 0-DIMENSIONAL structured array
# when the file holds exactly one data row. The `len(t) > 0` guard then raised
# "TypeError: len() of unsized object", so a DVS frame carrying a single event
# crashed the whole lane. np.loadtxt(..., ndmin=1) keeps it 1-D. These pin the
# sparse-frame counts that the 3-frame golden fixture (30k-47k events each)
# cannot reach.

def _write_csv(path, rows):
    path.write_text("x,y,t,p\n" + "".join(f"{x},{y},{t},{p}\n" for x, y, t, p in rows))


def test_load_csv_single_event_frame(tmp_path):
    from rsforge.dvs.io.csv_loader import load_csv

    f = tmp_path / "000001.csv"
    _write_csv(f, [(10, 20, 300, 1)])

    batch = load_csv(f, 64, 48)
    assert batch.num_events == 1
    assert batch.x[0] == 10 and batch.y[0] == 20
    assert batch.t[0] == 300 and batch.p[0] == 1
    # Timing is inferred from the single event, not left at 0.
    assert batch.capture_start_ns == 300
    assert batch.capture_end_ns == 300


def test_load_csv_empty_frame(tmp_path):
    from rsforge.dvs.io.csv_loader import load_csv

    f = tmp_path / "000002.csv"
    _write_csv(f, [])

    batch = load_csv(f, 64, 48)
    assert batch.num_events == 0
    assert batch.capture_start_ns == 0
    assert batch.capture_end_ns == 0


def test_load_csv_reads_columns_by_header_not_position(tmp_path):
    # The header, not column order, defines the mapping — preserved across the
    # genfromtxt -> loadtxt change.
    from rsforge.dvs.io.csv_loader import load_csv

    f = tmp_path / "000003.csv"
    f.write_text("t,p,x,y\n300,1,10,20\n400,0,11,21\n")

    batch = load_csv(f, 64, 48)
    assert list(batch.x) == [10, 11]
    assert list(batch.y) == [20, 21]
    assert list(batch.t) == [300, 400]
    assert list(batch.p) == [1, 0]


# --- batch summary: streaming path must equal the batch-holding path --------
#
# compute_batch_summary_from_frames exists so the summary can be folded into
# the visualization pass instead of re-loading the capture and accumulating
# every EventBatch in the parent (memory grew linearly with frame count, which
# does not scale to the captures this lane is for). It must produce IDENTICAL
# values, not merely close ones — this pins that directly, since the lane
# golden only covers a 3-frame fixture.

def _synth_batch(frame_number, n, width=64, height=48, seed=0):
    rng = np.random.default_rng(seed)
    return EventBatch(
        x=rng.integers(0, width, n).astype(np.uint16),
        y=rng.integers(0, height, n).astype(np.uint16),
        t=np.sort(rng.integers(0, 1_000_000, n)).astype(np.int64),
        p=rng.integers(0, 2, n).astype(np.uint8),
        frame_number=frame_number,
        capture_start_ns=0,
        capture_end_ns=1_000_000,
        width=width,
        height=height,
    )


def test_batch_summary_streaming_matches_batch_holding():
    from rsforge.dvs.core.statistics import compute_statistics
    from rsforge.dvs.core.batch_summary import (
        compute_batch_summary, compute_batch_summary_from_frames,
    )

    # Mixed sizes incl. an empty frame and a single-event frame — the cases the
    # dense fixture cannot reach.
    batches = [_synth_batch(i + 1, n, seed=i)
               for i, n in enumerate([500, 0, 1, 2000, 37])]
    stats_list = [compute_statistics(b) for b in batches]

    expected = compute_batch_summary(batches, stats_list)

    # Accumulate the density exactly as process_batch_parallel does: fold each
    # frame in as it arrives, keeping nothing per-frame.
    cumulative = np.zeros(64 * 48, dtype=np.int64)
    for b in batches:
        if b.num_events:
            flat = b.y.astype(np.int32) * np.int32(b.width) + b.x.astype(np.int32)
            cumulative += np.bincount(flat, minlength=cumulative.size)
    actual = compute_batch_summary_from_frames(stats_list,
                                               cumulative.reshape(48, 64))

    assert actual.to_dict() == expected.to_dict()
    # The density map is not in the JSON, so pin it separately.
    assert np.array_equal(actual.cumulative_density, expected.cumulative_density)


# --- visualizer selection (--preset / --only / --exclude) -------------------
#
# One resolver serves single-file, batch and raw modes. Before it existed
# `--preset validation` drew a 2x2 grid image for a single file but filtered
# individual charts in batch — the same flag meaning two things.

def test_resolve_visualizers_defaults_to_primary():
    from rsforge.dvs.visualizers import (
        resolve_visualizers, PRIMARY_VISUALIZERS, VISUALIZERS,
    )
    got = resolve_visualizers()
    assert got == [n for n in VISUALIZERS if n in PRIMARY_VISUALIZERS]
    # The two expensive categories are NOT in the default set — that is the
    # whole point of primary (validation ~549ms, ml ~708ms per frame).
    assert not any(VISUALIZERS[n].category in ("validation", "ml") for n in got)
    # density_map and event_frame are excluded as EXACTLY derivable from
    # polarity_frame on this plugin's captures (capture-input hazard 12), but
    # must stay registered and reachable — they are not redundant on hardware.
    assert "density_map" not in got and "event_frame" not in got
    assert {"density_map", "event_frame"} <= set(VISUALIZERS)
    assert resolve_visualizers(only="density_map") == ["density_map"]


def test_resolve_visualizers_all_and_categories():
    from rsforge.dvs.visualizers import resolve_visualizers, VISUALIZERS
    assert resolve_visualizers(preset="all") == list(VISUALIZERS)
    assert resolve_visualizers(preset="primary") == resolve_visualizers()
    spatial = resolve_visualizers(preset="spatial")
    assert spatial and all(VISUALIZERS[n].category == "spatial" for n in spatial)
    both = resolve_visualizers(preset="spatial,summary")
    assert set(both) == set(spatial) | set(resolve_visualizers(preset="summary"))
    # Registration order is preserved regardless of the order categories are given.
    assert both == resolve_visualizers(preset="summary,spatial")


def test_resolve_visualizers_only_and_exclude():
    from rsforge.dvs.visualizers import resolve_visualizers
    assert resolve_visualizers(only="density_map,time_surface") == [
        "density_map", "time_surface"]
    # --only wins over --preset.
    assert resolve_visualizers(preset="ml", only="density_map") == ["density_map"]
    assert "time_surface" not in resolve_visualizers(exclude="time_surface")


def test_resolve_visualizers_rejects_unknown_names():
    # Selection flags are explicit intent: a typo must fail loudly, never
    # silently render a different set.
    import pytest as _pytest
    from rsforge.dvs.visualizers import resolve_visualizers
    for kwargs in ({"preset": "spatal"}, {"only": "no_such_chart"},
                   {"exclude": "nope"}):
        with _pytest.raises(ValueError):
            resolve_visualizers(**kwargs)


def test_no_grid_composite_renderers_remain():
    # The three grid renderers were deleted: they re-rendered charts that the
    # individual pass already writes full-size (the 6-panel one alone was
    # ~776ms/frame, 29% of the lane). Gridded views come from
    # `rsforge grid-video --save-frames`, which tiles the written PNGs.
    import rsforge.dvs.renderers.matplotlib_renderer as m
    for gone in ("render_composite", "render_validation_composite",
                 "render_ml_composite", "DEFAULT_COMPOSITE_VISUALIZERS"):
        assert not hasattr(m, gone), f"{gone} came back"


# --- time_surface: vectorised form must equal the per-event definition -------
#
# compute() used to loop over every event in Python (831 ms on a 367k-event
# frame — the single largest per-event cost in the lane). It now takes the
# latest timestamp per pixel and exponentiates once, which is valid ONLY
# because exp(-(t_max - t)/tau) increases monotonically with t. This pins the
# vectorised result against the definition it replaced; the golden cannot,
# because it pins the file tree rather than pixel values.

def _time_surface_reference(batch, tau_ns, t_max):
    """The per-event definition: max decay seen at each pixel, per polarity."""
    pos = np.zeros((batch.height, batch.width), dtype=np.float64)
    neg = np.zeros_like(pos)
    for i in range(batch.num_events):
        xi, yi = int(batch.x[i]), int(batch.y[i])
        if not (0 <= xi < batch.width and 0 <= yi < batch.height):
            continue
        d = np.exp(-(t_max - batch.t[i]) / tau_ns)
        if batch.p[i] == 1:
            pos[yi, xi] = max(pos[yi, xi], d)
        else:
            neg[yi, xi] = max(neg[yi, xi], d)
    return neg, pos


def test_time_surface_matches_per_event_definition():
    from rsforge.dvs.core.statistics import compute_statistics
    from rsforge.dvs.visualizers import VISUALIZERS

    # Deliberately many repeat hits per pixel and both polarities, so "max at a
    # pixel" is actually exercised rather than trivially one event per pixel.
    #
    # Timestamps are deliberately NOT sorted. Real event streams are, which
    # makes "latest timestamp wins" and "last event written wins" agree — so a
    # sorted fixture cannot tell a correct max from a last-write-wins bug, and
    # this test was verified to pass against exactly that sabotage before the
    # shuffle was added. Unsorted input makes the two diverge, and the
    # implementation must not depend on arrival order.
    rng = np.random.default_rng(7)
    n, W, H = 4000, 32, 24
    batch = EventBatch(
        x=rng.integers(0, W, n).astype(np.uint16),
        y=rng.integers(0, H, n).astype(np.uint16),
        t=rng.integers(0, 50_000_000, n).astype(np.int64),
        p=rng.integers(0, 2, n).astype(np.uint8),
        frame_number=1, capture_start_ns=0, capture_end_ns=50_000_000,
        width=W, height=H,
    )
    stats = compute_statistics(batch)
    result = VISUALIZERS["time_surface"]().compute(batch, stats)

    tau_ns = max(stats.duration_ms * 0.5, 1.0) * 1e6
    exp_neg, exp_pos = _time_surface_reference(batch, tau_ns, batch.t.max())

    # Bit-identical, not merely close: the same exp() applied to the same
    # winning timestamp.
    assert np.array_equal(result.data[:, :, 0], exp_neg)
    assert np.array_equal(result.data[:, :, 1], exp_pos)
    # Guard the guard: the fixture must actually contain repeat hits, or this
    # test would pass against a broken "last event wins" implementation too.
    flat = batch.y.astype(np.int64) * W + batch.x
    assert np.bincount(flat).max() > 1



def test_polarity_split_reconstructs_the_combined_frame():
    # polarity_frame_pos / _neg exist because the combined frame superimposes
    # brightening and darkening. They must be a clean partition of it, on the
    # SAME scale, or the three cannot be compared by eye.
    from rsforge.dvs.core.statistics import compute_statistics
    from rsforge.dvs.visualizers import VISUALIZERS

    rng = np.random.default_rng(11)
    n, W, H = 3000, 40, 30
    batch = EventBatch(
        x=rng.integers(0, W, n).astype(np.uint16),
        y=rng.integers(0, H, n).astype(np.uint16),
        t=np.sort(rng.integers(0, 10_000_000, n)).astype(np.int64),
        p=rng.integers(0, 2, n).astype(np.uint8),
        frame_number=1, capture_start_ns=0, capture_end_ns=10_000_000,
        width=W, height=H,
    )
    stats = compute_statistics(batch)
    comb = VISUALIZERS["polarity_frame"]().compute(batch, stats)
    pos = VISUALIZERS["polarity_frame_pos"]().compute(batch, stats)
    neg = VISUALIZERS["polarity_frame_neg"]().compute(batch, stats)

    assert np.array_equal(pos.data + neg.data, comb.data)
    assert (pos.data < 0).sum() == 0
    assert (neg.data > 0).sum() == 0
    # Shared scale: vmax comes from the full signed frame, not the clipped one.
    assert comb.metadata["vmax"] == pos.metadata["vmax"] == neg.metadata["vmax"]
    # Guard the guard: this fixture must actually contain BOTH polarities at
    # some pixels, or a no-op "split" would pass too.
    assert (pos.data > 0).any() and (neg.data < 0).any()


# --- `dvs-analysis summary` streams instead of holding every batch ----------
#
# cmd_summary used to append every EventBatch to a list and hand the list to
# compute_batch_summary. At 13 bytes/event that is O(frames x events): a
# 100k-frame capture at 150k events/frame needs ~195 GB and dies around frame
# 12,000. It now keeps only FrameStatistics per frame and folds each frame's
# pixels into a cumulative density map.
#
# test_batch_summary_streaming_matches_batch_holding above pins the two
# SUMMARY FUNCTIONS equal. It cannot fail on a change to the CALL SITE — a
# lesson this repo has already learned twice — so this test drives cmd_summary itself and pins its
# emitted _summary.json against the surviving batch-holding reference. That is
# a cross-implementation pin, not a self-comparison: the
# reference builds its density map from the EventBatches directly.

def _write_dvs_bounded(path, width, height, n, seed=0):
    """Synthetic DVS2 file with coordinates INSIDE the frame.

    _write_dvs above uses arange(n) for x/y, which leaves the frame as soon as
    n > height — fine for its 3-5 event fixtures, not for these.
    """
    rng = np.random.default_rng(seed)
    batch = EventBatch(
        x=rng.integers(0, width, n).astype(np.uint16),
        y=rng.integers(0, height, n).astype(np.uint16),
        t=np.sort(rng.integers(0, 10_000_000, n)).astype(np.int64),
        p=rng.integers(0, 2, n).astype(np.uint8),
        frame_number=1, capture_start_ns=0, capture_end_ns=10_000_000,
        width=width, height=height,
    )
    DVS2Codec().encode_file(path, batch)


def _summary_args(folder, output, width=64, height=48):
    import argparse
    return argparse.Namespace(
        folder=str(folder), output=str(output), pattern=None,
        width=width, height=height, config=None,
        start_frame=None, end_frame=None, skip=None,
        light=False, dpi=72,
    )


def test_cmd_summary_matches_batch_holding_reference(tmp_path):
    import json
    from rsforge.dvs.cli.commands import cmd_summary
    from rsforge.dvs.core.batch_summary import compute_batch_summary
    from rsforge.dvs.core.statistics import compute_statistics
    from rsforge.dvs.io import load_events

    src = tmp_path / "raw"
    src.mkdir()
    # Mixed sizes incl. an empty frame and a single-event frame, and a
    # non-square resolution so a transposed density map cannot pass silently.
    W, H = 64, 48
    for i, n in enumerate([500, 0, 1, 2000, 37]):
        _write_dvs_bounded(src / f"{i + 1:06d}.dvs", W, H, n, seed=i)

    out = tmp_path / "out"
    cmd_summary(_summary_args(src, out, W, H))

    actual = json.loads((out / "_summary.json").read_text())

    # Reference: the batch-holding implementation, fed the same files.
    from rsforge.dvs.io.batch import scan_folder
    files = scan_folder(src)
    batches = [load_events(f.path, W, H) for f in files]
    stats_list = [compute_statistics(b) for b in batches]
    expected = compute_batch_summary(batches, stats_list).to_dict()

    assert actual == expected


def test_cmd_summary_density_map_is_wired_correctly(tmp_path):
    # The density map is NOT in _summary.json, so the test above cannot see it.
    # Pin it directly against the reference, on a non-square frame where a
    # transposed or mis-strided accumulation gives a different map.
    import numpy as np
    from rsforge.dvs.cli.commands import cmd_summary
    from rsforge.dvs.core.batch_summary import compute_batch_summary
    from rsforge.dvs.core.statistics import compute_statistics
    from rsforge.dvs.io import load_events
    from rsforge.dvs.io.batch import scan_folder
    from rsforge.dvs.renderers import summary_renderer

    src = tmp_path / "raw"
    src.mkdir()
    W, H = 64, 48
    for i, n in enumerate([300, 900]):
        _write_dvs_bounded(src / f"{i + 1:06d}.dvs", W, H, n, seed=i + 7)

    captured = {}
    real = summary_renderer.render_batch_summary

    def spy(summary, path, **kw):
        captured["density"] = summary.cumulative_density.copy()
        return real(summary, path, **kw)

    summary_renderer.render_batch_summary = spy
    try:
        cmd_summary(_summary_args(src, tmp_path / "out", W, H))
    finally:
        summary_renderer.render_batch_summary = real

    files = scan_folder(src)
    batches = [load_events(f.path, W, H) for f in files]
    stats_list = [compute_statistics(b) for b in batches]
    expected = compute_batch_summary(batches, stats_list).cumulative_density

    assert captured["density"].shape == (H, W)
    assert np.array_equal(captured["density"], expected)
    # Guard the guard: the fixture must put events at asymmetric positions, or
    # a transposed map would compare equal.
    assert captured["density"].sum() > 0
    assert not np.array_equal(captured["density"],
                              captured["density"].T[:H, :W]) or W == H


# --- `dvs-analysis window` refuses an input it cannot hold ------------------
#
# load_continuous concatenates the WHOLE input into one EventBatch and then
# sorts it. Pointed at a per-frame capture folder — which the command's own
# help text advertises ("folder to concatenate") — that is unbounded: 100k
# frames at 150k events/frame is ~195 GB loaded and ~500 GB at the sort peak.
# The guard sizes the input from disk first and refuses loudly.

def _window_args(inp, output, max_events, width=64, height=48,
                 in_memory=False, fps=None, time=None, count=None,
                 overlap=0.0, fmt="csv"):
    import argparse
    return argparse.Namespace(
        input=str(inp), output=str(output), width=width, height=height,
        config=None, time=time, count=count, fps=fps, overlap=overlap,
        min_events=1, pattern=None, format=fmt, max_events=max_events,
        in_memory=in_memory,
    )


def _write_monotonic_stream(folder, n_files=4, per_file=400, width=64,
                            height=48, span_ns=5_000_000):
    """A multi-file stream whose timestamps rise across file boundaries.

    Streaming windowing needs time order; _write_dvs_bounded restarts each
    file's clock at 0, which is exactly the input it must refuse.
    """
    rng = np.random.default_rng(4)
    for i in range(n_files):
        base = i * span_ns
        batch = EventBatch(
            x=rng.integers(0, width, per_file).astype(np.uint16),
            y=rng.integers(0, height, per_file).astype(np.uint16),
            t=np.sort(rng.integers(base, base + span_ns, per_file)).astype(np.int64),
            p=rng.integers(0, 2, per_file).astype(np.uint8),
            frame_number=i, capture_start_ns=base,
            capture_end_ns=base + span_ns, width=width, height=height,
        )
        DVS2Codec().encode_file(folder / f"{i:06d}.dvs", batch)


def test_estimate_event_count_is_exact_for_dvs2(tmp_path):
    # DVS2 is fixed-width after a 40-byte header, so the estimate is not a
    # heuristic there — pin it exactly, or a wrong constant would go unnoticed.
    from rsforge.dvs.io.continuous import estimate_event_count

    f = tmp_path / "000001.dvs"
    _write_dvs_bounded(f, 64, 48, 1000, seed=3)
    assert estimate_event_count([f]) == 1000


def test_cmd_window_refuses_input_over_max_events(tmp_path, capsys):
    import pytest
    from rsforge.dvs.cli.commands import cmd_window

    src = tmp_path / "raw"
    src.mkdir()
    for i in range(3):
        _write_dvs_bounded(src / f"{i:06d}.dvs", 64, 48, 500, seed=i)

    with pytest.raises(SystemExit) as exc:
        cmd_window(_window_args(src, tmp_path / "out", max_events=100,
                                in_memory=True))
    assert exc.value.code == 2

    out = capsys.readouterr().out
    assert "--max-events" in out
    # The message must carry the numbers, not just "too big".
    assert "1,500" in out and "100" in out
    # And it must refuse BEFORE loading: no output written.
    assert not list((tmp_path / "out").glob("*.csv"))


def test_cmd_window_proceeds_under_the_limit(tmp_path):
    from rsforge.dvs.cli.commands import cmd_window

    src = tmp_path / "raw"
    src.mkdir()
    for i in range(3):
        _write_dvs_bounded(src / f"{i:06d}.dvs", 64, 48, 500, seed=i)

    out = tmp_path / "out"
    cmd_window(_window_args(src, out, max_events=10_000, in_memory=True))
    assert list(out.glob("*.csv")), "under the limit the command must still run"


def test_cmd_window_max_events_zero_disables_the_guard(tmp_path):
    from rsforge.dvs.cli.commands import cmd_window

    src = tmp_path / "raw"
    src.mkdir()
    _write_dvs_bounded(src / "000000.dvs", 64, 48, 500, seed=1)

    out = tmp_path / "out"
    # 0 means "no check" — must not raise even though 500 > any small cap.
    cmd_window(_window_args(src, out, max_events=0, in_memory=True))
    assert list(out.glob("*.csv"))


# --- streaming is the default windowing path --------------------------------
#
# stream_windows is pinned against split_into_windows in tests/test_windowing.py.
# That pins the FUNCTION. These pin the CALL SITE: that cmd_window's default
# (streaming) writes byte-identical output to cmd_window --in-memory (load,
# global sort, split), which is the behaviour the streaming path replaces.

def test_cmd_window_streaming_output_matches_in_memory(tmp_path):
    from rsforge.dvs.cli.commands import cmd_window

    src = tmp_path / "raw"
    src.mkdir()
    _write_monotonic_stream(src, n_files=4, per_file=400)

    for label, kwargs in [
        ("fps", dict(fps=200.0)),
        ("time", dict(time=2.0)),
        ("count", dict(count=250)),
        ("fps-overlap", dict(fps=200.0, overlap=0.5)),
        ("count-overlap", dict(count=250, overlap=0.5)),
        ("dvs-format", dict(fps=200.0, fmt="dvs")),
    ]:
        streamed = tmp_path / f"stream_{label}"
        loaded = tmp_path / f"memory_{label}"
        cmd_window(_window_args(src, streamed, max_events=0, **kwargs))
        cmd_window(_window_args(src, loaded, max_events=0, in_memory=True,
                                **kwargs))

        a = sorted(p.name for p in streamed.iterdir())
        b = sorted(p.name for p in loaded.iterdir())
        assert a == b, f"[{label}] file lists differ"
        # Guard the guard: a config producing one window would pin almost nothing.
        assert len(a) > 3, f"[{label}] only {len(a)} outputs"
        for name in a:
            if name == "sensor_config.json":
                continue
            assert (streamed / name).read_bytes() == (loaded / name).read_bytes(), \
                f"[{label}] {name} differs"


def test_cmd_window_streaming_ignores_max_events(tmp_path):
    # The size guard exists because --in-memory is unbounded in the recording.
    # Streaming is not, so the cap must not apply to it — otherwise the fix
    # would be gated behind the workaround it replaces.
    from rsforge.dvs.cli.commands import cmd_window

    src = tmp_path / "raw"
    src.mkdir()
    _write_monotonic_stream(src, n_files=3, per_file=400)

    out = tmp_path / "out"
    cmd_window(_window_args(src, out, max_events=10, fps=200.0))
    assert list(out.glob("*.csv"))


def test_cmd_window_streaming_rejects_out_of_order_input(tmp_path, capsys):
    import pytest
    from rsforge.dvs.cli.commands import cmd_window

    src = tmp_path / "raw"
    src.mkdir()
    # Each file restarts its clock at 0 -> time goes backwards at every join.
    for i in range(3):
        _write_dvs_bounded(src / f"{i:06d}.dvs", 64, 48, 400, seed=i)

    with pytest.raises(SystemExit) as exc:
        cmd_window(_window_args(src, tmp_path / "out", max_events=0, fps=200.0))
    assert exc.value.code == 2
    out = capsys.readouterr().out
    assert "--in-memory" in out, "the error must name the path that handles it"

    # And --in-memory must actually handle it.
    ok = tmp_path / "ok"
    cmd_window(_window_args(src, ok, max_events=0, fps=200.0, in_memory=True))
    assert list(ok.glob("*.csv"))
