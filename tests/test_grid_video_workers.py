"""Pins that ``grid-video`` builds frames on threads without changing its output.

Whole video frames are built on a thread pool (``-w N``) and written in frame
order by the main thread, which also counts the holes (a downstream request:
the one-thread render loop took hours on a large capture). What must not move:
the video and every ``--save-frames`` image (byte for byte, with either
writer), the hole summary and the exit code, for any worker count. What must
hold: frames are written in order whatever order they finish in; an error in
a frame leaves the frames before it written and no thread running; the frames
in flight and the cell caches fit ``FRAME_MEMORY_BUDGET``.

The video was also compared once with the module as it was before the pool
(byte-identical with -w 1, 2 and 4, both writers); that comparison is not
kept here, because a committed reference video would pin one encoder build.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rsforge import make_grid_video
from rsforge.common import parallel
from tests.test_lane_drop_reporting import break_idat_crc


def _lane(root: Path, name: str, numbers, w=64, h=48, skip=()):
    """A folder of frames, each a distinct colour with its name drawn on it."""
    d = root / name
    d.mkdir()
    for n in numbers:
        if n in skip:
            continue
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = ((n * 37) % 256, (n * 91 + len(name)) % 256, (n * 13) % 256)
        cv2.putText(img, f"{name}{n}", (2, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(d / f"{n:06d}.png"), img)
    return d


def build_grid(root: Path, unreadable: bool = True) -> Path:
    """A 3x2 grid with every kind of cell; returns its config.

    An animated cell (frame 5 unreadable unless ``unreadable`` is False), an
    animated cell missing frame 3 (absent), a static image, a blank slot and
    a 2-wide spanned cell from images of another size. Run with ``--sync
    --fill-missing --duration 1.3`` at 10 fps: 13 video frames from 6 source
    frames, so each source frame lands on about two video frames.
    """
    a = _lane(root, "rgb", range(1, 7))
    if unreadable:
        break_idat_crc(a / "000005.png")
    b = _lane(root, "dvs", range(1, 7), skip=(3,))
    s = root / "static.png"
    cv2.imwrite(str(s), np.full((30, 50, 3), (10, 200, 90), np.uint8))
    p = _lane(root, "pano", range(1, 7), w=100, h=40)
    cfg = {"output": str(root / "out" / "overview.mp4"), "grid": "3x2",
           "cell": "64x48", "fps": 10,
           "cells": [[str(a), "RGB"], [str(b), "DVS"], [str(s), "Static"],
                     None, [str(p), "Pano", 1, 2]]}
    c = root / "grid.json"
    c.write_text(json.dumps(cfg))
    return c


GRID_ARGS = ["--sync", "--fill-missing", "--duration", "1.3", "--save-frames"]


def _run(cfg: Path, extra, monkeypatch, capsys, ffmpeg=True):
    """Run main(); return (exit code, {output file: sha256}, stdout)."""
    out_dir = Path(json.loads(cfg.read_text())["output"]).parent
    if out_dir.exists():
        shutil.rmtree(out_dir)
    if not ffmpeg:
        monkeypatch.setattr(make_grid_video.shutil, "which", lambda name: None)
    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), *extra])
    code = 0
    try:
        make_grid_video.main()
    except SystemExit as e:
        code = e.code
    finally:
        monkeypatch.undo()
    stdout = capsys.readouterr().out
    hashes = {p.relative_to(out_dir).as_posix():
              hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(out_dir.rglob("*")) if p.is_file()}
    return code, hashes, stdout


def _summary(stdout: str) -> str:
    return stdout[stdout.index("Frame holes"):]


class _Recorder:
    """A video writer that keeps each frame; release() leaves an empty file."""

    def __init__(self, output):
        self.output = output
        self.frames = []
        self.released = False

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True
        Path(self.output).write_bytes(b"")


def _record(monkeypatch):
    rec = {}

    def open_writer(output, fps, width, height, **_settings):
        rec["writer"] = _Recorder(output)
        return rec["writer"], "recorder", None

    monkeypatch.setattr(make_grid_video, "open_video_writer", open_writer)
    return rec


# ── 1. the output does not depend on the worker count ──────────────────────

@pytest.mark.parametrize("writer", ["ffmpeg", "cv2"])
def test_video_and_frames_are_byte_identical_for_any_worker_count(
        tmp_path, monkeypatch, capsys, writer):
    if writer == "ffmpeg" and not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not on PATH")
    cfg = build_grid(tmp_path)
    runs = {w: _run(cfg, [*GRID_ARGS, "-w", str(w)], monkeypatch, capsys,
                    ffmpeg=writer == "ffmpeg")
            for w in (1, 2, 4)}

    code, hashes, stdout = runs[1]
    assert "overview.mp4" in hashes and len(hashes) == 1 + 13, sorted(hashes)
    assert f"encoder={writer}" in stdout
    for w in (2, 4):
        assert f"workers={w}," in runs[w][2], (
            f"the printed plan does not show {w} workers")
        assert runs[w][1] == hashes, f"-w {w} wrote different bytes than -w 1"
        assert runs[w][0] == code
        assert _summary(runs[w][2]) == _summary(stdout)
    assert "workers=1, look-ahead=1," in stdout


# ── 2. the hole counts and the exit code ────────────────────────────────────

@pytest.mark.parametrize("max_missing, unreadable, expected", [
    (None, True, 1),    # unreadable always fails
    (None, False, 0),   # absent alone passes
    ("0", False, 1),    # ...until past --max-missing
    ("1", False, 0),
])
def test_holes_and_exit_code_do_not_depend_on_the_worker_count(
        tmp_path, monkeypatch, capsys, max_missing, unreadable, expected):
    cfg = build_grid(tmp_path, unreadable=unreadable)
    extra = [*GRID_ARGS] + ([] if max_missing is None
                            else ["--max-missing", max_missing])
    one = _run(cfg, [*extra, "-w", "1"], monkeypatch, capsys)
    four = _run(cfg, [*extra, "-w", "4"], monkeypatch, capsys)

    assert one[0] == four[0] == expected
    assert _summary(one[2]) == _summary(four[2])
    assert 'Cell 1 "DVS": absent 1, unreadable 0' in _summary(four[2])
    if unreadable:
        assert 'Cell 0 "RGB": absent 0, unreadable 1' in _summary(four[2])


# ── 3. written in order, whatever order the frames finish in ────────────────

def _slow_early_frames(monkeypatch, finished, fail_at=None):
    """Make source frame n take (8 - n) * 30 ms, so late frames finish first."""
    real = make_grid_video.load_and_resize

    def load(filepath, w, h, rotate=0, frame_number=None):
        n = int(Path(filepath).stem)
        if n == fail_at:
            raise RuntimeError(f"frame {n} would not compose")
        time.sleep((8 - n) * 0.03)
        finished.append(n)
        return real(filepath, w, h, rotate, frame_number)

    monkeypatch.setattr(make_grid_video, "load_and_resize", load)


def _one_cell(tmp_path):
    lane = _lane(tmp_path, "cam", range(8))
    cfg = {"output": str(tmp_path / "out" / "o.mp4"), "grid": "1x1",
           "cell": "64x48", "fps": 8, "cells": [[str(lane), "Cam"]]}
    p = tmp_path / "grid.json"
    p.write_text(json.dumps(cfg))
    return p


def test_frames_are_written_in_order_when_late_ones_finish_first(
        tmp_path, monkeypatch):
    cfg = _one_cell(tmp_path)

    rec = _record(monkeypatch)
    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "-w", "1"])
    make_grid_video.main()
    expected = rec["writer"].frames
    assert len(expected) == 8
    assert len({f.tobytes() for f in expected}) == 8, "frames must differ"

    finished = []
    _slow_early_frames(monkeypatch, finished)
    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "-w", "4"])
    make_grid_video.main()

    assert finished != sorted(finished), (
        f"the test is vacuous: frames finished in order {finished}")
    written = rec["writer"].frames
    assert len(written) == 8
    for i, (got, want) in enumerate(zip(written, expected)):
        assert np.array_equal(got, want), f"video frame {i} is out of order"


# ── 4. an error in a frame ──────────────────────────────────────────────────

@pytest.mark.parametrize("workers", ["1", "4"])
def test_an_error_in_a_frame_writes_the_frames_before_it_and_stops_every_thread(
        tmp_path, monkeypatch, workers):
    cfg = _one_cell(tmp_path)
    rec = _record(monkeypatch)
    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "-w", "1"])
    make_grid_video.main()
    expected = rec["writer"].frames

    _slow_early_frames(monkeypatch, [], fail_at=5)
    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "-w", workers])
    with pytest.raises(RuntimeError, match="frame 5"):
        make_grid_video.main()

    written = rec["writer"].frames
    assert len(written) == 5
    assert all(np.array_equal(g, e) for g, e in zip(written, expected))
    assert rec["writer"].released, "the writer must be closed on the error"
    left = [t.name for t in threading.enumerate()
            if t.name.startswith("grid-video")]
    assert left == [], f"worker threads left running: {left}"


# ── 5. the cache loads each source image once ───────────────────────────────

def _count_loads(monkeypatch, delay=0.0):
    """Record every load_and_resize call; ``delay`` stands in for a real decode."""
    loads = []
    real = make_grid_video.load_and_resize

    def load(filepath, w, h, rotate=0, frame_number=None):
        loads.append((filepath, frame_number))
        if delay:
            time.sleep(delay)
        return real(filepath, w, h, rotate, frame_number)

    monkeypatch.setattr(make_grid_video, "load_and_resize", load)
    return loads


@pytest.mark.parametrize("workers", ["1", "2", "4"])
def test_resampling_loads_each_source_image_once(tmp_path, monkeypatch, workers):
    """13 video frames from 6 source frames: each source is read once, not twice.

    With several workers, video frames that share a source frame are built at
    the same moment; a cache that lets both miss loads the image twice.
    """
    cfg = build_grid(tmp_path, unreadable=False)
    loads = _count_loads(monkeypatch, delay=0.005)
    monkeypatch.setattr("sys.argv",
                        ["grid-video", str(cfg), *GRID_ARGS, "-w", workers])
    make_grid_video.main()
    assert len(loads) == len(set(loads)), (
        f"-w {workers}: {len(loads)} loads of {len(set(loads))} images")


@pytest.mark.parametrize("workers", ["2", "4"])
def test_each_source_on_four_video_frames_is_loaded_once(
        tmp_path, monkeypatch, workers):
    """Four cells of 8 sources, 32 video frames: 32 loads at any worker count."""
    cells = [[str(_lane(tmp_path, f"c{i}", range(8))), f"C{i}"] for i in range(4)]
    cfg = tmp_path / "grid.json"
    cfg.write_text(json.dumps({"output": str(tmp_path / "out" / "o.mp4"),
                               "grid": "2x2", "cell": "64x48", "fps": 10,
                               "cells": cells}))
    _record(monkeypatch)
    loads = _count_loads(monkeypatch, delay=0.005)
    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--duration",
                                     "3.2", "-w", workers])
    make_grid_video.main()
    assert len(set(loads)) == 32
    assert len(loads) == 32, f"-w {workers}: {len(loads)} loads of 32 images"


# ── the per-cell cache itself ───────────────────────────────────────────────

def test_cache_second_request_waits_for_the_first_load():
    calls = []
    gate = threading.Event()

    def load(i):
        calls.append(i)
        gate.wait(5)
        return object()

    cache = make_grid_video._SourceCache(load, 3)
    got = []
    threads = [threading.Thread(target=lambda: got.append(cache.get(7)))
               for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    gate.set()
    for t in threads:
        t.join(5)
    assert calls == [7], f"loaded {len(calls)} times"
    assert len(got) == 4 and all(g is got[0] for g in got)


def test_cache_a_failed_load_raises_in_every_waiter_and_is_retried():
    calls = []
    gate = threading.Event()

    def load(i):
        calls.append(i)
        gate.wait(5)
        if len(calls) == 1:
            raise RuntimeError("decode failed")
        return "ok"

    cache = make_grid_video._SourceCache(load, 3)
    errors = []

    def get():
        try:
            cache.get(2)
        except RuntimeError as e:
            errors.append(e)

    threads = [threading.Thread(target=get) for _ in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    gate.set()
    for t in threads:
        t.join(5)
    assert len(errors) == 3, "every waiter sees the failure"
    assert cache.get(2) == "ok", "the failure must not stay cached"
    assert calls == [2, 2]


def test_cache_holds_at_most_maxsize_and_drops_the_smallest_index():
    cache = make_grid_video._SourceCache(lambda i: i * 10, 2)
    for i in (5, 3, 4):     # 3 is used last but is the smallest index
        cache.get(i)
    assert sorted(cache._entries) == [4, 5]


# ── the look-ahead is enforced, not only computed ───────────────────────────

@pytest.mark.parametrize("workers, in_flight, n_frames", [
    (2, 2, 12), (4, 3, 20), (4, 12, 5), (3, 4, 1), (2, 2, 0), (1, 1, 6)])
def test_frames_in_flight_never_exceed_the_look_ahead(
        workers, in_flight, n_frames):
    """A frame counts from the moment it is built until it has been emitted."""
    lock = threading.Lock()
    live = [0]
    peak = [0]
    emitted = []

    def compose(fi):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        return fi

    def emit(fi, frame):
        time.sleep(0.003)       # a slow writer lets an unbounded pool run ahead
        emitted.append(frame)
        with lock:
            live[0] -= 1

    make_grid_video.compose_in_order(compose, n_frames, workers, in_flight, emit)
    assert emitted == list(range(n_frames))
    assert peak[0] <= in_flight, f"{peak[0]} frames alive, look-ahead {in_flight}"


def test_a_look_ahead_below_one_is_refused():
    for workers in (1, 4):
        with pytest.raises(ValueError, match="in_flight"):
            make_grid_video.compose_in_order(lambda fi: fi, 3, workers, 0,
                                             lambda fi, f: None)


# ── the pipeline's canvases equal a plain one-thread loop ───────────────────

def test_written_canvases_equal_a_plain_reference_loop(tmp_path, monkeypatch):
    """Byte for byte, at -w 1, 2 and 4, against a loop built from the public pieces.

    No encoder: the canvases handed to the writer are compared, so a fault
    every worker count shares (the identity test across counts cannot see
    one) shows here. The grid: an animated cell with an unreadable frame, a
    rotated cell spanning two rows, a static cell and a 2-wide cell from
    images of another size; 13 video frames from 6 and 9 source frames.
    """
    a = _lane(tmp_path, "rgb", range(6))
    break_idat_crc(a / "000004.png")
    r = _lane(tmp_path, "rot", range(9), w=80, h=40)
    s = tmp_path / "static.png"
    cv2.imwrite(str(s), np.full((30, 50, 3), (10, 200, 90), np.uint8))
    p = _lane(tmp_path, "pano", range(6), w=100, h=40)
    cfg = tmp_path / "grid.json"
    cfg.write_text(json.dumps({
        "output": str(tmp_path / "out" / "o.mp4"), "grid": "3x2",
        "cell": "64x48", "fps": 10,
        "cells": [[str(a), "RGB"], [str(r), "Rot", 2, 1, None, 90],
                  [str(s), "Static"], [str(p), "Pano", 1, 2]]}))

    # (frames, label, row, col, rowspan, colspan, rotate), placed by hand.
    def files(d):
        return sorted(str(f) for f in d.glob("*.png"))
    layout = [(files(a), "RGB", 0, 0, 1, 1, 0), (files(r), "Rot", 0, 1, 2, 1, 90),
              ([str(s)], "Static", 1, 0, 1, 1, 0), (files(p), "Pano", 2, 0, 1, 2, 0)]
    n_video = 13
    reference = []
    for fi in range(n_video):
        t = fi / n_video
        canvas = np.zeros((48 * 3, 64 * 2, 3), np.uint8)
        for frames, label, row, col, rspan, cspan, rot in layout:
            w, h, n = 64 * cspan, 48 * rspan, len(frames)
            idx = min(int(t * n), n - 1)
            img, _ = make_grid_video.load_and_resize(
                frames[idx], w, h, rot, make_grid_video.frame_label(frames[idx], None, idx))
            make_grid_video.draw_label(img, label, w)
            canvas[row * 48:row * 48 + h, col * 64:col * 64 + w] = img
        reference.append(canvas)

    rec = _record(monkeypatch)
    for workers in ("1", "2", "4"):
        monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--duration",
                                         "1.3", "-w", workers])
        with pytest.raises(SystemExit) as e:
            make_grid_video.main()
        assert e.value.code == 1, "the unreadable frame fails the run"
        written = rec["writer"].frames
        assert len(written) == n_video
        for fi, (got, want) in enumerate(zip(written, reference)):
            assert got.tobytes() == want.tobytes(), f"-w {workers}: frame {fi}"


# ── an empty frame is refused ───────────────────────────────────────────────

def test_a_zero_canvas_is_refused_by_the_planner():
    with pytest.raises(ValueError, match="canvas_bytes"):
        make_grid_video.plan_frame_pipeline(4, 0, 0)


def test_a_zero_grid_is_a_usage_error(tmp_path, monkeypatch):
    cfg = _one_cell(tmp_path)
    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--grid", "0x0"])
    with pytest.raises(SystemExit) as e:
        make_grid_video.main()
    assert e.value.code == 2


# ── 6. the worker count and the memory budget ───────────────────────────────

def test_automatic_workers_honour_the_cpu_helper_and_the_cap(monkeypatch):
    monkeypatch.setattr(parallel, "available_cpus", lambda: 8)
    assert make_grid_video.grid_workers(1000) == 4     # half the CPUs
    assert make_grid_video.grid_workers(3) == 3        # no more than frames
    monkeypatch.setattr(parallel, "available_cpus", lambda: 128)
    assert make_grid_video.grid_workers(1000) == make_grid_video.MAX_AUTO_WORKERS
    assert make_grid_video.grid_workers(1000, 24) == 24, "-w N is honoured"
    assert make_grid_video.grid_workers(1000, 1) == 1


def _held(in_flight, cache, canvas, round_, fixed=0):
    return fixed + in_flight * canvas + cache * round_


def test_an_ordinary_grid_gets_the_full_look_ahead():
    """3x3 of 640x480: 48 frames in flight for 16 workers, inside the budget."""
    canvas = 1920 * 1440 * 3
    w, f, c = make_grid_video.plan_frame_pipeline(16, canvas, canvas)
    assert (w, f, c) == (16, 3 * 16, 3 * 16 + 1)
    assert _held(f, c, canvas, canvas) <= make_grid_video.FRAME_MEMORY_BUDGET


def test_a_large_canvas_gets_fewer_frames_in_flight_not_more_memory():
    budget = make_grid_video.FRAME_MEMORY_BUDGET
    last = None
    for side in (640, 1280, 1920, 3840, 7680):
        canvas = side * side * 3
        w, f, c = make_grid_video.plan_frame_pipeline(16, canvas, canvas)
        assert c == f + 1
        assert w == min(16, f)
        if f > 1:
            assert _held(f, c, canvas, canvas) <= budget, side
            # ...and one more frame in flight would not fit.
            if f < 48:
                assert _held(f + 1, c + 1, canvas, canvas) > budget, side
        if last is not None:
            assert f <= last
        last = f
    # 4x4 of 1920x1080, a 99.5 MB frame: 4 in flight, 4 workers.
    canvas = 7680 * 4320 * 3
    assert make_grid_video.plan_frame_pipeline(16, canvas, canvas) == (4, 4, 5)
    # A frame larger than half the budget: one frame, on the main thread.
    assert make_grid_video.plan_frame_pipeline(16, budget, budget) == (1, 1, 2)


def test_static_cells_and_one_worker_shrink_the_plan():
    canvas = 1920 * 1440 * 3
    assert make_grid_video.plan_frame_pipeline(1, canvas, canvas) == (1, 1, 2)
    # Static cells hold memory for the whole run and take room from the frames.
    free = make_grid_video.plan_frame_pipeline(16, canvas * 8, canvas * 8)
    held = make_grid_video.plan_frame_pipeline(16, canvas * 8, canvas * 4,
                                               fixed_bytes=600 * 1024 * 1024)
    assert held[1] < free[1]
