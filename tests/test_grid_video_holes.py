"""Pins that ``grid-video`` is honest about the frames it could not show.

Until 2026-08-25 ``load_and_resize`` did ``if img is None: return np.zeros(...)``
— so a missing path, a truncated PNG and a garbage file all produced the same
black cell, with no warning, no tally and no effect on the exit code (I064). The
mounts this runs on have demonstrated transient read faults, so the quiet black
cell was indistinguishable from a genuinely dark frame.

Three states now, not one: PRESENT, ABSENT (no file / not in this cell's frame
map at all) and UNREADABLE (present, will not decode — the evict-and-retry has
already happened inside ``read_image``). Absent and unreadable are counted per
cell and printed; unreadable always fails the run; absent fails only past an
opt-in ``--max-missing``.

Why absent does NOT default to a threshold of 0: ``run-all`` starts each camera
lane at its sensor's first frame plus its declared ``warmup_frames`` (RS ADR-0034
"Coverage"), so lanes start at different frames and cross-cell absence is routine
in an ordinary run-all grid video. A default of 0 would fail them.

Why the placeholder is grey and not black: black is exactly what an unreadable
frame produced before this change, and the two must not look alike.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rsforge import make_grid_video
from tests.test_lane_drop_reporting import break_idat_crc


def _frame(path, value=128, w=64, h=48):
    cv2.imwrite(str(path), np.full((h, w, 3), value, np.uint8))
    return str(path)


def _lane(tmp_path, name, frame_numbers, value=128):
    d = tmp_path / name
    d.mkdir()
    return d, [_frame(d / f"{n:06d}.png", value) for n in frame_numbers]


# ── 1. the render helper: three states, three answers ───────────────────────



def test_absent_path_is_reported_and_not_black(tmp_path):
    img, status = make_grid_video.load_and_resize(
        str(tmp_path / "nope.png"), 64, 48, frame_number=7)
    assert status == "absent"
    assert img.shape == (48, 64, 3)
    assert img.any(), "the I064 shape: an absent frame must not be all-zeros"
    assert (img == 48).any(), "placeholder ground is the dark grey (48,48,48)"
    assert img.max() > 48, "the placeholder must carry its text"


def test_unreadable_frame_is_reported_and_not_black(tmp_path):
    from pathlib import Path
    p = Path(_frame(tmp_path / "000003.png"))
    break_idat_crc(p)
    img, status = make_grid_video.load_and_resize(str(p), 64, 48, frame_number=3)
    assert status == "unreadable"
    assert img.any(), "the I064 shape: an unreadable frame must not be all-zeros"
    assert (img == 48).any()
    assert img.max() > 48


def test_absent_and_unreadable_placeholders_do_not_look_alike(tmp_path):
    from pathlib import Path
    p = Path(_frame(tmp_path / "000003.png"))
    break_idat_crc(p)
    absent, _ = make_grid_video.load_and_resize(
        str(tmp_path / "gone.png"), 64, 48, frame_number=3)
    unreadable, _ = make_grid_video.load_and_resize(str(p), 64, 48, frame_number=3)
    assert not np.array_equal(absent, unreadable), \
        "'no frame' and 'unreadable' are different facts and must read differently"


def test_good_frame_returns_the_image(tmp_path):
    p = _frame(tmp_path / "000001.png", value=200)
    img, status = make_grid_video.load_and_resize(p, 64, 48)
    assert status == "ok"
    assert img.shape == (48, 64, 3)
    assert int(img[24, 32, 0]) == 200


# ── 2. the frame set: intersection by default, union under the flag ─────────

def test_default_frame_set_is_the_intersection():
    maps = {0: {1: "a1", 2: "a2", 3: "a3"}, 1: {2: "b2", 3: "b3"}}
    frames, absent = make_grid_video.compute_frame_set(maps)
    assert frames == [2, 3]


def test_fill_missing_frame_set_is_the_union():
    maps = {0: {1: "a1", 2: "a2", 3: "a3"}, 1: {2: "b2", 3: "b3"}}
    frames, absent = make_grid_video.compute_frame_set(maps, fill_missing=True)
    assert frames == [1, 2, 3]


def test_absent_is_counted_against_the_union_in_both_modes():
    """The default mode narrows the set silently; the count is what says so."""
    maps = {0: {1: "a1", 2: "a2", 3: "a3"}, 1: {2: "b2", 3: "b3"}}
    for fill in (False, True):
        frames, absent = make_grid_video.compute_frame_set(maps, fill_missing=fill)
        assert absent[0] == set(), f"cell 0 has every frame (fill={fill})"
        assert absent[1] == {1}, (
            f"cell 1 lacks frame 1 and must be counted for it (fill={fill}) — "
            "counting against the intersection would report 0"
        )


def test_no_synced_cells_yields_no_frame_set():
    assert make_grid_video.compute_frame_set({0: None}) == (None, {})


# ── 3. the exit policy, on synthetic tallies ────────────────────────────────
# tally rows are (cell_index, label, absent, unreadable).

def test_unreadable_anywhere_fails():
    assert make_grid_video.hole_exit_code([(0, "A", 0, 0), (1, "B", 0, 1)]) == 1


def test_unreadable_fails_even_under_a_generous_max_missing():
    assert make_grid_video.hole_exit_code([(0, "A", 0, 1)], max_missing=99) == 1


def test_absent_alone_passes_without_the_flag():
    """run-all starts each lane at its sensor's declared warm-up: absence is routine."""
    assert make_grid_video.hole_exit_code([(0, "A", 1, 0)]) == 0


def test_absent_fails_past_an_opt_in_threshold():
    assert make_grid_video.hole_exit_code([(0, "A", 1, 0)], max_missing=0) == 1
    assert make_grid_video.hole_exit_code([(0, "A", 1, 0)], max_missing=1) == 0
    assert make_grid_video.hole_exit_code([(0, "A", 2, 0)], max_missing=1) == 1


def test_a_clean_run_passes():
    assert make_grid_video.hole_exit_code([(0, "A", 0, 0)]) == 0
    assert make_grid_video.hole_exit_code([(0, "A", 0, 0)], max_missing=0) == 0


# ── 4. the call site ────────────────────────────────────────────────────────

def _write_cfg(tmp_path, cells, **extra):
    cfg = {"output": str(tmp_path / "out" / "overview.mp4"),
           "grid": "2x1", "cell": "64x48", "fps": 30, "cells": cells}
    cfg.update(extra)
    p = tmp_path / "grid.json"
    p.write_text(json.dumps(cfg))
    return p


def test_main_names_the_unreadable_cell_and_exits_1(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    a, _ = _lane(tmp_path, "rgb", [1, 2, 3])
    b, paths = _lane(tmp_path, "dvs", [1, 2, 3])
    break_idat_crc(Path(paths[1]))
    cfg = _write_cfg(tmp_path, [[str(a), "RGB"], [str(b), "DVS"]])

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--save-frames"])
    with pytest.raises(SystemExit) as e:
        make_grid_video.main()

    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "DVS" in out and "unreadable 1" in out, out
    assert (tmp_path / "out" / "overview.mp4").exists(), \
        "the video is still written: the counts are about honesty, not withholding"

    # The corrupt frame's cell is the placeholder, not zeros. Cell 1 is the
    # bottom half of a 2x1 grid; source frame index 1 lands on video frame 1.
    grid = cv2.imread(str(tmp_path / "out" / "overview_frames" / "000001.png"))
    cell_b = grid[48:96, 0:64]
    assert cell_b.any(), "the I064 shape, at the call site: not a black cell"
    assert (cell_b == 48).sum() > 100, "the dark-grey placeholder ground"


def test_main_counts_absence_against_the_union_and_still_exits_0(
        tmp_path, monkeypatch, capsys):
    a, _ = _lane(tmp_path, "rgb", [1, 2, 3])
    b, _ = _lane(tmp_path, "dvs", [2, 3])
    cfg = _write_cfg(tmp_path, [[str(a), "RGB"], [str(b), "DVS"]])

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--sync"])
    make_grid_video.main()

    out = capsys.readouterr().out
    assert "Common frames: 2" in out
    assert "absent 1" in out, (
        "the default mode narrows the set to the intersection; the absent count "
        "is the only thing that tells the operator what it dropped\n" + out)


def test_main_max_missing_opts_into_failing_on_absence(tmp_path, monkeypatch):
    a, _ = _lane(tmp_path, "rgb", [1, 2, 3])
    b, _ = _lane(tmp_path, "dvs", [2, 3])
    cfg = _write_cfg(tmp_path, [[str(a), "RGB"], [str(b), "DVS"]])

    monkeypatch.setattr("sys.argv",
                        ["grid-video", str(cfg), "--sync", "--max-missing", "0"])
    with pytest.raises(SystemExit) as e:
        make_grid_video.main()
    assert e.value.code == 1


def test_main_fill_missing_renders_the_union_with_placeholders(
        tmp_path, monkeypatch, capsys):
    a, _ = _lane(tmp_path, "rgb", [1, 2, 3])
    b, _ = _lane(tmp_path, "dvs", [2, 3])
    cfg = _write_cfg(tmp_path, [[str(a), "RGB"], [str(b), "DVS"]])

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--sync",
                                     "--fill-missing", "--save-frames"])
    make_grid_video.main()

    out = capsys.readouterr().out
    assert "All frames (fill-missing): 3 (range 1-3)" in out, out
    assert "absent 1" in out, out

    # Frame 1 exists only in cell A; cell B renders the placeholder for it.
    grid = cv2.imread(str(tmp_path / "out" / "overview_frames" / "000000.png"))
    cell_b = grid[48:96, 0:64]
    assert (cell_b == 48).sum() > 100, "cell B's frame 1 must be the placeholder"
    assert cell_b.max() > 48, "...carrying its 'no frame' text"


# ── how a hole names itself ─────────────────────────────────────────────────
# Under --sync a cell's frames carry logical frame numbers. Without it a cell
# plays its own files in order, and the list POSITION is not a frame number:
# labelling it "no frame 000000" invents one, which is exactly the kind of
# plausible-looking wrong answer this whole commit exists to stop.

def test_frame_label_is_the_frame_number_under_sync():
    assert make_grid_video.frame_label("/x/000007.png", [5, 6, 7], 2) == 7


def test_frame_label_names_the_file_without_sync():
    assert make_grid_video.frame_label("/x/000007.png", None, 0) == "000007"


def test_frame_label_marks_a_bare_index_as_one():
    assert make_grid_video.frame_label(None, None, 3) == "#3"


def test_a_bare_index_does_not_render_as_a_frame_number(tmp_path):
    """``#3`` and frame 3 are different claims and must not draw the same cell.

    (A stem that IS a zero-padded number renders identically to that number,
    which is correct: the label is faithful either way. The discriminator has
    to be a label that is not a frame number at all.)
    """
    gone = str(tmp_path / "gone.png")
    indexed, _ = make_grid_video.load_and_resize(gone, 64, 48, frame_number="#3")
    numbered, _ = make_grid_video.load_and_resize(gone, 64, 48, frame_number=3)
    assert not np.array_equal(indexed, numbered)


# ── usage errors, before any per-cell work ──────────────────────────────────

def test_negative_max_missing_is_a_usage_error(tmp_path, monkeypatch):
    """``0 > -1`` would otherwise fail every run, including a spotless one."""
    a, _ = _lane(tmp_path, "rgb", [1, 2, 3])
    cfg = _write_cfg(tmp_path, [[str(a), "RGB"]])
    monkeypatch.setattr("sys.argv",
                        ["grid-video", str(cfg), "--max-missing", "-1"])
    with pytest.raises(SystemExit) as e:
        make_grid_video.main()
    assert e.value.code == 2


def test_fill_missing_without_sync_is_a_usage_error(tmp_path, monkeypatch):
    """There is nothing to fill: unsync mode has no frame numbers to align on."""
    a, _ = _lane(tmp_path, "rgb", [1, 2, 3])
    cfg = _write_cfg(tmp_path, [[str(a), "RGB"]])
    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--fill-missing"])
    with pytest.raises(SystemExit) as e:
        make_grid_video.main()
    assert e.value.code == 2


# ── --check sees absence, and admits what it cannot see ─────────────────────
# --check reads no frames, so it knows the frame SETS but nothing about decode.
# Reporting "unreadable 0" there would be a claim it never tested.

def test_check_reports_absence_and_says_unreadable_is_unknown(
        tmp_path, monkeypatch, capsys):
    a, _ = _lane(tmp_path, "rgb", [1, 2, 3])
    b, _ = _lane(tmp_path, "dvs", [2, 3])
    cfg = _write_cfg(tmp_path, [[str(a), "RGB"], [str(b), "DVS"]])

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--sync", "--check"])
    make_grid_video.main()

    out = capsys.readouterr().out
    assert "absent 1" in out, out
    assert "unreadable unknown" in out, out
    assert not (tmp_path / "out" / "overview.mp4").exists()


def test_check_applies_max_missing(tmp_path, monkeypatch, capsys):
    """--check accepted --max-missing and silently ignored it (review finding 1)."""
    a, _ = _lane(tmp_path, "rgb", [1, 2, 3])
    b, _ = _lane(tmp_path, "dvs", [2, 3])
    cfg = _write_cfg(tmp_path, [[str(a), "RGB"], [str(b), "DVS"]])

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--sync",
                                     "--check", "--max-missing", "0"])
    with pytest.raises(SystemExit) as e:
        make_grid_video.main()

    assert e.value.code == 1
    assert "absent 1" in capsys.readouterr().out
