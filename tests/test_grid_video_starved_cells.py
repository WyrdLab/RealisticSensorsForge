"""Pins that ``grid-video`` refuses to render a cell that found no frames.

A cell whose directory is missing or empty renders black, and before this guard
``grid-video`` reported ``(empty)`` and exited 0 — so a capture whose analysis
silently produced nothing yielded a plausible-looking video that was mostly
black. Found in the field: a ``run-all`` that discovered no sensors still
created ``analysis_output/`` and left ``run_log.txt`` in it, so a caller
checking only that the directory existed saw success, and the resulting 2x2 had
three black cells and exit 0.

The distinction that has to survive: a cell with ``path: null`` is a
deliberately blank grid slot and is NOT an error. Only a cell that NAMES a path
and resolves to zero frames is.

As with ``test_grid_video_output_dir``, the load-bearing test is the CALL SITE
one: a pin on ``find_starved_cells`` alone stays green if ``main`` stops calling
it. ``test_main_exits_on_starved_cell`` asserts main exits non-zero AND that no
video was written.
"""
from __future__ import annotations

import json
import os

import pytest

from rsforge import make_grid_video


# ── the helper itself ───────────────────────────────────────────────────────

def test_named_path_with_no_frames_is_starved():
    assert make_grid_video.find_starved_cells([(0, "/nope", 0)]) == [(0, "/nope")]


def test_null_path_is_a_deliberate_blank_not_starved():
    # A 2x2 holding three sensors is a layout, not a fault.
    assert make_grid_video.find_starved_cells([(3, None, 0)]) == []


def test_populated_cells_are_not_starved():
    counts = [(0, "/a", 811), (1, "/b", 1), (2, None, 0)]
    assert make_grid_video.find_starved_cells(counts) == []


def test_reports_every_starved_cell_not_just_the_first():
    counts = [(0, "/a", 811), (1, "/b", 0), (2, "/c", 0), (3, None, 0)]
    assert make_grid_video.find_starved_cells(counts) == [(1, "/b"), (2, "/c")]


# ── the call site ───────────────────────────────────────────────────────────

def _write_cfg(tmp_path, cells, **extra):
    """A config whose output lands under tmp_path."""
    cfg = {"output": str(tmp_path / "out" / "overview.mp4"),
           "grid": "2x1", "cell": "64x48", "fps": 30, "cells": cells}
    cfg.update(extra)
    p = tmp_path / "grid.json"
    p.write_text(json.dumps(cfg))
    return p


def _populated_lane(tmp_path, name, n=3):
    import numpy as np
    import cv2
    d = tmp_path / name
    d.mkdir()
    for i in range(n):
        cv2.imwrite(str(d / f"{i:06d}.png"), np.full((48, 64, 3), 128, np.uint8))
    return str(d)


def test_main_exits_on_starved_cell(tmp_path, monkeypatch, capsys):
    good = _populated_lane(tmp_path, "rgb")
    missing = str(tmp_path / "analysis_output" / "dvs" / "polarity_frame")
    cfg = _write_cfg(tmp_path, [[good, "RGB"], [missing, "DVS"]])

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg)])
    with pytest.raises(SystemExit) as e:
        make_grid_video.main()

    assert e.value.code == 1
    out = capsys.readouterr().out
    assert missing in out, "the starved cell's path must be named"
    assert not (tmp_path / "out" / "overview.mp4").exists(), \
        "no video may be written when a cell is starved"


def _holes_block(out):
    """The closing per-cell hole summary, as a list of lines."""
    if "Frame holes" not in out:
        return []
    tail = out.split("Frame holes", 1)[1].splitlines()[1:]
    return [ln for ln in tail if ln.startswith("  Cell ")]


def test_main_renders_when_the_blank_cell_is_deliberate(tmp_path, monkeypatch,
                                                        capsys):
    good = _populated_lane(tmp_path, "rgb")
    cfg = _write_cfg(tmp_path, [[good, "RGB"], [None, "reserved"]])

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg)])
    make_grid_video.main()

    assert (tmp_path / "out" / "overview.mp4").exists()
    # A deliberately blank slot asked for no frames, so it can be missing none.
    # "absent 0, unreadable 0" against it is noise that trains the reader to
    # skim the block the block exists to be read.
    holes = _holes_block(capsys.readouterr().out)
    assert not any("reserved" in ln for ln in holes), holes


def test_allow_empty_cells_opts_back_in(tmp_path, monkeypatch, capsys):
    good = _populated_lane(tmp_path, "rgb")
    missing = str(tmp_path / "gone")
    cfg = _write_cfg(tmp_path, [[good, "RGB"], [missing, "DVS"]])

    monkeypatch.setattr("sys.argv",
                        ["grid-video", str(cfg), "--allow-empty-cells"])
    make_grid_video.main()

    assert (tmp_path / "out" / "overview.mp4").exists()
    # The cell IS black — but it is black because it found no frames at all,
    # not because a frame was absent or would not decode. "absent 0,
    # unreadable 0" would read as a clean bill of health for a cell that has
    # nothing in it.
    holes = _holes_block(capsys.readouterr().out)
    dvs = [ln for ln in holes if "DVS" in ln]
    assert dvs, holes
    assert "starved" in dvs[0], dvs
    assert "absent 0" not in dvs[0], dvs


def test_allow_empty_cells_works_from_the_config_too(tmp_path, monkeypatch):
    # The config is what gets frozen alongside a capture; a flag typed at launch
    # leaves no trace. Both spellings have to work.
    good = _populated_lane(tmp_path, "rgb")
    cfg = _write_cfg(tmp_path, [[good, "RGB"], [str(tmp_path / "gone"), "DVS"]],
                     allow_empty_cells=True)

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg)])
    make_grid_video.main()

    assert (tmp_path / "out" / "overview.mp4").exists()


def test_check_mode_renders_nothing_and_passes_when_healthy(tmp_path, monkeypatch):
    a = _populated_lane(tmp_path, "rgb")
    b = _populated_lane(tmp_path, "dvs")
    cfg = _write_cfg(tmp_path, [[a, "RGB"], [b, "DVS"]])

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--check"])
    make_grid_video.main()

    assert not (tmp_path / "out" / "overview.mp4").exists(), \
        "--check must not render"


def test_check_mode_exits_1_on_starved_cell(tmp_path, monkeypatch):
    good = _populated_lane(tmp_path, "rgb")
    cfg = _write_cfg(tmp_path, [[good, "RGB"], [str(tmp_path / "gone"), "DVS"]])

    monkeypatch.setattr("sys.argv", ["grid-video", str(cfg), "--check"])
    with pytest.raises(SystemExit) as e:
        make_grid_video.main()

    assert e.value.code == 1
