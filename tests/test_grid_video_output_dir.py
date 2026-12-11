"""Pins that ``grid-video`` creates its output directory before writing.

Neither encoder creates it, and the two disagree about complaining: cv2 reports
a closed writer, but ffmpeg's ``Popen`` succeeds — the binary exists; it is
ffmpeg that exits 1 on the missing directory — so ``open_video_writer`` returns
a live-looking writer and the first ``write()`` dies on a broken pipe, after
every frame has already been scanned.

The load-bearing test is the CALL SITE one: a pin on ``ensure_output_dir``
alone stays green if ``main`` stops calling it, which is the failure this repo
has already met twice. ``test_main_creates_missing_output_dir``
asserts the directory exists AT THE MOMENT ``open_video_writer`` is entered, so
it fails both if the call is removed and if it is moved after the writer opens.
"""
from __future__ import annotations

import json
import os

import pytest

from rsforge import make_grid_video


# ── the helper itself ───────────────────────────────────────────────────────

def test_creates_missing_parents(tmp_path):
    out = tmp_path / "a" / "b" / "c" / "out.mp4"
    make_grid_video.ensure_output_dir(str(out))
    assert out.parent.is_dir()


def test_idempotent_and_nondestructive(tmp_path):
    out = tmp_path / "a" / "out.mp4"
    make_grid_video.ensure_output_dir(str(out))
    keep = out.parent / "keep.txt"
    keep.write_text("untouched")
    make_grid_video.ensure_output_dir(str(out))
    assert keep.read_text() == "untouched"


def test_bare_filename_is_a_noop(tmp_path, monkeypatch):
    """No directory component -> resolves to the cwd, which already exists."""
    monkeypatch.chdir(tmp_path)
    make_grid_video.ensure_output_dir("overview.mp4")
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_path_component_that_is_a_file_exits_cleanly(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    with pytest.raises(SystemExit) as exc:
        make_grid_video.ensure_output_dir(str(blocker / "sub" / "out.mp4"))
    assert exc.value.code == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory mode bits")
def test_unwritable_parent_exits_cleanly(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        with pytest.raises(SystemExit) as exc:
            make_grid_video.ensure_output_dir(str(ro / "sub" / "out.mp4"))
        assert exc.value.code == 1
    finally:
        ro.chmod(0o755)


# ── the call site ───────────────────────────────────────────────────────────

class _Aborted(Exception):
    """Stops ``main`` at the writer; the run past this point needs an encoder."""


def test_main_creates_missing_output_dir(tmp_path, monkeypatch, capsys):
    """The directory must exist by the time the writer is opened.

    Fails if ``ensure_output_dir`` is dropped from ``main`` OR if it is called
    after ``open_video_writer`` — the ordering is the whole point.
    """
    out = tmp_path / "does" / "not" / "exist" / "overview.mp4"
    config = tmp_path / "grid.json"
    config.write_text(json.dumps({"output": str(out), "cells": []}))

    seen = {}

    def _spy(output, fps, width, height, **_settings):
        seen["dir_existed"] = os.path.isdir(os.path.dirname(output))
        raise _Aborted

    monkeypatch.setattr(make_grid_video, "open_video_writer", _spy)
    monkeypatch.setattr("sys.argv", ["rsforge grid-video", str(config)])

    with pytest.raises(_Aborted):
        make_grid_video.main()

    assert seen["dir_existed"], (
        "output directory did not exist when open_video_writer was called"
    )
    assert out.parent.is_dir()
