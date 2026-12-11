"""Pins ``grid-video``'s encoder settings and how its video writer is chosen.

The ffmpeg writer encodes with libx264 at ``-preset veryfast -crf 23`` unless
``--x264-preset`` / ``--crf`` (or the config's ``x264_preset`` / ``crf``) say
otherwise; it was ``ultrafast`` / 18 until 2026-11-30, and a downstream
project copying the videos found them too large. A bad value is refused
before any frame is read. The ffmpeg run is the one on PATH; when there is
none or it fails to start, the cv2/mp4v writer is used and one Warning says
so and why. No test here needs a real ffmpeg except the last, which is
skipped without one: the others capture the ``Popen`` arguments.
"""
from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rsforge import make_grid_video


N_FRAMES = 4


def build_config(root: Path, **settings) -> Path:
    """One animated 32x24 cell of ``N_FRAMES`` frames at 10 fps; its config."""
    d = root / "lane"
    d.mkdir()
    for n in range(N_FRAMES):
        cv2.imwrite(str(d / f"{n:06d}.png"),
                    np.full((24, 32, 3), (n * 40, 100, 200), np.uint8))
    cfg = {"output": str(root / "out" / "overview.mp4"), "grid": "1x1",
           "cell": "32x24", "fps": 10, "cells": [[str(d), "Lane"]], **settings}
    c = root / "grid.json"
    c.write_text(json.dumps(cfg))
    return c


class _FakeProc:
    """Stands in for the ffmpeg process: takes the frames, leaves an empty file."""

    def __init__(self, args, stdin=None):
        self.args = args
        self.stdin = io.BytesIO()

    def wait(self):
        Path(self.args[-1]).write_bytes(b"")
        return 0


PATH_FFMPEG = "/usr/bin/ffmpeg"


def _capture_popen(monkeypatch):
    """Record the argument list of every ``Popen`` grid-video makes."""
    calls = []

    def popen(args, stdin=None):
        calls.append(list(args))
        return _FakeProc(args, stdin)

    monkeypatch.setattr(make_grid_video.subprocess, "Popen", popen)
    monkeypatch.setattr(make_grid_video.shutil, "which",
                        lambda name: PATH_FFMPEG if name == "ffmpeg" else None)
    return calls


def _main(monkeypatch, cfg: Path, *extra) -> int:
    monkeypatch.setattr("sys.argv", ["rsforge grid-video", str(cfg), *extra])
    try:
        make_grid_video.main()
    except SystemExit as e:
        return e.code
    return 0


def _option(args, name):
    return args[args.index(name) + 1]


# ── 1. the settings reach ffmpeg's command line ─────────────────────────────

def test_defaults_are_veryfast_and_crf_23(tmp_path, monkeypatch):
    calls = _capture_popen(monkeypatch)
    assert _main(monkeypatch, build_config(tmp_path)) == 0
    (args,) = calls
    assert args[0] == PATH_FFMPEG
    assert _option(args, "-c:v") == "libx264"
    assert _option(args, "-preset") == "veryfast"
    assert _option(args, "-crf") == "23"


def test_flags_set_preset_and_crf(tmp_path, monkeypatch):
    calls = _capture_popen(monkeypatch)
    assert _main(monkeypatch, build_config(tmp_path),
                 "--crf", "18", "--x264-preset", "ultrafast") == 0
    (args,) = calls
    assert _option(args, "-preset") == "ultrafast"
    assert _option(args, "-crf") == "18"


def test_config_sets_them_and_flags_override_the_config(tmp_path, monkeypatch):
    calls = _capture_popen(monkeypatch)
    cfg = build_config(tmp_path, crf=30, x264_preset="slow")
    assert _main(monkeypatch, cfg) == 0
    assert _option(calls[-1], "-preset") == "slow"
    assert _option(calls[-1], "-crf") == "30"

    assert _main(monkeypatch, cfg, "--crf", "0", "--x264-preset", "medium") == 0
    assert _option(calls[-1], "-preset") == "medium"
    assert _option(calls[-1], "-crf") == "0"


@pytest.mark.parametrize("crf", ["0", "51"])
def test_crf_bounds_are_accepted(tmp_path, monkeypatch, crf):
    calls = _capture_popen(monkeypatch)
    assert _main(monkeypatch, build_config(tmp_path), "--crf", crf) == 0
    assert _option(calls[-1], "-crf") == crf


# ── 2. a bad value is refused before any frame is read ──────────────────────

@pytest.mark.parametrize("extra, settings, word", [
    (["--crf", "52"], {}, "crf"),
    (["--crf", "-1"], {}, "crf"),
    ([], {"crf": 60}, "crf"),
    ([], {"crf": 23.5}, "crf"),
    ([], {"crf": "23"}, "crf"),
    ([], {"crf": True}, "crf"),
    (["--x264-preset", "turbo"], {}, "preset"),
    ([], {"x264_preset": "Fast"}, "preset"),
])
def test_bad_setting_is_refused_before_any_frame_is_read(
        tmp_path, monkeypatch, capsys, extra, settings, word):
    calls = _capture_popen(monkeypatch)
    reads = []
    monkeypatch.setattr(make_grid_video, "load_and_resize",
                        lambda *a, **k: reads.append(a))
    monkeypatch.setattr(make_grid_video, "place_cells",
                        lambda *a, **k: reads.append(a))

    code = _main(monkeypatch, build_config(tmp_path, **settings), *extra)

    assert code == 2
    assert word in capsys.readouterr().err
    assert reads == [] and calls == []


# ── 3. the cv2 fallback says so, once, and why ──────────────────────────────

def _fallback_run(tmp_path, monkeypatch, capsys):
    """Run main on the cv2 writer; return its stdout and the Warning lines."""
    assert _main(monkeypatch, build_config(tmp_path)) == 0
    out = capsys.readouterr().out
    warnings = [ln for ln in out.splitlines()
                if ln.startswith("  Warning:") and "cv2/mp4v" in ln]
    assert "encoder=cv2/mp4v..." in out
    assert (tmp_path / "out" / "overview.mp4").stat().st_size > 0
    return out, warnings


def test_fallback_warns_once_when_no_ffmpeg_is_found(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(make_grid_video.shutil, "which", lambda name: None)
    out, warnings = _fallback_run(tmp_path, monkeypatch, capsys)
    assert len(warnings) == 1, out
    assert "no ffmpeg was found on PATH" in warnings[0]
    assert "failed to start" not in warnings[0]
    assert "single-threaded" in warnings[0]
    assert "several times larger" in warnings[0]
    assert "install it and put it on PATH" in warnings[0]
    assert "pip" not in warnings[0] and "uv " not in warnings[0]
    assert out.index("encoder=cv2/mp4v") < out.index(warnings[0])


def test_fallback_warns_once_when_ffmpeg_fails_to_start(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(make_grid_video.shutil, "which",
                        lambda name: "/opt/broken/ffmpeg")

    def popen(args, stdin=None):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(make_grid_video.subprocess, "Popen", popen)
    out, warnings = _fallback_run(tmp_path, monkeypatch, capsys)
    assert len(warnings) == 1, out
    assert "/opt/broken/ffmpeg" in warnings[0]
    assert "failed to start" in warnings[0]
    assert "no ffmpeg was found" not in warnings[0]


def test_ffmpeg_prints_no_warning(tmp_path, monkeypatch, capsys):
    _capture_popen(monkeypatch)
    assert _main(monkeypatch, build_config(tmp_path)) == 0
    assert "Warning" not in capsys.readouterr().out


# ── 4. the option list, the help text and the writer's return shape ─────────

def test_preset_list_is_libx264s_ten_names():
    assert make_grid_video.X264_PRESETS == (
        "ultrafast", "superfast", "veryfast", "faster", "fast",
        "medium", "slow", "slower", "veryslow", "placebo")


def test_help_shows_the_defaults_and_that_cv2_ignores_both(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["rsforge grid-video", "--help"])
    with pytest.raises(SystemExit):
        make_grid_video.main()
    text = " ".join(capsys.readouterr().out.split())
    crf_help = text[text.rindex("--crf N"):text.rindex("--x264-preset NAME")]
    preset_help = text[text.rindex("--x264-preset NAME"):]
    assert "(default: 23)" in crf_help
    assert "(default: veryfast)" in preset_help
    for part in (crf_help, preset_help):
        assert "Ignored by the cv2/mp4v fallback writer" in part


def test_open_video_writer_returns_three_values_when_cv2_cannot_open(
        tmp_path, monkeypatch):
    monkeypatch.setattr(make_grid_video.shutil, "which", lambda name: None)
    result = make_grid_video.open_video_writer(
        str(tmp_path / "no" / "such" / "dir" / "out.mp4"), 10, 32, 24,
        preset="veryfast", crf=23)
    assert result == (None, None, None)


# ── 5. a real ffmpeg writes a video that holds every frame ──────────────────

@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not on PATH")
def test_real_ffmpeg_writes_every_frame(tmp_path, monkeypatch, capsys):
    cfg = build_config(tmp_path)
    assert _main(monkeypatch, cfg) == 0
    assert "encoder=ffmpeg/libx264" in capsys.readouterr().out

    cap = cv2.VideoCapture(str(tmp_path / "out" / "overview.mp4"))
    assert cap.isOpened()
    frames = 0
    while cap.read()[0]:
        frames += 1
    cap.release()
    assert frames == N_FRAMES
