"""Unit guards for common.tracked_actors -- finding and reading TrackedActors/.

The finder and the concurrent reader moved here from fusion.actors so that
readers outside fusion share them (``common`` never imports ``fusion``);
fusion.actors' own tests still pin the stream it builds from them.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from rsforge.common import tracked_actors

FIX = Path(__file__).parent / "fixtures" / "captures" / "SimpleSceneOBB"


def test_find_tracked_actors_dir_in_fixture():
    got = tracked_actors.find_tracked_actors_dir(FIX)
    assert got == FIX / "SensorSystem" / "TrackedActors"


# ── find_tracked_actors_dir: the walk must be pruned (2026-08-21) ───────────
#
# This was an unbounded rglob over the whole capture. Pruning discovery's three
# walks moved the owner's 100k-frame stall HERE rather than ending it -- the
# same defect in a different costume, found only because the run hung a second
# time. Measured on the real series0 capture: 1.988s unpruned vs 0.047s pruned
# (42x), and that capture's analysis_output is 88% of its tree; the owner's is
# large enough that a bare `find` over it did not finish in five minutes.

def test_find_tracked_actors_dir_ignores_analysis_output(tmp_path):
    """A TrackedActors under analysis_output/ is derived output, not input."""
    cap = tmp_path / "SensorSystem"
    (cap / "TrackedActors").mkdir(parents=True)
    (cap / "analysis_output" / "fusion" / "annotate" / "TrackedActors").mkdir(parents=True)
    assert tracked_actors.find_tracked_actors_dir(cap) == cap / "TrackedActors", \
        "the copy under analysis_output must not be found (and must not raise ambiguity)"


def test_find_tracked_actors_dir_does_not_descend_into_sensors(tmp_path):
    """A sensor's children are its output streams, never a session export."""
    cap = tmp_path / "SensorSystem"
    (cap / "TrackedActors").mkdir(parents=True)
    sensor = cap / "BP_Actor" / "SceneCaptureSensor"
    sensor.mkdir(parents=True)
    (sensor / "sensor_config.json").write_text(json.dumps({"sensor_type": "x"}))
    (sensor / "TrackedActors").mkdir()
    assert tracked_actors.find_tracked_actors_dir(cap) == cap / "TrackedActors"


def test_find_tracked_actors_dir_does_not_walk_analysis_output(tmp_path, monkeypatch):
    """Not just 'ignores the result' -- it must never ENTER that subtree."""
    cap = tmp_path / "SensorSystem"
    (cap / "TrackedActors").mkdir(parents=True)
    deep = cap / "analysis_output" / "fusion" / "annotate" / "BP_Actor" / "Sensor"
    deep.mkdir(parents=True)

    walked = []
    real_walk = tracked_actors.os.walk

    def spy(top, *a, **k):
        for row in real_walk(top, *a, **k):
            walked.append(str(row[0]))
            yield row

    monkeypatch.setattr(tracked_actors.os, "walk", spy)
    tracked_actors.find_tracked_actors_dir(cap)
    assert walked, "the walk never ran — this guard would pass vacuously"
    assert not any("analysis_output" in w for w in walked), \
        "the walk entered analysis_output — pruning is not applied"


def test_find_tracked_actors_dir_still_raises_on_two_real_ones(tmp_path):
    """The ambiguity guard must survive the pruning rewrite."""
    cap = tmp_path / "SensorSystem"
    (cap / "TrackedActors").mkdir(parents=True)
    (cap / "sub" / "TrackedActors").mkdir(parents=True)
    with pytest.raises(ValueError, match="multiple TrackedActors"):
        tracked_actors.find_tracked_actors_dir(cap)


def test_find_tracked_actors_dir_absent_returns_none(tmp_path):
    cap = tmp_path / "SensorSystem"
    cap.mkdir()
    assert tracked_actors.find_tracked_actors_dir(cap) is None


# ── read_tracked_actors: which files, in what order, and where progress goes ──

def _frames(ta: Path, names) -> None:
    ta.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        (ta / name).write_text(json.dumps({"capture_start_ns": i, "capture_end_ns": 100 + i}))


def test_read_orders_by_frame_number_not_file_name(tmp_path):
    """Past 999,999 the stem grows a digit: as text 1000000 sorts first."""
    _frames(tmp_path, ["1000001.json", "999998.json", "1000000.json", "999999.json"])
    got = tracked_actors.read_tracked_actors(tmp_path, lambda rec, end: end)
    assert list(got) == [999998, 999999, 1000000, 1000001]
    assert got == {999998: 101, 999999: 103, 1000000: 102, 1000001: 100}


def test_read_skips_stems_that_are_not_frame_numbers(tmp_path):
    """``isdecimal``, the canonical rule: ``²`` passes ``isdigit`` and crashes ``int()``."""
    _frames(tmp_path, ["000001.json", "\u00b2.json", "notes.json", "000002.json"])
    got = tracked_actors.read_tracked_actors(tmp_path, lambda rec, end: end)
    assert list(got) == [1, 2]


def test_read_prints_progress_only_to_the_stream_given(tmp_path, capsys):
    _frames(tmp_path, ["000000.json", "000001.json"])
    tracked_actors.read_tracked_actors(tmp_path, lambda rec, end: end)
    assert capsys.readouterr() == ("", "")
    stream = io.StringIO()
    tracked_actors.read_tracked_actors(tmp_path, lambda rec, end: end, progress=stream)
    assert "loading TrackedActors: 2/2" in stream.getvalue()
    assert capsys.readouterr() == ("", "")


def test_parse_error_names_the_file(tmp_path):
    _frames(tmp_path, ["000000.json", "000007.json"])

    def parse(rec, end):
        if end == 101:
            raise ValueError("bad record")
        return end

    with pytest.raises(ValueError, match=r"000007\.json: bad record"):
        tracked_actors.read_tracked_actors(tmp_path, parse)
