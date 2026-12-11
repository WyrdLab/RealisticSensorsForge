"""Guards for common.context -- TrackedActors' ``properties`` block and declared context.

RS ADR-0047 decision 3: ``properties`` and ``properties.rs.context`` are on
every new TrackedActors frame (``{}`` when nothing is declared), and the
reading rule is "read each frame as written; nothing carries forward" -- the
opposite of the delta-compressed ``actors[]``. A reader must tell four cases
apart: old capture without trackers (no ``properties``), old capture with
trackers (no ``rs``), new with nothing declared, new with values declared.

THE FIXTURE (``fixtures/context/ContextBoundary``) is 13 frames of the testbed's
ContextBoundary render, copied unchanged but for line endings (CRLF -> LF),
frame numbers kept: 26-29, 71-74, 95-97 and 117-118. The render declares
``trial=t01`` at frame 28, ``trial=t02`` + ``phase=settling`` at 73 and removes
``phase`` at 96; nothing is cleared at 117: it is where playback ends and the
key actors are destroyed, so 117 and 118 declare nothing. The slice holds each
change with a frame on both sides, and its kept numbering leaves real gaps
(29 -> 71, 74 -> 95, 97 -> 117). The other cases are built here from its
frame 26.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from rsforge.common.context import (ContextStretch, FrameProperties,
                                    context_stretches, read_properties)

FIX = Path(__file__).parent / "fixtures" / "context" / "ContextBoundary"
FIX_TA = FIX / "TrackedActors"
FRAMES = [26, 27, 28, 29, 71, 72, 73, 74, 95, 96, 97, 117, 118]
_ABSENT = object()


def _raw(n: int) -> dict:
    """A fixture frame read straight from disk, not through rsforge."""
    return json.loads((FIX_TA / f"{n:06d}.json").read_text())


def _end(n: int) -> int:
    return _raw(n)["capture_end_ns"]


def _write(root: Path, n: int, properties=_ABSENT, *, old_time=False) -> None:
    """Write frame ``n`` under ``root/TrackedActors``, built from fixture frame 26.

    ``properties`` replaces the block (``_ABSENT`` leaves the key out, as old
    captures without trackers did); ``old_time`` writes the pre-ADR-0034 time
    field (``timestamp_ns``) instead of the capture window.
    """
    rec = copy.deepcopy(_raw(26))
    rec["frame"] = n
    end = 1_000_000_000 + n * 33_333_335
    if old_time:
        del rec["capture_start_ns"], rec["capture_end_ns"]
        rec["timestamp_ns"] = end
    else:
        rec["capture_start_ns"] = rec["capture_end_ns"] = end
    if properties is _ABSENT:
        rec.pop("properties", None)
    else:
        rec["properties"] = properties
    ta = root / "TrackedActors"
    ta.mkdir(parents=True, exist_ok=True)
    (ta / f"{n:06d}.json").write_text(json.dumps(rec))


def _ctx(**values) -> dict:
    return {"rs": {"context": dict(values)}}


def _spans(stretches) -> list[tuple]:
    return [(s.key, s.value, s.first_frame, s.last_frame) for s in stretches]


# ── the real capture ─────────────────────────────────────────────────────────

def test_read_properties_gives_every_frame_its_own_block_and_time():
    got = read_properties(FIX)
    assert [fp.frame for fp in got] == FRAMES
    for fp in got:
        raw = _raw(fp.frame)
        assert fp.capture_end_ns == raw["capture_end_ns"], fp.frame
        assert fp.properties == raw["properties"], fp.frame


def test_real_capture_context_per_frame():
    ctx = {fp.frame: fp.context for fp in read_properties(FIX)}
    assert ctx[26] == ctx[27] == {}                     # new, nothing declared
    assert ctx[28] == ctx[72] == {"trial": "t01"}
    assert ctx[73] == ctx[95] == {"phase": "settling", "trial": "t02"}
    assert ctx[96] == ctx[97] == {"trial": "t02"}
    assert ctx[117] == ctx[118] == {}


def test_real_capture_stretches():
    """Every change in the render, and every gap in the slice, ends a stretch."""
    got = context_stretches(read_properties(FIX))
    assert got == [
        ContextStretch("trial", "t01", 28, 29, _end(28), _end(29)),
        ContextStretch("trial", "t01", 71, 72, _end(71), _end(72)),
        ContextStretch("phase", "settling", 73, 74, _end(73), _end(74)),
        ContextStretch("trial", "t02", 73, 74, _end(73), _end(74)),
        ContextStretch("phase", "settling", 95, 95, _end(95), _end(95)),
        ContextStretch("trial", "t02", 95, 97, _end(95), _end(97)),
    ]


def test_real_frames_renumbered_consecutive_make_one_stretch(tmp_path):
    """The other direction of the gap rule: the same four t01 frames with no
    gap between them are ONE stretch, so the split above is the gap's doing."""
    ta = tmp_path / "TrackedActors"
    ta.mkdir()
    for i, n in enumerate((28, 29, 71, 72)):
        shutil.copy(FIX_TA / f"{n:06d}.json", ta / f"{i:06d}.json")
    got = context_stretches(read_properties(tmp_path))
    assert got == [ContextStretch("trial", "t01", 0, 3, _end(28), _end(72))]


# ── old captures: no context, never an error, never a guess ──────────────────

def test_old_capture_without_properties_reads_as_no_context(tmp_path):
    for n in range(3):
        _write(tmp_path, n, old_time=True)
    got = read_properties(tmp_path)
    assert [(fp.frame, fp.properties, fp.context) for fp in got] == [
        (0, {}, None), (1, {}, None), (2, {}, None)]
    # the old time field still keys the frame (old TrackedActors: timestamp_ns)
    assert got[1].capture_end_ns == 1_000_000_000 + 33_333_335
    assert context_stretches(got) == []


def test_old_capture_with_trackers_only_reads_as_written(tmp_path):
    block = {"BP_MyTracker": {"speed": "3.5", "lap": "2"}}
    for n in range(3):
        _write(tmp_path, n, block)
    got = read_properties(tmp_path)
    assert [fp.properties for fp in got] == [block] * 3
    assert [fp.context for fp in got] == [None] * 3
    assert context_stretches(got) == []


def test_old_capture_with_a_tracker_named_rs_reads_as_no_context(tmp_path):
    """Before ADR-0047 reserved ``rs``, a project tracker could be named so:
    its object at ``properties.rs`` has no ``context`` key. An old capture is
    never an error (§6c): no context, and the block kept as written."""
    block = {"rs": {"speed": "3.5", "lap": "2"}, "BP_Other": {"x": "1"}}
    for n in range(2):
        _write(tmp_path, n, block)
    got = read_properties(tmp_path)
    assert [fp.properties for fp in got] == [block] * 2
    assert [fp.context for fp in got] == [None] * 2
    assert context_stretches(got) == []


def test_trackers_beside_context_are_kept_and_ignored_by_stretches(tmp_path):
    block = {"BP_MyTracker": {"speed": "3.5"}, **_ctx(trial="t07")}
    for n in range(2):
        _write(tmp_path, n, block)
    got = read_properties(tmp_path)
    assert got[0].properties == block
    assert _spans(context_stretches(got)) == [("trial", "t07", 0, 1)]


def test_no_tracked_actors_dir_is_empty(tmp_path):
    (tmp_path / "Actor" / "Sensor").mkdir(parents=True)
    assert read_properties(tmp_path) == []
    assert context_stretches([]) == []


# ── the stretch rules ────────────────────────────────────────────────────────

def test_gap_in_frame_numbers_ends_a_stretch(tmp_path):
    for n in (10, 11, 13, 14):
        _write(tmp_path, n, _ctx(trial="a"))
    assert _spans(context_stretches(read_properties(tmp_path))) == [
        ("trial", "a", 10, 11), ("trial", "a", 13, 14)]


def test_removed_key_ends_its_stretch_only(tmp_path):
    """Removing ``phase`` ends its stretch and not ``trial``'s; declaring it
    again with the same value starts a new stretch, never resumes the old."""
    for n, block in enumerate([_ctx(trial="a", phase="p"),
                               _ctx(trial="a", phase="p"),
                               _ctx(trial="a"), _ctx(trial="a"),
                               _ctx(trial="a", phase="p")]):
        _write(tmp_path, n, block)
    assert _spans(context_stretches(read_properties(tmp_path))) == [
        ("phase", "p", 0, 1), ("trial", "a", 0, 4), ("phase", "p", 4, 4)]


def test_changed_value_ends_a_stretch(tmp_path):
    for n, v in enumerate("aabb"):
        _write(tmp_path, n, _ctx(trial=v))
    assert _spans(context_stretches(read_properties(tmp_path))) == [
        ("trial", "a", 0, 1), ("trial", "b", 2, 3)]


@pytest.mark.parametrize("middle", [_ABSENT, {"BP_MyTracker": {}},
                                    _ctx()],
                         ids=["no-properties", "trackers-only", "empty-context"])
def test_nothing_carries_forward(tmp_path, middle):
    """A frame without the key ends the stretch, whatever form it takes: the
    value before it is not borrowed."""
    _write(tmp_path, 0, _ctx(trial="a"))
    _write(tmp_path, 1, middle)
    _write(tmp_path, 2, _ctx(trial="a"))
    assert _spans(context_stretches(read_properties(tmp_path))) == [
        ("trial", "a", 0, 0), ("trial", "a", 2, 2)]


def test_frames_past_999999_are_ordered_by_number(tmp_path):
    """RS pads frame numbers to AT LEAST six digits, so 1000000.json sorts
    before 999998.json as text; read in that order, the stretches refused the
    session as out of order. One value over the four frames is one stretch."""
    frames = (999998, 999999, 1000000, 1000001)
    for n in frames:
        _write(tmp_path, n, _ctx(trial="a"))
    assert sorted(p.name for p in (tmp_path / "TrackedActors").iterdir())[0] \
        == "1000000.json", "the text order this guards against"
    got = read_properties(tmp_path)
    assert [fp.frame for fp in got] == list(frames)
    assert _spans(context_stretches(got)) == [("trial", "a", 999998, 1000001)]


@pytest.mark.parametrize("encode", [
    lambda t: t.encode("utf-8"),
    lambda t: b"\xef\xbb\xbf" + t.encode("utf-8"),
    lambda t: b"\xff\xfe" + t.encode("utf-16-le"),
], ids=["utf-8", "utf-8-bom", "utf-16le-bom"])
def test_non_ascii_context_reads_from_any_encoding_rs_wrote(tmp_path, encode):
    """RS wrote a frame holding a non-ASCII character as UTF-16LE with a BOM
    (FFileHelper's AutoDetect) until it forced UTF-8 without one: both read,
    and equal. A UTF-8 BOM reads too (json.loads of bytes skips it)."""
    values = {"place": "caf\u00e9", "mood": "\U0001F600"}
    _write(tmp_path, 0, _ctx(**values))
    path = tmp_path / "TrackedActors" / "000000.json"
    text = json.dumps(json.loads(path.read_bytes()), ensure_ascii=False, indent="\t")
    path.write_bytes(encode(text))
    (fp,) = read_properties(tmp_path)
    assert fp.context == values


def test_stretches_refuse_frames_out_of_order():
    a = FrameProperties(5, 50, _ctx(trial="a"))
    b = FrameProperties(4, 40, _ctx(trial="a"))
    with pytest.raises(ValueError, match="out of order: 4 after 5"):
        context_stretches([a, b])
    with pytest.raises(ValueError, match="out of order: 5 after 5"):
        context_stretches([a, a])


# ── a malformed block is refused, naming the frame ───────────────────────────

@pytest.mark.parametrize("block, match", [
    ({"rs": "x"}, "frame 3: properties.rs is not an object"),
    ({"rs": {"context": ["trial"]}}, "frame 3: properties.rs.context is not an object"),
    ({"rs": {"context": "t01"}}, "frame 3: properties.rs.context is not an object"),
    ({"rs": {"context": {"trial": 7}}}, "frame 3: context values must be strings"),
    (["rs"], r"000003\.json: properties is not an object"),
])
def test_malformed_properties_raise(tmp_path, block, match):
    _write(tmp_path, 2, _ctx())
    _write(tmp_path, 3, block)
    with pytest.raises(ValueError, match=match):
        read_properties(tmp_path)


# ── the CLI ──────────────────────────────────────────────────────────────────

def _cli(monkeypatch, *argv):
    from rsforge.sensor_tools import context as cli
    monkeypatch.setattr("sys.argv", ["rsforge context", *argv])
    cli.main()


def _rows(out: str) -> list[list[str]]:
    """The table's rows split on exactly one tab, the key and value decoded."""
    assert out.endswith("\n")
    lines = out[:-1].split("\n")
    assert lines[0].split("\t") == ["key", "value", "first_frame", "last_frame",
                                    "first_capture_end_ns", "last_capture_end_ns"]
    rows = [line.split("\t") for line in lines[1:]]
    assert all(len(r) == 6 for r in rows), rows
    return [[json.loads(r[0]), json.loads(r[1]), *r[2:]] for r in rows]


def test_cli_prints_the_stretches(capsys, monkeypatch):
    _cli(monkeypatch, str(FIX))
    assert _rows(capsys.readouterr().out) == [
        [s.key, s.value, str(s.first_frame), str(s.last_frame),
         str(s.first_capture_end_ns), str(s.last_capture_end_ns)]
        for s in context_stretches(read_properties(FIX))]


def test_cli_row_is_one_line_whatever_the_value_holds(capsys, monkeypatch, tmp_path):
    """RS refuses only NUL and lone surrogates in a value: a tab or a newline
    written raw would split a row. Each row stays one line of six fields."""
    value = "a\tb\nc\r\"d\\ caf\u00e9 \U0001F600 \u2028e"
    for n in range(2):
        _write(tmp_path, n, _ctx(note=value, trial="t01"))
    _cli(monkeypatch, str(tmp_path))
    out = capsys.readouterr().out
    assert out.isascii()
    assert len(out.splitlines()) == 3        # no line break of any kind inside a row
    end0, end1 = (1_000_000_000 + n * 33_333_335 for n in range(2))
    assert _rows(out) == [["note", value, "0", "1", str(end0), str(end1)],
                          ["trial", "t01", "0", "1", str(end0), str(end1)]]


def test_cli_progress_goes_to_stderr(capsys, monkeypatch, tmp_path):
    for n in range(3):
        _write(tmp_path, n, _ctx(trial="t01"))
    _cli(monkeypatch, str(tmp_path))
    got = capsys.readouterr()
    assert "loading TrackedActors: 3/3" in got.err
    assert "loading" not in got.out
    assert len(_rows(got.out)) == 1


def test_cli_missing_path_exits_non_zero(capsys, monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as exit_:
        _cli(monkeypatch, str(tmp_path / "no_such_session"))
    assert exit_.value.code == 2
    got = capsys.readouterr()
    assert "no such directory" in got.err and got.out == ""


def test_cli_says_when_there_is_no_context(capsys, monkeypatch, tmp_path):
    from rsforge.sensor_tools import context as cli
    _write(tmp_path, 0)
    monkeypatch.setattr("sys.argv", ["rsforge context", str(tmp_path)])
    cli.main()
    assert "no declared context in 1 TrackedActors frame" in capsys.readouterr().out
