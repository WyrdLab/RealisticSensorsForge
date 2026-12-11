"""rsforge unpack --recover: every whole file of a packed file that was cut off or damaged.

What a recovery must give back is worked out here WITHOUT the code under
test: the record boundaries by walking the file's opcode and length fields,
and the files each chunk and attachment holds through mcap's own reader, the
whole file's summary and the third-party ROS 2 decoder (for pictures). Every recording is made up in a temp folder.
"""
import errno
import json
import os
import shutil
import struct
import sys
import zlib
from pathlib import Path

import pytest
import zstandard
from mcap.data_stream import RecordBuilder
from mcap.reader import make_reader
from mcap.records import Attachment, Channel, Chunk, Message, Metadata
from mcap.stream_reader import StreamReader, breakup_chunk
from mcap_ros2.decoder import DecoderFactory

from rsforge.sensor_tools import pack as pk
from tests.test_pack import T0, _flip, _png, _put, _summary, _tree, _write, recording  # noqa: F401  (a fixture)

STEP = 33_333_333


@pytest.fixture
def small(tmp_path):
    """Three frames: TrackedActors, FrameCosts, a picture and a depth sensor, whole-recording files, the marker."""
    r = tmp_path / "Small"
    _put(r, ".rs_session", b"marker\n")
    for n in range(3):
        t = T0 + n * STEP
        _put(r, f"TrackedActors/{n:06d}.json", {"frame": n, "capture_end_ns": t, "actors": []})
        _put(r, f"FrameCosts/{n:06d}.json", {"frame": n})
        for s in ("RGB", "Depth"):
            _put(r, f"H/{s}/metadata/{n:06d}.json", {"frame": n, "capture_end_ns": t})
        _put(r, f"H/RGB/rgb/{n:06d}.png", _png(n))
        _put(r, f"H/Depth/raw/{n:06d}.exr", bytes([n]) * (40 + n))
    for s in ("RGB", "Depth"):
        _put(r, f"H/{s}/sensor_config.json", {"sensor_type": s})
    _put(r, "H/Depth/imu_data.csv", b"frame,ax\n0,1.0\n")
    return r


def _records(path):
    """Every top-level record of the data section as (start, end, opcode), by its opcode and length fields."""
    data = path.read_bytes()
    out, at = [], 8
    while True:
        opcode, length = data[at], struct.unpack_from("<Q", data, at + 1)[0]
        out.append((at, at + 9 + length, opcode))
        if opcode == 0x0F:                     # DataEnd
            return out
        at += 9 + length


def _holdings(path):
    """Per chunk and attachment, in file order: (start, end, {recording path: bytes}), read through mcap."""
    summary = _summary(path)
    topics = {c.id: c.topic for c in summary.channels.values()}
    pictures = {c.id for c in summary.channels.values() if c.schema_id}
    schema_of = {c.id: c.schema_id for c in summary.channels.values()}
    decoders = DecoderFactory()
    chunks = sorted(summary.chunk_indexes, key=lambda c: c.chunk_start_offset)
    out = []
    with open(path, "rb") as f:
        records = [r for r in StreamReader(f, emit_chunks=True).records if isinstance(r, Chunk)]
    for index, chunk in zip(chunks, records):
        files = {}
        for m in breakup_chunk(chunk):
            if isinstance(m, Message):
                folder, _, ext = topics[m.channel_id].rpartition(".")
                rel = f"{folder}/{m.sequence:06d}.{ext}" if folder else f"{m.sequence:06d}.{ext}"
                files[rel] = (bytes(decoders.decoder_for("cdr", summary.schemas[schema_of[m.channel_id]])(m.data).data)
                              if m.channel_id in pictures else m.data)
        out.append((index.chunk_start_offset, index.chunk_start_offset + index.chunk_length, files))
    with open(path, "rb") as f:
        for index, a in zip(summary.attachment_indexes, make_reader(f).iter_attachments()):
            out.append((index.offset, index.offset + index.length, {a.name: a.data}))
    return sorted(out, key=lambda h: h[0])


def _expected(holdings, cut):
    """What a recovery of the file's first ``cut`` bytes gives back: whole chunks and attachments, no marker."""
    want = {}
    for start, end, files in holdings:
        if end <= cut:
            want.update(files)
    want.pop(".rs_session", None)
    return want


def _pack_small(small, tmp_path, monkeypatch, compression, chunk_size):
    monkeypatch.setattr(pk, "CHUNK_SIZE", chunk_size)
    out = tmp_path / f"small_{compression}.mcap"
    pk.pack(small, out, compression=compression, verify=True)
    return out


def _cut(path, length, to):
    to.write_bytes(path.read_bytes()[:length])
    return to


# ── a cut at every byte length ──────────────────────────────────────────────

@pytest.mark.parametrize("compression", ["zstd", "none"])
def test_a_cut_at_every_byte_length(small, tmp_path, monkeypatch, compression):
    whole = _pack_small(small, tmp_path, monkeypatch, compression, chunk_size=300)
    original = _tree(small)
    holdings = _holdings(whole)
    records = _records(whole)
    boundaries = {start for start, _, _ in records}
    data_end = records[-1]
    first_beyond_header = records[1]
    assert sum(1 for *_, op in records if op == 0x06) >= 4               # several chunks to cut through
    data = whole.read_bytes()
    before = 0
    for length in range(len(data) + 1):
        cut = tmp_path / "cut.mcap"
        cut.write_bytes(data[:length])
        out = tmp_path / f"r{length}"
        want = _expected(holdings, length)
        if length < first_beyond_header[1]:
            with pytest.raises(pk.PackError, match="nothing was written"):
                pk.recover(cut, out)
            assert not out.exists() and not Path(f"{out}.partial").exists() and not want
            continue
        report = pk.recover(cut, out)
        got = _tree(out)
        assert got == want, length                                     # equal bytes, nothing extra
        assert ".rs_session" not in got and report["marker_left_out"] == (length >= _marker_end(holdings))
        assert len(got) >= before, length                              # never falls as the cut moves later
        before = len(got)
        stop = report["stopped"]
        if length >= data_end[1]:
            assert stop["reason"] == "data-end" and stop["offset"] == data_end[0]
            assert report["complete"] is True and report["everything_but_the_marker"] is True
        elif length in boundaries:
            assert stop == {"offset": length, "reason": "end-of-file",
                            "detail": f"the file ends at {length}, between two records"}, length
        else:
            start = max(b for b in boundaries if b < length)
            assert stop["offset"] == start and stop["reason"] == "cut-inside-record", length
        assert not Path(f"{out}.partial").exists()
        report_files = report["messages"] + report["attachments"]
        assert report_files == report["files"] == len(got)
        shutil.rmtree(out)
    assert got == {k: v for k, v in original.items() if k != ".rs_session"}


def _marker_end(holdings):
    return next(end for _, end, files in holdings if ".rs_session" in files)


def test_a_cut_inside_a_chunk_gives_back_nothing_of_it(small, tmp_path, monkeypatch):
    whole = _pack_small(small, tmp_path, monkeypatch, "zstd", chunk_size=300)
    chunk = _a_middle_chunk(whole)
    start, end = chunk.chunk_start_offset, chunk.chunk_start_offset + chunk.chunk_length
    files = next(h[2] for h in _holdings(whole) if h[0] == start)
    for length in (start + 9, (start + end) // 2, end - 1):
        report = pk.recover(_cut(whole, length, tmp_path / "c.mcap"), tmp_path / f"x{length}")
        assert files and not set(files) & set(_tree(tmp_path / f"x{length}"))
        assert report["stopped"] == {**report["stopped"], "offset": start, "reason": "cut-inside-record"}


# ── what the layout's order leaves at each kind of cut ──────────────────────

def test_a_cut_in_the_trackedactors_chunks_gives_trackedactors_only(small, tmp_path, monkeypatch):
    whole = _pack_small(small, tmp_path, monkeypatch, "zstd", chunk_size=100)
    holdings = _holdings(whole)
    ta = [h for h in holdings if any(rel.startswith("TrackedActors/") for rel in h[2])]
    assert len(ta) >= 2
    report = pk.recover(_cut(whole, ta[1][1] - 3, tmp_path / "c.mcap"), tmp_path / "x")
    assert set(_tree(tmp_path / "x")) == set(ta[0][2]) and all(r.startswith("TrackedActors/") for r in ta[0][2])
    assert report["reached"] == {"attachments": False, "rs_recording": False, "data_end": False}
    assert report["stated"] is None and report["complete"] is None


def test_a_cut_in_the_message_chunks_gives_every_trackedactors_file_and_no_attachment(small, tmp_path):
    whole = tmp_path / "w.mcap"
    pk.pack(small, whole)
    first_attachment = min(i.offset for i in _summary(whole).attachment_indexes)
    report = pk.recover(_cut(whole, first_attachment - 1, tmp_path / "c.mcap"), tmp_path / "x")
    got = _tree(tmp_path / "x")
    assert sorted(r for r in got if r.startswith("TrackedActors/")) == [f"TrackedActors/{n:06d}.json" for n in range(3)]
    assert not any(r.endswith("sensor_config.json") or r.endswith(".csv") for r in got)
    assert report["attachments"] == 0 and report["reached"]["attachments"] is False
    assert any("no attachment was reached" in n for n in report["notes"])


# ── damage: recovery stops at the damaged record ────────────────────────────

def _stops_at(path, tmp_path, start, reasons):
    holdings = _holdings_of_original(path)
    report = pk.recover(path, tmp_path / "x")
    assert report["stopped"]["offset"] == start and report["stopped"]["reason"] in reasons, report["stopped"]
    assert _tree(tmp_path / "x") == _expected(holdings, start)
    return report


_ORIGINALS = {}


def _holdings_of_original(path):
    return _ORIGINALS[path]


def _damage_ready(small, tmp_path, monkeypatch, compression="none"):
    whole = _pack_small(small, tmp_path, monkeypatch, compression, chunk_size=300)
    _ORIGINALS[whole] = _holdings(whole)
    return whole


def _a_middle_chunk(path):
    chunks = sorted(_summary(path).chunk_indexes, key=lambda c: c.chunk_start_offset)
    return chunks[len(chunks) // 2]


def test_a_flipped_byte_in_a_chunk(small, tmp_path, monkeypatch):
    whole = _damage_ready(small, tmp_path, monkeypatch)                 # no compression: only the CRC sees it
    chunk = _a_middle_chunk(whole)
    _flip(whole, chunk.chunk_start_offset + chunk.chunk_length - 30)
    _stops_at(whole, tmp_path, chunk.chunk_start_offset, {"crc"})


def test_a_flipped_byte_in_a_compressed_chunk(small, tmp_path, monkeypatch):
    whole = _damage_ready(small, tmp_path, monkeypatch, "zstd")
    chunk = _a_middle_chunk(whole)
    _flip(whole, chunk.chunk_start_offset + chunk.chunk_length - 30)
    _stops_at(whole, tmp_path, chunk.chunk_start_offset, {"crc", "unreadable"})


def test_a_flipped_byte_in_an_attachment(small, tmp_path, monkeypatch):
    whole = _damage_ready(small, tmp_path, monkeypatch)
    index = next(i for i in _summary(whole).attachment_indexes if i.name == "H/Depth/imu_data.csv")
    _flip(whole, index.offset + index.length - 6)                      # a byte of the data, before the CRC
    report = _stops_at(whole, tmp_path, index.offset, {"crc"})
    assert report["attachments"] == 0                                  # .rs_session is the only one before it


@pytest.mark.parametrize("byte,reason", [(1, "unreadable"), (7, "cut-inside-record")])
def test_a_flipped_byte_in_a_record_s_length_field(small, tmp_path, monkeypatch, byte, reason):
    whole = _damage_ready(small, tmp_path, monkeypatch)
    chunk = _a_middle_chunk(whole)
    _flip(whole, chunk.chunk_start_offset + byte)                      # a low or a high byte of the length
    _stops_at(whole, tmp_path, chunk.chunk_start_offset, {reason})


def test_a_flipped_byte_in_an_attachment_s_length_field(small, tmp_path, monkeypatch):
    whole = _damage_ready(small, tmp_path, monkeypatch)
    index = next(i for i in _summary(whole).attachment_indexes if i.name == "H/Depth/imu_data.csv")
    _flip(whole, index.offset + 1)
    _stops_at(whole, tmp_path, index.offset, {"unreadable", "cut-inside-record"})


def test_a_chunk_that_stores_no_crc_stops_the_reading(tmp_path):
    topics = ["A/S/metadata.json"]
    _write(tmp_path / "nocrc.mcap", topics, [(topics[0], 1, 10, b"{}")], [("A/S/sensor_config.json", b"{}")],
           enable_crcs=False)
    with pytest.raises(pk.PackError, match="no file can be given back .*stores no CRC.*nothing was written"):
        pk.recover(tmp_path / "nocrc.mcap", tmp_path / "x")
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial").exists()


def test_a_damaged_metadata_record_is_reported_by_the_data_section_crc(small, tmp_path, monkeypatch):
    whole = _damage_ready(small, tmp_path, monkeypatch)
    index = _summary(whole).metadata_indexes[0]
    _flip(whole, index.offset + index.length - 2)                      # inside its last value
    report = pk.recover(whole, tmp_path / "x")
    assert report["stopped"]["reason"] == "data-end" and "FAILS" in report["stopped"]["detail"]
    assert _tree(tmp_path / "x") == {k: v for k, v in _tree(small).items() if k != ".rs_session"}


# ── a whole file ────────────────────────────────────────────────────────────

def test_a_whole_file_gives_back_everything_but_the_marker(recording, tmp_path):
    pk.pack(recording, tmp_path / "w.mcap")
    report = pk.recover(tmp_path / "w.mcap", tmp_path / "x")
    assert _tree(tmp_path / "x") == {k: v for k, v in _tree(recording).items() if k != ".rs_session"}
    assert report["complete"] is True and report["everything_but_the_marker"] is True
    assert report["marker_left_out"] is True and report["stated"] == {"messages": "56", "attachments": "4"}
    assert report["stopped"] == {"offset": _records(tmp_path / "w.mcap")[-1][0], "reason": "data-end",
                                 "detail": "the data section's CRC matches"}
    assert report["channels"]["Host/RGB/rgb.png"] == {"frames": 8, "first": 0, "last": 7}
    group = report["last_time_group"]
    assert group["whole"] is True and group["may_be_cut"] == [] and group["frames"] == [7]
    assert report["part"] is False and report["filter"] is None


def test_counts_that_disagree_make_complete_false(tmp_path):
    topics = ["A/S/metadata.json"]
    _write(tmp_path / "w.mcap", topics, [(topics[0], 1, 10, b"{}")], [("A/S/sensor_config.json", b"{}")],
           counts=(2, 1))
    report = pk.recover(tmp_path / "w.mcap", tmp_path / "x")
    assert report["stated"] == {"messages": "2", "attachments": "1"}
    assert report["complete"] is False and report["everything_but_the_marker"] is False


# ── the last time group ─────────────────────────────────────────────────────

def _staggered(tmp_path):
    """Frames 0..5: H/A every frame, H/Early frames 0..2 only, H/Late frames 3..5 only; TrackedActors; the marker."""
    r = tmp_path / "Stag"
    _put(r, ".rs_session", b"marker\n")
    for n in range(6):
        t = T0 + n * STEP
        _put(r, f"TrackedActors/{n:06d}.json", {"capture_end_ns": t})
        for s, on in (("A", True), ("Early", n <= 2), ("Late", n >= 3)):
            if on:
                _put(r, f"H/{s}/metadata/{n:06d}.json", {"capture_end_ns": t})
                _put(r, f"H/{s}/raw/{n:06d}.exr", bytes([n]) * 9)
    for s in ("A", "Early", "Late"):
        _put(r, f"H/{s}/sensor_config.json", {})
    return r


A, A_RAW = "H/A/metadata.json", "H/A/raw.exr"
EARLY, EARLY_RAW = "H/Early/metadata.json", "H/Early/raw.exr"
LATE, LATE_RAW = "H/Late/metadata.json", "H/Late/raw.exr"


@pytest.fixture
def staggered(tmp_path, monkeypatch):
    """The staggered recording packed with one message per chunk; and the end of each message's chunk."""
    monkeypatch.setattr(pk, "CHUNK_SIZE", 1)
    whole = tmp_path / "stag.mcap"
    pk.pack(_staggered(tmp_path), whole, verify=True)
    ends = {}
    for _, end, files in _holdings(whole):
        for rel in files:
            ends[rel] = end
    return whole, ends


def _group(staggered, tmp_path, cut):
    whole, _ = staggered
    report = pk.recover(_cut(whole, cut, tmp_path / "c.mcap"), tmp_path / f"x{cut}")
    assert not any("cut in the middle" in n for n in report["notes"])
    return report, report["last_time_group"]


def test_a_cut_after_a_whole_time_group(staggered, tmp_path):
    _, ends = staggered
    report, group = _group(staggered, tmp_path, ends["H/Late/raw/000004.exr"])
    assert group.pop("may_miss_unseen_channels") is True and _not_whole_note(report)
    assert group == {"stream": "other", "time_ns": T0 + 4 * STEP, "time_s": pk._seconds(T0 + 4 * STEP),
                     "frames": [4], "last_topic": LATE_RAW, "whole": False, "in_order": True,
                     "has": [A_RAW, LATE_RAW], "may_be_cut": [], "not_at_this_time": [EARLY_RAW]}
    assert report["last_whole_stream"] == "other" and report["stop_in"] == ["other", "after_messages"]
    assert {k: (v["messages"], v["whole"], v["last_frame"]) for k, v in report["streams"].items()} == {
        "tracked_actors": (6, True, 5), "json": (12, True, 5), "other": (10, False, 4)}


def test_a_cut_inside_a_time_group(staggered, tmp_path):
    _, ends = staggered
    report, group = _group(staggered, tmp_path, ends["H/A/raw/000004.exr"])
    # Early has no frame 4 at all, but sorts after the last message: the report can only say "may".
    assert (group["frames"], group["has"], group["may_be_cut"], group["not_at_this_time"]) == (
        [4], [A_RAW], [EARLY_RAW, LATE_RAW], [])
    assert _not_whole_note(report) and any("each channel in may_be_cut was seen earlier" in n for n in report["notes"])


def test_a_cut_inside_an_early_time_group(staggered, tmp_path):
    _, ends = staggered
    report, group = _group(staggered, tmp_path, ends["H/A/metadata/000001.json"])
    assert (group["stream"], group["frames"], group["has"], group["may_be_cut"], group["not_at_this_time"]) == (
        "json", [1], [A], [EARLY], [])


def test_a_cut_before_a_time_group(staggered, tmp_path):
    _, ends = staggered
    _, group = _group(staggered, tmp_path, ends["H/Late/raw/000003.exr"])     # just before frame 4's group
    assert (group["frames"], group["has"], group["may_be_cut"], group["not_at_this_time"]) == (
        [3], [A_RAW, LATE_RAW], [], [EARLY_RAW])


def test_after_the_message_chunks_the_last_group_is_whole(staggered, tmp_path):
    whole, _ = staggered
    first_attachment = min(i.offset + i.length for i in _summary(whole).attachment_indexes)
    report, group = _group(staggered, tmp_path, first_attachment)
    assert report["reached"]["attachments"] is True and report["stop_in"] == ["after_messages"]
    assert all(v["whole"] for v in report["streams"].values())
    assert (group["stream"], group["frames"], group["whole"], group["has"], group["may_be_cut"],
            group["not_at_this_time"]) == ("other", [5], True, [A_RAW, LATE_RAW], [], [EARLY_RAW])
    assert any("is whole" in n for n in report["notes"]) and not _not_whole_note(report)
    assert group["may_miss_unseen_channels"] is False


def _not_whole_note(report):
    return any("may not be whole" in n and "cannot be named" in n and "listed in may_be_cut or not" in n
               for n in report["notes"])


def test_a_cut_in_the_first_time_group_says_what_it_cannot_know(staggered, tmp_path):
    _, ends = staggered
    report, group = _group(staggered, tmp_path, ends["H/A/metadata/000000.json"])
    assert (group["frames"], group["has"], group["may_be_cut"], group["not_at_this_time"]) == (
        [0], [A], [], [])
    assert group["may_miss_unseen_channels"] is True and _not_whole_note(report)


def test_a_cut_where_a_sensor_starts_says_what_it_cannot_know(tmp_path, monkeypatch):
    monkeypatch.setattr(pk, "CHUNK_SIZE", 1)
    r = tmp_path / "Starts"
    for n in range(4):
        t = T0 + n * STEP
        for s, on in (("A", True), ("B", n >= 2)):
            if on:
                _put(r, f"H/{s}/metadata/{n:06d}.json", {"capture_end_ns": t})
                _put(r, f"H/{s}/raw/{n:06d}.exr", bytes([n]) * 9)
    for s in "AB":
        _put(r, f"H/{s}/sensor_config.json", {})
    pk.pack(r, tmp_path / "w.mcap", verify=True)
    end = next(e for _, e, files in _holdings(tmp_path / "w.mcap") if "H/A/raw/000002.exr" in files)
    report = pk.recover(_cut(tmp_path / "w.mcap", end, tmp_path / "c.mcap"), tmp_path / "x")
    group = report["last_time_group"]
    assert (group["frames"], group["has"], group["may_be_cut"]) == ([2], [A_RAW], [])   # H/B's raw starts here
    assert group["may_miss_unseen_channels"] is True and _not_whole_note(report)


def test_trackedactors_alone_gives_a_time_group_of_its_own_stream(staggered, tmp_path):
    _, ends = staggered
    report, group = _group(staggered, tmp_path, ends["TrackedActors/000005.json"])
    assert report["messages"] == 6 and report["last_whole_stream"] == "tracked_actors"
    assert report["stop_in"] == ["tracked_actors", "json", "other", "after_messages"]
    assert group == {"stream": "tracked_actors", "time_ns": T0 + 5 * STEP, "time_s": pk._seconds(T0 + 5 * STEP),
                     "frames": [5], "last_topic": "TrackedActors.json", "whole": False, "in_order": True,
                     "has": ["TrackedActors.json"], "may_be_cut": [], "not_at_this_time": [],
                     "may_miss_unseen_channels": False}


# ── what a cut in each stream leaves, said plainly ──────────────────────────

def _frame_files(tree, folder):
    return sorted(int(rel.rpartition("/")[2][:6]) for rel in tree if rel.rpartition("/")[0] == folder)


def _check_streams_against(report, got, original):
    """Every per-stream statement of the report holds against the files given back and the original."""
    def of(tree, k):
        return [rel for rel in tree if rel != ".rs_session" and pk._FRAME_NAME.fullmatch(rel.rpartition("/")[2])
                and pk._stream(pk._topic(rel.rpartition("/")[0], rel.rpartition(".")[2])) == k]
    for k, name in enumerate(pk.STREAMS):
        about = report["streams"][name]
        assert about["messages"] == len(of(got, k)), name
        if about["whole"]:
            assert sorted(of(got, k)) == sorted(of(original, k)), name
    assert not any("up to" in n for n in report["notes"])


@pytest.mark.parametrize("cut_after,last_whole,stop_in,counts", [
    ("TrackedActors/000002.json", "tracked_actors", ["tracked_actors", "json", "other", "after_messages"],
     {"tracked_actors": (3, False, 2), "json": (0, False, None), "other": (0, False, None)}),
    ("H/A/metadata/000004.json", "json", ["json", "other", "after_messages"],
     {"tracked_actors": (6, True, 5), "json": (9, False, 4), "other": (0, False, None)}),
    ("H/A/raw/000002.exr", "other", ["other", "after_messages"],
     {"tracked_actors": (6, True, 5), "json": (12, True, 5), "other": (5, False, 2)})])
def test_a_cut_in_each_stream_says_what_it_left(staggered, tmp_path, cut_after, last_whole, stop_in, counts):
    whole, ends = staggered
    report, group = _group(staggered, tmp_path, ends[cut_after])
    got = _tree(tmp_path / f"x{ends[cut_after]}")
    assert got == _expected(_holdings(whole), ends[cut_after])
    assert report["last_whole_stream"] == group["stream"] == last_whole and report["stop_in"] == stop_in
    assert {k: (v["messages"], v["whole"], v["last_frame"]) for k, v in report["streams"].items()} == counts
    _check_streams_against(report, got, _tree(_staggered(tmp_path / "again")))
    assert f"the last whole message chunk read is of the {last_whole} stream; the stop lies " + " or ".join(
        "after the message chunks" if w == "after_messages" else f"in the {w} stream" for w in stop_in) in \
        report["notes"]


# ── each stream ONE chunk, as in a real recording: a cut chunk cannot say its stream ──

@pytest.fixture
def one_chunk_each(tmp_path):
    """The staggered recording packed at the real chunk size: one chunk per stream; the offsets of the records."""
    whole = tmp_path / "one.mcap"
    pk.pack(_staggered(tmp_path), whole, verify=True)
    chunks = sorted((c.chunk_start_offset, c.chunk_start_offset + c.chunk_length)
                    for c in _summary(whole).chunk_indexes)
    assert len(chunks) == 3
    first_attachment = min(i.offset for i in _summary(whole).attachment_indexes)
    return whole, chunks, first_attachment


ALL = ["tracked_actors", "json", "other", "after_messages"]


@pytest.mark.parametrize("where,last_whole,stop_in,whole_streams", [
    ("json chunk start", "tracked_actors", ALL, []),
    ("inside the json chunk", "tracked_actors", ALL[:3], []),
    ("other chunk start", "json", ALL[1:], ["tracked_actors"]),
    ("inside the other chunk", "json", ALL[1:3], ["tracked_actors"]),
    ("first attachment start", "other", ALL[2:], ["tracked_actors", "json"]),
    ("inside the first attachment", "other", ALL[3:], ["tracked_actors", "json", "other"])])
def test_a_cut_where_each_stream_is_one_chunk(one_chunk_each, tmp_path, where, last_whole, stop_in, whole_streams):
    whole, chunks, attachment = one_chunk_each
    at = {"json chunk start": chunks[1][0], "inside the json chunk": chunks[1][0] + 100,
          "other chunk start": chunks[2][0], "inside the other chunk": chunks[2][0] + 100,
          "first attachment start": attachment, "inside the first attachment": attachment + 20}[where]
    report = pk.recover(_cut(whole, at, tmp_path / "c.mcap"), tmp_path / "x")
    got = _tree(tmp_path / "x")
    assert got == _expected(_holdings(whole), at)
    assert report["last_whole_stream"] == last_whole and report["stop_in"] == stop_in
    assert [k for k, v in report["streams"].items() if v["whole"]] == whole_streams
    _check_streams_against(report, got, _tree(_staggered(tmp_path / "again")))
    for name in pk.STREAMS:                    # a stream is said to be cut only where the stop may lie
        said = [n for n in report["notes"] if n.startswith(f"the {name} stream ")]
        assert said == [] or ("came back whole" in said[0]) == (name in whole_streams)
        assert said == [] or ("may be cut" in said[0]) == (name in stop_in)


def test_a_cut_inside_the_only_trackedactors_chunk_gives_back_nothing(one_chunk_each, tmp_path):
    whole, chunks, _ = one_chunk_each
    with pytest.raises(pk.PackError, match="holds no whole record beyond its header .*nothing was written"):
        pk.recover(_cut(whole, chunks[0][0] + 100, tmp_path / "c.mcap"), tmp_path / "x")


def test_the_last_message_is_reported_by_frame_and_time_not_as_a_range(tmp_path, monkeypatch):
    """World time restarts: frame 5 comes before frames 1 and 2 in time; nothing says "up to"."""
    monkeypatch.setattr(pk, "CHUNK_SIZE", 1)
    r = tmp_path / "Restart"
    for n, t in ((5, 100), (1, 200), (2, 300)):
        _put(r, f"TrackedActors/{n:06d}.json", {"capture_end_ns": t})
        _put(r, f"H/A/metadata/{n:06d}.json", {"capture_end_ns": t})
        _put(r, f"H/A/raw/{n:06d}.exr", bytes([n]) * 9)
    _put(r, "H/A/sensor_config.json", {})
    pk.pack(r, tmp_path / "w.mcap", verify=True)
    end = next(e for _, e, files in _holdings(tmp_path / "w.mcap") if "H/A/raw/000001.exr" in files)
    report = pk.recover(_cut(tmp_path / "w.mcap", end, tmp_path / "c.mcap"), tmp_path / "x")
    other = report["streams"]["other"]                     # frames 5 and 1 came back: the last is 1, not 5
    assert (other["messages"], other["last_frame"], other["last_time_ns"]) == (2, 1, 200)
    assert "the other stream may be cut: 2 files came back; the last given back is frame 1 at 0.000000200 s" \
        in report["notes"]
    assert not any("up to" in n for n in report["notes"])


def test_a_stream_after_a_later_one_makes_the_report_untrusted(tmp_path):
    raw = Channel(id=2, schema_id=0, topic="A/S/raw.bin", message_encoding="bin", metadata={})
    path = _raw(tmp_path / "f.mcap", _chunk(_bytes(raw) + _msg(1, channel=2)), _first_chunk())
    report = pk.recover(path, tmp_path / "x")
    group = report["last_time_group"]
    assert group["in_order"] is False and group["order_problem"] == (
        "A/S/metadata.json frame 1 (json stream) follows a message of the other stream")
    assert any("cannot be trusted" in n for n in report["notes"])


def test_messages_out_of_order_make_the_time_group_untrusted(tmp_path):
    topics = ["A/S/metadata.json", "B/S/metadata.json"]
    _write(tmp_path / "f.mcap", topics, [(topics[1], 1, 20, b"{}"), (topics[0], 1, 10, b"{}")])
    report = pk.recover(tmp_path / "f.mcap", tmp_path / "x")
    group = report["last_time_group"]
    assert group["in_order"] is False and "A/S/metadata.json frame 1 at 10 ns follows" in group["order_problem"]
    assert any("cannot be trusted" in n for n in report["notes"])


# ── refused: a foreign file, a header alone ─────────────────────────────────

def test_a_foreign_header_is_refused(tmp_path):
    _write(tmp_path / "f.mcap", ["A/S/metadata.json"], [("A/S/metadata.json", 1, 10, b"{}")], layout="other/1")
    with pytest.raises(pk.PackError, match=r"not a rs-recording/1 file \(its header's library is b'other/1'\); "
                                           r"nothing was written"):
        pk.recover(tmp_path / "f.mcap", tmp_path / "x")
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial").exists()


@pytest.mark.parametrize("data", [b"", b"\x89MCAP0\r", b"not an mcap file at all", b"\x89MCAP0\r\n\x02" + b"\0" * 20])
def test_no_magic_or_no_header_is_refused(tmp_path, data):
    (tmp_path / "f.mcap").write_bytes(data)
    with pytest.raises(pk.PackError, match="not a packed recording.*nothing was written"):
        pk.recover(tmp_path / "f.mcap", tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_a_header_alone_is_refused(small, tmp_path):
    pk.pack(small, tmp_path / "w.mcap")
    header_end = _records(tmp_path / "w.mcap")[0][1]
    for length in (header_end, header_end + 5):
        with pytest.raises(pk.PackError, match="holds no whole record beyond its header.*nothing was written"):
            pk.recover(_cut(tmp_path / "w.mcap", length, tmp_path / "c.mcap"), tmp_path / "x")
        assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial").exists()


@pytest.mark.parametrize("name", ["../evil.json", "a/../../evil.json", "/tmp/evil.json"])
def test_a_name_that_would_leave_the_folder_stops_with_a_refusal(tmp_path, name):
    topics = ["A/S/metadata.json"]
    _write(tmp_path / "f.mcap", topics, [(topics[0], 1, 10, b"{}")], [(name, b"{}"), ("zz.json", b"{}")])
    with pytest.raises(pk.PackError, match=r"leave the folder.*1 files were written to .*x\.partial"):
        pk.recover(tmp_path / "f.mcap", tmp_path / "x")
    assert not (tmp_path / "x").exists() and _tree(tmp_path / "x.partial") == {"A/S/metadata/000001.json": b"{}"}
    assert not (tmp_path / "evil.json").exists()


def test_a_foreign_topic_stops_with_a_refusal(tmp_path):
    _write(tmp_path / "f.mcap", ["A/S/metadata"], [("A/S/metadata", 1, 10, b"{}")])
    with pytest.raises(pk.PackError, match="a topic this layout does not write.*nothing was written"):
        pk.recover(tmp_path / "f.mcap", tmp_path / "x")


@pytest.mark.skipif(os.name == "nt", reason="these names collide with the marker on Windows")
def test_a_marker_under_another_spelling_is_refused(tmp_path):
    topics = ["A/S/metadata.json"]
    _write(tmp_path / "f.mcap", topics, [(topics[0], 1, 10, b"{}")], [(".RS_SESSION", b"m")])
    with pytest.raises(pk.PackError, match="a session marker under another spelling"):
        pk.recover(tmp_path / "f.mcap", tmp_path / "x")
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial" / ".RS_SESSION").exists()


# ── <folder>.partial, as for extract ────────────────────────────────────────

def test_an_existing_partial_folder_is_refused(small, tmp_path):
    pk.pack(small, tmp_path / "w.mcap")
    (tmp_path / "x.partial").mkdir()
    with pytest.raises(pk.PackError, match=r"x\.partial exists"):
        pk.recover(tmp_path / "w.mcap", tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_a_folder_that_is_not_empty_is_refused(small, tmp_path):
    pk.pack(small, tmp_path / "w.mcap")
    _put(tmp_path, "x/keep.txt", b"mine")
    with pytest.raises(pk.PackError, match="not an empty folder"):
        pk.recover(tmp_path / "w.mcap", tmp_path / "x")
    assert _tree(tmp_path / "x") == {"keep.txt": b"mine"}


def test_an_empty_target_is_filled_and_no_partial_is_left(small, tmp_path):
    pk.pack(small, tmp_path / "w.mcap")
    (tmp_path / "x").mkdir()
    pk.recover(tmp_path / "w.mcap", tmp_path / "x")
    assert len(_tree(tmp_path / "x")) == len(_tree(small)) - 1 and not (tmp_path / "x.partial").exists()


def test_files_are_written_into_the_partial_folder(small, tmp_path, monkeypatch):
    pk.pack(small, tmp_path / "w.mcap")
    seen = []
    real = pk._create
    monkeypatch.setattr(pk, "_create", lambda folder, rel, data: (seen.append(Path(folder).name),
                                                                  real(folder, rel, data)))
    pk.recover(tmp_path / "w.mcap", tmp_path / "x")
    assert seen and set(seen) == {"x.partial"}


# ── errors: reading becomes a stopping point, writing is not swallowed ──────

def test_a_write_error_is_not_swallowed(small, tmp_path, monkeypatch):
    pk.pack(small, tmp_path / "w.mcap")

    def full(folder, rel, data):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(pk, "_create", full)
    with pytest.raises(OSError) as e:
        pk.recover(tmp_path / "w.mcap", tmp_path / "x")
    assert not isinstance(e.value, pk.PackError) and e.value.errno == errno.ENOSPC


def test_a_read_error_is_a_stopping_point(small, tmp_path, monkeypatch):
    whole = _damage_ready(small, tmp_path, monkeypatch)
    chunk = _a_middle_chunk(whole)

    class Failing:
        """The packed file, whose reads fail from the middle chunk's data on."""

        def __init__(self, path):
            self.f = open(path, "rb")

        def read(self, n):
            if self.f.tell() + n > chunk.chunk_start_offset + 40:
                raise OSError(errno.EIO, "Input/output error")
            return self.f.read(n)

        def seek(self, *a):
            return self.f.seek(*a)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()
    monkeypatch.setattr(pk, "_open_packed", Failing)
    report = _stops_at(whole, tmp_path, chunk.chunk_start_offset, {"read-error"})
    assert "Input/output error" in report["stopped"]["detail"]


# ── the command line, and unpack without the flag ───────────────────────────

def test_unpack_without_the_flag_still_refuses_a_cut_off_file(small, tmp_path, monkeypatch, capsys):
    pk.pack(small, tmp_path / "w.mcap")
    cut = _cut(tmp_path / "w.mcap", (tmp_path / "w.mcap").stat().st_size // 2, tmp_path / "c.mcap")
    with pytest.raises(pk.PackError, match="cut off or not a packed recording"):
        pk.unpack(cut, tmp_path / "x")
    monkeypatch.setattr(sys, "argv", ["rsforge unpack", str(cut), str(tmp_path / "y")])
    with pytest.raises(SystemExit) as e:
        pk.main_unpack()
    assert e.value.code == 1 and "cut off or not a packed recording" in capsys.readouterr().err
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()


def test_cli_unpack_recover(small, tmp_path, monkeypatch, capsys):
    pk.pack(small, tmp_path / "w.mcap")
    data = (tmp_path / "w.mcap").read_bytes()
    cut = _cut(tmp_path / "w.mcap", len(data) // 2, tmp_path / "c.mcap")
    monkeypatch.setattr(sys, "argv", ["rsforge unpack", str(cut), str(tmp_path / "x"), "--recover"])
    pk.main_unpack()
    report = json.loads(capsys.readouterr().out)
    assert report["files"] == len(_tree(tmp_path / "x")) > 0 and report["stopped"]["reason"] == "cut-inside-record"
    monkeypatch.setattr(sys, "argv", ["rsforge unpack", str(cut), str(tmp_path / "x"), "--recover"])
    with pytest.raises(SystemExit) as e:
        pk.main_unpack()
    assert e.value.code == 1 and capsys.readouterr().err.startswith("refused:")


def test_a_message_on_a_channel_the_file_has_not_defined_is_refused(tmp_path):
    path = tmp_path / "f.mcap"
    with open(path, "wb") as f:
        w = pk.Writer(f, enable_data_crcs=True)
        w.start(library="rs-recording/1")
        good = w.register_channel("A/S/metadata.json", "json", 0)
        w.add_message(good, log_time=10, data=b"{}", publish_time=10, sequence=1)
        w.add_message(good + 7, log_time=20, data=b"{}", publish_time=20, sequence=2)
        w.finish()
    with pytest.raises(pk.PackError, match=r"a message on channel \d+, which the file has not defined; "
                                           r"1 files were written"):
        pk.recover(path, tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_a_foreign_schema_is_refused(tmp_path):
    path = tmp_path / "f.mcap"
    with open(path, "wb") as f:
        w = pk.Writer(f, enable_data_crcs=True)
        w.start(library="rs-recording/1")
        schema = w.register_schema("other_msgs/msg/Picture", "ros2msg", b"uint8[] data\n")
        pic = w.register_channel("A/S/rgb.png", "cdr", schema)
        w.add_message(pic, log_time=10, data=pk.wrap_picture(_png(1), 10, "A"), publish_time=10, sequence=1)
        w.finish()
    with pytest.raises(pk.PackError, match="nothing was written"):
        pk.recover(path, tmp_path / "x")
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial").exists()


def test_a_file_that_holds_only_the_marker_gives_back_nothing_and_is_refused(tmp_path):
    _write(tmp_path / "f.mcap", attachments=[(".rs_session", b"m")])
    with pytest.raises(pk.PackError, match=r"no file can be given back \(reading stopped at \d+: the data "
                                           r"section's CRC matches\); nothing was written"):
        pk.recover(tmp_path / "f.mcap", tmp_path / "x")
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial").exists()


def test_a_read_error_in_the_header_is_a_plain_refusal(small, tmp_path, monkeypatch):
    pk.pack(small, tmp_path / "w.mcap")

    class Failing:
        """The packed file, whose reads fail after its magic."""

        def __init__(self, path):
            self.f = open(path, "rb")

        def read(self, n):
            if self.f.tell() >= 8:
                raise OSError(errno.EIO, "Input/output error")
            return self.f.read(n)

        def seek(self, *a):
            return self.f.seek(*a)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()
    monkeypatch.setattr(pk, "_open_packed", Failing)
    with pytest.raises(pk.PackError, match="cannot read .*Input/output error; nothing was written"):
        pk.recover(tmp_path / "w.mcap", tmp_path / "x")
    assert not (tmp_path / "x").exists()


# ── files built record by record: what a chunk, the header and the data section may hold ──

def _bytes(record):
    builder = RecordBuilder()
    record.write(builder)
    return builder.end()


def _rec(opcode, body):
    return bytes([opcode]) + struct.pack("<Q", len(body)) + body


def _chunk(inner, compression=b"", data=None, pad=b""):
    """A chunk record holding the record bytes ``inner``, its CRC right; ``pad`` is extra bytes its length counts."""
    data = inner if data is None else data
    return _rec(0x06, struct.pack("<QQQI", 0, 0, len(inner), zlib.crc32(inner)) + struct.pack("<I", len(compression))
                + compression + struct.pack("<Q", len(data)) + data + pad)


def _raw(path, *records, library=pk.LAYOUT, header_pad=b""):
    """The magic, a header, then ``records``: a prefix of a file, as a cut leaves one (no DataEnd, no footer)."""
    header = struct.pack("<I", 0) + struct.pack("<I", len(library)) + library.encode() + header_pad
    path.write_bytes(b"\x89MCAP0\r\n" + _rec(0x01, header) + b"".join(records))
    return path


CH = Channel(id=1, schema_id=0, topic="A/S/metadata.json", message_encoding="json", metadata={})


def _msg(n, channel=1):
    return _bytes(Message(channel_id=channel, sequence=n, log_time=10 * n, publish_time=10 * n, data=b"{}"))


def _att(name, data=b"{}"):
    return _bytes(Attachment(create_time=0, log_time=0, name=name, media_type="application/json", data=data))


def _first_chunk():
    return _chunk(_bytes(CH) + _msg(1))


def _recovered(path, tmp_path):
    report = pk.recover(path, tmp_path / "x")
    return report, sorted(_tree(tmp_path / "x"))


def test_the_raw_builder_gives_a_file_that_recovers(tmp_path):
    path = _raw(tmp_path / "f.mcap", _first_chunk(), _chunk(_msg(2)), _att("A/S/sensor_config.json"))
    report, files = _recovered(path, tmp_path)
    assert files == ["A/S/metadata/000001.json", "A/S/metadata/000002.json", "A/S/sensor_config.json"]
    assert report["stopped"]["reason"] == "end-of-file"


@pytest.mark.parametrize("inner", ["attachment", "metadata", "opcode 0x80"])
def test_a_record_that_does_not_belong_in_a_chunk_stops_at_that_chunk(tmp_path, inner):
    stray = {"attachment": _att("z.json"), "metadata": _bytes(Metadata(name="m", metadata={})),
             "opcode 0x80": _rec(0x80, b"abc")}[inner]
    second = _chunk(_msg(2) + stray)
    path = _raw(tmp_path / "f.mcap", _first_chunk(), second, _att("A/S/sensor_config.json"))
    report, files = _recovered(path, tmp_path)
    at = len(path.read_bytes()) - len(second) - len(_att("A/S/sensor_config.json"))
    assert report["stopped"]["offset"] == at and report["stopped"]["reason"] == "unexpected-record"
    assert files == ["A/S/metadata/000001.json"]                     # nothing of the second chunk


def test_a_channel_defined_again_with_other_content_stops(tmp_path):
    other = Channel(id=1, schema_id=0, topic="B/S/metadata.json", message_encoding="json", metadata={})
    second = _chunk(_bytes(other) + _msg(2))
    path = _raw(tmp_path / "f.mcap", _first_chunk(), second)
    report, files = _recovered(path, tmp_path)
    assert report["stopped"]["reason"] == "foreign" and "channel 1 again" in report["stopped"]["detail"]
    assert files == ["A/S/metadata/000001.json"]


def test_a_channel_defined_again_with_the_same_content_is_fine(tmp_path):
    path = _raw(tmp_path / "f.mcap", _first_chunk(), _chunk(_bytes(CH) + _msg(2)))
    _, files = _recovered(path, tmp_path)
    assert files == ["A/S/metadata/000001.json", "A/S/metadata/000002.json"]


@pytest.mark.parametrize("compression", [b"lz4", b"brotli"])
def test_a_compression_this_layout_does_not_write_stops(tmp_path, compression):
    path = _raw(tmp_path / "f.mcap", _first_chunk(), _chunk(_msg(2), compression=compression))
    report, files = _recovered(path, tmp_path)
    assert report["stopped"]["reason"] == "foreign" and files == ["A/S/metadata/000001.json"]


def test_a_chunk_that_does_not_decompress_stops(tmp_path):
    path = _raw(tmp_path / "f.mcap", _first_chunk(), _chunk(_msg(2), compression=b"zstd", data=b"not zstd"))
    report, files = _recovered(path, tmp_path)
    assert report["stopped"]["reason"] == "unreadable" and files == ["A/S/metadata/000001.json"]


def test_any_decoder_error_is_a_stop_not_a_traceback(tmp_path, monkeypatch):
    inner = _msg(2)
    path = _raw(tmp_path / "f.mcap", _first_chunk(), _chunk(inner, compression=b"zstd", data=zstandard.compress(inner)))

    def broken(data, max_output_size=0):
        raise RuntimeError("a decoder's own error")
    monkeypatch.setattr(pk.zstandard, "decompress", broken)
    report, files = _recovered(path, tmp_path)
    assert report["stopped"]["reason"] == "unreadable" and "RuntimeError" in report["stopped"]["detail"]
    assert files == ["A/S/metadata/000001.json"]


def test_an_unknown_top_level_record_stops_it_is_not_skipped(tmp_path):
    path = _raw(tmp_path / "f.mcap", _first_chunk(), _rec(0x80, b"user record"), _att("A/S/sensor_config.json"))
    report, files = _recovered(path, tmp_path)
    assert report["stopped"]["reason"] == "unexpected-record" and files == ["A/S/metadata/000001.json"]


def test_a_chunk_whose_fields_do_not_fill_its_length_stops(tmp_path):
    second = _chunk(_msg(2), pad=b"\0\0\0\0")
    path = _raw(tmp_path / "f.mcap", _first_chunk(), second, _att("A/S/sensor_config.json"))
    report, files = _recovered(path, tmp_path)
    assert report["stopped"]["reason"] == "unreadable" and files == ["A/S/metadata/000001.json"]


def test_an_attachment_whose_fields_do_not_fill_its_length_stops(tmp_path):
    att = _att("A/S/sensor_config.json")
    padded = att[:1] + struct.pack("<Q", len(att) - 9 + 4) + att[9:] + b"\0\0\0\0"
    path = _raw(tmp_path / "f.mcap", _first_chunk(), padded, _att("A/S/z.json"))
    report, files = _recovered(path, tmp_path)
    assert report["stopped"]["reason"] == "unreadable" and files == ["A/S/metadata/000001.json"]


def test_a_header_whose_fields_do_not_fill_its_length_is_refused(tmp_path):
    path = _raw(tmp_path / "f.mcap", _first_chunk(), header_pad=b"\0\0\0\0")
    with pytest.raises(pk.PackError, match="its header does not read .*do not fill its length.*nothing was written"):
        pk.recover(path, tmp_path / "x")


def test_a_channel_that_disagrees_with_its_extension_is_refused(tmp_path):
    bad = Channel(id=1, schema_id=0, topic="A/S/metadata.json", message_encoding="cbor", metadata={})
    path = _raw(tmp_path / "f.mcap", _chunk(_bytes(bad) + _msg(1)))
    with pytest.raises(pk.PackError, match="disagrees with its extension; nothing was written"):
        pk.recover(path, tmp_path / "x")


def test_complete_counts_the_attachments_too(tmp_path):
    topics = ["A/S/metadata.json"]
    _write(tmp_path / "w.mcap", topics, [(topics[0], 1, 10, b"{}")], [("A/S/sensor_config.json", b"{}")],
           counts=(1, 2))
    report = pk.recover(tmp_path / "w.mcap", tmp_path / "x")
    assert report["stated"] == {"messages": "1", "attachments": "2"} and report["complete"] is False


def test_reached_attachments_says_whether_one_was_read(tmp_path):
    path = _raw(tmp_path / "f.mcap", _first_chunk())
    assert pk.recover(path, tmp_path / "x")["reached"]["attachments"] is False
    path = _raw(tmp_path / "g.mcap", _first_chunk(), _att("A/S/sensor_config.json"))
    assert pk.recover(path, tmp_path / "y")["reached"]["attachments"] is True


@pytest.mark.parametrize("error", [MemoryError, OverflowError])
def test_a_record_too_large_to_read_is_a_stop(tmp_path, monkeypatch, error):
    path = _raw(tmp_path / "f.mcap", _first_chunk(), _chunk(_msg(2)))
    second = len(path.read_bytes()) - len(_chunk(_msg(2)))

    class Huge:
        """The file, whose reads inside the second chunk's data fail for want of memory."""

        def __init__(self, p):
            self.f = open(p, "rb")

        def read(self, n):
            if self.f.tell() >= second + 9 + 32:
                raise error("too large")
            return self.f.read(n)

        def seek(self, *a):
            return self.f.seek(*a)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()
    monkeypatch.setattr(pk, "_open_packed", Huge)
    report, files = _recovered(path, tmp_path)
    assert report["stopped"] == {**report["stopped"], "offset": second, "reason": "too-large"}
    assert files == ["A/S/metadata/000001.json"]


def test_a_short_read_is_a_stop(tmp_path, monkeypatch):
    path = _raw(tmp_path / "f.mcap", _first_chunk(), _chunk(_msg(2)))
    second = len(path.read_bytes()) - len(_chunk(_msg(2)))

    class Shrinking:
        """The file, which gives one byte less than asked inside the second chunk (it shrank while read)."""

        def __init__(self, p):
            self.f = open(p, "rb")

        def read(self, n):
            if self.f.tell() >= second + 9 and n > 1:
                return self.f.read(n - 1)
            return self.f.read(n)

        def seek(self, *a):
            return self.f.seek(*a)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()
    monkeypatch.setattr(pk, "_open_packed", Shrinking)
    report, files = _recovered(path, tmp_path)
    assert report["stopped"]["reason"] == "read-error" and "short read" in report["stopped"]["detail"]
    assert files == ["A/S/metadata/000001.json"]


def test_a_part_says_so(recording, tmp_path):
    pk.pack(recording, tmp_path / "p.mcap", terms={"exclude-outputs": "raw_colorized"})
    report = pk.recover(tmp_path / "p.mcap", tmp_path / "x")
    assert report["part"] is True and report["filter"]["exclude-outputs"] == ["raw_colorized"]
    assert report["complete"] is True and report["marker_left_out"] is False
    assert any("PART" in n and "complete for this part" in n for n in report["notes"])
