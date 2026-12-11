"""The promises of docs/contracts/packed-recording.md that no other test held.

The page names each test beside the sentence it holds. Some of these hold what
the code does NOT do today (a header it does not read, a count it does not
compare): the page states those limits, and a change to them must change the
page too. Every recording here is made up in a temp folder.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from rsforge.sensor_tools import pack as pk
from rsforge.sensor_tools import pack_delete as pd
from tests.test_pack import T0, _handmade, _png, _put, _tree, _write, recording  # noqa: F401  (a fixture)

STEP = 33_333_333
PAGE = Path(__file__).resolve().parents[1] / "docs" / "contracts" / "packed-recording.md"


def _reader_parts(path):
    """The header, the summary, the attachments and the metadata records of a packed file."""
    with open(path, "rb") as f:
        reader = make_reader(f)
        return (reader.get_header(), reader.get_summary(), list(reader.iter_attachments()),
                {m.name: m.metadata for m in reader.iter_metadata()})


def _with_analysis(recording):
    """Add an analysis folder: one lane folder with a frame manifest, and a whole-run file."""
    a = recording / "analysis_output"
    _put(a, "Host/depth/frames/colorized/_frame_manifest.json", {
        "schema_version": 3, "frames": [{"frame_number": n, "capture_start_ns": T0 + n * STEP,
                                         "capture_end_ns": T0 + n * STEP, "pose": None,
                                         "files": [f"{n:06d}.png"]} for n in range(3)]})
    for n in range(3):
        _put(a, f"Host/depth/frames/colorized/{n:06d}.png", _png(50 + n))
    _put(a, "run_manifest.json", {"lanes": ["depth"]})
    return recording


# ── section 2: the layout rs-recording/1 ────────────────────────────────────

def test_the_header_names_the_layout_and_no_profile(recording, tmp_path):
    pk.pack(recording, tmp_path / "a.mcap")
    header, _, _, _ = _reader_parts(tmp_path / "a.mcap")
    assert (header.profile, header.library) == ("", "rs-recording/1")


def test_each_channel_s_encoding_and_schema_follow_its_extension(recording, tmp_path):
    pk.pack(recording, tmp_path / "a.mcap")
    _, summary, _, _ = _reader_parts(tmp_path / "a.mcap")
    seen = {}
    for channel in summary.channels.values():
        schema = summary.schemas.get(channel.schema_id)
        seen[channel.topic] = (channel.message_encoding, schema.name if schema else None,
                               schema.encoding if schema else None)
    assert seen == {
        "TrackedActors.json": ("json", None, None), "FrameCosts.json": ("json", None, None),
        "Host/RGB/metadata.json": ("json", None, None), "Host/Depth/metadata.json": ("json", None, None),
        "Host/Depth/raw.exr": ("exr", None, None),
        "Host/RGB/rgb.png": ("cdr", "sensor_msgs/msg/CompressedImage", "ros2msg"),
        "Host/Depth/raw_colorized.png": ("cdr", "sensor_msgs/msg/CompressedImage", "ros2msg")}
    ids = sorted(summary.channels)
    assert [summary.channels[i].topic for i in ids] == sorted(seen)          # ids in sorted topic order


def test_a_picture_message_is_the_png_in_its_envelope(recording, tmp_path):
    pk.pack(recording, tmp_path / "a.mcap")
    decoders = DecoderFactory()
    found = 0
    with open(tmp_path / "a.mcap", "rb") as f:
        for schema, channel, message in make_reader(f).iter_messages(topics=["Host/RGB/rgb.png"]):
            assert message.data[:4] == b"\x00\x01\x00\x00"                 # CDR, little-endian
            decoded = decoders.decoder_for(channel.message_encoding, schema)(message.data)
            rel = f"Host/RGB/rgb/{message.sequence:06d}.png"
            assert bytes(decoded.data) == (recording / rel).read_bytes() and decoded.format == "png"
            assert decoded.header.frame_id == "Host/RGB"
            stamp = decoded.header.stamp.sec * 10**9 + decoded.header.stamp.nanosec
            assert stamp == message.log_time == message.publish_time == T0 + message.sequence * STEP
            found += 1
    assert found == 8


def test_attachments_carry_no_time_and_a_media_type_by_their_extension(recording, tmp_path):
    _put(recording, "l3_current/a.png", _png(9))           # a picture whose name is no frame name
    _put(recording, "Host/RGB/notes.txt", b"text")
    pk.pack(recording, tmp_path / "a.mcap")
    _, _, attachments, _ = _reader_parts(tmp_path / "a.mcap")
    assert [a.name for a in attachments] == sorted(a.name for a in attachments)
    assert {a.name: a.media_type for a in attachments} == {
        ".rs_session": "application/octet-stream", "Host/Depth/imu_data.csv": "text/csv",
        "Host/Depth/sensor_config.json": "application/json", "Host/RGB/notes.txt": "application/octet-stream",
        "Host/RGB/sensor_config.json": "application/json", "l3_current/a.png": "image/png"}
    assert {(a.log_time, a.create_time) for a in attachments} == {(0, 0)}


def test_a_reader_without_rsforge_rebuilds_every_file(recording, tmp_path):
    """The page's five lines, with mcap's reader and the ROS 2 decoder only."""
    pk.pack(recording, tmp_path / "a.mcap")
    decoders, rebuilt = DecoderFactory(), {}
    with open(tmp_path / "a.mcap", "rb") as f:
        reader = make_reader(f)
        for schema, channel, message in reader.iter_messages(log_time_order=False):
            folder, _, ext = channel.topic.rpartition(".")
            name = f"{message.sequence:06d}.{ext}"
            data = (bytes(decoders.decoder_for(channel.message_encoding, schema)(message.data).data)
                    if schema is not None else message.data)
            rebuilt[f"{folder}/{name}" if folder else name] = data
        for attachment in reader.iter_attachments():
            rebuilt[attachment.name] = attachment.data
    assert rebuilt == _tree(recording)


def test_a_png_whose_seconds_overflow_the_stamp_is_an_unstamped_attachment(recording, tmp_path):
    late = 2**31 * 10**9                                    # 2^31 s: one more than the stamp's seconds can hold
    (recording / "Host/RGB/metadata/000003.json").write_text(json.dumps({"frame": 3, "capture_end_ns": late}))
    report = pk.pack(recording, tmp_path / "a.mcap", verify=True)
    assert report["unstamped"] == 1 and report["verified"] is True
    _, _, attachments, _ = _reader_parts(tmp_path / "a.mcap")
    assert "Host/RGB/rgb/000003.png" in {a.name for a in attachments}
    with open(tmp_path / "a.mcap", "rb") as f:
        times = {(c.topic, m.sequence): m.log_time for _, c, m in make_reader(f).iter_messages()}
    assert times[("Host/RGB/metadata.json", 3)] == late and ("Host/RGB/rgb.png", 3) not in times


def test_a_frame_named_file_that_is_no_per_frame_file_is_counted_as_unstamped(recording, tmp_path):
    _put(recording, "Host/RGB/rgb/0000012.png", _png(12))      # seven digits: 2.1 calls it no per-frame file
    report = pk.pack(recording, tmp_path / "a.mcap")
    assert report["unstamped"] == 1
    assert "Host/RGB/rgb/0000012.png" in {a.name for a in _reader_parts(tmp_path / "a.mcap")[2]}


def _page_script():
    """The code block of the page's section 2.6, as printed."""
    section = PAGE.read_text(encoding="utf-8").split("### 2.6 ", 1)[1].split("\n## ", 1)[0]
    return re.search(r"```python\n(.*?)```", section, re.DOTALL)[1]


def test_the_page_s_rebuild_script_runs_as_printed(recording, tmp_path):
    pk.pack(recording, tmp_path / "a.mcap")
    script = tmp_path / "rebuild.py"
    script.write_text(_page_script(), encoding="utf-8")
    run = subprocess.run([sys.executable, "-I", str(script), str(tmp_path / "a.mcap"), str(tmp_path / "back")],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert _tree(tmp_path / "back") == _tree(recording)


# ── section 5: the commands ─────────────────────────────────────────────────

def test_pack_refuses_what_is_not_a_folder_and_a_folder_with_no_file(tmp_path):
    with pytest.raises(pk.PackError, match="not a folder"):
        pk.pack(tmp_path / "none", tmp_path / "a.mcap")
    (tmp_path / "Empty").mkdir()
    with pytest.raises(pk.PackError, match="no file in"):
        pk.pack(tmp_path / "Empty", tmp_path / "a.mcap")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Empty"]


def test_a_dry_run_is_refused_when_the_output_exists(recording, tmp_path):
    (tmp_path / "a.mcap").write_bytes(b"x")
    with pytest.raises(pk.PackError, match="exists"):
        pk.pack(recording, tmp_path / "a.mcap", dry_run=True)


@pytest.mark.parametrize("main,args", [(pk.main_pack, ["--compression", "lz4"]),
                                       (pk.main_extract, ["x.mcap", "out", "--start-frame", "two"]),
                                       (pk.main_unpack, ["only-one-argument"])],
                         ids=["pack", "extract", "unpack"])
def test_a_usage_error_exits_2(recording, monkeypatch, capsys, main, args):
    argv = [str(recording), *args] if main is pk.main_pack else args
    monkeypatch.setattr(sys, "argv", ["rsforge", *argv])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and "usage:" in capsys.readouterr().err


def test_two_files_of_one_name_are_refused_by_unpack(tmp_path):
    _write(tmp_path / "twice.mcap", attachments=[("a.json", b"{}"), ("a.json", b"{}")])
    with pytest.raises(pk.PackError, match="two files of one name"):
        pk.unpack(tmp_path / "twice.mcap", tmp_path / "back")
    assert not (tmp_path / "back" / ".rs_session").exists()


def test_excluding_every_output_is_refused(recording, tmp_path):
    with pytest.raises(pk.PackError, match="metadata/ folder always comes along"):
        pk.pack(recording, tmp_path / "a.mcap", terms={"exclude-outputs": "*"})
    assert not list(tmp_path.glob("a.mcap*"))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="a named pipe needs POSIX")
def test_what_is_neither_a_file_nor_a_folder_is_refused(recording, tmp_path):
    os.mkfifo(recording / "Host/pipe")
    with pytest.raises(pk.PackError, match="neither a file nor a folder"):
        pk.pack(recording, tmp_path / "a.mcap")
    assert not list(tmp_path.glob("a.mcap*"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX links")
def test_pack_analysis_takes_its_argument_as_written_where_pack_resolves_it(recording, tmp_path):
    _with_analysis(recording)
    (tmp_path / "x").mkdir()
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "L").symlink_to(tmp_path / "x")
    through = tmp_path / "a" / "L" / ".." / "Rec"                # the system reaches Rec; the text names a/Rec
    assert pk.pack(through, tmp_path / "p.mcap")["messages"] == 56
    with pytest.raises(pk.PackError, match="not a folder"):
        pk.pack_analysis(through, tmp_path / "p.analysis.mcap")
    (tmp_path / "link").symlink_to(recording)
    pk.pack_analysis(tmp_path / "link")
    pk.pack(tmp_path / "link")
    assert (tmp_path / "link.analysis.mcap").is_file() and (tmp_path / "Rec.mcap").is_file()


PACK_KEYS = {"file", "messages", "attachments", "unstamped", "left_out", "empty_folders", "bytes", "frame_times",
             "frames", "rename_retries"}
DRY_RUN_KEYS = {"dry_run", "file", "filter", "in", "out", "files_in", "bytes_in", "left_out", "empty_folders",
                "too_large", "record_limit"}
DELETE_KEYS = {"deleted_files", "deleted_bytes", "already_gone", "kept", "source_removed"}
KEPT_KEYS = {"analysis_folders", "empty_folders", "appeared", "not_deleted", "other_folders", "unreadable_folders"}
RECOVER_KEYS = {"file", "folder", "file_bytes", "stopped", "everything_but_the_marker", "files", "messages",
                "attachments", "marker_left_out", "reached", "stated", "complete", "part", "filter", "channels",
                "last_whole_stream", "stop_in", "streams", "last_time_group", "rename_retries", "notes"}
EXTRACT_KEYS = {"file_time_s", "range_s", "range_frames", "came_out", "frames", "per_sensor", "out",
                "whole_not_cut_to_the_range", "left_out", "files", "bytes", "dry_run", "rename_retries"}
PACK_ANALYSIS_KEYS = {"file", "bytes", "messages", "attachments", "unstamped", "channels", "rename_retries"}


def test_the_report_keys_a_script_may_rely_on(recording, tmp_path):
    _with_analysis(recording)
    assert set(pk.pack(recording, tmp_path / "w.mcap", verify=True)) == PACK_KEYS | {"verified"}
    part = pk.pack(recording, tmp_path / "p.mcap", terms={"exclude-outputs": "raw_colorized"})
    assert set(part) == PACK_KEYS | {"filter", "filtered_out"}
    assert set(pk.pack(recording, tmp_path / "d.mcap", dry_run=True)) == DRY_RUN_KEYS
    assert set(pk.unpack(tmp_path / "w.mcap", tmp_path / "w")) == {"files", "messages", "attachments"}
    assert set(pk.unpack(tmp_path / "p.mcap", tmp_path / "p")) == {"files", "messages", "attachments", "part",
                                                                    "filter"}
    cut = tmp_path / "cut.mcap"
    cut.write_bytes((tmp_path / "w.mcap").read_bytes()[:-100])
    recovered = pk.recover(cut, tmp_path / "r")
    assert set(recovered) == RECOVER_KEYS
    assert set(recovered["stopped"]) == {"offset", "reason", "detail"}
    assert set(recovered["reached"]) == {"attachments", "rs_recording", "data_end"}
    assert set(recovered["streams"]) == set(pk.STREAMS)
    assert set(recovered["last_time_group"]) == {"stream", "time_ns", "time_s", "frames", "last_topic", "whole",
                                                 "in_order", "has", "may_be_cut", "not_at_this_time",
                                                 "may_miss_unseen_channels"}
    assert set(pk.extract(tmp_path / "w.mcap", tmp_path / "x", start_frame=1, end_frame=2)) == EXTRACT_KEYS
    assert set(pk.extract(tmp_path / "p.mcap", tmp_path / "y")) == EXTRACT_KEYS | {"part"}
    analysis = pk.pack_analysis(recording, tmp_path / "a.analysis.mcap", verify=True)
    assert set(analysis) == PACK_ANALYSIS_KEYS | {"verified"}
    again = pk.pack_analysis(recording, tmp_path / "a.analysis.mcap", replace=True)
    assert set(again) == PACK_ANALYSIS_KEYS | {"replaced"} and again["replaced"] is True
    assert set(pk.unpack(tmp_path / "a.analysis.mcap", tmp_path / "a")) == {"files", "messages", "attachments",
                                                                            "layout", "rename_retries"}
    deleted = pk.pack(recording, tmp_path / "del.mcap", delete_source=True)
    assert set(deleted) == PACK_KEYS | {"verified"} | DELETE_KEYS and set(deleted["kept"]) == KEPT_KEYS


def test_a_stop_before_the_marker_went_is_finished_only_under_another_name(recording, tmp_path, monkeypatch):
    real = pk._rename_into_place

    def rename(source, target):
        retries = real(source, target)
        (recording / ".rs_session").write_bytes(b"changed after the check\n")     # the delete stops at once
        return retries
    monkeypatch.setattr(pk, "_rename_into_place", rename)
    with pytest.raises(pd.DeleteStopped, match="stopped at .rs_session"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    monkeypatch.undo()
    before = _tree(recording)
    assert before[".rs_session"] == b"changed after the check\n"
    with pytest.raises(pk.PackError, match="exists"):                # the same name: refused, nothing written
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _tree(recording) == before and not (tmp_path / "a.mcap.partial").exists()
    report = pk.pack(recording, tmp_path / "b.mcap", delete_source=True)
    assert report["source_removed"] is True and not recording.exists()


# ── section 6: what the check proves, and what it does not ──────────────────

@pytest.mark.parametrize("change", ["format", "frame_id"])
def test_the_check_refuses_a_picture_whose_format_or_frame_id_is_wrong(recording, tmp_path, monkeypatch, change):
    if change == "format":
        real = pk._cdr_string
        monkeypatch.setattr(pk, "_cdr_string", lambda body, text: real(body, "jpeg" if text == "png" else text))
    else:
        real = pk.wrap_picture
        monkeypatch.setattr(pk, "wrap_picture", lambda data, t, frame_id: real(data, t, "Host/Other"))
    pk.pack(recording, tmp_path / "a.mcap")
    monkeypatch.undo()
    problems = pk.check_pack(recording, tmp_path / "a.mcap")["problems"]
    pictures = sorted(rel for rel in _tree(recording) if rel.endswith(".png"))
    assert sorted(problems) == [["picture", rel] for rel in pictures]


def test_an_analysis_folder_deeper_in_the_recording_is_in_neither_file(recording, tmp_path):
    _with_analysis(recording)
    _put(recording, "Host/Depth/analysis_output/summary.json", {"lane": "depth"})
    report = pk.pack(recording, tmp_path / "a.mcap", verify=True)
    assert report["left_out"] == 5 + 1                       # the top folder's five files and the deeper one
    _, _, attachments, _ = _reader_parts(tmp_path / "a.mcap")
    assert not any("analysis_output" in a.name for a in attachments)
    pk.pack_analysis(recording, tmp_path / "a.analysis.mcap", verify=True)
    pk.unpack(tmp_path / "a.analysis.mcap", tmp_path / "back")
    assert sorted(_tree(tmp_path / "back")) == sorted(_tree(recording / "analysis_output"))
    assert "summary.json" not in {p.rpartition("/")[2] for p in _tree(tmp_path / "back")}


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_file_permissions_are_not_carried(recording, tmp_path):
    pk.pack(recording, tmp_path / "a.mcap")
    (recording / "Host/Depth/imu_data.csv").chmod(0o600)
    (recording / "Host/RGB/rgb/000001.png").chmod(0o755)
    pk.pack(recording, tmp_path / "b.mcap")
    assert (tmp_path / "a.mcap").read_bytes() == (tmp_path / "b.mcap").read_bytes()


def test_the_checker_does_not_compare_a_recording_file_s_unstamped_count(recording, tmp_path, monkeypatch):
    real = pk.Writer.add_metadata
    monkeypatch.setattr(pk.Writer, "add_metadata", lambda self, name, data: real(
        self, name, {**data, "unstamped": "5"} if name == pk.METADATA_NAME else data))
    pk.pack(recording, tmp_path / "a.mcap")
    monkeypatch.undo()
    assert pk.check_pack(recording, tmp_path / "a.mcap")["problems"] == []


def test_check_analysis_takes_its_times_from_the_manifests_only(recording, tmp_path):
    _with_analysis(recording)
    pk.pack_analysis(recording, tmp_path / "a.analysis.mcap")
    p = recording / "Host/RGB/metadata/000001.json"
    p.write_text(json.dumps({"frame": 1, "capture_end_ns": 1}))        # the recording's own time, changed later
    assert pk.check_analysis(recording, tmp_path / "a.analysis.mcap")["problems"] == []


# ── section 8: stability ────────────────────────────────────────────────────

def test_extract_refuses_and_the_checker_reports_an_unknown_layout(tmp_path):
    _handmade(tmp_path / "old.mcap", layout="rs-recording/0")
    with pytest.raises(pk.PackError, match="not a rs-recording/1 file"):
        pk.extract(tmp_path / "old.mcap", tmp_path / "x")
    rec = tmp_path / "R"
    _put(rec, "x.json", b"{}")
    assert ["metadata", "rs-recording"] in pk.check_pack(rec, tmp_path / "old.mcap")["problems"]


def test_only_recover_reads_a_recording_file_s_header(recording, tmp_path, monkeypatch):
    real = pk.Writer.start
    monkeypatch.setattr(pk.Writer, "start", lambda self, profile="", library="": real(self, profile, "other/9"))
    pk.pack(recording, tmp_path / "a.mcap")
    monkeypatch.undo()
    assert _reader_parts(tmp_path / "a.mcap")[0].library == "other/9"
    assert pk.check_pack(recording, tmp_path / "a.mcap")["problems"] == []
    assert pk.unpack(tmp_path / "a.mcap", tmp_path / "back")["files"] == len(_tree(recording))
    pk.extract(tmp_path / "a.mcap", tmp_path / "x", end_frame=1)
    with pytest.raises(pk.PackError, match="not a rs-recording/1 file .*library is b'other/9'"):
        pk.recover(tmp_path / "a.mcap", tmp_path / "r")
