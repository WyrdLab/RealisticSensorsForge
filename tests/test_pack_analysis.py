"""rsforge pack-analysis: a recording's analysis folder as one file (layout rs-analysis/1).

Small made-up analysis folders are built in a temp folder. A file is a message
only when its name is a frame name, its folder's frame manifest reads, exactly
one row lists it and that row's capture_end_ns is a time; each condition
switched off gives an attachment, one test each.
"""
import json
import os
import re
import shutil
import struct
import sys
import zlib
from pathlib import Path

import pytest
from mcap.reader import make_reader

from rsforge.sensor_tools import pack as pk

T0 = 16_398_913_587
STEP = 33_333_333


def _png(seed):
    """A tiny valid 2x2 PNG whose bytes depend on ``seed``."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    pixels = zlib.compress(bytes([0, *[seed % 256] * 6] * 2))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", pixels) + chunk(b"IEND", b""))


def _put(root, rel, data):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else json.dumps(data, indent=2).encode())


def _manifest(root, folder, rows):
    """Write ``<folder>/_frame_manifest.json`` with rows (frame_number, capture_end_ns, files)."""
    _put(root, f"{folder}/_frame_manifest.json" if folder else "_frame_manifest.json", {
        "schema_version": 3, "sensor_type": "x", "frame_count": len(rows), "intrinsics": None,
        "frames": [{"frame_number": n, "capture_start_ns": t, "capture_end_ns": t, "pose": None, "files": files}
                   for n, t, files in rows]})


def _t(n):
    return T0 + n * STEP


@pytest.fixture
def recording(tmp_path):
    """A recording with one sensor and an analysis folder of three lanes and whole-run files."""
    r = tmp_path / "Rec"
    _put(r, ".rs_session", b"marker\n")
    for n in range(4):
        _put(r, f"TrackedActors/{n:06d}.json", {"frame": n, "capture_end_ns": _t(n), "actors": []})
        _put(r, f"Host/RGB/metadata/{n:06d}.json", {"frame": n, "capture_end_ns": _t(n)})
        _put(r, f"Host/RGB/rgb/{n:06d}.png", _png(n))
    _put(r, "Host/RGB/sensor_config.json", {"sensor_type": "RGB"})
    a = r / "analysis_output"
    _manifest(a, "Host/depth/frames/colorized", [(n, _t(n), [f"{n:06d}.png"]) for n in range(4)])
    for n in range(4):
        _put(a, f"Host/depth/frames/colorized/{n:06d}.png", _png(10 + n))
    # The LiDAR case: the file's digits are not its frame number.
    _manifest(a, "Host/lidar/sweeps", [(n + 1, _t(n + 1), [f"{n:06d}.png"]) for n in range(3)])
    for n in range(3):
        _put(a, f"Host/lidar/sweeps/{n:06d}.png", _png(20 + n))
    # A row that lists two files.
    _manifest(a, "fusion/annotate/Host/RGB/annotations/rgb",
              [(n, _t(n), [f"{n:06d}.json", f"{n:06d}.png"]) for n in range(2)])
    for n in range(2):
        _put(a, f"fusion/annotate/Host/RGB/annotations/rgb/{n:06d}.json", {"frame": n, "boxes": []})
        _put(a, f"fusion/annotate/Host/RGB/annotations/rgb/{n:06d}.png", _png(30 + n))
    _put(a, "Host/depth/_summary.json", {"frames": 4})
    _put(a, "Host/depth/sequence/depth_strip.png", _png(40))
    _put(a, "Host/lidar/processed/sweep_000000.npz", b"\x93NUMPY" + bytes(range(50)))
    _put(a, "run_manifest.json", {"lanes": ["depth", "lidar"]})
    return r


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}


def _kinds(check):
    return sorted({kind for kind, _ in check["problems"]})


def _packed(recording, tmp_path, name="a.analysis.mcap", **kw):
    out = tmp_path / name
    return out, pk.pack_analysis(recording, out, **kw)


def _messages(path):
    """{file path: (sequence, log time)} for every message, and the attachment names."""
    with open(path, "rb") as f:
        reader = make_reader(f)
        msgs = {pk._frame_path(c.topic, m.sequence): (m.sequence, m.log_time) for _, c, m in reader.iter_messages()}
        names = [a.name for a in reader.iter_attachments()]
    return msgs, names


A = "analysis_output"


# ── the round trip, the checker passing ─────────────────────────────────────

@pytest.mark.parametrize("compression", ["zstd", "none"])
def test_round_trip_and_the_checker_passes(recording, tmp_path, compression):
    out, report = _packed(recording, tmp_path, compression=compression, verify=True)
    files = _tree(recording / A)
    assert report["verified"] is True and report["bytes"] == out.stat().st_size
    assert report["messages"] == 4 + 3 + 4 and report["attachments"] == len(files) - 11
    assert report["unstamped"] == 0
    assert report["channels"] == {"Host/depth/frames/colorized.png": 4, "Host/lidar/sweeps.png": 3,
                                  "fusion/annotate/Host/RGB/annotations/rgb.json": 2,
                                  "fusion/annotate/Host/RGB/annotations/rgb.png": 2}
    check = pk.check_analysis(recording, out)
    assert check["problems"] == [] and check["files"] == check["carried"] == len(files)
    assert check["pictures"] == 4 + 3 + 2
    back = pk.unpack(out, tmp_path / "back")
    assert back == {"files": len(files), "messages": 11, "attachments": len(files) - 11, "layout": "rs-analysis/1",
                    "rename_retries": 0}
    assert _tree(tmp_path / "back") == files


def test_the_metadata_and_the_header_name_the_analysis_layout(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    with open(out, "rb") as f:
        reader = make_reader(f)
        meta = {m.name: m.metadata for m in reader.iter_metadata()}
        library = reader.get_header().library
    assert library == "rs-analysis/1"
    assert meta == {"rs-analysis": {"layout": "rs-analysis/1", "time_base": pk.ANALYSIS_TIME_BASE,
                                    "messages": "11", "attachments": "7", "unstamped": "0"}}
    assert "manifest" in pk.ANALYSIS_TIME_BASE and "world time" in pk.ANALYSIS_TIME_BASE


def test_the_default_output_is_beside_the_recording(recording):
    report = pk.pack_analysis(recording)
    assert Path(report["file"]) == recording.parent / "Rec.analysis.mcap"
    assert (recording.parent / "Rec.analysis.mcap").is_file()


def test_pack_analysis_changes_nothing_and_reads_nothing_outside_the_folder(recording, tmp_path):
    before = _tree(recording)
    out, _ = _packed(recording, tmp_path, verify=True)
    assert _tree(recording) == before
    _, names = _messages(out)
    msgs, _ = _messages(out)
    assert not any(n.startswith(("Host/RGB", "TrackedActors", ".rs_session")) for n in [*names, *msgs])


# ── the message rule ────────────────────────────────────────────────────────

def test_the_sequence_is_the_file_s_number_and_the_time_is_the_row_s(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    msgs, _ = _messages(out)
    # sweeps/000000.png is listed under frame_number 1, at frame 1's time
    assert [msgs[f"Host/lidar/sweeps/{n:06d}.png"] for n in range(3)] == [(n, _t(n + 1)) for n in range(3)]
    pk.unpack(out, tmp_path / "back")
    assert sorted(p.name for p in (tmp_path / "back/Host/lidar/sweeps").iterdir()) == [
        "000000.png", "000001.png", "000002.png", "_frame_manifest.json"]


def test_a_row_that_lists_two_files_stamps_both(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    msgs, _ = _messages(out)
    folder = "fusion/annotate/Host/RGB/annotations/rgb"
    assert msgs[f"{folder}/000001.json"] == msgs[f"{folder}/000001.png"] == (1, _t(1))


def test_a_name_that_is_not_a_frame_name_is_an_attachment(recording, tmp_path):
    folder = recording / A / "Host/depth/frames/colorized"
    _put(folder, "0000004.png", _png(1))                         # seven digits: not the plain form of 4
    _put(folder, "frame_5.png", _png(2))
    _manifest(recording / A, "Host/depth/frames/colorized",
              [(n, _t(n), [f"{n:06d}.png"]) for n in range(4)] + [(4, _t(4), ["0000004.png"]),
                                                                  (5, _t(5), ["frame_5.png"])])
    out, report = _packed(recording, tmp_path, verify=True)
    msgs, names = _messages(out)
    assert {"Host/depth/frames/colorized/0000004.png", "Host/depth/frames/colorized/frame_5.png"} <= set(names)
    assert report["unstamped"] == 1 and report["messages"] == 11


def test_a_folder_without_a_manifest_gives_no_time(recording, tmp_path):
    (recording / A / "Host/lidar/sweeps/_frame_manifest.json").unlink()
    out, report = _packed(recording, tmp_path, verify=True)
    _, names = _messages(out)
    assert {f"Host/lidar/sweeps/{n:06d}.png" for n in range(3)} <= set(names)
    assert report["unstamped"] == 3


@pytest.mark.parametrize("manifest", [
    b"{ not json",
    b"\xff\xfe\x00",
    json.dumps({"frame_map": {"1": "000000.png"}}).encode(),                         # no frames list
    json.dumps({"frames": {"1": "000000.png"}}).encode(),                            # frames not a list
    json.dumps([1, 2]).encode(),                                                     # not an object
    json.dumps({"frames": [{"capture_end_ns": 1, "files": ["000000.png"]}, 7]}).encode(),        # a row not an object
    json.dumps({"frames": [{"capture_end_ns": 1, "files": "000000.png"}]}).encode(),             # files not a list
    json.dumps({"frames": [{"capture_end_ns": 1, "files": ["000000.png", 3]}]}).encode(),        # a name not text
    json.dumps({"frames": [{"capture_end_ns": 1}]}).encode(),                                    # no files
    b"[" * 100_000 + b"]" * 100_000,                                                 # nested past the parser
], ids=["no-parse", "not-utf8", "no-frames", "frames-dict", "list", "row-int", "files-str", "name-int",
        "no-files", "deep"])
def test_a_broken_manifest_gives_no_time_to_any_file_of_its_folder(recording, tmp_path, manifest):
    (recording / A / "Host/lidar/sweeps/_frame_manifest.json").write_bytes(manifest)
    out, report = _packed(recording, tmp_path, verify=True)
    msgs, names = _messages(out)
    assert {f"Host/lidar/sweeps/{n:06d}.png" for n in range(3)} <= set(names)
    assert not any(k.startswith("Host/lidar/sweeps/") for k in msgs)
    assert report["unstamped"] == 3 and report["messages"] == 8


def test_a_frame_named_file_in_no_row_is_an_attachment_never_stamped_from_a_neighbour(recording, tmp_path):
    _put(recording / A, "Host/depth/frames/colorized/000004.png", _png(9))     # a lane that dropped a frame
    out, report = _packed(recording, tmp_path, verify=True)
    msgs, names = _messages(out)
    assert "Host/depth/frames/colorized/000004.png" in names
    assert report["unstamped"] == 1 and report["messages"] == 11


def test_a_file_two_rows_list_is_an_attachment(recording, tmp_path):
    _manifest(recording / A, "Host/depth/frames/colorized",
              [(n, _t(n), [f"{n:06d}.png"]) for n in range(4)] + [(9, _t(9), ["000002.png"])])
    out, report = _packed(recording, tmp_path, verify=True)
    msgs, names = _messages(out)
    assert "Host/depth/frames/colorized/000002.png" in names
    assert msgs["Host/depth/frames/colorized/000001.png"] == (1, _t(1))
    assert report["unstamped"] == 1


def test_the_checker_reads_each_manifest_row_once_not_once_per_file(tmp_path):
    # The rows: one name twice in a row, one name in two rows, a row without a time.
    rows = [{"capture_end_ns": 10, "files": ["000000.png", "000000.png"]},
            {"capture_end_ns": 11, "files": ["000001.json"]}, {"capture_end_ns": 12, "files": ["000001.json"]},
            {"files": ["000003.png"]}] + [{"capture_end_ns": 100 + n, "files": [f"{n:06d}.png"]}
                                         for n in range(4, 300)]
    _put(tmp_path, "f/_frame_manifest.json", {"frames": rows})
    on_disk = {"f/_frame_manifest.json": str(tmp_path / "f/_frame_manifest.json")}
    manifests = {}
    lines = 0

    def tracer(frame, event, arg):
        if frame.f_code is not pk._expected_analysis_time.__code__:
            return None

        def count(frame, event, arg):
            nonlocal lines
            lines += event == "line"
            return count
        return count
    sys.settrace(tracer)
    try:
        times = {(n, ext): pk._expected_analysis_time(f"f/{n:06d}.{ext}", on_disk, manifests)
                 for n in range(300) for ext in ("png", "json")}
    finally:
        sys.settrace(None)
    assert times[0, "png"] == 10 and times[1, "json"] is None and times[1, "png"] is None
    assert times[3, "png"] is None and times[4, "png"] == 104 and times[299, "png"] == 399
    assert sum(t is not None for t in times.values()) == 297
    # Read once into an index, never searched per file: a search would run a
    # line per row for each of the 600 lookups (180,000 lines).
    assert lines < 20 * 600 + 10 * len(rows)


@pytest.mark.parametrize("value", [None, 1.5, True, -1, 2**64, "16398913587", [1]],
                         ids=["null", "float", "bool", "negative", "too-large", "text", "list"])
def test_a_row_whose_time_is_not_a_time_gives_no_time(recording, tmp_path, value):
    rows = [(n, _t(n), [f"{n:06d}.png"]) for n in range(4)]
    _manifest(recording / A, "Host/depth/frames/colorized", rows)
    p = recording / A / "Host/depth/frames/colorized/_frame_manifest.json"
    doc = json.loads(p.read_text())
    doc["frames"][2]["capture_end_ns"] = value
    p.write_text(json.dumps(doc))
    out, report = _packed(recording, tmp_path, verify=True)
    msgs, names = _messages(out)
    assert "Host/depth/frames/colorized/000002.png" in names
    assert msgs["Host/depth/frames/colorized/000003.png"] == (3, _t(3))
    assert report["unstamped"] == 1


def test_a_row_without_capture_end_ns_gives_no_time(recording, tmp_path):
    p = recording / A / "Host/depth/frames/colorized/_frame_manifest.json"
    doc = json.loads(p.read_text())
    del doc["frames"][0]["capture_end_ns"]
    p.write_text(json.dumps(doc))
    _, report = _packed(recording, tmp_path, verify=True)
    assert report["unstamped"] == 1


def test_a_picture_time_past_its_stamp_is_an_attachment_and_other_files_keep_it(recording, tmp_path):
    late = (2**31) * 10**9                                   # one second past what a picture's stamp holds
    folder = "fusion/annotate/Host/RGB/annotations/rgb"
    _manifest(recording / A, folder, [(0, _t(0), ["000000.json", "000000.png"]),
                                      (1, late, ["000001.json", "000001.png"])])
    out, report = _packed(recording, tmp_path, verify=True)
    msgs, names = _messages(out)
    assert msgs[f"{folder}/000001.json"] == (1, late) and f"{folder}/000001.png" in names
    assert report["unstamped"] == 1


def test_a_frame_file_at_the_folder_s_root_is_a_message(tmp_path):
    r = tmp_path / "Root"
    _manifest(r / A, "", [(0, 5, ["000000.json"])])
    _put(r / A, "000000.json", {"x": 1})
    out, report = _packed(r, tmp_path, verify=True)
    msgs, _ = _messages(out)
    assert msgs == {"000000.json": (0, 5)} and report["channels"] == {".json": 1}
    pk.unpack(out, tmp_path / "back")
    assert _tree(tmp_path / "back") == _tree(r / A)


# ── the streams ─────────────────────────────────────────────────────────────

def _chunk_streams(path):
    with open(path, "rb") as f:
        summary = make_reader(f).get_summary()
    return [{"json" if summary.channels[i].topic.endswith(".json") else "other" for i in c.message_index_offsets}
            for c in sorted(summary.chunk_indexes, key=lambda c: c.chunk_start_offset)]


def test_json_topics_lie_in_chunks_of_their_own_before_the_others(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    assert _chunk_streams(out) == [{"json"}, {"other"}]


def test_there_is_no_trackedactors_stream(tmp_path):
    r = tmp_path / "R"
    _manifest(r / A, "TrackedActors", [(n, 10 * (2 - n), [f"{n:06d}.json"]) for n in range(2)])
    _manifest(r / A, "B", [(n, 10 * (2 - n), [f"{n:06d}.json"]) for n in range(2)])
    for n in range(2):
        _put(r / A, f"TrackedActors/{n:06d}.json", {"n": n})
        _put(r / A, f"B/{n:06d}.json", {"n": n})
    out, _ = _packed(r, tmp_path, verify=True)
    assert pk._analysis_stream("TrackedActors.json") == 1
    with open(out, "rb") as f:
        order = [(c.topic, m.sequence) for _, c, m in make_reader(f).iter_messages(log_time_order=False)]
    # one stream in (time, topic, sequence) order: TrackedActors.json sorts after B.json at each time
    assert order == [("B.json", 1), ("TrackedActors.json", 1), ("B.json", 0), ("TrackedActors.json", 0)]
    assert _chunk_streams(out) == [{"json"}]


def test_the_checker_fails_on_a_trackedactors_stream_in_an_analysis_file(tmp_path, monkeypatch):
    r = tmp_path / "R"
    for folder in ("TrackedActors", "B"):
        _manifest(r / A, folder, [(n, 10 * (n + 1), [f"{n:06d}.json"]) for n in range(2)])
        for n in range(2):
            _put(r / A, f"{folder}/{n:06d}.json", {"n": n})
    monkeypatch.setattr(pk, "_analysis_stream", pk._stream)       # the recording's streams
    out, _ = _packed(r, tmp_path)
    monkeypatch.undo()
    assert _kinds(pk.check_analysis(r, out)) == ["message-order"]


# ── byte-identical files ────────────────────────────────────────────────────

def test_two_packs_are_identical_also_of_a_plain_copy_under_another_name(recording, tmp_path):
    a, _ = _packed(recording, tmp_path, "a.mcap")
    b, _ = _packed(recording, tmp_path, "b.mcap")
    copy = tmp_path / "elsewhere" / "OtherName"
    shutil.copytree(recording, copy, copy_function=shutil.copyfile)
    for p in copy.rglob("*"):
        os.utime(p, (1_000_000_000, 1_000_000_000))
    c, _ = _packed(copy, tmp_path, "c.mcap")
    assert a.read_bytes() == b.read_bytes() == c.read_bytes()


# ── refusals ────────────────────────────────────────────────────────────────

def _refused(recording, tmp_path, match, **kw):
    with pytest.raises(pk.PackError, match=match):
        pk.pack_analysis(recording, tmp_path / "x.analysis.mcap", **kw)
    assert not any(p.name.startswith("x.analysis.mcap") for p in tmp_path.iterdir())


def test_a_recording_that_does_not_exist_is_refused(tmp_path):
    _refused(tmp_path / "nothing", tmp_path, "not a folder")


def test_a_recording_without_an_analysis_folder_is_refused(recording, tmp_path):
    shutil.rmtree(recording / A)
    _refused(recording, tmp_path, "no analysis_output folder")


def test_an_analysis_folder_without_a_file_is_refused(recording, tmp_path):
    shutil.rmtree(recording / A)
    (recording / A / "empty" / "deeper").mkdir(parents=True)
    _refused(recording, tmp_path, "no file in .*analysis_output")


def _link(link, target, is_dir=True):
    try:
        link.symlink_to(target, target_is_directory=is_dir)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"this platform or account cannot make a symbolic link here: {e}")


def test_a_link_inside_the_analysis_folder_is_refused(recording, tmp_path):
    _link(recording / A / "Host/link", recording / "Host/RGB")
    _refused(recording, tmp_path, "a link inside the analysis folder: Host/link")


def test_an_analysis_folder_that_is_a_link_is_refused(recording, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    shutil.move(recording / A, elsewhere)
    _link(recording / A, elsewhere)
    _refused(recording, tmp_path, "is a link")


@pytest.mark.skipif(os.name == "nt", reason="Windows forbids '*' in a file name")
def test_a_name_holding_a_star_is_refused(recording, tmp_path):
    _put(recording / A, "Host/*/000001.json", {})
    _refused(recording, tmp_path, "a name holding")


@pytest.mark.skipif(os.name == "nt" or sys.platform == "darwin", reason="needs a file system that takes any bytes")
def test_a_name_that_is_not_utf8_is_refused(recording, tmp_path):
    (recording / A).joinpath(os.fsdecode(b"bad\xff.txt")).write_bytes(b"x")
    _refused(recording, tmp_path, "not UTF-8")


def test_a_file_over_the_record_limit_is_refused(recording, tmp_path, monkeypatch):
    rel = "Host/lidar/processed/sweep_000000.npz"
    _put(recording / A, rel, b"x" * 1_200_000)
    monkeypatch.setattr(pk, "CHUNK_SIZE", 1)              # so this attachment has the largest bound of all
    bound = pk._record_length_bound(rel, 1_200_000, False)
    monkeypatch.setattr(pk, "RECORD_LIMIT", bound - 1)
    _refused(recording, tmp_path, rf"{rel} is 1200000 bytes: as an attachment its record could exceed .* "
                                  rf"\(1 such files\); nothing was written")
    monkeypatch.setattr(pk, "RECORD_LIMIT", bound)
    assert pk.pack_analysis(recording, tmp_path / "x.analysis.mcap", verify=True)["verified"]


def test_an_output_inside_the_recording_is_refused(recording):
    with pytest.raises(pk.PackError, match="inside the recording"):
        pk.pack_analysis(recording, recording / A / "x.mcap")
    assert not (recording / A / "x.mcap").exists()


def test_the_refusals_exit_1_without_a_traceback(recording, tmp_path, monkeypatch, capsys):
    shutil.rmtree(recording / A)
    monkeypatch.setattr(sys, "argv", ["rsforge pack-analysis", str(recording)])
    with pytest.raises(SystemExit) as e:
        pk.main_pack_analysis()
    err = capsys.readouterr().err
    assert e.value.code == 1 and err.startswith("refused: no analysis_output folder") and "Traceback" not in err


# ── an existing file, --replace ─────────────────────────────────────────────

def test_an_existing_file_is_refused_without_replace(recording, tmp_path):
    (tmp_path / "a.analysis.mcap").write_bytes(b"old")
    with pytest.raises(pk.PackError, match="exists"):
        pk.pack_analysis(recording, tmp_path / "a.analysis.mcap")
    assert (tmp_path / "a.analysis.mcap").read_bytes() == b"old"
    assert not (tmp_path / "a.analysis.mcap.partial").exists()


def _old_analysis():
    """The bytes of a small analysis file made by hand: what --replace may replace."""
    from io import BytesIO
    from mcap.writer import Writer
    buf = BytesIO()
    w = Writer(buf)
    w.start(profile="", library=pk.ANALYSIS_LAYOUT)
    w.add_metadata(pk.ANALYSIS_METADATA_NAME, {"layout": pk.ANALYSIS_LAYOUT, "note": "an older pack"})
    w.finish()
    return buf.getvalue()


def test_replace_replaces(recording, tmp_path, monkeypatch, capsys):
    first, _ = _packed(recording, tmp_path, "first.mcap")
    (tmp_path / "a.analysis.mcap").write_bytes(_old_analysis())
    monkeypatch.setattr(sys, "argv", ["rsforge pack-analysis", str(recording), "-o",
                                      str(tmp_path / "a.analysis.mcap"), "--replace", "--verify"])
    pk.main_pack_analysis()
    report = json.loads(capsys.readouterr().out)
    assert report["replaced"] is True and report["verified"] is True
    assert (tmp_path / "a.analysis.mcap").read_bytes() == first.read_bytes()
    assert not (tmp_path / "a.analysis.mcap.partial").exists()
    report = pk.pack_analysis(recording, tmp_path / "new.mcap", replace=True)
    assert report["replaced"] is False and (tmp_path / "new.mcap").read_bytes() == first.read_bytes()
    assert "replaced" not in pk.pack_analysis(recording, tmp_path / "third.mcap")


def test_replace_refuses_a_target_that_is_not_a_file(recording, tmp_path):
    (tmp_path / "a.analysis.mcap").mkdir()
    with pytest.raises(pk.PackError, match="is not a file"):
        pk.pack_analysis(recording, tmp_path / "a.analysis.mcap", replace=True)
    assert (tmp_path / "a.analysis.mcap").is_dir()


def _late_by_one(monkeypatch, rel="Host/lidar/sweeps/000001.png"):
    real = pk._analysis_time

    def late(root, r, cache):
        t = real(root, r, cache)
        return t + 1 if r == rel else t
    monkeypatch.setattr(pk, "_analysis_time", late)


def _fails_part_way(monkeypatch, error=pk.PackError("planted: a failure part-way")):
    real = pk.wrap_picture
    calls = []

    def wrap(data, t, frame_id):
        calls.append(frame_id)
        if len(calls) == 3:
            raise error
        return real(data, t, frame_id)
    monkeypatch.setattr(pk, "wrap_picture", wrap)


def _interrupted(monkeypatch):
    _fails_part_way(monkeypatch, KeyboardInterrupt())


def _disk_full(monkeypatch):
    _fails_part_way(monkeypatch, OSError(28, "No space left on device"))


def _put_fails(monkeypatch):
    monkeypatch.setattr(pk, "RENAME_RETRY_S", 0.2)

    def refused(src, dst):
        raise PermissionError(13, "Access is denied")
    monkeypatch.setattr(os, "replace", refused)


@pytest.mark.parametrize("fault", ["part-way", "verify", "put-in-place", "interrupt", "disk-full"])
def test_replace_that_fails_leaves_the_old_file_and_no_temporary_file(recording, tmp_path, monkeypatch, fault):
    target = tmp_path / "a.analysis.mcap"
    target.write_bytes(_old_analysis())
    {"part-way": _fails_part_way, "verify": _late_by_one, "put-in-place": _put_fails, "interrupt": _interrupted,
     "disk-full": _disk_full}[fault](monkeypatch)
    error, match = {"part-way": (pk.PackError, "planted"),
                    "verify": (pk.PackError, "check failed.*nothing was put in place"),
                    "put-in-place": (pk.PackError, "could not be put in place .*Access is denied"),
                    "interrupt": (KeyboardInterrupt, None), "disk-full": (OSError, "No space")}[fault]
    with pytest.raises(error, match=match):
        pk.pack_analysis(recording, target, verify=True, replace=True)
    assert target.read_bytes() == _old_analysis()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Rec", "a.analysis.mcap"]


def test_verify_that_fails_leaves_nothing(recording, tmp_path, monkeypatch, capsys):
    _late_by_one(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["rsforge pack-analysis", str(recording), "--verify"])
    with pytest.raises(SystemExit) as e:
        pk.main_pack_analysis()
    assert e.value.code == 1 and "check failed" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Rec"]


def test_a_temporary_file_that_exists_is_refused_and_kept(recording, tmp_path):
    (tmp_path / "a.analysis.mcap.partial").write_bytes(b"someone's")
    with pytest.raises(pk.PackError, match="partial exists"):
        pk.pack_analysis(recording, tmp_path / "a.analysis.mcap")
    assert (tmp_path / "a.analysis.mcap.partial").read_bytes() == b"someone's"
    assert not (tmp_path / "a.analysis.mcap").exists()


def test_without_replace_a_target_that_appears_is_never_replaced(recording, tmp_path, monkeypatch):
    calls = []

    def appear_while_refused(src, dst):        # refused once; the target appears meanwhile
        calls.append(dst)
        Path(dst).write_bytes(b"someone else's")
        raise PermissionError(13, "Access is denied")
    monkeypatch.setattr(os, "rename", appear_while_refused)
    with pytest.raises(pk.PackError, match="appeared while packing"):
        pk.pack_analysis(recording, tmp_path / "t.mcap")
    assert len(calls) == 1 and (tmp_path / "t.mcap").read_bytes() == b"someone else's"
    assert not (tmp_path / "t.mcap.partial").exists()


def test_a_replace_refused_twice_then_done_succeeds(recording, tmp_path, monkeypatch):
    first, _ = _packed(recording, tmp_path, "first.mcap")
    target = tmp_path / "a.mcap"
    target.write_bytes(_old_analysis())
    real = os.replace
    calls = []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) <= 2:
            raise PermissionError(13, "Access is denied")
        return real(src, dst)
    monkeypatch.setattr(os, "replace", flaky)
    assert pk.pack_analysis(recording, target, replace=True)["rename_retries"] == 2
    assert target.read_bytes() == first.read_bytes()


# ── the checker fails on each planted fault ─────────────────────────────────

def test_the_checker_fails_on_a_changed_byte(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    p = recording / A / "Host/lidar/sweeps/000002.png"
    p.write_bytes(p.read_bytes()[:-1] + bytes([p.read_bytes()[-1] ^ 1]))
    assert pk.check_analysis(recording, out)["problems"] == [["bytes", "Host/lidar/sweeps/000002.png"]]


def test_the_checker_fails_on_a_changed_time_in_the_manifest(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    p = recording / A / "Host/lidar/sweeps/_frame_manifest.json"
    doc = json.loads(p.read_text())
    doc["frames"][1]["capture_end_ns"] += 1
    p.write_text(json.dumps(doc))
    assert pk.check_analysis(recording, out)["problems"] == [
        ["time", "Host/lidar/sweeps/000001.png"], ["bytes", "Host/lidar/sweeps/_frame_manifest.json"]]


def test_the_checker_fails_on_an_extra_file(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    (recording / A / "Host/depth/_summary.json").unlink()
    assert pk.check_analysis(recording, out)["problems"] == [["extra", "Host/depth/_summary.json"]]


def test_the_checker_fails_on_a_missing_file(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    _put(recording / A, "Host/depth/notes.txt", b"written after the pack")
    assert pk.check_analysis(recording, out)["problems"] == [["missing", "Host/depth/notes.txt"]]


def test_the_checker_fails_on_a_stamped_file_carried_as_an_attachment(recording, tmp_path, monkeypatch):
    real = pk._analysis_time
    monkeypatch.setattr(pk, "_analysis_time",
                        lambda root, rel, cache: None if rel.endswith("sweeps/000001.png") else real(root, rel, cache))
    out, _ = _packed(recording, tmp_path)
    assert pk.check_analysis(recording, out)["problems"] == [
        ["time", "Host/lidar/sweeps/000001.png"], ["metadata", "rs-analysis"]]


def test_the_checker_fails_on_a_wrong_count_of_unstamped(recording, tmp_path, monkeypatch):
    real = pk._split
    monkeypatch.setattr(pk, "_split", lambda files, time_of: (lambda r: (r[0], r[1], r[2] + 1))(real(files, time_of)))
    out, _ = _packed(recording, tmp_path)
    assert pk.check_analysis(recording, out)["problems"] == [["metadata", "rs-analysis"]]


def test_the_checker_fails_on_the_recording_s_header(recording, tmp_path, monkeypatch):
    real = pk._write_packed
    monkeypatch.setattr(pk, "_write_packed", lambda f, root, m, a, c, library, *rest: real(f, root, m, a, c,
                                                                                         pk.LAYOUT, *rest))
    out, _ = _packed(recording, tmp_path)
    assert pk.check_analysis(recording, out)["problems"] == [["metadata", "the header's library is 'rs-recording/1'"]]


# ── one layout is never taken for the other ─────────────────────────────────

def test_the_recording_checker_refuses_an_analysis_file(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    with pytest.raises(pk.PackError, match=r"an analysis file \(layout rs-analysis/1\), not a packed recording"):
        pk.check_pack(recording, out)


def test_the_analysis_checker_refuses_a_recording_file(recording, tmp_path):
    out = tmp_path / "Rec.mcap"
    pk.pack(recording, out)
    with pytest.raises(pk.PackError, match=r"a packed recording \(layout rs-recording/1\), not an analysis file"):
        pk.check_analysis(recording, out)


def test_extract_refuses_an_analysis_file(recording, tmp_path, monkeypatch, capsys):
    out, _ = _packed(recording, tmp_path)
    with pytest.raises(pk.PackError) as e:
        pk.extract(out, tmp_path / "x")
    assert str(e.value) == ("this is an analysis file (layout rs-analysis/1), not a recording: unpack it whole "
                            "with 'rsforge unpack'; nothing was written")
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial").exists()
    monkeypatch.setattr(sys, "argv", ["rsforge extract", str(out), str(tmp_path / "x")])
    with pytest.raises(SystemExit) as exit_:
        pk.main_extract()
    assert exit_.value.code == 1 and "unpack it whole" in capsys.readouterr().err


@pytest.mark.parametrize("cut", [False, True], ids=["whole", "cut-off"])
def test_recover_refuses_an_analysis_file(recording, tmp_path, cut):
    out, _ = _packed(recording, tmp_path)
    if cut:
        out.write_bytes(out.read_bytes()[: out.stat().st_size // 2])
    with pytest.raises(pk.PackError) as e:
        pk.recover(out, tmp_path / "x")
    assert str(e.value) == ("this is an analysis file (layout rs-analysis/1), not a recording: unpack it whole "
                            "with 'rsforge unpack'; nothing was written")
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial").exists()


def test_unpack_tells_the_layout_from_the_file_not_its_name(recording, tmp_path):
    analysis, _ = _packed(recording, tmp_path, "looks_like_a_recording.mcap")
    recording_file = tmp_path / "looks_like.analysis.mcap"
    pk.pack(recording, recording_file)
    a = pk.unpack(analysis, tmp_path / "a")
    r = pk.unpack(recording_file, tmp_path / "r")
    assert a["layout"] == "rs-analysis/1" and _tree(tmp_path / "a") == _tree(recording / A)
    assert "layout" not in r and set(r) == {"files", "messages", "attachments"}
    assert _tree(tmp_path / "r") == {k: v for k, v in _tree(recording).items() if not k.startswith(A + "/")}


def test_unpack_refuses_an_analysis_record_of_another_layout(recording, tmp_path, monkeypatch):
    monkeypatch.setattr(pk, "ANALYSIS_LAYOUT", "rs-analysis/0")
    out, _ = _packed(recording, tmp_path)
    monkeypatch.undo()
    with pytest.raises(pk.PackError, match="not a rs-analysis/1 file .*nothing was written"):
        pk.unpack(out, tmp_path / "back")
    assert not (tmp_path / "back").exists()


def test_pack_analysis_is_registered_with_a_help_line():
    from rsforge import cli
    assert cli.TOOL_COMMANDS["pack-analysis"] == "rsforge.sensor_tools.pack:main_pack_analysis"
    assert cli._HELP["pack-analysis"]


def test_a_folder_named_analysis_output_inside_it_is_packed_too(recording, tmp_path):
    _put(recording / A, "Host/analysis_output/notes.txt", b"a lane's own folder of that name")
    out, report = _packed(recording, tmp_path, verify=True)
    _, names = _messages(out)
    assert "Host/analysis_output/notes.txt" in names
    pk.unpack(out, tmp_path / "back")
    assert _tree(tmp_path / "back") == _tree(recording / A)


# ── --replace replaces only an analysis file (it reads so from its front) ───

def test_replace_refuses_a_packed_recording(recording, tmp_path, monkeypatch, capsys):
    target = tmp_path / "Rec.mcap"
    pk.pack(recording, target)
    before = target.read_bytes()
    monkeypatch.setattr(sys, "argv", ["rsforge pack-analysis", str(recording), "-o", str(target), "--replace"])
    with pytest.raises(SystemExit) as e:
        pk.main_pack_analysis()
    err = capsys.readouterr().err
    assert e.value.code == 1 and "is not an analysis file (rs-analysis/1)" in err and "Traceback" not in err
    assert target.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Rec", "Rec.mcap"]


@pytest.mark.parametrize("content", [b"", b"plain text", b"\x89MCAP0\r\n", b"\x89MCAP0\r\n\x01\xff"],
                         ids=["empty", "text", "magic-only", "header-cut"])
def test_replace_refuses_any_other_file(recording, tmp_path, content):
    target = tmp_path / "a.mcap"
    target.write_bytes(content)
    with pytest.raises(pk.PackError, match="is not an analysis file"):
        pk.pack_analysis(recording, target, replace=True)
    assert target.read_bytes() == content and not (tmp_path / "a.mcap.partial").exists()


def test_replace_refuses_a_link_even_to_an_analysis_file(recording, tmp_path):
    first, _ = _packed(recording, tmp_path, "first.mcap")
    _link(tmp_path / "a.mcap", first, is_dir=False)
    with pytest.raises(pk.PackError, match="is a link"):
        pk.pack_analysis(recording, tmp_path / "a.mcap", replace=True)
    assert (tmp_path / "a.mcap").is_symlink()


def test_replace_takes_a_cut_off_analysis_file(recording, tmp_path):
    first, _ = _packed(recording, tmp_path, "first.mcap")
    target = tmp_path / "a.mcap"
    target.write_bytes(first.read_bytes()[:100])
    assert pk.pack_analysis(recording, target, replace=True)["replaced"] is True
    assert target.read_bytes() == first.read_bytes()


def test_replace_refuses_an_analysis_header_with_another_profile(recording, tmp_path):
    from mcap.writer import Writer
    target = tmp_path / "a.mcap"
    with open(target, "wb") as f:
        w = Writer(f)
        w.start(profile="ros2", library=pk.ANALYSIS_LAYOUT)
        w.finish()
    with pytest.raises(pk.PackError, match="is not an analysis file"):
        pk.pack_analysis(recording, target, replace=True)


# ── inside the recording, decided on resolved paths ─────────────────────────

def test_an_output_through_a_link_to_the_recording_is_refused(recording, tmp_path):
    alias = tmp_path / "linkrec"
    _link(alias, recording)
    config = recording / "Host/RGB/sensor_config.json"
    before = config.read_bytes()
    for out, replace in [(alias / "Host/RGB/sensor_config.json", True), (alias / A / "z.mcap", False)]:
        with pytest.raises(pk.PackError, match="inside the recording"):
            pk.pack_analysis(recording, out, replace=replace)
    assert config.read_bytes() == before and not (recording / A / "z.mcap").exists()
    with pytest.raises(pk.PackError, match="inside the recording"):
        pk.pack(recording, alias / "x.mcap")
    assert not (recording / "x.mcap").exists() and not (recording / "x.mcap.partial").exists()


def test_an_output_through_dot_dot_into_the_recording_is_refused(recording, tmp_path):
    (tmp_path / "side").mkdir()
    out = tmp_path / "side" / ".." / "Rec" / "x.mcap"
    for run in (lambda: pk.pack_analysis(recording, out), lambda: pk.pack(recording, out)):
        with pytest.raises(pk.PackError, match="inside the recording"):
            run()
    assert not (recording / "x.mcap").exists()


# ── no session marker in an analysis file ───────────────────────────────────

MARKERS = [".rs_session", "Host/depth/.rs_session", ".RS_SESSION"] + ([] if os.name == "nt" else [".rs_session."])


@pytest.mark.parametrize("rel", MARKERS)
def test_a_marker_in_the_analysis_folder_is_refused(recording, tmp_path, rel):
    _put(recording / A, rel, b"marker")
    _refused(recording, tmp_path, rf"a session marker in the analysis folder: {re.escape(rel)}")


def _with_a_marker(recording, tmp_path, monkeypatch, rel=".rs_session"):
    """An analysis file that carries a marker: the packer's refusal switched off to make it."""
    _put(recording / A, rel, b"marker")
    monkeypatch.setattr(pk, "_marker_spellings", lambda names: [])
    out, _ = _packed(recording, tmp_path)
    monkeypatch.undo()
    return out


@pytest.mark.parametrize("rel", [".rs_session", "Host/depth/.RS_SESSION"])
def test_unpack_refuses_an_analysis_file_that_carries_a_marker(recording, tmp_path, monkeypatch, rel):
    out = _with_a_marker(recording, tmp_path, monkeypatch, rel)
    with pytest.raises(pk.PackError, match=rf"a session marker in an analysis file \('{re.escape(rel)}'\).*nothing "
                                           r"was written"):
        pk.unpack(out, tmp_path / "back")
    assert not (tmp_path / "back").exists() and not (tmp_path / "back.partial").exists()


def test_the_checker_reports_a_marker(recording, tmp_path, monkeypatch):
    out = _with_a_marker(recording, tmp_path, monkeypatch, "Host/depth/.rs_session")
    assert pk.check_analysis(recording, out)["problems"] == [["marker", "Host/depth/.rs_session"]]


# ── unpack of an analysis file: all or nothing ─────────────────────────────

def _damage_second_chunk(out):
    with open(out, "rb") as f:
        chunks = sorted(make_reader(f).get_summary().chunk_indexes, key=lambda c: c.chunk_start_offset)
    second = chunks[1]
    data = bytearray(out.read_bytes())
    data[second.chunk_start_offset + second.chunk_length - 40] ^= 0x40
    out.write_bytes(bytes(data))


def test_unpack_of_a_damaged_analysis_file_leaves_nothing(recording, tmp_path, monkeypatch, capsys):
    out, _ = _packed(recording, tmp_path)
    _damage_second_chunk(out)
    with pytest.raises(pk.PackError, match="damaged.*; nothing was written$"):
        pk.unpack(out, tmp_path / "back")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Rec", "a.analysis.mcap"]
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(sys, "argv", ["rsforge unpack", str(out), str(tmp_path / "empty")])
    with pytest.raises(SystemExit) as e:
        pk.main_unpack()
    assert e.value.code == 1 and "Traceback" not in capsys.readouterr().err
    assert list((tmp_path / "empty").iterdir()) == [] and not (tmp_path / "empty.partial").exists()


def test_unpack_of_an_analysis_file_goes_through_partial(recording, tmp_path, monkeypatch):
    out, _ = _packed(recording, tmp_path)
    seen = []
    real = pk._create
    monkeypatch.setattr(pk, "_create", lambda folder, rel, data: (seen.append(folder.name), real(folder, rel, data)))
    (tmp_path / "back").mkdir()                                  # an empty target is taken
    pk.unpack(out, tmp_path / "back")
    assert set(seen) == {"back.partial"} and not (tmp_path / "back.partial").exists()
    assert _tree(tmp_path / "back") == _tree(recording / A)


def test_unpack_of_an_analysis_file_refuses_an_existing_partial(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    _put(tmp_path, "back.partial/theirs.txt", b"x")
    with pytest.raises(pk.PackError, match="back.partial exists.*nothing was written"):
        pk.unpack(out, tmp_path / "back")
    assert _tree(tmp_path / "back.partial") == {"theirs.txt": b"x"} and not (tmp_path / "back").exists()


def test_unpack_of_an_analysis_file_interrupted_leaves_nothing(recording, tmp_path, monkeypatch):
    out, _ = _packed(recording, tmp_path)
    real = pk._create
    calls = []

    def create(folder, rel, data):
        calls.append(rel)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(folder, rel, data)
    monkeypatch.setattr(pk, "_create", create)
    with pytest.raises(KeyboardInterrupt):
        pk.unpack(out, tmp_path / "back")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Rec", "a.analysis.mcap"]


def test_unpack_of_an_analysis_file_retries_its_rename(recording, tmp_path, monkeypatch):
    out, _ = _packed(recording, tmp_path)
    real = os.rename
    calls = []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) <= 2:
            raise PermissionError(13, "Access is denied")
        return real(src, dst)
    monkeypatch.setattr(os, "rename", flaky)
    assert pk.unpack(out, tmp_path / "back")["rename_retries"] == 2
    assert _tree(tmp_path / "back") == _tree(recording / A)


# ── plain refusals: an output folder missing or not writable, an input not readable ──

def _cannot_chmod():
    return os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0)


@pytest.mark.parametrize("command", ["pack", "pack-analysis"])
def test_an_output_folder_that_does_not_exist_is_a_plain_refusal(recording, tmp_path, monkeypatch, capsys, command):
    main = {"pack": pk.main_pack, "pack-analysis": pk.main_pack_analysis}[command]
    monkeypatch.setattr(sys, "argv", [f"rsforge {command}", str(recording), "-o", str(tmp_path / "no" / "x.mcap")])
    with pytest.raises(SystemExit) as e:
        main()
    err = capsys.readouterr().err
    assert e.value.code == 1 and err.startswith("refused: cannot write") and "Traceback" not in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Rec"]


@pytest.mark.skipif(_cannot_chmod(), reason="needs POSIX permissions and an account they bind")
@pytest.mark.parametrize("command", ["pack", "pack-analysis"])
def test_an_output_folder_that_cannot_be_written_is_a_plain_refusal(recording, tmp_path, command):
    locked = tmp_path / "locked"
    locked.mkdir()
    old = locked / "x.mcap"
    if command == "pack-analysis":
        _packed(recording, tmp_path, "first.mcap")
        shutil.copyfile(tmp_path / "first.mcap", old)
    before = old.read_bytes() if old.exists() else None
    locked.chmod(0o500)
    try:
        run = {"pack": lambda: pk.pack(recording, locked / "y.mcap"),
               "pack-analysis": lambda: pk.pack_analysis(recording, old, replace=True)}[command]
        with pytest.raises(pk.PackError, match="cannot write .*Permission denied; nothing was written"):
            run()
        assert sorted(p.name for p in locked.iterdir()) == (["x.mcap"] if before is not None else [])
        if before is not None:
            assert old.read_bytes() == before
    finally:
        locked.chmod(0o700)


@pytest.mark.skipif(_cannot_chmod(), reason="needs POSIX permissions and an account they bind")
@pytest.mark.parametrize("command", ["pack", "pack-analysis"])
@pytest.mark.parametrize("what", ["file", "folder"])
def test_an_input_that_cannot_be_read_is_a_plain_refusal(recording, tmp_path, command, what):
    base = recording / A if command == "pack-analysis" else recording
    rel = {"file": "Host/depth/sequence/depth_strip.png" if command == "pack-analysis" else "Host/RGB/rgb/000002.png",
           "folder": "Host/depth/sequence" if command == "pack-analysis" else "Host/RGB/rgb"}[what]
    target = base / rel
    target.chmod(0)
    try:
        run = {"pack": lambda: pk.pack(recording, tmp_path / "x.mcap", verify=True),
               "pack-analysis": lambda: pk.pack_analysis(recording, tmp_path / "x.mcap", verify=True)}[command]
        with pytest.raises(pk.PackError, match=rf"cannot read .*{re.escape(rel)}.*nothing was written"):
            run()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["Rec"]
    finally:
        target.chmod(0o755 if what == "folder" else 0o644)


# ── wording, -o ─────────────────────────────────────────────────────────────

def test_a_refused_put_in_place_says_what_was_not_done(recording, tmp_path, monkeypatch):
    def gone(src, dst):
        raise FileNotFoundError(2, "No such file or directory")
    monkeypatch.setattr(os, "rename", gone)
    with pytest.raises(pk.PackError, match=r"could not be put in place \(.*\); nothing was put in place$"):
        pk.pack_analysis(recording, tmp_path / "x.mcap")


@pytest.mark.parametrize("flag", ["-o", "--out"])
def test_pack_takes_both_spellings_of_the_output(recording, tmp_path, monkeypatch, capsys, flag):
    monkeypatch.setattr(sys, "argv", ["rsforge pack", str(recording), flag, str(tmp_path / "r.mcap")])
    pk.main_pack()
    assert json.loads(capsys.readouterr().out)["file"] == str(tmp_path / "r.mcap")
    monkeypatch.setattr(sys, "argv", ["rsforge pack-analysis", str(recording), flag, str(tmp_path / "a.mcap")])
    pk.main_pack_analysis()
    assert json.loads(capsys.readouterr().out)["file"] == str(tmp_path / "a.mcap")


def test_replace_reads_the_target_again_before_it_replaces_it(recording, tmp_path, monkeypatch):
    target = tmp_path / "a.mcap"
    target.write_bytes(_old_analysis())
    pk.pack(recording, tmp_path / "Rec.mcap")
    recording_bytes = (tmp_path / "Rec.mcap").read_bytes()
    real = pk._write_packed

    def swapped_meanwhile(*args):
        target.write_bytes(recording_bytes)              # a packed recording put there while this is written
        return real(*args)
    monkeypatch.setattr(pk, "_write_packed", swapped_meanwhile)
    with pytest.raises(pk.PackError, match="is not an analysis file"):
        pk.pack_analysis(recording, target, replace=True)
    assert target.read_bytes() == recording_bytes and not (tmp_path / "a.mcap.partial").exists()
