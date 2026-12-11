"""rsforge pack / unpack and the checker, on a small made-up recording.

The recording is built in a temp folder: no real capture is committed. The
checker must pass on a fresh pack and FAIL on each planted fault (a changed
byte, a missing file, an extra file, a wrong time), one test each.
"""
import contextlib
import inspect
import json
import os
import random
import shutil
import stat
import struct
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcap.reader import make_reader
from mcap.records import Schema
from mcap.stream_reader import StreamReader
from mcap.writer import IndexType, Writer
from mcap_ros2.decoder import DecoderFactory

from rsforge.sensor_tools import pack as pk

T0 = 16_398_913_587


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
    p.write_bytes(data if isinstance(data, bytes) else json.dumps(data, indent="\t").encode())


@pytest.fixture
def recording(tmp_path):
    """Two sensors on one host, TrackedActors, FrameCosts and whole-recording files."""
    r = tmp_path / "Rec"
    _put(r, ".rs_session", b"marker\n")
    for n in range(8):
        t = T0 + n * 33_333_333
        _put(r, f"TrackedActors/{n:06d}.json",
             {"frame": n, "capture_end_ns": t, "actors": [], "removed": {"actors": [], "components": []}})
        _put(r, f"FrameCosts/{n:06d}.json", {"frame": n, "total_ms": 1.5})
        for s in ("RGB", "Depth"):
            _put(r, f"Host/{s}/metadata/{n:06d}.json", {"frame": n, "capture_start_ns": t - 5, "capture_end_ns": t})
        _put(r, f"Host/RGB/rgb/{n:06d}.png", _png(n))
        _put(r, f"Host/Depth/raw/{n:06d}.exr", bytes([n]) * (50 + n))
        _put(r, f"Host/Depth/raw_colorized/{n:06d}.png", _png(100 + n))
    for s in ("RGB", "Depth"):
        _put(r, f"Host/{s}/sensor_config.json", {"sensor_type": s})
    _put(r, "Host/Depth/imu_data.csv", b"frame,ax\n0,1.0\n")
    return r


def _rel(topic, n):
    """The file a message on ``topic`` with sequence ``n`` stands for: ``<folder>/<n:06d>.<ext>``."""
    folder, _, ext = topic.rpartition(".")
    return f"{folder}/{n:06d}.{ext}"


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}


def _kinds(check):
    return sorted({kind for kind, _ in check["problems"]})


def _packed(recording, tmp_path, name="a.mcap", **kw):
    out = tmp_path / name
    report = pk.pack(recording, out, **kw)
    return out, report


# ── round trip and the checker passing ──────────────────────────────────────

@pytest.mark.parametrize("compression", ["zstd", "none"])
def test_round_trip_and_the_checker_passes(recording, tmp_path, compression):
    out, report = _packed(recording, tmp_path, compression=compression)
    files = _tree(recording)
    frame_files = [k for k in files if k.split("/")[-1][:6].isdigit()]
    assert report["messages"] == len(frame_files) == 8 * 7
    assert report["attachments"] == len(files) - len(frame_files) == 4
    assert report["unstamped"] == 0 and report["left_out"] == 0
    assert report["bytes"] == out.stat().st_size
    check = pk.check_pack(recording, out)
    assert check["problems"] == []
    assert check["files"] == check["carried"] == len(files)
    assert check["pictures"] == 16
    back = pk.unpack(out, tmp_path / "back")
    assert back["files"] == len(files)
    assert _tree(tmp_path / "back") == files


def test_messages_carry_their_times_and_the_metadata_has_no_start_time(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    with open(out, "rb") as f:
        reader = make_reader(f)
        meta = {m.name: m.metadata for m in reader.iter_metadata()}
        rows = [(c.topic, m.sequence, m.log_time, m.publish_time) for _, c, m in reader.iter_messages()]
    assert meta == {pk.METADATA_NAME: {
        "layout": "rs-recording/1",
        "time_base": "world time in nanoseconds (capture_end_ns); it restarts when a world loads",
        "messages": "56", "attachments": "4", "unstamped": "0", "frame_times": "table"},
        pk.FRAMES_NAME: {str(n): str(T0 + n * 33_333_333) for n in range(8)}}
    assert ("FrameCosts.json", 3, T0 + 3 * 33_333_333, T0 + 3 * 33_333_333) in rows
    assert ("Host/Depth/raw.exr", 7, T0 + 7 * 33_333_333, T0 + 7 * 33_333_333) in rows


def test_pack_changes_nothing_in_the_recording(recording, tmp_path):
    before = _tree(recording)
    _packed(recording, tmp_path, verify=True)
    assert _tree(recording) == before


# ── the checker fails on each planted fault ─────────────────────────────────

def test_checker_fails_on_a_changed_byte(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    p = recording / "Host/RGB/rgb/000003.png"
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    assert pk.check_pack(recording, out)["problems"] == [["bytes", "Host/RGB/rgb/000003.png"]]


def test_checker_fails_on_a_missing_file(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    _put(recording, "Host/RGB/notes.txt", b"written after the pack")
    assert pk.check_pack(recording, out)["problems"] == [["missing", "Host/RGB/notes.txt"]]


def test_checker_fails_on_an_extra_file(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    (recording / "Host/Depth/raw/000005.exr").unlink()
    assert pk.check_pack(recording, out)["problems"] == [["extra", "Host/Depth/raw/000005.exr"]]


def test_checker_fails_on_a_wrong_time(recording, tmp_path, monkeypatch):
    real = pk._frame_time

    def one_ns_late(root, rel, cache):
        t = real(root, rel, cache)
        return t + 1 if rel == "Host/Depth/raw/000002.exr" else t
    monkeypatch.setattr(pk, "_frame_time", one_ns_late)
    out, report = _packed(recording, tmp_path)
    assert report["frame_times"] == "inconsistent" and report["inconsistent_frame"] == 2
    assert pk.check_pack(recording, out)["problems"] == [
        ["time", "Host/Depth/raw/000002.exr"],
        ["frames", "frame_times says 'inconsistent', the folder gives 'table'"],
        ["frames", "no rs-frames record"]]


def test_the_checker_reads_a_frame_s_json_once_for_its_times(recording, tmp_path, monkeypatch):
    out, _ = _packed(recording, tmp_path)
    opened = []
    real = open

    def counting_open(file, *a, **k):
        opened.append(Path(file).relative_to(recording).as_posix() if str(file).startswith(str(recording)) else "")
        return real(file, *a, **k)
    monkeypatch.setattr("builtins.open", counting_open)
    assert pk.check_pack(recording, out)["problems"] == []
    # Once for the times of every file of its frame, once to hash it.
    assert opened.count("Host/RGB/metadata/000003.json") == 2 and opened.count("TrackedActors/000003.json") == 2


def test_a_picture_s_time_rule_is_not_cached_for_the_other_files_of_its_frame(tmp_path):
    # A time past 2**31 s fits no picture stamp, so a picture gets none; the other files of the frame keep it.
    t = (pk._INT32_MAX + 1) * 1_000_000_000
    _put(tmp_path, "Host/S/metadata/000001.json", {"capture_end_ns": t})
    on_disk = {"Host/S/metadata/000001.json": str(tmp_path / "Host/S/metadata/000001.json")}
    sources: dict = {}
    assert pk._expected_time("Host/S/rgb/000001.png", on_disk, sources) is None
    assert pk._expected_time("Host/S/raw/000001.exr", on_disk, sources) == t
    assert pk._expected_time("Host/S/rgb/000001.png", on_disk, sources) is None


def test_checker_fails_on_a_wrong_picture_stamp(recording, tmp_path, monkeypatch):
    real = pk.wrap_picture
    monkeypatch.setattr(pk, "wrap_picture", lambda data, t, frame_id: real(data, t + 1, frame_id))
    out, _ = _packed(recording, tmp_path)
    assert _kinds(pk.check_pack(recording, out)) == ["picture"]


def test_checker_fails_on_a_stamped_frame_carried_as_attachment(recording, tmp_path, monkeypatch):
    real = pk._frame_time
    monkeypatch.setattr(pk, "_frame_time",
                        lambda root, rel, cache: None if rel.endswith("000001.exr") else real(root, rel, cache))
    out, _ = _packed(recording, tmp_path)
    assert pk.check_pack(recording, out)["problems"] == [["time", "Host/Depth/raw/000001.exr"]]


def test_verify_without_the_decoder_is_refused_before_anything_is_written(recording, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mcap_ros2.decoder", None)     # a broken install: the import fails
    with pytest.raises(pk.PackError, match="mcap-ros2-support"):
        pk.pack(recording, tmp_path / "a.mcap", verify=True)
    assert list(tmp_path.iterdir()) == [recording]


def test_verify_refuses_a_bad_file_and_leaves_it_partial(recording, tmp_path, monkeypatch):
    real = pk._frame_time

    def one_ns_late(root, rel, cache):
        t = real(root, rel, cache)
        return t + 1 if rel == "Host/Depth/raw/000002.exr" else t
    monkeypatch.setattr(pk, "_frame_time", one_ns_late)
    with pytest.raises(pk.PackError, match="check failed"):
        pk.pack(recording, tmp_path / "a.mcap", verify=True)
    assert not (tmp_path / "a.mcap").exists() and (tmp_path / "a.mcap.partial").exists()


# ── byte-identical packs ────────────────────────────────────────────────────

def test_two_packs_are_identical(recording, tmp_path):
    a, _ = _packed(recording, tmp_path, "a.mcap")
    b, _ = _packed(recording, tmp_path, "b.mcap")
    assert a.read_bytes() == b.read_bytes()


def test_a_plain_copy_packs_identically(recording, tmp_path):
    copy = tmp_path / "elsewhere" / "Copy"
    shutil.copytree(recording, copy, copy_function=shutil.copyfile)   # contents only, new dates
    for p in copy.rglob("*"):
        os.utime(p, (1_000_000_000, 1_000_000_000))
    a, _ = _packed(recording, tmp_path, "a.mcap")
    b, _ = _packed(copy, tmp_path, "b.mcap")
    assert a.read_bytes() == b.read_bytes()


# ── the picture envelope ────────────────────────────────────────────────────

@pytest.mark.parametrize("id_len", range(9))
def test_wrapper_at_every_alignment(id_len):
    schema = Schema(id=1, name=pk.PICTURE_SCHEMA, encoding="ros2msg", data=pk.PICTURE_MSGDEF)
    decoder = DecoderFactory().decoder_for("cdr", schema)
    frame_id = "h/s" + "x" * id_len
    for data_len in range(9):
        data = bytes(range(1, data_len + 1))
        t = 5_000_000_001 + data_len
        msg = pk.wrap_picture(data, t, frame_id)
        assert msg.endswith(data) or data_len == 0
        assert pk.unwrap_picture(msg) == data
        decoded = decoder(msg)
        assert bytes(decoded.data) == data and decoded.format == "png"
        assert decoded.header.frame_id == frame_id
        assert decoded.header.stamp.sec * 10**9 + decoded.header.stamp.nanosec == t


def test_unwrap_refuses_a_message_cut_short():
    msg = pk.wrap_picture(b"abcdef", 1, "h/s")
    with pytest.raises(pk.PackError):
        pk.unwrap_picture(msg[:-1])


# ── files without a time ────────────────────────────────────────────────────

def test_a_frame_file_without_a_time_is_a_counted_attachment(recording, tmp_path):
    (recording / "Host/RGB/metadata/000004.json").unlink()
    _put(recording, "Host/Depth/raw/0000009.exr", b"not the plain form of 9")
    out, report = _packed(recording, tmp_path)
    assert report["unstamped"] == 2
    with open(out, "rb") as f:
        names = {a.name for a in make_reader(f).iter_attachments()}
    assert {"Host/RGB/rgb/000004.png", "Host/Depth/raw/0000009.exr"} <= names
    assert pk.check_pack(recording, out)["problems"] == []
    pk.unpack(out, tmp_path / "back")
    assert _tree(tmp_path / "back") == _tree(recording)


def test_a_time_that_is_not_an_integer_is_no_time(recording, tmp_path):
    p = recording / "Host/Depth/metadata/000006.json"
    p.write_text(json.dumps({"frame": 6, "capture_end_ns": True}))
    _, report = _packed(recording, tmp_path)
    # frame 6 of Depth: the metadata JSON itself, raw and raw_colorized
    assert report["unstamped"] == 3


# ── what is left out, and what is refused ───────────────────────────────────

def test_the_analysis_folder_is_left_out_and_counted(recording, tmp_path):
    _put(recording, "analysis_output/depth/000001.png", _png(1))
    _put(recording, "analysis_output/run_manifest.json", {})
    out, report = _packed(recording, tmp_path, verify=True)
    assert report["left_out"] == 2 and report["verified"] is True
    pk.unpack(out, tmp_path / "back")
    assert not (tmp_path / "back" / "analysis_output").exists()


def test_an_existing_output_is_refused(recording, tmp_path):
    (tmp_path / "a.mcap").write_bytes(b"x")
    with pytest.raises(pk.PackError, match="exists"):
        pk.pack(recording, tmp_path / "a.mcap")
    assert (tmp_path / "a.mcap").read_bytes() == b"x"


def test_a_link_inside_the_recording_is_refused(recording, tmp_path):
    try:
        (recording / "Host/link").symlink_to(recording / "Host/RGB", target_is_directory=True)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"this platform or account cannot make a symbolic link here: {e}")
    with pytest.raises(pk.PackError, match="a link inside the recording: Host/link"):
        pk.pack(recording, tmp_path / "b.mcap")
    assert not (tmp_path / "b.mcap").exists() and not (tmp_path / "b.mcap.partial").exists()


class _Junction:
    """A folder's directory entry as Python 3.11 on Windows gives a junction.

    No ``is_junction`` (it exists from 3.12), not a symbolic link, a folder, and the
    reparse-point bit set in ``st_file_attributes``.
    """

    def __init__(self, entry):
        self.name, self.path, self._entry = entry.name, entry.path, entry

    def is_symlink(self):
        return False

    def is_dir(self, follow_symlinks=True):
        return True

    def is_file(self, follow_symlinks=True):
        return False

    def stat(self, follow_symlinks=True):
        st = self._entry.stat(follow_symlinks=False)
        return SimpleNamespace(st_mode=st.st_mode, st_size=st.st_size, st_mtime_ns=st.st_mtime_ns,
                               st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)


def test_a_junction_is_refused_without_is_junction(recording, tmp_path, monkeypatch):
    real = os.scandir

    @contextlib.contextmanager
    def listing(path):
        with real(path) as entries:
            yield [_Junction(e) if e.name == "Depth" else e for e in entries]
    monkeypatch.setattr(os, "scandir", listing)
    with pytest.raises(pk.PackError, match="a link inside the recording: Host/Depth"):
        pk.pack(recording, tmp_path / "b.mcap")
    assert not (tmp_path / "b.mcap").exists() and not (tmp_path / "b.mcap.partial").exists()


def _disk_files_by_os_walk(root, leave_out):
    """The checker's folder walk as it was written before it was made linear: the reference it must still equal."""
    problems, on_disk = [], {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != leave_out]
        for name in dirnames + filenames:
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            if os.path.islink(path):
                problems.append(["link", rel])
            elif name in filenames:
                on_disk[rel] = path
    return on_disk, problems


@pytest.mark.parametrize("leave_out", ["analysis_output", None])
def test_the_checker_s_folder_walk_equals_os_walk(recording, tmp_path, leave_out):
    _put(recording, "Host/RGB/analysis_output/x.json", b"{}")             # a nested leave_out folder
    _put(recording, "analysis_output/deep/y.png", b"p")
    _put(recording, "Host/Depth/raw/analysis_output", b"a file of that name")
    for odd in ("a b.json", "ünï cödé.csv", ".hidden", "x.y.z", "#1 (copy)"):
        _put(recording, f"Host/odd {odd}/{odd}", b"o")
    (recording / "Host/empty").mkdir()
    try:
        (recording / "Host/file_link.exr").symlink_to(recording / "Host/Depth/raw/000001.exr")
        (recording / "Host/folder_link").symlink_to(recording / "Host/RGB", target_is_directory=True)
        (recording / "Host/broken_link").symlink_to(recording / "nowhere")
        (recording / "Host/Depth/analysis_output").symlink_to(recording / "Host/RGB", target_is_directory=True)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"this platform or account cannot make a symbolic link here: {e}")
    on_disk, problems = pk._disk_files(str(recording), leave_out)
    want, want_problems = _disk_files_by_os_walk(str(recording), leave_out)
    assert on_disk == want and sorted(problems) == sorted(want_problems)
    assert ["link", "Host/file_link.exr"] in problems and ["link", "Host/folder_link"] in problems
    assert ("Host/RGB/analysis_output/x.json" in on_disk) == (leave_out is None)


@pytest.mark.skipif(os.name != "nt", reason="a junction")
@pytest.mark.parametrize("leave_out", ["analysis_output", None])
def test_the_checker_s_folder_walk_reports_a_junction_and_never_enters_it(recording, tmp_path, leave_out):
    import _winapi
    _put(recording, "Host/RGB/analysis_output/x.json", b"{}")
    before, before_problems = pk._disk_files(str(recording), leave_out)
    _put(tmp_path, "outside/a.json", b"{}")
    _put(tmp_path, "outside/b.json", b"{}")
    (tmp_path / "vanished").mkdir()
    for link, target in (("Host/junction", "outside"), ("junction_top", "outside"),
                         ("Host/broken_junction", "vanished")):
        _winapi.CreateJunction(str(tmp_path / target), str(recording / link))
    (tmp_path / "vanished").rmdir()
    on_disk, problems = pk._disk_files(str(recording), leave_out)
    assert on_disk == before                                   # nothing behind a junction, everything else as before
    assert sorted(problems) == sorted(before_problems + [["link", "Host/junction"], ["link", "junction_top"],
                                                         ["link", "Host/broken_junction"]])


def _outcome(walk, root, leave_out):
    """What a folder walk gives, or the error it raises (its type and text)."""
    try:
        on_disk, problems = walk(root, leave_out)
        return on_disk, sorted(problems)
    except ValueError as e:
        return type(e).__name__, str(e)


@pytest.mark.skipif(os.name != "nt", reason="names that Windows' path functions rewrite")
@pytest.mark.parametrize("root_name", ["Rec", "Rec "])
@pytest.mark.parametrize("leave_out", ["analysis_output", None])
def test_the_checker_s_folder_walk_equals_os_walk_where_windows_rewrites_names(tmp_path, root_name, leave_out):
    # relpath drops a trailing dot or space from a path's LAST name only: a folder so named keeps it in the
    # paths below it. Every name is made through the \\?\ prefix, which leaves names as written.
    root = os.path.join(str(tmp_path), root_name)
    for rel in ("Host/sub /f.txt", "Host/sub /in /deeper /z.json", "Host/sub /g.", "Host/dots../in /g.txt",
                "Host/x. . /y", "Host/f. ", "Host/plain/a.txt", "analysis_output /f.txt", "analysis_output./g.txt",
                "Host/analysis_output/h.txt", "Host/a b/c d.json", "Host/console/aux_x.txt"):
        path = "\\\\?\\" + os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(rel.encode())
    assert _outcome(pk._disk_files, root, leave_out) == _outcome(_disk_files_by_os_walk, root, leave_out)
    on_disk, _ = pk._disk_files(root, leave_out)
    if root_name == "Rec":
        assert "Host/sub /f.txt" in on_disk and "Host/sub /in /deeper /z.json" in on_disk


@pytest.mark.skipif(os.name != "nt", reason="device names")
@pytest.mark.parametrize("name", ["aux", "NUL", "com1", "LPT1.png", "prn "])
def test_a_device_name_gives_what_os_walk_gave(tmp_path, name):
    # A file or a folder so named: the same paths as before, or the same error.
    for rel in (f"Host/{name}", f"Host/{name}x/f.txt", f"Dev/{name}/f.txt", "Host/plain.txt"):
        path = "\\\\?\\" + os.path.join(str(tmp_path), "Rec", *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"x")
    root = os.path.join(str(tmp_path), "Rec")
    assert _outcome(pk._disk_files, root, None) == _outcome(_disk_files_by_os_walk, root, None)


class _CountedName(str):
    """A file name that counts the equality tests made on it."""
    tests = 0

    def __eq__(self, other):
        type(self).tests += 1
        return str.__eq__(self, other)

    __hash__ = str.__hash__


class _NamedEntry:
    """A directory entry whose name is a :class:`_CountedName`."""

    def __init__(self, entry):
        self._entry, self.name, self.path = entry, _CountedName(entry.name), entry.path

    def __getattr__(self, attr):
        return getattr(self._entry, attr)


def test_the_checker_s_folder_walk_is_linear_in_a_folder_s_files(tmp_path, monkeypatch):
    # A membership test in a list of the folder's names compares each name with
    # the ones before it: n * n / 2 tests for n files. The walk must make none.
    for n in range(1000):
        (tmp_path / f"{n:06d}.json").write_bytes(b"{}")
    real = os.scandir

    class Listing:          # what os.scandir returns: an iterator that is its own context manager
        def __init__(self, path):
            with real(path) as entries:
                self._entries = iter([_NamedEntry(e) for e in entries])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._entries)
    monkeypatch.setattr(os, "scandir", Listing)
    _CountedName.tests = 0
    on_disk, _ = pk._disk_files(str(tmp_path), None)
    assert len(on_disk) == 1000 and _CountedName.tests < 1000


def test_empty_folders_are_counted_and_change_no_byte(recording, tmp_path):
    a, report = _packed(recording, tmp_path, "a.mcap")
    assert report["empty_folders"] == 0
    (recording / "Host/Empty").mkdir()
    (recording / "Host/Outer/Inner").mkdir(parents=True)        # Outer holds Inner: not empty
    (recording / "analysis_output/blank").mkdir(parents=True)  # inside an analysis folder: not counted
    b, report = _packed(recording, tmp_path, "b.mcap")
    assert report["empty_folders"] == 2
    assert pk.pack(recording, tmp_path / "c.mcap", dry_run=True)["empty_folders"] == 2
    assert a.read_bytes() == b.read_bytes()


def test_an_output_inside_the_recording_is_refused(recording):
    with pytest.raises(pk.PackError, match="inside the recording"):
        pk.pack(recording, recording / "x.mcap")


def test_default_output_is_beside_the_folder(recording):
    report = pk.pack(recording)
    assert Path(report["file"]) == recording.parent / "Rec.mcap"
    assert (recording.parent / "Rec.mcap").is_file()


def test_unpack_refuses_a_folder_that_is_not_empty(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    _put(tmp_path, "back/keep.txt", b"mine")
    with pytest.raises(pk.PackError, match="not an empty folder"):
        pk.unpack(out, tmp_path / "back")
    assert _tree(tmp_path / "back") == {"keep.txt": b"mine"}


def _write(path, topics=(), messages=(), attachments=(), layout="rs-recording/1", counts=None, encoding="json",
           edit=None, **writer_args):
    """A file written by hand, in exactly the order given: channels registered in
    ``topics`` order, ``messages`` as (topic, sequence, time, bytes), then
    ``attachments`` as (name, bytes), then the layout's metadata. ``edit(w)``
    may change the writer's summary (its private lists) before it is written."""
    with open(path, "wb") as f:
        w = Writer(f, enable_data_crcs=True, **writer_args)
        w.start(library=layout)
        ids = {t: w.register_channel(t, encoding, 0) for t in topics}
        for topic, seq, t, data in messages:
            w.add_message(ids[topic], log_time=t, data=data, publish_time=t, sequence=seq)
        w.flush()
        for name, data in attachments:
            w.add_attachment(0, 0, name, "application/json", data)
        n_msg, n_att = counts or (len(messages), len(attachments))
        times = {seq: t for _, seq, t, _ in messages}
        w.add_metadata("rs-recording", {"layout": layout, "time_base": pk.TIME_BASE,
                                        "messages": str(n_msg), "attachments": str(n_att),
                                        "frame_times": "table"})
        w.add_metadata("rs-frames", {str(n): str(times[n]) for n in sorted(times)})
        if edit is not None:
            edit(w)
        w.finish()


def _handmade(path, layout="rs-recording/1", attachment="x.json", topic=None):
    msgs = [(topic, 1, 1, b"{}")] if topic else []
    _write(path, [topic] if topic else [], msgs, [(attachment, b"{}")], layout)


@pytest.mark.parametrize("name", ["../evil.json", "a/../../evil.json", "/tmp/evil.json", "a//b.json"])
def test_unpack_refuses_a_path_that_leaves_the_folder(tmp_path, name):
    _handmade(tmp_path / "bad.mcap", attachment=name)
    with pytest.raises(pk.PackError, match="leave the folder"):
        pk.unpack(tmp_path / "bad.mcap", tmp_path / "out" / "back")
    assert not (tmp_path / "out" / "evil.json").exists() and not (tmp_path / "evil.json").exists()


def test_unpack_refuses_a_topic_that_leaves_the_folder(tmp_path):
    _handmade(tmp_path / "bad.mcap", topic="../x.json")
    with pytest.raises(pk.PackError, match="leave the folder"):
        pk.unpack(tmp_path / "bad.mcap", tmp_path / "out" / "back")
    assert not (tmp_path / "out" / "000001.json").exists()


def test_unpack_refuses_an_unknown_layout(tmp_path):
    _handmade(tmp_path / "old.mcap", layout="rs-recording/0")
    with pytest.raises(pk.PackError, match="not a rs-recording/1 file"):
        pk.unpack(tmp_path / "old.mcap", tmp_path / "back")


# ── the command lines ───────────────────────────────────────────────────────

def test_cli_pack_verify_then_unpack(recording, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rsforge pack", str(recording), "--verify"])
    pk.main_pack()
    report = json.loads(capsys.readouterr().out)
    assert report["verified"] is True and report["messages"] == 56
    monkeypatch.setattr(sys, "argv", ["rsforge unpack", report["file"], str(tmp_path / "back")])
    pk.main_unpack()
    assert json.loads(capsys.readouterr().out)["files"] == 60
    assert _tree(tmp_path / "back") == _tree(recording)


def test_cli_refusal_exits_1(recording, tmp_path, monkeypatch, capsys):
    (tmp_path / "a.mcap").write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["rsforge pack", str(recording), "--out", str(tmp_path / "a.mcap")])
    with pytest.raises(SystemExit) as e:
        pk.main_pack()
    assert e.value.code == 1 and "refused:" in capsys.readouterr().err


# ── the order of the records in the file ────────────────────────────────────

def _record_kinds(path):
    with open(path, "rb") as f:
        return [type(r).__name__ for r in StreamReader(f, emit_chunks=True).records]


def test_every_chunk_comes_before_the_attachments_and_the_metadata(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    kinds = _record_kinds(out)
    first = kinds.index("Attachment")
    assert "Chunk" in kinds[:first] and "Chunk" not in kinds[first:]
    assert kinds.index("Metadata") > len(kinds) - 1 - kinds[::-1].index("Attachment")


def test_checker_fails_on_a_chunk_after_an_attachment(recording, tmp_path, monkeypatch):
    monkeypatch.setattr(pk.Writer, "flush", lambda self: None)     # mcap's own order: chunk at finish()
    out, _ = _packed(recording, tmp_path)
    (chunk,) = _summary(out).chunk_indexes                         # without the flush the streams share too
    assert pk.check_pack(recording, out)["problems"] == [
        ["chunk-order", "a message chunk after the first attachment"],
        ["shared-chunk", f"the chunk at {chunk.chunk_start_offset} holds messages of the streams "
                         f"tracked_actors, json, other"]]


def test_checker_fails_on_attachments_out_of_name_order(recording, tmp_path, monkeypatch):
    real = pk._walk
    monkeypatch.setattr(pk, "_walk", lambda root: (lambda r: (r[0][::-1], *r[1:]))(real(root)))
    out, _ = _packed(recording, tmp_path)
    assert _kinds(pk.check_pack(recording, out)) == ["attachment-order"]


def _two_frames(tmp_path):
    rec = tmp_path / "R"
    for host in ("A", "B"):
        for n in (1, 2):
            _put(rec, f"{host}/TrackedActors/{n:06d}.json", {"capture_end_ns": 10 * n})
    return rec, {f"{h}/TrackedActors/{n:06d}.json": (rec / f"{h}/TrackedActors/{n:06d}.json").read_bytes()
                 for h in "AB" for n in (1, 2)}


def test_a_handmade_file_in_layout_order_passes(tmp_path):
    rec, data = _two_frames(tmp_path)
    topics = ["A/TrackedActors.json", "B/TrackedActors.json"]
    msgs = [(t, n, 10 * n, data[_rel(t, n)]) for n in (1, 2) for t in topics]
    _write(tmp_path / "ok.mcap", topics, msgs)
    assert pk.check_pack(rec, tmp_path / "ok.mcap")["problems"] == []


def test_checker_fails_on_messages_out_of_order(tmp_path):
    rec, data = _two_frames(tmp_path)
    topics = ["A/TrackedActors.json", "B/TrackedActors.json"]
    msgs = [(t, n, 10 * n, data[_rel(t, n)]) for n in (2, 1) for t in topics]
    _write(tmp_path / "bad.mcap", topics, msgs)
    assert pk.check_pack(rec, tmp_path / "bad.mcap")["problems"] == [
        ["message-order", "A/TrackedActors.json 1"]]


def test_checker_fails_on_channels_out_of_topic_order(tmp_path):
    rec, data = _two_frames(tmp_path)
    topics = ["B/TrackedActors.json", "A/TrackedActors.json"]
    msgs = [(t, n, 10 * n, data[_rel(t, n)]) for n in (1, 2) for t in sorted(topics)]
    _write(tmp_path / "bad.mcap", topics, msgs)
    assert pk.check_pack(rec, tmp_path / "bad.mcap")["problems"] == [
        ["channel-order", "channel ids are not in sorted topic order"]]


def test_checker_fails_on_a_file_carried_twice(tmp_path):
    rec, data = _two_frames(tmp_path)
    topics = ["A/TrackedActors.json", "B/TrackedActors.json"]
    msgs = [(t, n, 10 * n, data[_rel(t, n)]) for n in (1, 2) for t in topics]
    msgs.append(msgs[-1])
    _write(tmp_path / "twice.mcap", topics, msgs)
    assert pk.check_pack(rec, tmp_path / "twice.mcap")["problems"] == [
        ["twice", "B/TrackedActors/000002.json"]]


def _one_message_a_chunk(tmp_path, edit=None):
    """The two frames of :func:`_two_frames` packed by hand, one message to a chunk (four chunks), summary edited."""
    rec, data = _two_frames(tmp_path)
    topics = ["A/TrackedActors.json", "B/TrackedActors.json"]
    msgs = [(t, n, 10 * n, data[_rel(t, n)]) for n in (1, 2) for t in topics]
    _write(tmp_path / "hand.mcap", topics, msgs, edit=edit, chunk_size=1)
    return rec, tmp_path / "hand.mcap"


def _chunk_indexes(w, change):
    """Change the chunk index list a writer will write (``change(list)``), its statistics' count with it."""
    change(w._Writer__chunk_indices)
    w._Writer__statistics.chunk_count = len(w._Writer__chunk_indices)


def test_a_chunk_the_index_lists_twice_is_read_twice(tmp_path):
    # As mcap's indexed reader: each listing gives the chunk's messages once more.
    rec, out = _one_message_a_chunk(tmp_path, lambda w: _chunk_indexes(w, lambda ix: ix.append(ix[0])))
    assert pk.check_pack(rec, out)["problems"] == [["twice", "A/TrackedActors/000001.json"],
                                                   ["metadata", "rs-recording"]]


def test_a_chunk_the_index_does_not_list_is_not_read(tmp_path):
    rec, out = _one_message_a_chunk(tmp_path, lambda w: _chunk_indexes(w, lambda ix: ix.pop(1)))
    assert pk.check_pack(rec, out)["problems"] == [["metadata", "rs-recording"],
                                                   ["missing", "B/TrackedActors/000001.json"]]


def test_a_listed_chunk_the_file_s_walk_does_not_reach_is_read_through_the_index(tmp_path):
    rec, out = _one_message_a_chunk(tmp_path)
    first = _summary(out).chunk_indexes[0]
    data = bytearray(out.read_bytes())
    at = first.chunk_start_offset + first.chunk_length       # the message index after the first chunk
    assert data[at] == 0x07
    data[at + 1:at + 9] = struct.pack("<Q", 2**40)          # its length runs past the data section: the walk ends
    out.write_bytes(bytes(data))
    assert pk.check_pack(rec, out)["problems"] == [["crc", "the data section"],
                                                   ["crc", f"the record at {at} runs past the data section"]]


def test_a_message_whose_channel_the_summary_lacks_ends_the_messages(tmp_path):
    rec, out = _one_message_a_chunk(tmp_path, lambda w: w._Writer__channels.pop(2))     # B's channel
    assert pk.check_pack(rec, out)["problems"] == [
        ["crc", "a chunk: KeyError: 2"], ["metadata", "rs-recording"], ["missing", "A/TrackedActors/000002.json"],
        ["missing", "B/TrackedActors/000001.json"], ["missing", "B/TrackedActors/000002.json"]]


def test_a_file_whose_index_lists_no_chunk_is_read_as_it_lies(tmp_path):
    rec, out = _one_message_a_chunk(tmp_path, lambda w: _chunk_indexes(w, list.clear))
    assert _summary(out).chunk_indexes == []
    check = pk.check_pack(rec, out)
    assert check["problems"] == [] and check["carried"] == 4


# ── damage inside the packed file ───────────────────────────────────────────

def _flip(path, offset):
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x40
    path.write_bytes(bytes(data))


def _summary(path):
    with open(path, "rb") as f:
        return make_reader(f).get_summary()


def test_a_damaged_attachment_is_refused_and_reported(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    index = next(i for i in _summary(out).attachment_indexes if i.name == "Host/Depth/imu_data.csv")
    _flip(out, index.offset + index.length - 6)            # a byte of the data, before the CRC
    with pytest.raises(pk.PackError, match="fails its CRC; nothing was written"):
        pk.unpack(out, tmp_path / "back")
    assert not (tmp_path / "back").exists()
    assert ["crc", "Host/Depth/imu_data.csv"] in pk.check_pack(recording, out)["problems"]


@pytest.mark.parametrize("compression", ["zstd", "none"])
def test_a_damaged_chunk_is_refused_and_reported(recording, tmp_path, compression):
    out, _ = _packed(recording, tmp_path, compression=compression)
    chunk = _summary(out).chunk_indexes[0]
    _flip(out, chunk.chunk_start_offset + chunk.chunk_length - 40)
    with pytest.raises(pk.PackError, match="damaged.*not a whole recording"):
        pk.unpack(out, tmp_path / "back")
    assert not (tmp_path / "back" / ".rs_session").exists()
    assert "crc" in _kinds(pk.check_pack(recording, out))


def test_the_reader_s_start_of_every_chunk_is_the_offset_its_index_gives(recording, tmp_path, monkeypatch):
    # _PlacedStreamReader hooks a private method of the installed mcap: an mcap that stops calling it, or whose
    # byte count stops being the offset, shows here.
    monkeypatch.setattr(pk, "CHUNK_SIZE", 1)        # a chunk per message
    out, _ = _packed(recording, tmp_path)
    with open(out, "rb") as f:
        reader = pk._PlacedStreamReader(f, emit_chunks=True, validate_crcs=True)
        starts = [reader.start for record in reader.records if isinstance(record, pk.Chunk)]
    listed = sorted(index.chunk_start_offset for index in _summary(out).chunk_indexes)
    assert len(listed) > 3 and starts == listed


def test_with_the_reader_s_hook_off_a_good_file_passes_and_a_damaged_one_fails(recording, tmp_path, monkeypatch):
    # No chunk is then taken in the walk: every listed chunk is read again through the index.
    out, _ = _packed(recording, tmp_path)
    monkeypatch.delattr(pk._PlacedStreamReader, "_read_record")
    check = pk.check_pack(recording, out)
    assert check["problems"] == [] and check["carried"] == check["files"]
    chunk = _summary(out).chunk_indexes[0]
    _flip(out, chunk.chunk_start_offset + chunk.chunk_length - 40)
    assert "crc" in _kinds(pk.check_pack(recording, out))


# ── a damaged or foreign file is refused before anything is written ─────────

def _refused_by_both(recording, packed, tmp_path, match):
    with pytest.raises(pk.PackError, match=match):
        pk.unpack(packed, tmp_path / "back")
    assert not (tmp_path / "back").exists()
    with pytest.raises(pk.PackError, match=match):
        pk.check_pack(recording, packed)


def test_a_bit_flipped_in_the_summary_is_refused(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    data = out.read_bytes()
    at = data.rfind(b"Host/RGB/rgb.png")
    with open(out, "rb") as f:
        assert at > make_reader(f).get_summary().chunk_indexes[-1].chunk_start_offset   # in the summary
    _flip(out, at + 5)
    _refused_by_both(recording, out, tmp_path, "summary fails its CRC")


def test_a_cut_off_file_is_refused(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    out.write_bytes(out.read_bytes()[:-20])
    _refused_by_both(recording, out, tmp_path, "cut off or not a packed recording")


def test_trailing_bytes_are_refused(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    out.write_bytes(out.read_bytes() + b"\0")
    _refused_by_both(recording, out, tmp_path, "cut off or not a packed recording")


def test_a_file_without_a_summary_is_refused(tmp_path):
    rec, data = _two_frames(tmp_path)
    topics = ["A/TrackedActors.json", "B/TrackedActors.json"]
    msgs = [(t, n, 10 * n, data[_rel(t, n)]) for n in (1, 2) for t in topics]
    _write(tmp_path / "bare.mcap", topics, msgs, index_types=IndexType.NONE, repeat_schemas=False,
           repeat_channels=False, use_statistics=False, use_summary_offsets=False)
    _refused_by_both(rec, tmp_path / "bare.mcap", tmp_path, "without a summary")


def test_a_damaged_attachment_length_is_refused_before_writing(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    index = next(i for i in _summary(out).attachment_indexes if i.name == "Host/Depth/imu_data.csv")
    _flip(out, index.offset + 1)                           # the record's own length field
    with pytest.raises(pk.PackError, match="disagrees with its index; nothing was written"):
        pk.unpack(out, tmp_path / "back")
    assert not (tmp_path / "back").exists()


def test_a_damaged_chunk_length_is_refused_without_a_traceback(recording, tmp_path, monkeypatch, capsys):
    out, _ = _packed(recording, tmp_path)
    chunk = _summary(out).chunk_indexes[0]
    _flip(out, chunk.chunk_start_offset + 1 + 6)           # a high byte of the record's length field
    with pytest.raises(pk.PackError, match="disagrees with its index; nothing was written"):
        pk.unpack(out, tmp_path / "back")
    assert not (tmp_path / "back").exists()
    assert "crc" in _kinds(pk.check_pack(recording, out))
    monkeypatch.setattr(sys, "argv", ["rsforge unpack", str(out), str(tmp_path / "back")])
    with pytest.raises(SystemExit) as e:
        pk.main_unpack()
    assert e.value.code == 1 and capsys.readouterr().err.startswith("refused:")


@pytest.mark.parametrize("compression", ["zstd", "none"])
def test_an_impossible_length_inside_a_chunk_is_a_refusal(recording, tmp_path, compression):
    out, _ = _packed(recording, tmp_path, compression=compression)
    chunk = _summary(out).chunk_indexes[0]
    body = chunk.chunk_start_offset + 9
    data = out.read_bytes()
    (name_len,) = struct.unpack_from("<I", data, body + 28)        # after the times, size and CRC
    _flip(out, body + 28 + 4 + name_len + 6)               # a high byte of the records' length
    with pytest.raises(pk.PackError, match="damaged.*no session marker"):
        pk.unpack(out, tmp_path / "back")
    assert not (tmp_path / "back" / ".rs_session").exists()
    assert "crc" in _kinds(pk.check_pack(recording, out))


def test_counts_that_disagree_with_the_summary_are_refused_before_writing(tmp_path):
    rec, data = _two_frames(tmp_path)
    topics = ["A/TrackedActors.json", "B/TrackedActors.json"]
    msgs = [(t, n, 10 * n, data[_rel(t, n)]) for n in (1, 2) for t in topics]
    _write(tmp_path / "bad.mcap", topics, msgs, counts=(5, 0))
    with pytest.raises(pk.PackError, match="its summary 4 and 0; nothing was written"):
        pk.unpack(tmp_path / "bad.mcap", tmp_path / "back")
    assert not (tmp_path / "back").exists()


def test_a_refusal_after_files_were_written_leaves_no_marker(tmp_path):
    rec, data = _two_frames(tmp_path)
    topics = ["A/TrackedActors.json", "B/TrackedActors.json"]
    msgs = [(t, n, 10 * n, data[_rel(t, n)]) for n in (1, 2) for t in topics]
    _write(tmp_path / "bad.mcap", topics, msgs, [(".rs_session", b"m"), ("zz/../../evil.json", b"{}")])
    with pytest.raises(pk.PackError, match="4 files were written .* and no session marker"):
        pk.unpack(tmp_path / "bad.mcap", tmp_path / "back")
    assert len(_tree(tmp_path / "back")) == 4 and not (tmp_path / "back" / ".rs_session").exists()


def test_unpack_writes_the_marker_last(recording, tmp_path, monkeypatch):
    out, _ = _packed(recording, tmp_path)
    order = []
    real = pk._create
    monkeypatch.setattr(pk, "_create", lambda folder, rel, data: (order.append(rel), real(folder, rel, data)))
    pk.unpack(out, tmp_path / "back")
    assert order[-1] == ".rs_session" and order.count(".rs_session") == 1
    assert _tree(tmp_path / "back") == _tree(recording)


def test_checker_fails_on_a_damaged_metadata_record(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    index = _summary(out).metadata_indexes[0]
    _flip(out, index.offset + index.length - 10)           # inside its last value
    assert ["crc", "the data section"] in pk.check_pack(recording, out)["problems"]


def _equal_times(tmp_path):
    rec = tmp_path / "R"
    for host in "AB":
        for n in (1, 2):
            _put(rec, f"{host}/TrackedActors/{n:06d}.json", {"capture_end_ns": 10})
    return rec, {f"{h}/TrackedActors/{n:06d}.json": (rec / f"{h}/TrackedActors/{n:06d}.json").read_bytes()
                 for h in "AB" for n in (1, 2)}


def test_checker_fails_on_equal_times_ordered_without_the_topic(tmp_path):
    rec, data = _equal_times(tmp_path)
    topics = ["A/TrackedActors.json", "B/TrackedActors.json"]
    msgs = [(t, n, 10, data[_rel(t, n)]) for n in (1, 2) for t in reversed(topics)]
    _write(tmp_path / "bad.mcap", topics, msgs)
    assert _kinds(pk.check_pack(rec, tmp_path / "bad.mcap")) == ["message-order"]


def test_checker_fails_on_equal_times_ordered_without_the_sequence(tmp_path):
    rec, data = _equal_times(tmp_path)
    topics = ["A/TrackedActors.json", "B/TrackedActors.json"]
    msgs = [(t, n, 10, data[_rel(t, n)]) for t in topics for n in (2, 1)]
    _write(tmp_path / "bad.mcap", topics, msgs)
    assert _kinds(pk.check_pack(rec, tmp_path / "bad.mcap")) == ["message-order"]


@pytest.mark.parametrize("where", ["start", "end"])
def test_a_damaged_magic_is_refused(recording, tmp_path, where):
    out, _ = _packed(recording, tmp_path)
    _flip(out, 3 if where == "start" else out.stat().st_size - 3)
    _refused_by_both(recording, out, tmp_path, "cut off or not a packed recording")


# ── topics: <folder>.<ext>, exactly reversible ──────────────────────────────

def _topics(path):
    with open(path, "rb") as f:
        return sorted(c.topic for c in make_reader(f).get_summary().channels.values())


def test_the_topic_of_each_kind_of_file(tmp_path):
    r = tmp_path / "Kinds"
    t = 1_000
    _put(r, "metadata/000001.json", {"capture_end_ns": t})             # the root's own frame JSON
    _put(r, "000001.bin", b"a frame file at the root")
    _put(r, "a.b/000001.png", _png(1))                                  # a folder with a dot
    _put(r, "TrackedActors/000001.json", {"capture_end_ns": t})
    _put(r, "FrameCosts/000001.json", {"frame": 1})
    _put(r, "Host/RGB/metadata/000001.json", {"capture_end_ns": t})
    _put(r, "Host/RGB/rgb/000001.png", _png(2))
    _put(r, "Host/L/metadata/000001.json", {"capture_end_ns": t})
    _put(r, "Host/L/raw/000001.csv", b"x,y\n")                          # two extensions, one folder
    _put(r, "Host/L/raw/000001.label", b"\x01\x02")
    out, report = _packed(r, tmp_path, verify=True)
    assert report["unstamped"] == 0
    assert _topics(out) == sorted([
        ".bin", "metadata.json", "a.b.png", "TrackedActors.json", "FrameCosts.json",
        "Host/RGB/metadata.json", "Host/RGB/rgb.png", "Host/L/metadata.json", "Host/L/raw.csv",
        "Host/L/raw.label"])
    pk.unpack(out, tmp_path / "back")
    assert _tree(tmp_path / "back") == _tree(r)


def test_no_topic_written_by_pack_holds_a_star(recording, tmp_path):
    out, _ = _packed(recording, tmp_path)
    assert _topics(out) and not any("*" in t for t in _topics(out))


@pytest.mark.skipif(os.name == "nt", reason="Windows forbids '*' in a file name")
def test_a_name_holding_a_star_is_refused_by_pack(recording, tmp_path):
    _put(recording, "Host/*/000001.json", {"capture_end_ns": 1})
    with pytest.raises(pk.PackError, match="a name holding"):
        pk.pack(recording, tmp_path / "a.mcap")


def _one_topic_file(tmp_path, topic, encoding="json"):
    rec, data = _two_frames(tmp_path)
    good = "B/TrackedActors.json"
    msgs = sorted([(topic, 1, 10, data["A/TrackedActors/000001.json"]),
                   (topic, 2, 20, data["A/TrackedActors/000002.json"]),
                   (good, 1, 10, data["B/TrackedActors/000001.json"]),
                   (good, 2, 20, data["B/TrackedActors/000002.json"])], key=lambda m: (m[2], m[0], m[1]))
    path = tmp_path / "bad.mcap"
    with open(path, "wb") as f:
        w = Writer(f, enable_data_crcs=True)
        w.start(library="rs-recording/1")
        ids = {t: w.register_channel(t, encoding if t == topic else "json", 0) for t in sorted({topic, good})}
        for t, seq, time, d in msgs:
            w.add_message(ids[t], log_time=time, data=d, publish_time=time, sequence=seq)
        w.add_metadata("rs-recording", {"layout": "rs-recording/1", "time_base": pk.TIME_BASE,
                                        "messages": "4", "attachments": "0"})
        w.finish()
    return rec, path


@pytest.mark.parametrize("topic,encoding", [("A/TrackedActors/*.json", "json"),
                                            ("A/TrackedActors.json", "cbor"),
                                            ("A/TrackedActors", "json")],
                         ids=["star", "encoding", "no-extension"])
def test_a_foreign_topic_is_refused_and_reported(tmp_path, topic, encoding):
    rec, path = _one_topic_file(tmp_path, topic, encoding)
    with pytest.raises(pk.PackError, match="nothing was written"):
        pk.unpack(path, tmp_path / "back")
    assert not (tmp_path / "back").exists()
    assert ["topic", topic] in pk.check_pack(rec, path)["problems"]


def test_a_picture_topic_on_a_bare_channel_is_refused_and_reported(tmp_path):
    rec, path = _one_topic_file(tmp_path, "A/TrackedActors.png", "png")
    with pytest.raises(pk.PackError, match="disagrees with its extension; nothing was written"):
        pk.unpack(path, tmp_path / "back")
    assert ["topic", "A/TrackedActors.png"] in pk.check_pack(rec, path)["problems"]


# ── the chunk size ──────────────────────────────────────────────────────────

def _streams_of_chunks(path):
    """Per chunk in file order, the set of streams (pk.STREAMS names) its messages belong to."""
    summary = _summary(path)
    return [{pk.STREAMS[pk._stream(summary.channels[i].topic)] for i in c.message_index_offsets}
            for c in sorted(summary.chunk_indexes, key=lambda c: c.chunk_start_offset)]


def test_the_chunk_size_is_16_mib(tmp_path):
    r = tmp_path / "Big"
    noise = random.Random(7)
    for n in range(3):                                     # 2.1 MB that does not compress: two chunks at 1 MiB
        _put(r, f"H/D/metadata/{n:06d}.json", {"capture_end_ns": T0 + n})
        _put(r, f"H/D/raw/{n:06d}.exr", noise.randbytes(700_000))
    _put(r, "H/D/sensor_config.json", {})
    assert pk.CHUNK_SIZE == 16 * 1024 * 1024
    out, _ = _packed(r, tmp_path, verify=True)
    assert _streams_of_chunks(out) == [{"json"}, {"other"}]


# ── a file the reader could not give back is refused before anything is written ──

def _record_lengths(path):
    """Each attachment's and each chunk's record length field (the record's length less its 9-byte head)."""
    summary = _summary(path)
    return ({i.name: i.length - 9 for i in summary.attachment_indexes},
            [c.chunk_length - 9 for c in summary.chunk_indexes])


def test_the_attachment_bound_is_its_record_length_and_a_chunk_stays_under_its_message_bound(recording, tmp_path,
                                                                                            monkeypatch):
    monkeypatch.setattr(pk, "CHUNK_SIZE", 50_000)
    _put(recording, "Host/Depth/raw/000004.exr", random.Random(1).randbytes(300_000))   # incompressible
    out, _ = _packed(recording, tmp_path)
    attachments, chunks = _record_lengths(out)
    for name, length in attachments.items():
        assert pk._record_length_bound(name, len((recording / name).read_bytes()), False) == length
    assert max(chunks) > 300_000
    assert pk._record_length_bound("Host/Depth/raw/000004.exr", 300_000, True) >= max(chunks)


@pytest.mark.parametrize("rel,message", [("Host/Depth/raw/000007.exr", True), ("Host/Depth/imu_data.csv", False)])
def test_a_file_whose_record_could_exceed_the_reader_s_limit_is_refused(recording, tmp_path, monkeypatch, rel,
                                                                        message):
    monkeypatch.setattr(pk, "CHUNK_SIZE", 1)              # so the file below has the largest bound of all
    _put(recording, rel, b"x" * 1_200_000)
    bound = pk._record_length_bound(rel, 1_200_000, message)
    monkeypatch.setattr(pk, "RECORD_LIMIT", bound - 1)
    kind = "a message" if message else "an attachment"
    with pytest.raises(pk.PackError, match=rf"{rel} is 1200000 bytes: as {kind} its record could exceed the "
                                           rf"{bound - 1}-byte record limit .* nothing was written"):
        pk.pack(recording, tmp_path / "a.mcap", verify=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Rec"]
    monkeypatch.setattr(pk, "RECORD_LIMIT", bound)
    assert pk.pack(recording, tmp_path / "a.mcap", verify=True)["verified"]


def test_each_term_of_the_message_bound_counts():
    assert (pk.CHUNK_SIZE, pk._MESSAGE_OVERHEAD) == (16 * 1024 * 1024, 1 << 20)
    # 16,777,216 + 5,000 + 1,048,576 = 17,830,792; and 17,830,792 // 128 = 139,303
    assert pk._record_length_bound("H/S/raw/000001.exr", 5000, True) == 17_830_792 + 139_303


def test_an_upper_case_json_file_is_in_the_other_stream():
    assert [pk._stream(t) for t in ("TrackedActors.json", "H/S/metadata.json", "H/S/metadata.JSON",
                                    "H/S/raw.exr")] == [0, 1, 2, 2]


def test_a_dry_run_reports_what_the_record_limit_would_refuse(recording, tmp_path, monkeypatch):
    monkeypatch.setattr(pk, "CHUNK_SIZE", 1)
    _put(recording, "Host/Depth/imu_data.csv", b"x" * 1_200_000)
    bound = pk._record_length_bound("Host/Depth/imu_data.csv", 1_200_000, False)
    monkeypatch.setattr(pk, "RECORD_LIMIT", bound - 1)
    report = pk.pack(recording, tmp_path / "a.mcap", dry_run=True)
    assert report["too_large"] == [{"file": "Host/Depth/imu_data.csv", "bytes": 1_200_000, "as": "attachment"}]
    assert report["record_limit"] == bound - 1 and sorted(p.name for p in tmp_path.iterdir()) == ["Rec"]
    monkeypatch.setattr(pk, "RECORD_LIMIT", bound)
    assert pk.pack(recording, tmp_path / "a.mcap", dry_run=True)["too_large"] == []


def test_the_record_limit_is_the_installed_reader_s():
    from mcap.reader import SeekingReader
    assert pk.RECORD_LIMIT == inspect.signature(SeekingReader).parameters["record_size_limit"].default == 4 * 2**30


# ── the last rename is retried while it is refused for want of permission ──

def _flaky(monkeypatch, fails, error=PermissionError, then=None):
    """Make os.rename of a ``.partial`` source fail ``fails`` times with ``error``; return the targets tried.

    ``then(dst)``, if given, runs at the first failure (to make the target appear meanwhile).
    """
    real = os.rename
    calls = []

    def move(src, dst):
        if str(src).endswith(".partial"):
            calls.append(dst)
            if len(calls) <= fails:
                if then is not None and len(calls) == 1:
                    then(dst)
                raise error(13, "Access is denied")
        return real(src, dst)
    monkeypatch.setattr(os, "rename", move)
    return calls


def test_a_rename_refused_twice_then_done_succeeds(recording, tmp_path, monkeypatch):
    out, _ = _packed(recording, tmp_path)
    calls = _flaky(monkeypatch, 2)
    report = pk.extract(out, tmp_path / "x", start_frame=2, end_frame=3)
    assert len(calls) == 3 and report["rename_retries"] == 2
    assert (tmp_path / "x").is_dir() and not (tmp_path / "x.partial").exists()
    calls = _flaky(monkeypatch, 2)
    assert pk.pack(recording, tmp_path / "b.mcap")["rename_retries"] == 2 and len(calls) == 3
    assert (tmp_path / "b.mcap").read_bytes() == out.read_bytes()


def test_a_rename_refused_until_the_time_is_up_is_a_plain_refusal(recording, tmp_path, monkeypatch):
    out, _ = _packed(recording, tmp_path)
    monkeypatch.setattr(pk, "RENAME_RETRY_S", 0.3)
    calls = _flaky(monkeypatch, 10**9)
    with pytest.raises(pk.PackError, match=r"the recovered files could not be renamed into place \(.*Access is "
                                           r"denied.*\); they are left at .*x\.partial"):
        pk.recover(out, tmp_path / "x")
    assert len(calls) >= 2 and (tmp_path / "x.partial").is_dir() and not (tmp_path / "x").exists()
    with pytest.raises(pk.PackError, match=r"the whole extract could not be renamed into place .*y\.partial"):
        pk.extract(out, tmp_path / "y")
    assert (tmp_path / "y.partial").is_dir() and not (tmp_path / "y").exists()


def test_another_error_of_the_rename_is_not_retried(recording, tmp_path, monkeypatch):
    calls = _flaky(monkeypatch, 1, error=FileNotFoundError)
    with pytest.raises(pk.PackError, match=r"the packed file could not be renamed into place .*a\.mcap\.partial"):
        pk.pack(recording, tmp_path / "a.mcap")
    assert len(calls) == 1 and (tmp_path / "a.mcap.partial").is_file() and not (tmp_path / "a.mcap").exists()


@pytest.mark.parametrize("command", ["pack", "extract", "recover"])
def test_a_target_that_appears_during_the_retries_is_never_replaced(recording, tmp_path, monkeypatch, command):
    out, _ = _packed(recording, tmp_path)

    def appear(dst):
        if command == "pack":
            Path(dst).write_bytes(b"someone else's")
        else:
            _put(Path(dst), "theirs.txt", b"someone else's")
    calls = _flaky(monkeypatch, 1, then=appear)
    run = {"pack": lambda: pk.pack(recording, tmp_path / "t"),
           "extract": lambda: pk.extract(out, tmp_path / "t"),
           "recover": lambda: pk.recover(out, tmp_path / "t")}[command]
    with pytest.raises(pk.PackError, match=r"t appeared while .*left at .*t\.partial"):
        run()
    assert len(calls) == 1 and (tmp_path / "t.partial").exists()
    assert (tmp_path / "t").read_bytes() == b"someone else's" if command == "pack" else (
        _tree(tmp_path / "t") == {"theirs.txt": b"someone else's"})


class _Clock:
    """A clock that moves only when slept on."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        self.sleeps += 1


def test_the_retry_lasts_its_window_and_no_longer(tmp_path, monkeypatch):
    assert pk.RENAME_RETRY_S == 10.0
    clock = _Clock()
    monkeypatch.setattr(pk, "time", clock)
    (tmp_path / "s.partial").write_bytes(b"x")
    _flaky(monkeypatch, 90)                                # refused for 9 s: still renamed
    assert pk._rename_into_place(tmp_path / "s.partial", tmp_path / "s") == 90 and (tmp_path / "s").exists()
    assert 8.9 < clock.now < 9.1
    clock.now, clock.sleeps = 0.0, 0
    (tmp_path / "u.partial").write_bytes(b"x")
    calls = _flaky(monkeypatch, 10**9)
    with pytest.raises(PermissionError):
        pk._rename_into_place(tmp_path / "u.partial", tmp_path / "u")
    assert 10.0 <= clock.now < 10.2 and len(calls) == clock.sleeps + 1 >= 100
