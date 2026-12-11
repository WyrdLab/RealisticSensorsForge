"""rsforge pack --delete-source: the recording's files go only once the packed file is proven.

Every run is on a small made-up recording in a temp folder. Each rule of the
delete has a test that fails when the rule is switched off: the check that
always runs, the flush before the first delete, the marker first, the stat
again before each file, the stop at the first failure, the folders removed
only when empty, the refusals.
"""
import errno
import hashlib
import json
import os
import re
import stat
import struct
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsforge.sensor_tools import pack as pk
from rsforge.sensor_tools import pack_delete as pd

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
    """Two sensors on one host, TrackedActors, FrameCosts, whole-recording files and the session marker."""
    r = tmp_path / "Rec"
    _put(r, ".rs_session", b"marker\n")
    for n in range(6):
        t = T0 + n * 33_333_333
        _put(r, f"TrackedActors/{n:06d}.json", {"frame": n, "capture_end_ns": t, "actors": []})
        _put(r, f"FrameCosts/{n:06d}.json", {"frame": n, "total_ms": 1.5})
        for s in ("RGB", "Depth"):
            _put(r, f"Host/{s}/metadata/{n:06d}.json", {"frame": n, "capture_end_ns": t})
        _put(r, f"Host/RGB/rgb/{n:06d}.png", _png(n))
        _put(r, f"Host/Depth/raw/{n:06d}.exr", bytes([n]) * (50 + n))
    for s in ("RGB", "Depth"):
        _put(r, f"Host/{s}/sensor_config.json", {"sensor_type": s})
    _put(r, "Host/Depth/imu_data.csv", b"frame,ax\n0,1.0\n")
    return r


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}


def _hashes(root):
    return {k: hashlib.sha256(v).hexdigest() for k, v in _tree(root).items()}


def _folders(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_dir())


def _on_file_delete(monkeypatch, before=None, after=None):
    """Call ``before(name)`` and ``after(name)`` around each file delete of the delete module, by the file's name.

    POSIX: ``os.unlink`` relative to an open folder. Windows: the open
    handle marked for deletion; ``after`` runs once it is closed (the file
    goes at the close).
    """
    if os.name != "nt":
        real = os.unlink

        def unlink(path, *a, **k):
            if before:
                before(Path(path).name)
            result = real(path, *a, **k)
            if after:
                after(Path(path).name)
            return result
        monkeypatch.setattr(os, "unlink", unlink)
        return
    real_open, real_dispose, real_delete = pd._win_open, pd._win_dispose, pd._WindowsHandles.delete
    names = {}

    def win_open(path, folder):
        fd = real_open(path, folder)
        names[fd] = (Path(path).name, folder)
        return fd

    def win_dispose(fd):
        name, folder = names[fd]
        if before and not folder:
            before(name)
        return real_dispose(fd)

    def delete(self):
        name = names[self.fd][0]
        real_delete(self)
        if after:
            after(name)
    monkeypatch.setattr(pd, "_win_open", win_open)
    monkeypatch.setattr(pd, "_win_dispose", win_dispose)
    monkeypatch.setattr(pd._WindowsHandles, "delete", delete)


class _Spy:
    """Record, in order, every fsync (of a file or a folder), rename and file delete the process makes."""

    def __init__(self, monkeypatch):
        self.events = []
        real_fsync, real_rename = os.fsync, os.rename

        def fsync(fd):
            self.events.append(("fsync", "folder" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"))
            return real_fsync(fd)

        def rename(src, dst):
            self.events.append(("rename", Path(dst).name))
            return real_rename(src, dst)

        monkeypatch.setattr(os, "fsync", fsync)
        monkeypatch.setattr(os, "rename", rename)
        _on_file_delete(monkeypatch, before=lambda name: self.events.append(("unlink", name)))

    def unlinked(self):
        return [name for kind, name in self.events if kind == "unlink"]

    def first(self, event):
        return self.events.index(event)


def _rename_folder(source, target):
    """Rename a folder as a test's own step. On Windows another program (a scanner reading the files just
    written) can hold a file inside it open for a moment, and the rename is then refused: the test waits for it
    (up to 5 s); the code under test never retries."""
    for _ in range(100):
        try:
            return os.rename(source, target)
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(0.05)
    return os.rename(source, target)


def _after_rename(monkeypatch, action):
    """Run ``action()`` right after the packed file is renamed into place: between the check and the deletes."""
    real = pk._rename_into_place

    def rename(source, target):
        retries = real(source, target)
        action()
        return retries
    monkeypatch.setattr(pk, "_rename_into_place", rename)


# ── a whole run ─────────────────────────────────────────────────────────────

def test_a_whole_run_deletes_every_packed_file_and_the_folder(recording, tmp_path, monkeypatch):
    before = _tree(recording)
    spy = _Spy(monkeypatch)
    report = pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert not recording.exists() and report["source_removed"] is True
    assert report["verified"] is True
    assert report["deleted_files"] == len(before) and report["already_gone"] == 0
    assert report["deleted_bytes"] == sum(len(v) for v in before.values())
    assert set(report["kept"].values()) == {0}
    assert "stopped_at" not in report
    assert spy.unlinked()[0] == ".rs_session" and len(spy.unlinked()) == len(before)
    pk.unpack(tmp_path / "a.mcap", tmp_path / "back")
    assert _tree(tmp_path / "back") == before


def test_the_marker_goes_first_even_where_a_name_sorts_before_it(recording, tmp_path, monkeypatch):
    _put(recording, "+notes.txt", b"sorts before .rs_session")
    _put(recording, "-early/000000.json", {"capture_end_ns": T0})
    assert sorted(_tree(recording))[0] == "+notes.txt"
    spy = _Spy(monkeypatch)
    pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert spy.unlinked()[0] == ".rs_session" and "+notes.txt" in spy.unlinked()


def test_the_file_and_its_folder_are_flushed_before_the_first_delete(recording, tmp_path, monkeypatch):
    spy = _Spy(monkeypatch)
    pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    first_delete = spy.first(("unlink", ".rs_session"))
    renamed = spy.first(("rename", "a.mcap"))
    assert spy.first(("fsync", "file")) < renamed < first_delete
    if os.name != "nt":
        assert ("fsync", "folder") in spy.events[renamed:first_delete]
        # and the marker's delete is flushed before any other file goes
        assert spy.events[first_delete + 1] == ("fsync", "folder")


def test_the_check_runs_without_verify_and_a_failed_check_deletes_nothing(recording, tmp_path, monkeypatch):
    before = _tree(recording)
    real = pk._frame_time

    def one_ns_late(root, rel, cache):       # a fault planted in what is written: the check must catch it
        t = real(root, rel, cache)
        return t + 1 if rel == "Host/Depth/raw/000002.exr" else t
    monkeypatch.setattr(pk, "_frame_time", one_ns_late)
    with pytest.raises(pk.PackError, match="check failed"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _tree(recording) == before and not (tmp_path / "a.mcap").exists()


def test_a_refused_rename_deletes_nothing(recording, tmp_path, monkeypatch):
    before = _tree(recording)

    def refuse(source, target):
        raise OSError(5, "refused")
    monkeypatch.setattr(pk, "_rename_into_place", refuse)
    with pytest.raises(pk.PackError, match="could not be renamed"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _tree(recording) == before


def test_a_proven_list_that_is_not_the_walk_deletes_nothing(recording, tmp_path, monkeypatch):
    before = _tree(recording)
    real = pk._check_pack

    def short(root, packed):
        check, proven = real(root, packed)
        return check, proven - {"Host/Depth/imu_data.csv"}
    monkeypatch.setattr(pk, "_check_pack", short)
    with pytest.raises(pk.PackError, match="nothing was deleted"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _tree(recording) == before and (tmp_path / "a.mcap").is_file()


def _move_and(tmp_path, then):
    def act():
        os.rename(tmp_path / "a.mcap", tmp_path / "moved.mcap")
        then()
    return act


@pytest.mark.parametrize("swap, why", [
    ("same_size", "is another file than the one written and checked"),
    ("link", "is a link, not the packed file"),
    ("folder", "is not a plain file"),
])
def test_the_final_name_must_be_the_file_written_and_checked(recording, tmp_path, monkeypatch, swap, why):
    before = _tree(recording)
    out = tmp_path / "a.mcap"
    if swap == "link":
        try:
            (tmp_path / "probe").symlink_to(tmp_path)
        except (OSError, NotImplementedError) as e:
            pytest.skip(f"this platform or account cannot make a symbolic link here: {e}")
    act = {"same_size": lambda: out.write_bytes(b"\0" * (tmp_path / "moved.mcap").stat().st_size),
           "link": lambda: out.symlink_to(tmp_path / "moved.mcap"),
           "folder": lambda: out.mkdir()}[swap]
    _after_rename(monkeypatch, _move_and(tmp_path, act))
    with pytest.raises(pk.PackError, match=f"{why}.*nothing was deleted"):
        pk.pack(recording, out, delete_source=True)
    assert _tree(recording) == before


# ── what is never deleted ───────────────────────────────────────────────────

def test_analysis_folders_at_the_top_and_deeper_stay_whole(recording, tmp_path):
    _put(recording, "analysis_output/depth/000001.png", _png(1))
    _put(recording, "analysis_output/run_manifest.json", {})
    _put(recording, "Host/Depth/analysis_output/summary.json", {"n": 1})
    top, deep = _hashes(recording / "analysis_output"), _hashes(recording / "Host/Depth/analysis_output")
    report = pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _hashes(recording / "analysis_output") == top
    assert _hashes(recording / "Host/Depth/analysis_output") == deep
    assert report["kept"]["analysis_folders"] == 2 and report["source_removed"] is False
    # Their parents stay; every other folder went
    assert _folders(recording) == ["Host", "Host/Depth", "Host/Depth/analysis_output", "analysis_output",
                                   "analysis_output/depth"]
    assert len(_tree(recording)) == 3


def test_a_folder_that_was_empty_stays(recording, tmp_path):
    (recording / "Host/RGB/blank").mkdir()
    report = pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert report["empty_folders"] == 1 and report["kept"]["empty_folders"] == 1
    assert _folders(recording) == ["Host", "Host/RGB", "Host/RGB/blank"] and _tree(recording) == {}


def test_a_file_added_after_the_check_stays_with_its_folders(recording, tmp_path, monkeypatch):
    _after_rename(monkeypatch, lambda: _put(recording, "Host/RGB/rgb/000099.png", b"late"))
    report = pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _tree(recording) == {"Host/RGB/rgb/000099.png": b"late"}
    assert report["kept"]["appeared"] == 1 and report["source_removed"] is False and "stopped_at" not in report


def test_a_file_already_gone_is_counted_not_an_error(recording, tmp_path, monkeypatch):
    _after_rename(monkeypatch, lambda: (recording / "Host/Depth/raw/000003.exr").unlink())
    report = pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert report["already_gone"] == 1 and report["source_removed"] is True


# ── a change between the check and the delete stops it there ───────────────

def _changes():
    victim = "Host/Depth/raw/000003.exr"

    def grow(r):
        with open(r / victim, "ab") as f:
            f.write(b"!")

    def touch(r):
        st = os.stat(r / victim)
        os.utime(r / victim, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    def to_link(r):
        (r / victim).unlink()
        (r / victim).symlink_to(r / "Host/Depth/raw/000004.exr")

    def to_folder(r):
        (r / victim).unlink()
        (r / victim).mkdir()

    def replace(r):                           # another file of the same bytes, size and time, renamed over it
        st = os.stat(r / victim)
        (r / "new.tmp").write_bytes((r / victim).read_bytes())
        os.utime(r / "new.tmp", ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(r / "new.tmp", r / victim)
    return victim, {"grow": (grow, "size changed"), "touch": (touch, "modification time changed"),
                    "link": (to_link, "become a link"), "folder": (to_folder, "no longer a plain file"),
                    "replace": (replace, "another file now")}


@pytest.mark.parametrize("change", ["grow", "touch", "link", "folder", "replace"])
def test_a_file_changed_after_the_check_stops_the_delete_there(recording, tmp_path, monkeypatch, change):
    victim, changes = _changes()
    act, why = changes[change]
    files = sorted(_tree(recording))
    if change == "link":
        try:
            (tmp_path / "probe").symlink_to(tmp_path)
        except (OSError, NotImplementedError) as e:
            pytest.skip(f"this platform or account cannot make a symbolic link here: {e}")
    _after_rename(monkeypatch, lambda: act(recording))
    with pytest.raises(pd.DeleteStopped, match=f"deleting stopped at {re.escape(victim)}: .*{why}") as e:
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    report = e.value.report
    assert report["stopped_at"] == victim and why in report["stopped_why"]
    order = [".rs_session"] + [f for f in files if f != ".rs_session"]
    gone = order[:order.index(victim)]
    left = {p.relative_to(recording).as_posix() for p in recording.rglob("*") if not p.is_dir() or p.is_symlink()}
    left |= {victim} if change == "folder" else set()
    assert left == set(order[order.index(victim):])
    assert report["deleted_files"] == len(gone)
    assert report["kept"]["not_deleted"] == len(left) - (change == "folder")    # a folder is no file of the pack
    assert report["source_removed"] is False
    assert (tmp_path / "a.mcap").is_file()


def test_a_folder_that_became_a_link_stops_the_delete(recording, tmp_path, monkeypatch):
    def swap():
        _rename_folder(recording / "Host/Depth", tmp_path / "moved")
        (recording / "Host/Depth").symlink_to(tmp_path / "moved", target_is_directory=True)
    try:
        (tmp_path / "probe").symlink_to(tmp_path)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"this platform or account cannot make a symbolic link here: {e}")
    outside = _tree(recording / "Host/Depth")
    _after_rename(monkeypatch, swap)
    with pytest.raises(pd.DeleteStopped, match="stopped at Host/Depth: a folder above the next file to delete: it has "
                                                       "become a link"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _tree(tmp_path / "moved") == outside          # nothing deleted through the link


# ── a file that cannot be deleted ───────────────────────────────────────────

def test_a_file_that_cannot_be_deleted_stops_and_exits_1(recording, tmp_path, monkeypatch, capsys):
    before = _tree(recording)
    tries = []

    def held(name):
        if name == "000002.png":
            tries.append(name)
            raise PermissionError(13, "held open by another program")
    _on_file_delete(monkeypatch, before=held)
    monkeypatch.setattr(sys, "argv", ["rsforge pack", str(recording), "--out", str(tmp_path / "a.mcap"),
                                      "--delete-source"])
    with pytest.raises(SystemExit) as e:
        pk.main_pack()
    out = capsys.readouterr()
    assert e.value.code == 1
    report = json.loads(out.out)
    assert report["stopped_at"] == "Host/RGB/rgb/000002.png" and "held open" in report["stopped_why"]
    assert "whole and proven" in out.err and len(tries) == 1          # no retry
    assert "Host/RGB/rgb/000002.png" in _tree(recording) and recording.joinpath(".rs_session").exists() is False
    assert (recording / "FrameCosts").is_dir() and not any((recording / "FrameCosts").iterdir())   # no folder after a stop
    assert report["kept"]["other_folders"] == 4     # FrameCosts, Host/Depth/metadata, Host/Depth/raw, Host/RGB/metadata
    pk.unpack(tmp_path / "a.mcap", tmp_path / "back")
    assert _tree(tmp_path / "back") == before


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="POSIX folder permissions, not as root")
def test_a_folder_without_write_permission_stops_and_the_file_stays(recording, tmp_path):
    folder = recording / "Host/RGB/rgb"
    folder.chmod(0o555)
    try:
        with pytest.raises(pd.DeleteStopped, match="stopped at Host/RGB/rgb/000000.png: it could not be deleted"):
            pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
        assert len(list(folder.iterdir())) == 6 and stat.S_IMODE(folder.stat().st_mode) == 0o555
    finally:
        folder.chmod(0o755)


# ── refusals before anything is written ─────────────────────────────────────

def _refused(recording, tmp_path, match, **kw):
    before = _tree(recording)
    with pytest.raises(pk.PackError, match=match):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True, **kw)
    assert _tree(recording) == before
    assert not (tmp_path / "a.mcap").exists() and not (tmp_path / "a.mcap.partial").exists()


@pytest.mark.parametrize("option", pk.FILTER_OPTIONS)
def test_refused_with_any_choosing_option(recording, tmp_path, option):
    _refused(recording, tmp_path, "refused with a choosing option", terms={option: "RGB"})


def test_refused_with_a_dry_run(recording, tmp_path):
    _refused(recording, tmp_path, "refused with --dry-run", dry_run=True)


def test_refused_without_a_session_marker(recording, tmp_path):
    (recording / ".rs_session").unlink()
    _refused(recording, tmp_path, "holds no session marker")


def test_refused_when_the_recording_is_a_link(recording, tmp_path):
    try:
        (tmp_path / "Alias").symlink_to(recording, target_is_directory=True)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"this platform or account cannot make a symbolic link here: {e}")
    before = _tree(recording)
    with pytest.raises(pk.PackError, match="is a link or a junction"):
        pk.pack(tmp_path / "Alias", tmp_path / "a.mcap", delete_source=True)
    assert _tree(recording) == before and not (tmp_path / "a.mcap").exists()


def test_refused_when_the_recording_is_a_junction_without_is_junction(recording, tmp_path, monkeypatch):
    real = os.lstat

    def lstat(path, *a, **k):
        st = real(path, *a, **k)
        if os.path.abspath(path) == str(recording):       # as Python 3.11 on Windows stats a junction
            return SimpleNamespace(st_mode=st.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return st
    monkeypatch.setattr(os, "lstat", lstat)
    _refused(recording, tmp_path, "is a link or a junction")


def test_refused_when_the_output_is_inside_the_recording(recording):
    before = _tree(recording)
    with pytest.raises(pk.PackError, match="inside the recording"):
        pk.pack(recording, recording / "x.mcap", delete_source=True)
    assert _tree(recording) == before


def test_the_cli_refuses_with_exit_1(recording, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rsforge pack", str(recording), "--out", str(tmp_path / "a.mcap"),
                                      "--delete-source", "--dry-run"])
    with pytest.raises(SystemExit) as e:
        pk.main_pack()
    assert e.value.code == 1 and "refused: --delete-source is refused with --dry-run" in capsys.readouterr().err
    assert (recording / ".rs_session").exists() and not (tmp_path / "a.mcap").exists()


def test_the_cli_runs_a_whole_delete(recording, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rsforge pack", str(recording), "--delete-source"])
    pk.main_pack()
    report = json.loads(capsys.readouterr().out)
    assert report["source_removed"] is True and Path(report["file"]) == tmp_path / "Rec.mcap"


# ── names, and the module itself ────────────────────────────────────────────

@pytest.mark.parametrize("name", ["../x", "a/../b", "/abs", "a//b", "./a", "a/", ""]
                         + (["a\\b", "C:x", "a/b:s"] if os.name == "nt" else []))
def test_a_name_the_walk_could_not_produce_is_refused(name):
    with pytest.raises(pk.PackError, match="could not have produced"):
        pd._parts(name)


def test_without_the_option_nothing_is_deleted_and_the_bytes_are_unchanged(recording, tmp_path):
    before = _tree(recording)
    a = pk.pack(recording, tmp_path / "a.mcap")
    assert _tree(recording) == before and "deleted_files" not in a
    copy = tmp_path / "copy" / "Rec"
    for rel, data in before.items():
        _put(copy, rel, data)
    pk.pack(copy, tmp_path / "b.mcap", delete_source=True)
    assert (tmp_path / "a.mcap").read_bytes() == (tmp_path / "b.mcap").read_bytes()


def test_the_delete_module_removes_only_single_files_and_empty_folders():
    source = Path(pd.__file__).read_text(encoding="utf-8")
    for word in ("rmtree", "removedirs", "shutil", "subprocess", "os.system", "os.popen", "os.exec", "os.spawn",
                 "shell=", "glob", "fnmatch", "os.remove(", ".unlink(", ".rmdir("):
        hits = [line for line in source.splitlines() if word in line and not line.lstrip().startswith("#")]
        allowed = {".unlink(": ["os.unlink(self.name, dir_fd=self.at)"],
                   ".rmdir(": ["os.rmdir(self.name, dir_fd=self.at)"]}.get(word, [])
        assert all(any(a in line for a in allowed) for line in hits), (word, hits)
    # One file delete and one folder removal, each relative to an open folder; one handle disposal on Windows
    assert source.count("os.unlink(") == 1 and source.count("os.rmdir(") == 1
    assert source.count(".SetFileInformationByHandle(") == 1 and "DeleteFileW" not in source


# ── the recording argument ─────────────────────────────────────────────────

def _symlinks_or_skip(tmp_path):
    try:
        (tmp_path / "probe").symlink_to(tmp_path)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"this platform or account cannot make a symbolic link here: {e}")


def test_the_recording_is_the_folder_the_system_resolves(recording, tmp_path):
    _symlinks_or_skip(tmp_path)
    other = tmp_path / "elsewhere" / "Rec"                 # what the system opens for sym/../Rec
    for rel, data in _tree(recording).items():
        _put(other, rel, data)
    (tmp_path / "elsewhere" / "sub").mkdir()
    (tmp_path / "sym").symlink_to(tmp_path / "elsewhere" / "sub", target_is_directory=True)
    arg = str(tmp_path / "sym") + os.sep + ".." + os.sep + "Rec"
    before = _tree(recording)
    plain = pk.pack(arg)
    assert Path(plain["file"]) == tmp_path / "elsewhere" / "Rec.mcap"
    report = pk.pack(arg, tmp_path / "a.mcap", delete_source=True)
    assert report["source_removed"] is True and not other.exists()
    assert _tree(recording) == before                       # the folder abspath would have named is untouched


@pytest.mark.parametrize("suffix", ["", "/", "/.", "/./"])
def test_a_recording_argument_that_is_a_link_is_refused_however_spelled(recording, tmp_path, suffix):
    _symlinks_or_skip(tmp_path)
    (tmp_path / "Alias").symlink_to(recording, target_is_directory=True)
    before = _tree(recording)
    with pytest.raises(pk.PackError, match="is a link or a junction"):
        pk.pack(str(tmp_path / "Alias") + suffix, tmp_path / "a.mcap", delete_source=True)
    assert _tree(recording) == before and not (tmp_path / "a.mcap").exists()


def test_a_real_folder_with_a_trailing_separator_runs(recording, tmp_path):
    report = pk.pack(str(recording) + os.sep, tmp_path / "a.mcap", delete_source=True)
    assert report["source_removed"] is True


@pytest.mark.parametrize("command", ["pack", "pack_delete", "pack_analysis"])
def test_an_empty_recording_argument_is_refused(recording, tmp_path, monkeypatch, command):
    _put(recording, "analysis_output/x.json", {})
    monkeypatch.chdir(recording)
    before = _tree(recording)
    run = {"pack": lambda: pk.pack("", tmp_path / "a.mcap"),
           "pack_delete": lambda: pk.pack("", tmp_path / "a.mcap", delete_source=True),
           "pack_analysis": lambda: pk.pack_analysis("", tmp_path / "a.mcap")}[command]
    with pytest.raises(pk.PackError, match="the recording argument is empty"):
        run()
    assert _tree(recording) == before and not (tmp_path / "a.mcap").exists()


# ── what prepare notes before anything is written ──────────────────────────

def _after_walk(monkeypatch, action):
    real = pk._walk

    def walk(*a, **k):
        result = real(*a, **k)
        action()
        return result
    monkeypatch.setattr(pk, "_walk", walk)


def test_prepare_refuses_a_file_that_became_a_link_after_the_walk(recording, tmp_path, monkeypatch):
    _symlinks_or_skip(tmp_path)
    victim = recording / "Host/Depth/raw/000003.exr"
    _put(tmp_path, "outside.exr", victim.read_bytes())

    def swap():
        victim.unlink()
        victim.symlink_to(tmp_path / "outside.exr")
    _after_walk(monkeypatch, swap)
    with pytest.raises(pk.PackError, match="Host/Depth/raw/000003.exr is not the file the walk found; nothing was "
                                           "written"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert not (tmp_path / "a.mcap.partial").exists() and (tmp_path / "outside.exr").exists()


def test_prepare_refuses_a_file_that_changed_size_after_the_walk(recording, tmp_path, monkeypatch):
    victim = recording / "Host/Depth/raw/000003.exr"
    count = len(_tree(recording))
    _after_walk(monkeypatch, lambda: victim.write_bytes(victim.read_bytes() + b"!"))
    with pytest.raises(pk.PackError, match="000003.exr changed size while the recording was read; nothing was "
                                           "written"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert not (tmp_path / "a.mcap.partial").exists() and len(_tree(recording)) == count


# ── the look again: change time and device ─────────────────────────────────

class _Stat:
    """A stat result with some fields replaced."""

    def __init__(self, st, **over):
        self._st, self._over = st, over

    def __getattr__(self, name):
        return self._over[name] if name in self._over else getattr(self._st, name)


@pytest.mark.skipif(os.name == "nt", reason="the change time is compared on POSIX only")
def test_a_file_written_again_with_its_time_put_back_stops_the_delete(recording, tmp_path, monkeypatch):
    victim = recording / "Host/Depth/raw/000003.exr"

    def rewrite():
        st = os.stat(victim)
        with open(victim, "r+b") as f:
            f.write(b"NEW")
        os.utime(victim, ns=(st.st_atime_ns, st.st_mtime_ns))
    _after_rename(monkeypatch, rewrite)
    with pytest.raises(pd.DeleteStopped, match="stopped at Host/Depth/raw/000003.exr: its change time changed"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert victim.read_bytes().startswith(b"NEW")


@pytest.mark.parametrize("field", ["st_dev", "st_ino"])
def test_a_file_on_another_device_or_with_another_id_stops_the_delete(recording, tmp_path, monkeypatch, field):
    victim = os.path.join(recording, "Host", "Depth", "raw", "000003.exr")
    real = pd._TREE.look

    def look(self, rel, was):                # the look again before the delete (POSIX: no-follow stat; Windows: handle)
        st = real(self, rel, was)
        return _Stat(st, **{field: getattr(st, field) + 1}) if rel == "Host/Depth/raw/000003.exr" else st
    monkeypatch.setattr(pd._TREE, "look", look)
    with pytest.raises(pd.DeleteStopped, match="stopped at Host/Depth/raw/000003.exr: it is another file now"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert os.path.exists(victim)


def test_an_emptied_folder_swapped_before_its_removal_stops_and_stays(recording, tmp_path, monkeypatch):
    def after(name):
        if name == "000005.json" and not any((recording / "TrackedActors").iterdir()):    # the last file
            os.rmdir(recording / "FrameCosts")
            (recording / "FrameCosts").mkdir()                                         # another, empty folder
    _on_file_delete(monkeypatch, after=after)
    with pytest.raises(pd.DeleteStopped, match="stopped at FrameCosts: while removing the emptied folders: it is "
                                               "another folder now"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert (recording / "FrameCosts").is_dir()


# ── what a stop says ───────────────────────────────────────────────────────

@pytest.mark.skipif(os.name == "nt", reason="the recording folder is flushed on POSIX only")
def test_a_failed_flush_after_the_marker_says_the_marker_is_gone(recording, tmp_path, monkeypatch):
    real = os.fsync
    folders = {"n": 0}
    count = len(_tree(recording))

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            folders["n"] += 1
            if folders["n"] == 2:                   # 1: the packed file's folder; 2: the recording folder
                raise OSError(5, "Input/output error")
        return real(fd)
    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(pd.DeleteStopped) as e:
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    text = str(e.value)
    assert ".rs_session was deleted and every later file is left" in text
    assert "the session marker is gone" in text and "No second run can finish this" in text
    assert "whole and proven" in text and "by hand" in text
    assert not (recording / ".rs_session").exists() and len(_tree(recording)) == count - 1


def test_a_stop_says_no_second_run_can_finish_it(recording, tmp_path, monkeypatch):
    _after_rename(monkeypatch, lambda: (recording / "FrameCosts/000002.json").write_bytes(b"changed"))
    with pytest.raises(pd.DeleteStopped) as e:
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    text = str(e.value)
    assert "FrameCosts/000002.json and every later file are left" in text
    assert "No second run can finish this (the packed file exists and the session marker is gone)" in text
    assert "whole and proven" in text


def test_source_removed_is_true_only_when_this_run_removed_the_folder(recording, tmp_path, monkeypatch):
    count = len(_tree(recording))
    _after_rename(monkeypatch, lambda: _rename_folder(recording, tmp_path / "Renamed"))
    report = pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert report["deleted_files"] == 0 and report["source_removed"] is False
    assert len(_tree(tmp_path / "Renamed")) == count


# ── plain refusals in the write and the check ──────────────────────────────

def test_a_full_disk_while_writing_is_a_plain_refusal(recording, tmp_path, monkeypatch, capsys):
    def write(f, *a, **k):
        f.write(b"\x89MCAP0\r\n" + b"\0" * 100)
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(pk, "_write_packed", write)
    before = _tree(recording)
    monkeypatch.setattr(sys, "argv", ["rsforge pack", str(recording), "--out", str(tmp_path / "a.mcap"),
                                      "--delete-source"])
    with pytest.raises(SystemExit) as e:
        pk.main_pack()
    err = capsys.readouterr().err
    assert e.value.code == 1 and "No space left on device" in err and "was removed" in err
    assert "Traceback" not in err and _tree(recording) == before
    assert not (tmp_path / "a.mcap.partial").exists()


def test_a_failed_flush_of_the_written_file_is_a_plain_refusal(recording, tmp_path, monkeypatch):
    real = os.fsync

    def fsync(fd):
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(5, "Input/output error")
        return real(fd)
    monkeypatch.setattr(os, "fsync", fsync)
    before = _tree(recording)
    with pytest.raises(pk.PackError, match="could not be written or flushed .*Input/output error"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _tree(recording) == before and not (tmp_path / "a.mcap.partial").exists()


def test_a_file_vanishing_during_the_check_is_a_plain_refusal(recording, tmp_path, monkeypatch):
    real = pk._read_back
    victim = recording / "Host/Depth/raw/000003.exr"

    def read_back(*a, **k):
        result = real(*a, **k)
        victim.unlink()
        return result
    monkeypatch.setattr(pk, "_read_back", read_back)
    before = _tree(recording)
    with pytest.raises(pk.PackError, match="the check could not read the recording .*left at .*a.mcap.partial; "
                                           "nothing was deleted"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    del before["Host/Depth/raw/000003.exr"]
    assert _tree(recording) == before and (tmp_path / "a.mcap.partial").is_file()


# ── the temporary file ─────────────────────────────────────────────────────

@pytest.mark.parametrize("delete_source", [False, True])
def test_a_stale_partial_link_into_the_recording_is_refused_and_writes_nothing(recording, tmp_path, delete_source):
    _symlinks_or_skip(tmp_path)
    victim = recording / "Host/Depth/raw/000003.exr"
    before = _tree(recording)
    (tmp_path / "a.mcap.partial").symlink_to(victim)
    with pytest.raises(pk.PackError, match="a.mcap.partial exists"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=delete_source)
    assert _tree(recording) == before


def test_a_stale_plain_partial_is_refused_and_left_as_it_was(recording, tmp_path):
    (tmp_path / "a.mcap.partial").write_bytes(b"left by a stopped run")
    with pytest.raises(pk.PackError, match="a.mcap.partial exists"):
        pk.pack(recording, tmp_path / "a.mcap")
    assert (tmp_path / "a.mcap.partial").read_bytes() == b"left by a stopped run"


def test_a_checked_file_swapped_for_a_link_before_its_rename_deletes_nothing(recording, tmp_path, monkeypatch):
    _symlinks_or_skip(tmp_path)
    real = pk._check_pack
    partial = tmp_path / "a.mcap.partial"

    def check(root, packed):
        result = real(root, packed)
        os.rename(partial, tmp_path / "checked.mcap")
        partial.symlink_to(tmp_path / "checked.mcap")
        return result
    monkeypatch.setattr(pk, "_check_pack", check)
    before = _tree(recording)
    with pytest.raises(pk.PackError, match="a.mcap.partial is not a plain file; nothing was deleted"):
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _tree(recording) == before


# ── the look and the delete reach the same object (handles, not paths) ─────

def _link_folder(link, target):
    """Make ``link`` a link to the folder ``target``: a symbolic link on POSIX, a junction on Windows."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def _snapshot(folder):
    """Every file's bytes and every folder under ``folder``, followed through no link."""
    return _tree(folder), _folders(folder)


def _copy_as_outside(source, target, rels):
    """Same names as ``source`` under ``target``, other bytes: what a redirected delete would hit."""
    for rel in rels:
        _put(target, rel, b"OUTSIDE " + rel.encode())


def _swap_at_the_look(monkeypatch, recording, look_at, action, empty=False, after_open=False):
    """Run ``action()`` once, at the instant the delete looks at ``look_at`` again (after the packed file's rename).

    The hook is on the look itself, never on the delete: a path-based
    delete looks with ``os.lstat(path)``; a delete relative to an open
    folder with ``os.stat(name, dir_fd=...)``; on Windows the look is the
    open of the object itself (``pd._win_open``), so the swap comes just
    before it, or with ``after_open`` just after it. ``empty``: only once
    the folder ``look_at`` is empty (its removal, not a look while its
    files go). Only ``os`` calls and, where the module has it,
    ``pd._win_open`` are hooked: the same test runs on a path-based delete.
    """
    target = os.path.join(recording, *look_at.split("/"))
    state = {"armed": False, "done": False}

    def fire(now_target):
        if state["armed"] and not state["done"] and now_target and (not empty or not os.listdir(target)):
            state["done"] = True
            action()

    real_lstat, real_stat = os.lstat, os.stat

    def lstat(path, *a, **k):
        st = real_lstat(path, *a, **k)
        fire(isinstance(path, (str, os.PathLike)) and os.fspath(path) == target)
        return st

    def stat_(path, *a, **k):
        st = real_stat(path, *a, **k)
        fire(k.get("dir_fd") is not None and k.get("follow_symlinks") is False
             and os.fspath(path) == look_at.split("/")[-1])
        return st
    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "stat", stat_)
    if hasattr(pd, "_win_open"):
        real_open = pd._win_open

        def win_open(path, folder):
            here = path.endswith("\\" + look_at.replace("/", "\\"))
            if not after_open:
                fire(here)
            fd = real_open(path, folder)
            if after_open:
                fire(here)
            return fd
        monkeypatch.setattr(pd, "_win_open", win_open)
    _after_rename(monkeypatch, lambda: state.update(armed=True))
    return state


def _run_maybe_stopped(recording, tmp_path):
    try:
        return pk.pack(recording, tmp_path / "a.mcap", delete_source=True), None
    except pd.DeleteStopped as e:
        return e.report, e


@pytest.mark.parametrize("instant", ["look", "open"])
def test_a_folder_above_swapped_for_a_link_after_the_look_deletes_nothing_outside(recording, tmp_path, monkeypatch,
                                                                                  instant):
    victim = "Host/Depth/raw/000003.exr"
    raw = [rel for rel in _tree(recording) if rel.startswith("Host/Depth/raw/")]
    outside = tmp_path / "outside"
    _copy_as_outside(recording, outside, [rel[len("Host/Depth/"):] for rel in raw])
    kept = _snapshot(outside)
    refused = []

    def swap():
        try:
            if instant == "look":
                _rename_folder(recording / "Host/Depth/raw", tmp_path / "real_raw")
            else:
                os.rename(recording / "Host/Depth/raw", tmp_path / "real_raw")
        except PermissionError:             # Windows: a folder that holds a file open in this process
            refused.append(True)
            return
        _link_folder(recording / "Host/Depth/raw", outside / "raw")
    # "open": just after the object itself is opened (Windows); on POSIX, and on a path-based delete, the look
    # is the last call before the delete, so both instants are that look.
    state = _swap_at_the_look(monkeypatch, recording, victim, swap, after_open=instant == "open")
    report, stopped = _run_maybe_stopped(recording, tmp_path)
    assert state["done"]
    assert _snapshot(outside) == kept                       # every outside file still there, byte for byte
    assert stopped is not None or not (tmp_path / "real_raw/000003.exr").exists()
    assert refused == ([True] if os.name == "nt" and instant == "open" else [])


def test_the_recording_folder_swapped_for_a_link_after_the_look_deletes_nothing_outside(recording, tmp_path,
                                                                                         monkeypatch):
    victim = "Host/Depth/raw/000003.exr"
    outside = tmp_path / "outside_rec"
    _copy_as_outside(recording, outside, list(_tree(recording)))
    kept = _snapshot(outside)

    def swap():
        _rename_folder(recording, tmp_path / "real_rec")
        _link_folder(recording, outside)
    state = _swap_at_the_look(monkeypatch, recording, victim, swap)
    report, stopped = _run_maybe_stopped(recording, tmp_path)
    assert state["done"]
    assert _snapshot(outside) == kept
    assert stopped is not None or not (tmp_path / "real_rec" / victim).exists()


def test_a_folder_swapped_just_before_an_emptied_folder_is_removed_removes_nothing_outside(recording, tmp_path,
                                                                                          monkeypatch):
    outside = tmp_path / "outside_depth"
    (outside / "raw").mkdir(parents=True)                   # an empty folder of the same name, behind the link
    _put(outside, "keep.txt", b"outside")
    kept = _snapshot(outside)

    def swap():
        _rename_folder(recording / "Host/Depth", tmp_path / "real_depth")
        _link_folder(recording / "Host/Depth", outside)
    state = _swap_at_the_look(monkeypatch, recording, "Host/Depth/raw", swap, empty=True)
    report, stopped = _run_maybe_stopped(recording, tmp_path)
    assert state["done"]
    assert _snapshot(outside) == kept                       # the outside 'raw' is still there
    assert stopped is not None or not (tmp_path / "real_depth/raw").exists()


@pytest.mark.parametrize("where", ["recording", "folder", "file"])
def test_each_identity_mismatch_stops_the_run(recording, tmp_path, monkeypatch, where):
    key, at, why = {"recording": ("", ".", "another folder now"), "folder": ("Host", "Host", "another folder now"),
                    "file": ("Host/Depth/raw/000003.exr", "Host/Depth/raw/000003.exr", "another file now")}[where]
    real = pd.prepare
    before = _tree(recording)

    def prepare(*a, **k):
        seen = real(*a, **k)
        was = list(seen[key])
        was[2] += 1                                         # its file id as noted: the object now is another one
        seen[key] = tuple(was)
        return seen
    monkeypatch.setattr(pd, "prepare", prepare)
    with pytest.raises(pd.DeleteStopped, match=f"deleting stopped at {re.escape(at)}: .*{why}") as e:
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    order = [".rs_session"] + [f for f in sorted(before) if f != ".rs_session"]
    first_kept = 0 if where == "recording" else next(i for i, f in enumerate(order) if f.startswith(key))
    assert set(_tree(recording)) == set(order[first_kept:])
    assert e.value.report["deleted_files"] == first_kept


def _open_count():
    """How many descriptors (POSIX) or handles (Windows) this process holds; None where it cannot be counted."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k.GetProcessHandleCount.restype = wintypes.BOOL
        n = wintypes.DWORD()
        assert k.GetProcessHandleCount(k.GetCurrentProcess(), ctypes.byref(n))
        return n.value
    for folder in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(folder):
            return len(os.listdir(folder))
    return None


@pytest.mark.parametrize("run", ["whole", "stopped_file", "stopped_folder", "stopped_removal"])
def test_no_descriptor_or_handle_is_left_open(recording, tmp_path, monkeypatch, run):
    pk.pack(recording, tmp_path / "warm.mcap")              # imports and caches before the count
    if _open_count() is None:
        pytest.skip("this system cannot count its open descriptors")
    real = pd.prepare

    def prepare(*a, **k):
        seen = real(*a, **k)
        key = {"stopped_file": "Host/Depth/raw/000003.exr", "stopped_folder": "Host/RGB"}.get(run)
        if key:
            seen[key] = seen[key][:2] + (seen[key][2] + 1,) + seen[key][3:]
        return seen
    monkeypatch.setattr(pd, "prepare", prepare)
    if run == "stopped_removal":
        def swap_folder(name):
            if name == "000005.json" and not any((recording / "TrackedActors").iterdir()):
                os.rmdir(recording / "FrameCosts")
                (recording / "FrameCosts").mkdir()
        _on_file_delete(monkeypatch, after=swap_folder)
    before = _open_count()
    if run == "whole":
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    else:
        with pytest.raises(pd.DeleteStopped):
            pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert _open_count() == before


@pytest.mark.skipif(os.name == "nt", reason="the POSIX calls; Windows deletes through a handle")
@pytest.mark.parametrize("lack", ["supports_dir_fd", "O_NOFOLLOW", "O_DIRECTORY"])
def test_a_system_without_the_calls_is_refused_before_anything_is_written(recording, tmp_path, monkeypatch, lack):
    if lack == "supports_dir_fd":
        monkeypatch.setattr(os, "supports_dir_fd", set())
    else:
        monkeypatch.delattr(os, lack)
    _refused(recording, tmp_path, "refused on this system: it cannot open a folder without following a link and "
                                  "delete relative to it .* never deletes by path; nothing was written")


# ── Windows: the handle ────────────────────────────────────────────────────

windows_only = pytest.mark.skipif(os.name != "nt", reason="the Windows handle")


@windows_only
def test_the_handle_says_what_lstat_said_for_hundreds_of_real_files_and_folders(tmp_path):
    for i in range(300):
        _put(tmp_path, f"d{i % 7}/sub{i % 3}/f{i:03d}.bin", bytes([i % 256]) * (i * 37))
    for i in range(100):
        (tmp_path / f"empty{i:03d}").mkdir()
    checked = 0
    for p in sorted(tmp_path.rglob("*")):
        st = os.lstat(p)
        folder = stat.S_ISDIR(st.st_mode)
        fd = pd._win_open(pd._long(str(p)), folder)
        try:
            got = os.fstat(fd)
        finally:
            os.close(fd)
        assert (got.st_dev, got.st_ino, got.st_mtime_ns) == (st.st_dev, st.st_ino, st.st_mtime_ns), p
        assert folder or got.st_size == st.st_size
        assert stat.S_ISDIR(got.st_mode) == folder and stat.S_ISREG(got.st_mode) == (not folder)
        assert not got.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
        checked += 1
    assert checked >= 400


@windows_only
@pytest.mark.parametrize("kind", ["junction", "file_symlink"])
def test_the_handle_of_a_link_shows_the_reparse_point_bit(tmp_path, kind):
    (tmp_path / "target").mkdir()
    _put(tmp_path, "target/f.txt", b"x")
    if kind == "junction":
        _link_folder(tmp_path / "link", tmp_path / "target")
    else:
        try:
            (tmp_path / "link").symlink_to(tmp_path / "target/f.txt")
        except OSError as e:
            pytest.skip(f"this account cannot make a symbolic link: {e}")
    fd = pd._win_open(pd._long(str(tmp_path / "link")), kind == "junction")
    try:
        st = os.fstat(fd)
    finally:
        os.close(fd)
    assert st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    assert pk._is_link(st) and pd._changed(st, (0, 0, 0, 0, None), folder=kind == "junction") == "it has become a link"


@windows_only
def test_a_read_only_file_stops_the_run_and_keeps_its_attribute(recording, tmp_path):
    victim = recording / "Host/Depth/raw/000003.exr"
    victim.chmod(stat.S_IREAD)
    try:
        with pytest.raises(pd.DeleteStopped, match="stopped at Host/Depth/raw/000003.exr: it could not be deleted"):
            pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
        assert victim.exists() and os.lstat(victim).st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
    finally:
        victim.chmod(stat.S_IREAD | stat.S_IWRITE)


@windows_only
def test_a_file_held_open_by_another_process_stops_the_run(recording, tmp_path):
    import subprocess
    victim = recording / "Host/Depth/raw/000003.exr"
    holder = subprocess.Popen([sys.executable, "-c", "import sys; f = open(sys.argv[1], 'rb'); print('open', "
                               "flush=True); sys.stdin.read()", str(victim)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "open"
        with pytest.raises(pd.DeleteStopped, match="stopped at Host/Depth/raw/000003.exr: it could not be deleted"):
            pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
        assert victim.exists()
    finally:
        holder.communicate("")


@windows_only
def test_a_long_path_and_a_name_outside_the_code_page_are_deleted(recording, tmp_path):
    deep = "/".join(["d" * 60] * 5) + "/" + "f" * 30 + ".bin"
    odd = "\u6f22\u5b57\U0001F600\u0436.bin"
    for rel in (deep, odd):
        full = pd._long(os.path.join(recording, *rel.split("/")))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(b"payload")
    assert len(os.path.join(recording, *deep.split("/"))) > 260
    report = pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert report["source_removed"] is True and not os.path.lexists(recording)


@windows_only
@pytest.mark.parametrize("name", ["notes.", "notes "])
def test_a_name_windows_rewrites_is_deleted_through_its_handle(tmp_path, name):
    # pack's own reader refuses such a name (it is opened by its plain path), so no recording reaches the delete
    # with one; the delete itself opens it in the \\?\ form and deletes that very file.
    root = tmp_path / "Rec"
    root.mkdir()
    full = pd._long(os.path.join(root, name))
    with open(full, "wb") as f:
        f.write(b"x")
    _put(root, "notes", b"the name Windows would rewrite it to")
    seen = {"": pd._identity(os.lstat(root)), name: pd._identity(os.lstat(full))}
    tree = pd._WindowsHandles(root, seen)
    try:
        assert tree.enter(name) is None
        st = tree.look(name, seen[name])
        assert pd._changed(st, seen[name], folder=False) is None
        tree.delete()
    finally:
        tree.close()
    assert not os.path.lexists(full) and (root / "notes").read_bytes() == b"the name Windows would rewrite it to"


@windows_only
def test_the_name_goes_at_the_close_not_at_the_mark(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"x")
    fd = pd._win_open(pd._long(str(p)), False)
    try:
        pd._win_dispose(fd)
        listed_after_mark = "f.bin" in os.listdir(tmp_path)
    finally:
        os.close(fd)
    assert "f.bin" not in os.listdir(tmp_path)              # gone once the handle is closed
    print(f"listed after the mark, before the close: {listed_after_mark}")


# ── after the review of the delete through handles ─────────────────────────

def test_a_link_at_the_recording_s_path_is_never_followed_when_what_remains_is_counted(recording, tmp_path,
                                                                                         monkeypatch):
    outside = tmp_path / "outside_rec"
    _copy_as_outside(recording, outside, list(_tree(recording)))
    kept = _snapshot(outside)

    def swap():
        _rename_folder(recording, tmp_path / "real_rec")
        _link_folder(recording, outside)
    _after_rename(monkeypatch, swap)
    with pytest.raises(pd.DeleteStopped, match=r"stopped at \.: a folder above the next file to delete: it has "
                                               r"become a link") as e:
        pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
    assert e.value.report["kept"] == {"analysis_folders": 0, "empty_folders": 0, "appeared": 1, "not_deleted": 0,
                                      "other_folders": 0, "unreadable_folders": 0}
    assert _snapshot(outside) == kept


posix_folders = pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                                   reason="POSIX folder permissions, not as root")


def _in_a_box(recording, tmp_path):
    """Move the recording into a folder ``box`` of its own and return its new path."""
    (tmp_path / "box").mkdir()
    os.rename(recording, tmp_path / "box" / "Rec")
    return tmp_path / "box" / "Rec"


@posix_folders
def test_a_parent_that_can_be_searched_but_not_listed_is_no_stop(recording, tmp_path):
    rec = _in_a_box(recording, tmp_path)
    (tmp_path / "box").chmod(0o311)
    try:
        report = pk.pack(rec, tmp_path / "a.mcap", delete_source=True)
        assert report["source_removed"] is True and not os.path.lexists(rec)
    finally:
        (tmp_path / "box").chmod(0o755)


@posix_folders
def test_a_parent_that_cannot_be_opened_is_refused_before_anything_is_written(recording, tmp_path, monkeypatch):
    rec = _in_a_box(recording, tmp_path)
    monkeypatch.delattr(os, "O_PATH", raising=False)         # a system without it: the parent is opened to read
    (tmp_path / "box").chmod(0o311)
    try:
        _refused(rec, tmp_path, r"refused: the recording's parent folder .*box cannot be opened .*nothing was written")
    finally:
        (tmp_path / "box").chmod(0o755)


_HOLDER = r'''
import ctypes, sys
from ctypes import wintypes
k = ctypes.WinDLL("kernel32", use_last_error=True)
k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                          wintypes.DWORD, wintypes.HANDLE]
k.CreateFileW.restype = wintypes.HANDLE
h = k.CreateFileW(sys.argv[1], 0x80000000, 0x7, None, 3, 0, None)    # read, sharing read, write and delete
assert h not in (None, ctypes.c_void_p(-1).value), ctypes.get_last_error()
print("open", flush=True)
sys.stdin.read()
'''


@windows_only
def test_a_file_held_open_with_delete_sharing_stops_the_run_and_is_counted_once(recording, tmp_path):
    import subprocess
    victim = "Host/Depth/raw/000003.exr"
    order = [".rs_session"] + [f for f in sorted(_tree(recording)) if f != ".rs_session"]
    holder = subprocess.Popen([sys.executable, "-c", _HOLDER, str(recording / victim)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "open"
        with pytest.raises(pd.DeleteStopped, match=f"stopped at {re.escape(victim)}: it is marked for deletion, "
                                                   f"but its name is still there") as e:
            pk.pack(recording, tmp_path / "a.mcap", delete_source=True)
        assert os.path.lexists(recording / victim)           # listed while the other program holds it
    finally:
        holder.communicate("")
    report, at = e.value.report, order.index(victim)
    assert report["deleted_files"] == at + 1
    assert report["kept"]["not_deleted"] == len(order) - at - 1
    assert f"{victim} is counted deleted and every later file is left" in str(e.value)
    for _ in range(100):                                    # gone once the other program has closed it
        if not os.path.lexists(recording / victim):
            break
        time.sleep(0.05)
    assert not os.path.lexists(recording / victim)


@windows_only
def test_the_handle_is_closed_when_its_wrap_in_a_descriptor_fails(tmp_path, monkeypatch):
    import msvcrt
    p = tmp_path / "f.bin"
    p.write_bytes(b"x")
    os.close(pd._win_open(pd._long(str(p)), False))         # kernel32 loaded and declared before the count

    def fail(handle, flags):
        raise OSError(errno.EMFILE, "Too many open files")
    monkeypatch.setattr(msvcrt, "open_osfhandle", fail)
    before = _open_count()
    with pytest.raises(OSError, match="Too many open files"):
        pd._win_open(pd._long(str(p)), False)
    assert _open_count() == before


@windows_only
def test_the_handle_shares_delete(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"x")
    first = pd._win_open(pd._long(str(p)), False)
    try:
        os.close(pd._win_open(pd._long(str(p)), False))     # asks for DELETE: refused unless the first shares it
    finally:
        os.close(first)


@windows_only
def test_create_file_s_handle_is_declared_pointer_sized(tmp_path):
    from ctypes import wintypes
    assert pd._kernel32().CreateFileW.restype is wintypes.HANDLE
    with pytest.raises(FileNotFoundError):                  # INVALID_HANDLE_VALUE is told apart only as a pointer
        pd._win_open(pd._long(str(tmp_path / "missing.bin")), False)
