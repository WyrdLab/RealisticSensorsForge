r"""Delete a recording's files once its packed file is proven (``rsforge pack --delete-source``).

The one part of packing that destroys data. Every doubt is settled by
refusing and deleting nothing; there is no undo: once it ran, the packed
file is the only copy of what it deleted.

What it is safe against (the owner's decision): accidents, and other
programs working normally (the engine still writing, a viewer or a virus
scanner holding a file, a copy or sync tool replacing files, a link or a
junction inside the recording). It is NOT a defence against a program that
deliberately rearranges the recording at chosen instants. The one known
case: a program that swaps a folder for a stand-in folder with files of
the same names while the file is packed and checked, and swaps it back
before the delete, gets the stand-in packed and the real files deleted;
such a program could as well delete the recording itself.

What happens, in this order (:func:`rsforge.sensor_tools.pack.pack` calls
the steps):

1. Before anything is written (:func:`refuse_early`, :func:`prepare`):
   refused with a choosing option (a packed part must never delete the
   whole), with ``--dry-run``, when the recording argument is itself a link
   or a junction (stat'ed as given, its trailing separators and ``.``
   aside), and when the recording holds no session marker. Every file the
   walk found is stat'ed (no-follow) and noted, and so is every folder
   above a file: what is compared later is the size, the modification
   time, the file id and the device, and on POSIX also the change time
   (``st_ctime_ns``; on Windows that field is the creation time and is not
   compared). A folder's size and times are not compared: deleting changes
   them.
2. The pack is written and checked (the delete always checks, as
   ``--verify`` does), the file's data is flushed to the device, its
   identity (file id, device, size, modification time) is noted, and the
   file is renamed into place. A failed check, a refused rename or any
   error before this point deletes nothing.
3. :func:`delete_recording`: the final name must be that same file, not a
   link; on POSIX its folder is flushed after the rename. Then exactly the
   files the check proved the packed file carries, one by one, the session
   marker first (a folder that lost some frames must never be taken for a
   whole recording). Each is looked at again just before it goes, and so
   is every folder above it: anything that differs from step 1, a link, or
   anything that is not a plain file (a folder) STOPS the delete there;
   that file and every later one stay. A file already gone is counted,
   not an error. A file that cannot be deleted (open elsewhere, no
   permission, read-only) stops it too: there is no retry and no change
   of permissions.
4. Folders: after the files, a folder that held a deleted file (at any
   depth) is looked at again and removed only when it is empty, deepest
   first, by a call that cannot remove a folder with content; the
   recording folder too, when it ends up empty. After a stop no folder is
   removed. A second run cannot finish a stopped delete (the packed file
   exists): what is left is removed by hand.

Never deleted: every ``analysis_output`` folder at any depth and all it
holds; a folder that was empty before the pack; any file that was not
there at the walk; the packed file. What remains is counted in the report
by kind. Names to delete come only from the walk of the resolved recording
folder, never from the packed file; a name the walk could not have
produced (``..``, absolute, a separator) is refused.

The object looked at is the object deleted: no delete names a path that
the system resolves again from the top.

- POSIX (:class:`_PosixFolders`): the recording folder's parent is opened
  once (with ``O_PATH`` where the system has it, which needs no read
  permission; where it cannot be opened the option is refused before
  anything is written), the recording folder relative to it, and every
  folder below
  relative to its parent, each without following a link
  (``O_DIRECTORY | O_NOFOLLOW``) and each compared by file id and device
  with step 1 as it is opened; the open folders are kept for the next
  file in the same folders. A file is stat'ed (no-follow) and unlinked,
  and an emptied folder stat'ed and removed, relative to its open folder
  (``dir_fd``). A system without these calls is refused before anything
  is written. What remains: an entry that another program puts under the
  looked-at name inside one real folder of the recording (for the
  recording folder itself, its parent) between the look and the delete is
  deleted in its place, as POSIX has no call that deletes an opened file;
  the delete can no longer leave the recording's own folders.
- Windows (:class:`_WindowsHandles`): each file, and each emptied folder,
  is opened itself without following a link (``CreateFileW`` with
  ``FILE_FLAG_OPEN_REPARSE_POINT``, the ``\\?\`` form); its kind,
  reparse-point bit, size, modification time, file id and device are read
  from that handle (``os.fstat`` on a descriptor that owns it, the
  conversion ``os.lstat`` uses) and compared with step 1; then that
  handle is marked for deletion (``SetFileInformationByHandle``,
  ``FileDispositionInfo``) and closed. Every folder above a file is also
  stat'ed again by path before the file is opened (a look only). What
  remains: the file is opened by its path, and a file with two names
  (hard links) is one file to the comparison. A second program that swaps
  a folder above the file for a junction between that look and the open,
  and has placed behind it an outside hard link to the recording's own
  file, gets that OUTSIDE name deleted in place of the recording's name:
  the file's bytes stay under the recording's name, which is counted
  deleted. Any other object found there differs from step 1 and stops the
  delete. A file another program holds open with delete sharing is only
  marked: its name stays until that program closes it. The name is looked
  at by path after the close; when it is still there the delete STOPS,
  the file counted deleted (it goes at that close) and not as kept.

NOTE: this module removes nothing but single files and single empty
folders, each relative to an open folder (POSIX) or through its own open
handle (Windows). No tree removal, no shell, no pattern matching of
names: a test reads this file and fails on any of them.
"""
from __future__ import annotations

import ctypes
import errno
import functools
import os
import stat
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

from rsforge.common.output_paths import ANALYSIS_DIRNAME
from rsforge.sensor_tools.pack import SESSION_MARKER, PackError, _is_link, normal_terms

# A separator inside one part of a name: the walk joins parts with '/' and never produces one of these. On
# Windows ':' would name a stream of a file.
_SEPARATORS = tuple(c for c in (os.sep, os.altsep) if c and c != "/") + ((":",) if os.name == "nt" else ())

# POSIX: the calls a delete relative to an open folder needs (taken at import: a test may wrap them later).
_AT_CALLS = (os.open, os.stat, os.unlink, os.rmdir)
_FOLDER_FLAGS = (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_CLOEXEC", 0))


def _parent_flags() -> int:
    """Return the flags the recording folder's parent is opened with: ``O_PATH`` where the system has it.

    The parent is never listed or flushed, only named from (``dir_fd``), and
    a folder opened with ``O_PATH`` needs no read permission: a parent that
    can be searched but not listed is opened too. Read at each call (a test
    may take ``O_PATH`` away).
    """
    return (getattr(os, "O_PATH", os.O_RDONLY) | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0))


# Windows: CreateFileW's access, sharing (as the system's own delete), creation and flag values, and the
# information class and structure SetFileInformationByHandle marks a file for deletion with.
_DELETE, _FILE_READ_ATTRIBUTES = 0x00010000, 0x0080
_FILE_SHARE_ALL = 0x1 | 0x2 | 0x4                           # read, write, delete
_OPEN_EXISTING = 3
_FILE_FLAG_OPEN_REPARSE_POINT, _FILE_FLAG_BACKUP_SEMANTICS = 0x00200000, 0x02000000
_FILE_DISPOSITION_INFO_CLASS = 4                            # FileDispositionInfo
_ERROR_DIR_NOT_EMPTY = 145
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class _FileDispositionInfo(ctypes.Structure):
    _fields_ = [("DeleteFile", ctypes.c_ubyte)]             # BOOLEAN


class DeleteStopped(PackError):
    """Deleting began and stopped early; ``report`` is the pack's report, ``stopped_at`` and ``stopped_why`` included.

    The packed file is whole, proven and in place; it is never deleted.

    Parameters
    ----------
    message : str
        Where and why deleting stopped, in one sentence.
    report : dict
        The pack's report, with what was deleted and what is kept.
    """

    def __init__(self, message: str, report: dict) -> None:
        super().__init__(message)
        self.report = report


def _named(given: str) -> str:
    """Return the argument without trailing separators and trailing ``.`` parts: the entry it names itself.

    ``<link>/`` and ``<link>/.`` make the system follow the link, so
    ``lstat`` on them would see the folder behind it. A drive's root keeps
    its separator.
    """
    drive, rest = os.path.splitdrive(given)
    seps = os.sep + (os.altsep or "")
    while True:
        stripped = rest.rstrip(seps)
        if not stripped:
            return drive + rest[:1]
        if stripped != "." and stripped.endswith(".") and stripped[-2] in seps:
            rest = stripped[:-1]
            continue
        return drive + stripped


def refuse_early(recording: Union[str, os.PathLike], terms: Optional[Mapping[str, Union[str, Sequence[str]]]],
                 dry_run: bool) -> None:
    """Refuse a delete that must never start.

    Parameters
    ----------
    recording : Union[str, os.PathLike]
        The recording argument as given.
    terms : Optional[Mapping[str, Union[str, Sequence[str]]]]
        The choosing options of the call.
    dry_run : bool
        Whether ``--dry-run`` was given.

    Raises
    ------
    PackError
        With a choosing term, with ``dry_run``, on a POSIX system that
        cannot delete relative to an open folder, or when the recording
        argument is itself a link or a junction.
    """
    if any(normal_terms(terms).values()):
        raise PackError("--delete-source is refused with a choosing option: a packed part must never delete the "
                        "whole recording; nothing was written")
    if dry_run:
        raise PackError("--delete-source is refused with --dry-run: a dry run writes and deletes nothing; "
                        "nothing was written")
    if not _can_delete_at():
        raise PackError("--delete-source is refused on this system: it cannot open a folder without following a "
                        "link and delete relative to it (os.supports_dir_fd, O_NOFOLLOW, O_DIRECTORY), and this "
                        "tool never deletes by path; nothing was written")
    given = _named(os.fspath(recording))         # as given: abspath would fold '..' before links are followed
    try:
        st = os.lstat(given)
    except OSError as e:
        raise PackError(f"cannot read {given}: {e.strerror or e}; nothing was written") from None
    if _is_link(st):
        raise PackError(f"{given} is a link or a junction: --delete-source deletes only from the recording folder "
                        f"itself, never through a link; nothing was written")


def _can_delete_at() -> bool:
    """Whether this system has every call the delete needs (on Windows, ``CreateFileW`` always is there)."""
    return os.name == "nt" or (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")
                               and set(_AT_CALLS) <= os.supports_dir_fd and _AT_CALLS[1] in os.supports_follow_symlinks)


def _parts(rel: str) -> list[str]:
    """Split a name the walk produced into its parts; refuse one it could not have produced."""
    parts = rel.split("/")
    if (not rel or os.path.isabs(rel) or any(p in ("", ".", "..") for p in parts)
            or any(sep in p for p in parts for sep in _SEPARATORS)):
        raise PackError(f"a name the walk could not have produced: {rel!r}; nothing was deleted")
    return parts


def _folders_above(rel: str) -> list[str]:
    """Return the folders holding ``rel``, as '/' paths, the recording folder ('') first."""
    parts = _parts(rel)[:-1]
    return [""] + ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]


def _path(root: Path, rel: str) -> str:
    return os.path.join(root, *_parts(rel)) if rel else str(root)


def _identity(st: os.stat_result) -> tuple[int, int, int, int, Optional[int]]:
    """Size, modification time (ns), file id, device and on POSIX change time (ns) of a no-follow stat."""
    return st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev, (st.st_ctime_ns if os.name != "nt" else None)


def note_written(partial: Path) -> tuple[int, int, int, int]:
    """Note the identity of the packed file once it is written, flushed and checked, before its rename.

    Parameters
    ----------
    partial : Path
        The temporary file, under its ``.partial`` name.

    Returns
    -------
    tuple[int, int, int, int]
        Its file id, device, size and modification time (ns); a rename
        keeps all four.

    Raises
    ------
    PackError
        When it cannot be stat'ed, or is a link or not a plain file: nothing
        is renamed or deleted then.
    """
    try:
        st = os.lstat(partial)
    except OSError as e:
        raise PackError(f"the packed file {partial} cannot be read again ({e.strerror or e}); nothing was "
                        f"deleted") from None
    if _is_link(st) or not stat.S_ISREG(st.st_mode):
        raise PackError(f"the packed file {partial} is not a plain file; nothing was deleted")
    return st.st_ino, st.st_dev, st.st_size, st.st_mtime_ns


def prepare(root: Path, files: list[str], sizes: Mapping[str, int]) -> dict[str, tuple]:
    """Note what each file and each folder above one is, before anything is written.

    Parameters
    ----------
    root : Path
        The resolved recording folder (:func:`refuse_early`).
    files : list[str]
        The walk's files, '/' paths.
    sizes : Mapping[str, int]
        The walk's size of each file.

    Returns
    -------
    dict[str, tuple]
        ``{path: identity}`` for every file and every folder above one (the
        recording folder as ''): size, modification time in ns (both from a
        no-follow stat), file id and device.

    Raises
    ------
    PackError
        When the recording holds no session marker, on POSIX when the
        recording folder's parent cannot be opened as the delete opens it,
        or when a name is one the walk could not have produced, or a file or
        folder cannot be stat'ed, is a link, is not what the walk found, or
        changed size since the walk.
    """
    if SESSION_MARKER not in files:
        raise PackError(f"{root} holds no session marker ({SESSION_MARKER}): not a recording folder the engine "
                        f"wrote (an extract or an unpacked part has none); --delete-source deletes only a whole "
                        f"recording; nothing was written")
    if os.name != "nt" and root.name:
        try:
            os.close(os.open(root.parent, _parent_flags()))
        except OSError as e:
            raise PackError(f"--delete-source is refused: the recording's parent folder {root.parent} cannot be "
                            f"opened ({e.strerror or e}), and the recording folder is removed from it; nothing was "
                            f"written") from None
    seen: dict[str, tuple] = {}
    folders = sorted({folder for rel in files for folder in _folders_above(rel)})
    for rel, want_folder in [(f, True) for f in folders] + [(f, False) for f in files]:
        try:
            st = os.lstat(_path(root, rel))
        except OSError as e:
            raise PackError(f"cannot read {rel or '.'}: {e.strerror or e}; nothing was written") from None
        plain = stat.S_ISDIR(st.st_mode) if want_folder else stat.S_ISREG(st.st_mode)
        if _is_link(st) or not plain:
            raise PackError(f"{rel or '.'} is not the {'folder' if want_folder else 'file'} the walk found; nothing "
                            f"was written")
        if not want_folder and st.st_size != sizes[rel]:
            raise PackError(f"{rel} changed size while the recording was read; nothing was written")
        seen[rel] = _identity(st)
    return seen


def _changed(st: os.stat_result, was: tuple, folder: bool) -> Optional[str]:
    """Return why a path stat'ed again is not the one noted before (None when it is)."""
    if _is_link(st):
        return "it has become a link"
    if not (stat.S_ISDIR(st.st_mode) if folder else stat.S_ISREG(st.st_mode)):
        return "it is no longer a folder" if folder else "it is no longer a plain file"
    now = _identity(st)
    if not folder and now[0] != was[0]:
        return f"its size changed after it was read ({was[0]} bytes, now {now[0]})"
    if not folder and now[1] != was[1]:
        return "its modification time changed after it was read"
    if now[2:4] != was[2:4]:
        return "it is another " + ("folder" if folder else "file") + " now (its file id or device changed)"
    if not folder and now[4] != was[4]:
        return "its change time changed after it was read (written again, its modification time put back?)"
    return None


def _sync_folder(folder: Path) -> None:
    """Flush a folder's entries (a rename, a delete) to the device; on Windows there is no such call."""
    if os.name == "nt":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _kept(root: Path, files: set[str], empty: set[str], counted: set[str]) -> dict[str, int]:
    """Count what remains under ``root`` by kind (no-follow; an analysis folder is counted, never entered).

    A link or anything but a folder at ``root`` itself is one entry that
    appeared, never entered. ``counted``: names already counted deleted
    (marked, still listed while another program holds them open).
    """
    kept = dict.fromkeys(("analysis_folders", "empty_folders", "appeared", "not_deleted", "other_folders",
                          "unreadable_folders"), 0)
    try:
        st = os.lstat(root)
    except FileNotFoundError:
        return kept
    except OSError:
        kept["unreadable_folders"] += 1
        return kept
    if _is_link(st) or not stat.S_ISDIR(st.st_mode):
        kept["appeared"] += 1
        return kept
    stack = [""]
    while stack:
        rel = stack.pop()
        try:
            with os.scandir(_path(root, rel)) as listing:
                entries = list(listing)
        except OSError:
            kept["unreadable_folders"] += 1
            continue
        if rel and not entries:
            kept["empty_folders" if rel in empty else "other_folders"] += 1
        for entry in entries:
            path = f"{rel}/{entry.name}" if rel else entry.name
            if path in counted:
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                kept["appeared" if path not in files else "not_deleted"] += 1
                continue
            if stat.S_ISDIR(st.st_mode) and not _is_link(st):
                if entry.name == ANALYSIS_DIRNAME:
                    kept["analysis_folders"] += 1
                else:
                    stack.append(path)
            else:
                kept["not_deleted" if path in files else "appeared"] += 1
    return kept


class _Refused(Exception):
    """The system refused to open a file or folder for deletion (held open elsewhere, no permission).

    Parameters
    ----------
    error : OSError
        The system's refusal.
    """

    def __init__(self, error: OSError) -> None:
        super().__init__(error)
        self.error = error


class _StillListed(Exception):
    """A file was marked for deletion and its handle closed, and its name is still there (Windows)."""


class _PosixFolders:
    """The recording's folders, opened down from its parent without following a link; deletes relative to them.

    ``chain`` holds the open recording folder and below it one open folder
    per name in ``names``: the folders of the last entry looked at. Each
    folder is compared with :func:`prepare`'s identity as it is opened; an
    open folder stays the same folder whatever is renamed or swapped later.

    Parameters
    ----------
    root : Path
        The resolved recording folder.
    seen : Mapping[str, tuple]
        :func:`prepare`'s identities.
    """

    def __init__(self, root: Path, seen: Mapping[str, tuple]) -> None:
        self.root, self.seen = root, seen
        self.parent: Optional[int] = None        # the recording folder's parent
        self.chain: list[int] = []
        self.names: list[str] = []
        self.gone = False                        # the recording folder was gone when the delete began
        self.at: Optional[int] = None            # the open folder of the entry looked at, and its name there
        self.name = ""

    def open_root(self) -> Optional[str]:
        """Open the recording folder's parent, then the recording folder in it.

        Returns
        -------
        Optional[str]
            Why it is not the folder noted; None when it is, or when it is
            gone (every file is then counted as gone).
        """
        if not self.root.name:
            return "it is the root of a file system, with no parent to remove it from"
        try:
            self.parent = os.open(self.root.parent, _parent_flags())
            fd, reason = self._open_at(self.parent, self.root.name, "")
        except FileNotFoundError:
            self.gone = True                     # every file is counted as gone
            return None
        except OSError as e:
            return f"it cannot be read again ({e.strerror or e})"
        if fd is not None:
            self.chain = [fd]
        return reason

    def _open_at(self, at: int, name: str, rel: str) -> tuple[Optional[int], Optional[str]]:
        """Open folder ``rel`` as ``name`` in the open folder ``at``: its descriptor, or why it is not the one noted."""
        try:
            fd = os.open(name, _FOLDER_FLAGS, dir_fd=at)
        except FileNotFoundError:
            raise
        except OSError as e:                     # a link (O_NOFOLLOW), not a folder, no permission
            try:
                reason = _changed(os.stat(name, dir_fd=at, follow_symlinks=False), self.seen[rel], folder=True)
            except OSError:
                reason = None
            return None, reason or f"it cannot be read again ({e.strerror or e})"
        try:
            reason = _changed(os.fstat(fd), self.seen[rel], folder=True)
        except OSError as e:
            reason = f"it cannot be read again ({e.strerror or e})"
        if reason is not None:
            os.close(fd)
            return None, reason
        return fd, None

    def _walk_to(self, names: list[str]) -> Optional[tuple[str, str]]:
        """Make the chain the folders ``names`` below the recording folder; return (folder, why) where it stops."""
        if self.gone:
            raise FileNotFoundError
        keep = 0
        while keep < min(len(names), len(self.names)) and names[keep] == self.names[keep]:
            keep += 1
        while len(self.names) > keep:            # leave the folders the walk does not need, deepest first
            self.names.pop()
            os.close(self.chain.pop())
        for i in range(keep, len(names)):
            rel = "/".join(names[:i + 1])
            fd, reason = self._open_at(self.chain[-1], names[i], rel)
            if reason is not None:
                return rel, reason
            self.chain.append(fd)
            self.names.append(names[i])
        self.at = self.chain[-1]
        return None

    def enter(self, rel: str) -> Optional[tuple[str, str]]:
        """Open the folders above file ``rel``, keeping those already open.

        Parameters
        ----------
        rel : str
            The file, a '/' path.

        Returns
        -------
        Optional[tuple[str, str]]
            The folder that is not the folder noted, and why; None when all
            are.
        """
        names = _parts(rel)
        stop = self._walk_to(names[:-1])
        self.name = names[-1]
        return stop

    def enter_folder(self, rel: str) -> Optional[tuple[str, str]]:
        """Open the folders above folder ``rel``; for the recording folder ('') its parent is open already.

        Parameters
        ----------
        rel : str
            The folder, a '/' path.

        Returns
        -------
        Optional[tuple[str, str]]
            As :meth:`enter`.

        Raises
        ------
        FileNotFoundError
            When the recording folder was gone when the delete began.
        """
        if rel:
            return self.enter(rel)
        if self.gone:
            raise FileNotFoundError
        self.at, self.name = self.parent, self.root.name
        return None

    def look(self, rel: str, was: tuple) -> os.stat_result:
        """Stat the file entered, no-follow, relative to its open folder.

        Parameters
        ----------
        rel : str
            The file, a '/' path (its name is in the open folder).
        was : tuple
            Its identity as noted (not needed here).

        Returns
        -------
        os.stat_result
            What the file is now.
        """
        return os.stat(self.name, dir_fd=self.at, follow_symlinks=False)

    def look_folder(self, rel: str, was: tuple) -> os.stat_result:
        """Stat the folder entered, no-follow, relative to its open parent.

        Parameters
        ----------
        rel : str
            The folder, a '/' path.
        was : tuple
            Its identity as noted (not needed here).

        Returns
        -------
        os.stat_result
            What the folder is now.
        """
        return self.look(rel, was)

    def delete(self) -> None:
        """Unlink the file looked at, relative to its open folder."""
        os.unlink(self.name, dir_fd=self.at)

    def remove_folder(self) -> None:
        """Remove the folder looked at, relative to its open parent; never a folder with content."""
        os.rmdir(self.name, dir_fd=self.at)

    def release(self) -> None:
        """Nothing is held per entry: the open folders stay for the next one."""

    def flush_root(self) -> None:
        """Flush the recording folder's entries (the marker's delete) to the device."""
        os.fsync(self.chain[0])

    def close(self) -> None:
        """Close every open folder, deepest first."""
        while self.chain:
            os.close(self.chain.pop())
        self.names.clear()
        if self.parent is not None:
            fd, self.parent = self.parent, None
            os.close(fd)


@functools.lru_cache(maxsize=None)
def _kernel32():
    """Windows' kernel32 with every call this module makes declared (a HANDLE is pointer-sized)."""
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                              wintypes.DWORD, wintypes.HANDLE]
    k.CreateFileW.restype = wintypes.HANDLE
    k.SetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    k.SetFileInformationByHandle.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    return k


def _long(path: str) -> str:
    r"""Return an absolute Windows path in its ``\\?\`` form: no length limit, no name rewritten."""
    if path.startswith("\\\\?\\"):
        return path
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


def _win_open(path: str, folder: bool) -> int:
    """Open a file or folder for deletion without following a link; return a descriptor that owns the handle.

    Sharing read, write and delete, as the system's own delete does: a file
    another program holds open without sharing delete is refused. From the
    descriptor on, only ``os.close`` closes the handle.
    """
    import msvcrt
    k = _kernel32()
    flags = _FILE_FLAG_OPEN_REPARSE_POINT | (_FILE_FLAG_BACKUP_SEMANTICS if folder else 0)
    handle = k.CreateFileW(path, _DELETE | _FILE_READ_ATTRIBUTES, _FILE_SHARE_ALL, None, _OPEN_EXISTING, flags,
                           None)
    if handle is None or handle == _INVALID_HANDLE_VALUE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, 0)
    except BaseException:
        k.CloseHandle(handle)                    # not wrapped: nothing else owns it
        raise


def _win_dispose(fd: int) -> None:
    """Mark the file or folder a descriptor holds for deletion; it goes when its last handle is closed."""
    import msvcrt
    info = _FileDispositionInfo(1)
    if not _kernel32().SetFileInformationByHandle(msvcrt.get_osfhandle(fd), _FILE_DISPOSITION_INFO_CLASS,
                                                  ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())


class _WindowsHandles:
    """Each file and folder opened itself, compared by its handle and deleted through that handle (Windows).

    ``fd`` is the descriptor of the entry looked at; it owns the handle and
    is closed by :meth:`release` (or :meth:`delete`), never left open.

    Parameters
    ----------
    root : Path
        The resolved recording folder.
    seen : Mapping[str, tuple]
        :func:`prepare`'s identities.
    """

    def __init__(self, root: Path, seen: Mapping[str, tuple]) -> None:
        self.root, self.seen = root, seen
        self.fd: Optional[int] = None
        self.path = ""                           # the entry looked at last, by path

    def open_root(self) -> Optional[str]:
        """Nothing is opened ahead: each entry is opened itself.

        Returns
        -------
        Optional[str]
            Always None.
        """
        return None

    def enter(self, rel: str) -> Optional[tuple[str, str]]:
        """Look at every folder above file ``rel`` again by path (a look only; nothing is deleted by path).

        Parameters
        ----------
        rel : str
            The file, a '/' path.

        Returns
        -------
        Optional[tuple[str, str]]
            The folder that changed, and why; None when none did.

        Raises
        ------
        FileNotFoundError
            When a folder above it is gone, and the file with it.
        """
        for folder in _folders_above(rel):
            try:
                reason = _changed(os.lstat(_path(self.root, folder)), self.seen[folder], folder=True)
            except FileNotFoundError:
                raise                            # the file is gone with it
            except OSError as e:
                reason = f"it cannot be read again ({e.strerror or e})"
            if reason is not None:
                return folder, reason
        return None

    def enter_folder(self, rel: str) -> Optional[tuple[str, str]]:
        """Nothing to do: the folder itself is opened.

        Parameters
        ----------
        rel : str
            The folder, a '/' path.

        Returns
        -------
        Optional[tuple[str, str]]
            Always None.
        """
        return None

    def _open(self, rel: str, was: tuple, folder: bool):
        path = self.path = _path(self.root, rel)
        try:
            self.fd = _win_open(_long(path), folder)
        except FileNotFoundError:
            raise
        except OSError as e:
            try:
                st = os.lstat(path)              # a look only: why it could not be opened
            except FileNotFoundError:
                raise
            except OSError:
                raise _Refused(e) from None
            if _changed(st, was, folder) is not None:
                return st                        # the caller stops on it; nothing is open
            raise _Refused(e) from None
        return os.fstat(self.fd)

    def look(self, rel: str, was: tuple) -> os.stat_result:
        """Open file ``rel`` for deletion and stat the open handle.

        Parameters
        ----------
        rel : str
            The file, a '/' path.
        was : tuple
            Its identity as noted: when it cannot be opened, a look by path
            says whether it changed.

        Returns
        -------
        os.stat_result
            What the open handle is (or, when it could not be opened and has
            changed, what a look by path saw: nothing is open then).
        """
        return self._open(rel, was, folder=False)

    def look_folder(self, rel: str, was: tuple) -> os.stat_result:
        """Open folder ``rel`` for deletion and stat the open handle.

        Parameters
        ----------
        rel : str
            The folder, a '/' path.
        was : tuple
            Its identity as noted.

        Returns
        -------
        os.stat_result
            As :meth:`look`.
        """
        return self._open(rel, was, folder=True)

    def delete(self) -> None:
        """Mark the open file for deletion and close it, then look whether its name went with the close.

        A file another program holds open with delete sharing is only
        marked: it goes when the last handle to it is closed, and its name is
        listed until then.

        Raises
        ------
        OSError
            When nothing is open, or the system refuses (a read-only file).
        _StillListed
            When the name is still there after the close (a look by path).
        """
        if self.fd is None:
            raise OSError(errno.EBADF, "nothing is open to delete")
        _win_dispose(self.fd)
        self.release()
        try:
            os.lstat(_long(self.path))           # a look only; the \\?\ form names it as written
        except FileNotFoundError:
            return
        except OSError:
            pass
        raise _StillListed

    def remove_folder(self) -> None:
        """Mark the open folder for deletion and close it; a folder with content is refused by the system.

        Raises
        ------
        OSError
            When nothing is open, or the system refuses; ``ENOTEMPTY`` for a
            folder with content.
        """
        if self.fd is None:
            raise OSError(errno.EBADF, "nothing is open to remove")
        try:
            _win_dispose(self.fd)
        except OSError as e:
            if getattr(e, "winerror", None) == _ERROR_DIR_NOT_EMPTY:
                raise OSError(errno.ENOTEMPTY, e.strerror) from None
            raise
        self.release()

    def release(self) -> None:
        """Close the entry's descriptor, and with it its handle."""
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)

    def flush_root(self) -> None:
        """Windows has no call that flushes a folder's entries."""

    def close(self) -> None:
        """Close what is still open."""
        self.release()


_TREE = _WindowsHandles if os.name == "nt" else _PosixFolders


def delete_recording(root: Path, out: Path, written: tuple, files: list[str], proven: set[str],
                     seen: Mapping[str, tuple], empty: list[str], report: dict) -> None:
    """Delete the files a proven packed file carries, then the folders that held them and ended up empty.

    Called only after the check passed and the file was renamed into
    place. See the module docstring for the order and the rules.

    Parameters
    ----------
    root : Path
        The recording folder as the system resolves the argument (``realpath``).
    out : Path
        The packed file, in place under its final name.
    written : tuple
        :func:`note_written`'s identity of the file before its rename: the
        final name must be that same file.
    files : list[str]
        The walk's files: the only names this deletes.
    proven : set[str]
        The paths the check proved the packed file carries; must equal
        ``files``.
    seen : Mapping[str, tuple]
        :func:`prepare`'s identities.
    empty : list[str]
        The folders the walk found empty: they stay.
    report : dict
        The pack's report; this adds ``deleted_files`` and ``deleted_bytes``
        (on Windows with a file marked for deletion that another program
        still holds open: the stop is at it, and it is not counted as kept),
        ``already_gone`` (files gone before their turn), ``kept`` (what
        remains, by kind: ``analysis_folders``, ``empty_folders`` (empty
        before the pack), ``appeared`` (entries not there at the walk),
        ``not_deleted`` (files of the pack left by a stop), ``other_folders``
        (empty folders that are none of these), ``unreadable_folders``),
        ``source_removed`` (whether this run removed the recording folder
        itself), and on a stop ``stopped_at`` and ``stopped_why``.

    Raises
    ------
    PackError
        Before the first delete, when the final name is a link, not a plain
        file or not the file written and checked, the proven paths are not the walk's files, or on POSIX the
        file's folder cannot be flushed: nothing was deleted.
    DeleteStopped
        When deleting stopped early; its ``report`` says where and why.
    """
    if proven != set(files):
        raise PackError(f"the check proved {len(proven)} files but the walk found {len(files)}; the packed file "
                        f"is in place at {out}; nothing was deleted")
    try:
        st = os.lstat(out)
        _sync_folder(out.parent)
    except OSError as e:
        raise PackError(f"the packed file {out} or its folder cannot be read or flushed ({e}); nothing was "
                        f"deleted") from None
    if _is_link(st):
        raise PackError(f"{out} is a link, not the packed file that was checked; nothing was deleted")
    if not stat.S_ISREG(st.st_mode):
        raise PackError(f"{out} is not a plain file, not the packed file that was checked; nothing was deleted")
    if (st.st_ino, st.st_dev, st.st_size, st.st_mtime_ns) != tuple(written):
        raise PackError(f"{out} is another file than the one written and checked (its file id, device, size or "
                        f"modification time differs); nothing was deleted")

    order = [SESSION_MARKER] + [rel for rel in files if rel != SESSION_MARKER]
    deleted: list[str] = []
    deleted_bytes = gone = 0
    removed_root = False
    stop: Optional[tuple[str, str]] = None
    pending: Optional[str] = None               # marked for deletion, still listed (Windows)
    tree = _TREE(root, seen)
    try:
        reason = tree.open_root()
        if reason is not None:
            stop = (".", f"a folder above the next file to delete: {reason}")
        for rel in order if stop is None else []:
            try:
                above = tree.enter(rel)
            except FileNotFoundError:
                gone += 1                       # a folder above it is gone, and the file with it
                continue
            if above is not None:
                stop = (above[0] or ".", f"a folder above the next file to delete: {above[1]}")
                break
            try:
                try:
                    st = tree.look(rel, seen[rel])
                except FileNotFoundError:
                    gone += 1
                    continue
                except _Refused as e:
                    stop = (rel, f"it could not be deleted ({e.error.strerror or e.error})")
                    break
                except OSError as e:
                    stop = (rel, f"it cannot be read again ({e.strerror or e})")
                    break
                reason = _changed(st, seen[rel], folder=False)
                if reason is not None:
                    stop = (rel, reason)
                    break
                try:
                    tree.delete()
                except FileNotFoundError:
                    gone += 1
                    continue
                except _StillListed:
                    pending = rel
                    stop = (rel, "it is marked for deletion, but its name is still there after its handle was "
                                 "closed: another program holds it open, and it goes when that program closes it "
                                 "(or another file was put under its name)")
                except OSError as e:
                    stop = (rel, f"it could not be deleted ({e.strerror or e})")
                    break
            finally:
                tree.release()
            deleted.append(rel)
            deleted_bytes += st.st_size
            if pending is not None:
                break
            if rel == SESSION_MARKER:
                try:
                    tree.flush_root()           # the marker's delete reaches the device before any frame's
                except OSError as e:
                    stop = (rel, f"the recording folder could not be flushed after the marker was deleted ({e})")
                    break

        if stop is None:
            held = {folder for rel in deleted for folder in _folders_above(rel)}
            for folder in sorted(held, key=lambda f: (-(f.count("/") + 1 if f else 0), f)):
                try:
                    above = tree.enter_folder(folder)
                except FileNotFoundError:
                    continue
                if above is not None:
                    stop = (above[0] or ".", f"while removing the emptied folders: {above[1]}")
                    break
                try:
                    try:
                        reason = _changed(tree.look_folder(folder, seen[folder]), seen[folder], folder=True)
                    except FileNotFoundError:
                        continue
                    except _Refused as e:
                        reason = f"it could not be removed ({e.error.strerror or e.error})"
                    except OSError as e:
                        reason = f"it cannot be read again ({e.strerror or e})"
                    if reason is not None:
                        stop = (folder or ".", f"while removing the emptied folders: {reason}")
                        break
                    try:
                        tree.remove_folder()    # never removes a folder with content
                    except OSError as e:
                        if e.errno in (errno.ENOTEMPTY, errno.EEXIST):
                            continue            # it holds what is kept
                        stop = (folder or ".", f"while removing the emptied folders: it could not be removed "
                                               f"({e.strerror or e})")
                        break
                finally:
                    tree.release()
                removed_root = removed_root or folder == ""
    finally:
        tree.close()

    report.update(deleted_files=len(deleted), deleted_bytes=deleted_bytes, already_gone=gone,
                  kept=_kept(root, set(files), set(empty), {pending} if pending else set()),
                  source_removed=removed_root)
    if stop is not None:
        report.update(stopped_at=stop[0], stopped_why=stop[1])
        marker_gone = SESSION_MARKER in deleted and pending != SESSION_MARKER
        if stop[0] == pending:
            left = f"{stop[0]} is counted deleted and every later file is left"
        elif stop[0] in deleted:                # the marker went, then its folder could not be flushed
            left = f"{stop[0]} was deleted and every later file is left"
        elif stop[0] in files:
            left = f"{stop[0]} and every later file are left"
        else:
            left = "every file not yet deleted is left" if not stop[1].startswith("while removing") else (
                "every file was deleted and the folders not yet removed are left")
        raise DeleteStopped(
            f"deleting stopped at {stop[0]}: {stop[1]}. {len(deleted)} files were deleted; {left}. The packed file "
            f"{out} is whole and proven and is not deleted. No second run can finish this (the packed file "
            f"exists{' and the session marker is gone' if marker_gone else ''}): remove what is left of "
            f"{root} by hand", report)
