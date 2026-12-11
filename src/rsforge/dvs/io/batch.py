"""Batch file discovery and loading."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Set
import re

from rsforge.dvs.io.formats import FileFormat, detect_format


@dataclass
class FileInfo:
    """One event file found by :func:`scan_folder`.

    Attributes
    ----------
    path : Path
        The file.
    format : FileFormat
        Its detected format.
    frame_number : int
        From its name by :func:`extract_frame_number`; -1 when it has none.
    """

    path: Path
    format: FileFormat
    frame_number: int  # -1 if not detected
    
    @property
    def name(self) -> str:
        """The file's name."""
        return self.path.name


def extract_frame_number(filename: str) -> int:
    """Read a frame number from a file name: the stem, or its trailing digits.

    dvs's own permissive rule (``dvs_events_000123.csv`` is frame 123), not
    the capture-input one in ``common.discovery``.

    Parameters
    ----------
    filename : str
        The file name (a path works too; only its stem is read).

    Returns
    -------
    int
        The frame number; -1 when the stem does not end in digits.
    """
    stem = Path(filename).stem
    
    # Try pure numeric
    if stem.isdigit():
        return int(stem)
    
    # Try extracting trailing digits (e.g., "dvs_events_000123")
    match = re.search(r'(\d+)$', stem)
    if match:
        return int(match.group(1))
    
    return -1


def parse_skip_file(path: Path) -> Set[int]:
    """Read a skip file: the frame numbers to leave out.

    One entry per line: a frame number (``10``) or an inclusive range
    (``20-30``). Blank lines and lines starting with ``#`` are skipped, and so,
    silently, is any line that does not parse (a negative number among them).

    Parameters
    ----------
    path : Path
        The skip file.

    Returns
    -------
    Set[int]
        The frame numbers to skip.
    """
    skip_frames = set()
    
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue
            
            # FIXME: a line that does not parse (a typo, a negative number,
            # "1-2-3") is dropped silently below, so the skip file names
            # fewer frames than its author wrote and nothing says so.
            # Range: 10-20
            if '-' in line:
                parts = line.split('-')
                if len(parts) == 2:
                    try:
                        start = int(parts[0].strip())
                        end = int(parts[1].strip())
                        skip_frames.update(range(start, end + 1))
                    except ValueError:
                        pass
            else:
                # Single frame
                try:
                    skip_frames.add(int(line))
                except ValueError:
                    pass
    
    return skip_frames


def filter_frames(
    files: List[FileInfo],
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    skip_frames: Optional[Set[int]] = None,
) -> List[FileInfo]:
    """Keep the files whose frame number (from the name) is wanted.

    Files without a frame number are dropped; the range is applied by
    ``common.discovery.filter_frame_range`` (both ends inclusive, None open),
    and ``skip_frames`` removes the rest.

    Parameters
    ----------
    files : List[FileInfo]
        Files from :func:`scan_folder`.
    start_frame : Optional[int]
        First frame number kept. Default None.
    end_frame : Optional[int]
        Last frame number kept. Default None.
    skip_frames : Optional[Set[int]]
        Frame numbers dropped. Default None.

    Returns
    -------
    List[FileInfo]
        The kept files, in their input order.
    """
    from rsforge.common.discovery import filter_frame_range

    # Drop files without a valid frame number, then apply the range filter via
    # the shared common helper (dvs#10: was a duplicated inline range check).
    numbered = [f for f in files if f.frame_number >= 0]
    in_range = set(filter_frame_range(
        [f.frame_number for f in numbered], start_frame, end_frame))

    result = []
    for f in numbered:
        if f.frame_number not in in_range:
            continue
        if skip_frames and f.frame_number in skip_frames:
            continue
        result.append(f)

    return result


def scan_folder(
    folder: str | Path,
    pattern: Optional[str] = None,
    recursive: bool = False,
) -> List[FileInfo]:
    """List the event files in a folder.

    By default the ``*.csv``, ``*.dvs`` and ``*.evt2`` files; with
    ``pattern`` the files matching it, of any format ``detect_format`` knows.

    Parameters
    ----------
    folder : str | Path
        The folder.
    pattern : Optional[str]
        A glob (e.g. ``"dvs_*.csv"``) replacing the default set. Default None.
    recursive : bool
        Search subfolders too. Default False.

    Returns
    -------
    List[FileInfo]
        Sorted by frame number, files without one last, then by name.

    Raises
    ------
    ValueError
        If ``folder`` is not a directory.
    """
    folder = Path(folder)
    
    if not folder.is_dir():
        raise ValueError(f"Not a directory: {folder}")
    
    # Default: find all .csv, .dvs and .evt2 files
    if pattern:
        glob_func = folder.rglob if recursive else folder.glob
        paths = list(glob_func(pattern))
    else:
        glob_func = folder.rglob if recursive else folder.glob
        paths = (list(glob_func("*.csv"))
                 + list(glob_func("*.dvs"))
                 + list(glob_func("*.evt2")))
    
    # Filter to valid formats and build FileInfo
    files = []
    for p in paths:
        fmt = detect_format(p)
        if fmt != FileFormat.UNKNOWN:
            frame_num = extract_frame_number(p.name)
            files.append(FileInfo(path=p, format=fmt, frame_number=frame_num))
    
    # Sort by frame number, then by name
    files.sort(key=lambda f: (f.frame_number if f.frame_number >= 0 else float('inf'), f.name))
    
    return files


def load_batch(
    folder: str | Path,
    pattern: Optional[str] = None,
    width: int = 0,
    height: int = 0,
) -> Iterator:
    """Load every event file in a folder, one batch at a time.

    Files come in :func:`scan_folder` order. When the size is to be detected,
    the first file's detected size is passed on to every later file.

    Parameters
    ----------
    folder : str | Path
        The folder.
    pattern : Optional[str]
        A glob replacing the default file set. Default None.
    width : int
        Sensor width; 0 detects it from the first file. Default 0.
    height : int
        Sensor height; 0 detects it from the first file. Default 0.

    Yields
    ------
    EventBatch
        Each file's events.
    """  # noqa: DOC404 -- the bare `-> Iterator` annotation names no item type
    from rsforge.dvs.io import load_events
    
    files = scan_folder(folder, pattern)
    
    for file_info in files:
        batch = load_events(file_info.path, width, height)
        
        # Use first file's resolution for subsequent files if auto-detecting
        if width <= 0 or height <= 0:
            width = batch.width
            height = batch.height
        
        yield batch
