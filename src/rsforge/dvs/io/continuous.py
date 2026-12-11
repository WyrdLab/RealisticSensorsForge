"""Loader for continuous event streams spanning multiple files."""

from pathlib import Path
from typing import List, Union, Iterator
import numpy as np

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.io.formats import detect_format, FileFormat
from rsforge.dvs.io.csv_loader import load_csv
from rsforge.dvs.io.binary_loader import load_binary


#: Approximate bytes per event on disk, by suffix, for the pre-flight size
#: estimate in :func:`estimate_event_count`. ``.dvs`` is exact (fixed-width
#: records after a 40-byte header); the others are close enough to size a
#: guard. Values err SMALL (so the estimate errs LARGE), because a guard that
#: under-estimates lets through the load it exists to stop.
_BYTES_PER_EVENT = {
    ".dvs": 13.0,    # DVS2 record: x u16, y u16, t i64, p u8
    ".evt2": 4.0,    # one 32-bit word per CD event (+ periodic time-high words)
    ".raw": 4.0,     # Prophesee container: text header + EVT2/EVT3 words
    ".csv": 24.0,    # "x,y,t,p\n" with a nanosecond timestamp
}
_DVS2_HEADER_BYTES = 40

#: In-memory bytes per event in an ``EventBatch``: x u16 + y u16 + t i64 + p u8.
BYTES_PER_EVENT_IN_MEMORY = 13
#: Rough peak multiplier over the loaded stream when ``sort_by_time=True``:
#: ``np.argsort`` allocates an int64 index and each of the four reindexed
#: arrays is a fresh allocation while the original is still referenced.
SORT_PEAK_FACTOR = 3


def resolve_continuous_files(source: Union[Path, str, List[Path]]) -> List[Path]:
    """List the files :func:`load_continuous` would read, in load order.

    Factored out so the CLI's pre-flight size guard sizes exactly what the
    loader will load -- the two cannot drift into disagreeing about which files
    are in scope. A folder gives its ``*.csv``, then ``*.dvs``, then ``*.evt2``
    files, each group sorted by name (not interleaved by name); a single path
    is taken as given, existing or not.

    Parameters
    ----------
    source : Union[Path, str, List[Path]]
        A file, a folder, or an explicit list of files.

    Returns
    -------
    List[Path]
        The files.

    Raises
    ------
    ValueError
        If a folder (or the list) yields no files.
    """
    source = Path(source) if isinstance(source, str) else source

    if isinstance(source, list):
        files = [Path(f) for f in source]
    elif source.is_dir():
        files = (sorted(source.glob("*.csv"))
                 + sorted(source.glob("*.dvs"))
                 + sorted(source.glob("*.evt2")))
    else:
        files = [source]

    if not files:
        raise ValueError(f"No event files found in {source}")
    return files


def estimate_event_count(files: List[Path]) -> int:
    """Approximate total events in ``files`` from their size on disk.

    Cheap (one stat per file) and deliberately rough: it exists so a caller can
    refuse an input that cannot fit in memory BEFORE spending the memory, not
    to report an exact count. An unknown suffix contributes the smallest
    bytes-per-event of any known format, which over-counts rather than under-.
    A file that cannot be stat'ed counts 0.

    Parameters
    ----------
    files : List[Path]
        The files.

    Returns
    -------
    int
        The estimated event count.
    """
    smallest = min(_BYTES_PER_EVENT.values())
    total = 0
    for f in files:
        try:
            size = Path(f).stat().st_size
        except OSError:
            continue
        per = _BYTES_PER_EVENT.get(Path(f).suffix.lower(), smallest)
        if Path(f).suffix.lower() == ".dvs":
            size = max(0, size - _DVS2_HEADER_BYTES)
        total += int(size / per)
    return total


def iter_event_chunks(
    source: Union[Path, str, List[Path]],
    width: int,
    height: int,
    chunk_events: int = 1_000_000,
) -> Iterator[EventBatch]:
    """Yield the events :func:`load_continuous` would return, as bounded chunks.

    Same files, same order, same dtypes -- but never more than one chunk
    resident, so a caller that consumes chunks in order has memory bounded by
    ``chunk_events`` instead of by the length of the recording.

    What this does NOT do is sort. ``load_continuous(sort_by_time=True)``
    orders the whole stream globally, which is only possible once it is all in
    memory. Chunks come out in file order, so a consumer that needs time order
    must verify it as it goes (``stream_windows`` does) -- see
    :func:`rsforge.dvs.core.windowing.stream_windows`.

    Per format: a ``.csv`` is line-chunked by :func:`load_continuous_chunked`;
    a ``.dvs`` is one batch per file (DVS2 files are one frame each); anything
    else goes to its codec's streaming reader (about 1 MB per read for
    EVT2/RAW), and a file no codec matches is skipped.

    NOTE: the chunks agree with load_continuous on CSV only when its columns
    are in ``x,y,t,p`` order -- see the FIXME in load_continuous_chunked.

    Parameters
    ----------
    source : Union[Path, str, List[Path]]
        A file, a folder, or a list of files (see
        :func:`resolve_continuous_files`).
    width : int
        Sensor width stamped on the CSV chunks and passed to the codecs.
    height : int
        Sensor height, likewise.
    chunk_events : int
        Events per CSV chunk. Default 1_000_000.

    Yields
    ------
    EventBatch
        Each chunk, in file order.
    """
    for f in resolve_continuous_files(source):
        fmt = detect_format(f)
        if fmt == FileFormat.CSV:
            for chunk in load_continuous_chunked(f, width, height,
                                                 chunk_size=chunk_events):
                # load_continuous_chunked builds int32/int64/int8; load_csv (what
                # load_continuous uses) builds uint16/int64/uint8. Normalise, or
                # streamed output would differ from loaded output in dtype.
                yield EventBatch(
                    x=chunk.x.astype(np.uint16), y=chunk.y.astype(np.uint16),
                    t=chunk.t.astype(np.int64), p=chunk.p.astype(np.uint8),
                    width=chunk.width, height=chunk.height,
                    frame_number=chunk.frame_number,
                )
        elif fmt == FileFormat.BINARY:
            yield load_binary(f)
        else:
            from rsforge.dvs.io.codecs import detect_codec
            codec = detect_codec(f)
            if codec is None:
                # Mirrors load_continuous: an unreadable format is skipped, not
                # fatal — the file list may legitimately mix formats.
                continue
            yield from codec.load_file_streaming(f, width, height)


def load_continuous(
    source: Union[Path, str, List[Path]],
    width: int,
    height: int,
    sort_by_time: bool = True,
) -> EventBatch:
    """Load an event stream from one file, a folder, or a list of files.

    Loads the WHOLE stream into one EventBatch -- 13 bytes/event, and
    ``sort_by_time`` adds an int64 index plus reindexed copies on top, so peak
    memory is roughly 3x that. Callers taking arbitrary user input should size
    it first with :func:`estimate_event_count`. Files the codec registry
    cannot read are skipped. The batch carries the ``width``/``height``
    ARGUMENTS (not any file's header), frame number -1 and a zero capture
    window.

    Parameters
    ----------
    source : Union[Path, str, List[Path]]
        A file, a folder, or a list of files (see
        :func:`resolve_continuous_files`).
    width : int
        Sensor width; also passed to the CSV and codec loaders.
    height : int
        Sensor height, likewise.
    sort_by_time : bool
        Sort all events by timestamp (``np.argsort``, not stable). Default
        True.

    Returns
    -------
    EventBatch
        All the events.

    Raises
    ------
    ValueError
        If every file was skipped (no loader or codec matched it); a file that
        loads with no events -- a header-only CSV -- is not skipped, so the
        result may be an empty batch. Also from
        :func:`resolve_continuous_files` and the loaders.
    """
    files = resolve_continuous_files(source)

    # Load and concatenate
    all_x = []
    all_y = []
    all_t = []
    all_p = []
    
    for f in files:
        fmt = detect_format(f)
        if fmt == FileFormat.CSV:
            batch = load_csv(f, width, height)
        elif fmt == FileFormat.BINARY:
            # load_binary reads w/h from the DVS2 header (dvs#8: was passed
            # extra width/height args that its signature doesn't accept).
            batch = load_binary(f)
        else:
            # Anything the codec registry can read (EVT2, Prophesee RAW) rather
            # than dropping it. The bare `continue` that used to live here made a
            # directory of .evt2 files load as "no valid event data" — or worse,
            # load a partial stream silently if any .csv sat alongside them.
            from rsforge.dvs.io.codecs import detect_codec
            codec = detect_codec(f)
            if codec is None:
                continue
            batch = codec.load_file(f, width, height)
        
        all_x.append(batch.x)
        all_y.append(batch.y)
        all_t.append(batch.t)
        all_p.append(batch.p)
    
    if not all_x:
        raise ValueError(f"No valid event data loaded from {source}")
    
    # Concatenate arrays
    x = np.concatenate(all_x)
    y = np.concatenate(all_y)
    t = np.concatenate(all_t)
    p = np.concatenate(all_p)
    
    # Sort by timestamp if requested
    if sort_by_time and len(t) > 0:
        sort_idx = np.argsort(t)
        x = x[sort_idx]
        y = y[sort_idx]
        t = t[sort_idx]
        p = p[sort_idx]
    
    return EventBatch(
        x=x, y=y, t=t, p=p,
        width=width,
        height=height,
        frame_number=-1,  # Continuous data
    )


def load_continuous_chunked(
    path: Union[Path, str],
    width: int,
    height: int,
    chunk_size: int = 500000,
) -> Iterator[EventBatch]:
    """Read a large CSV event file in chunks.

    Columns are read by POSITION as x, y, t, p; a first row whose first field
    is not all digits is taken as a header and skipped. The chunks carry
    int32 x/y, int64 t, int8 p, the given size, and their chunk index as
    frame number.

    Parameters
    ----------
    path : Union[Path, str]
        The CSV file.
    width : int
        Sensor width stamped on each chunk.
    height : int
        Sensor height stamped on each chunk.
    chunk_size : int
        Events per chunk (the last may be short). Default 500000.

    Yields
    ------
    EventBatch
        Each chunk, in file order.
    """
    import csv
    
    path = Path(path)
    chunk_num = 0
    
    with open(path, 'r') as f:
        reader = csv.reader(f)
        
        # Check for header
        first_row = next(reader)
        has_header = not first_row[0].isdigit()
        
        # Prepare first chunk
        x_list, y_list, t_list, p_list = [], [], [], []
        
        # Add first row if not header
        if not has_header:
            x_list.append(int(first_row[0]))
            y_list.append(int(first_row[1]))
            t_list.append(int(first_row[2]))
            p_list.append(int(first_row[3]))
        
        # FIXME: columns are read by position as x,y,t,p, while load_csv maps
        # them by header name. A CSV headed `t,x,y,p` loads correctly through
        # load_continuous but streams through iter_event_chunks (and so `dvs
        # window`'s default path) with t read as x and y as t: x [1000, 2000],
        # t [4, 6] instead of x [3, 5], t [1000, 2000].
        for row in reader:
            x_list.append(int(row[0]))
            y_list.append(int(row[1]))
            t_list.append(int(row[2]))
            p_list.append(int(row[3]))
            
            if len(x_list) >= chunk_size:
                yield EventBatch(
                    x=np.array(x_list, dtype=np.int32),
                    y=np.array(y_list, dtype=np.int32),
                    t=np.array(t_list, dtype=np.int64),
                    p=np.array(p_list, dtype=np.int8),
                    width=width,
                    height=height,
                    frame_number=chunk_num,
                )
                x_list, y_list, t_list, p_list = [], [], [], []
                chunk_num += 1
        
        # Yield final chunk
        if x_list:
            yield EventBatch(
                x=np.array(x_list, dtype=np.int32),
                y=np.array(y_list, dtype=np.int32),
                t=np.array(t_list, dtype=np.int64),
                p=np.array(p_list, dtype=np.int8),
                width=width,
                height=height,
                frame_number=chunk_num,
            )
