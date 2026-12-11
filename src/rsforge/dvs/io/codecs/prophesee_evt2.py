"""
Prophesee EVT 2.0 codec.

EVT2 is a 32-bit event encoding format used by Prophesee event cameras.
Each word has a 4-bit type tag in the MSB. Timestamps are split: 6 LSB
embedded in each CD event, 28 MSB in periodic EVT_TIME_HIGH words.
Timestamp unit is microseconds.

Reference: https://docs.prophesee.ai/stable/data/encoding_formats/evt2.html
"""

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from rsforge.dvs.io.codecs.base import BaseCodec, CodecInfo
from rsforge.dvs.core.events import EventBatch

# EVT2 type tags (4 MSB of each 32-bit word)
EVT2_CD_OFF = 0x0
EVT2_CD_ON = 0x1
EVT2_TIME_HIGH = 0x8
EVT2_EXT_TRIGGER = 0xA
EVT2_OTHERS = 0xE
EVT2_CONTINUED = 0xF

# Valid EVT2 type tags for content probing
_VALID_EVT2_TYPES = {EVT2_CD_OFF, EVT2_CD_ON, EVT2_TIME_HIGH,
                     EVT2_EXT_TRIGGER, EVT2_OTHERS, EVT2_CONTINUED}


def decode_evt2_words(data: bytes, state: Optional[Dict[str, Any]] = None) -> Tuple[dict, Dict[str, Any]]:
    """Decode EVT2 32-bit little-endian words into event arrays.

    Only CD_OFF/CD_ON words are decoded; EXT_TRIGGER, OTHERS and CONTINUED
    words are skipped. A CD word's timestamp is ``(time_high << 6) |
    its 6 low bits``, microseconds, from the latest TIME_HIGH word before it
    (or the one the state carries); CD words before any TIME_HIGH are
    dropped. Trailing bytes short of a whole word are dropped, not carried
    (:meth:`PropheseeEVT2Codec.decode_chunk` carries them).

    Parameters
    ----------
    data : bytes
        The raw words.
    state : Optional[Dict[str, Any]]
        ``{'time_high': int, 'has_time_high': bool}`` from the previous call;
        None for a fresh start. Both keys are required when given. Default
        None.

    Returns
    -------
    Tuple[dict, Dict[str, Any]]
        ``(events, state)``: events maps ``x``, ``y`` (uint16), ``t_us``
        (int64 microseconds) and ``p`` (uint8, 1 ON) to arrays; state is a
        new dict with the last TIME_HIGH seen (when ``data`` holds no whole
        word, the state passed in, or a fresh one for None).
    """
    if state is None:
        state = {'time_high': 0, 'has_time_high': False}
    
    time_high = state['time_high']
    has_time_high = state['has_time_high']

    # Truncate to multiple of 4
    n_bytes = len(data) - (len(data) % 4)
    if n_bytes == 0:
        return {'x': np.array([], dtype=np.uint16),
                'y': np.array([], dtype=np.uint16),
                't_us': np.array([], dtype=np.int64),
                'p': np.array([], dtype=np.uint8)}, state

    # Parse all words at once
    words = np.frombuffer(data[:n_bytes], dtype='<u4')
    n_words = len(words)

    if n_words == 0:
        return {'x': np.empty(0, dtype=np.uint16),
                'y': np.empty(0, dtype=np.uint16),
                't_us': np.empty(0, dtype=np.int64),
                'p': np.empty(0, dtype=np.uint8)}, state

    # Extract type tag (4 MSB)
    types = (words >> 28).astype(np.uint8)

    is_time_high = types == EVT2_TIME_HIGH
    is_cd = (types == EVT2_CD_OFF) | (types == EVT2_CD_ON)

    # Forward-fill the current time_high at each word index.
    # marker[i] = index of last TIME_HIGH word at or before i, or -1 if none.
    marker = np.where(is_time_high, np.arange(n_words, dtype=np.int64), -1)
    np.maximum.accumulate(marker, out=marker)

    # time_high value active at each word: pulled from the nearest prior
    # TIME_HIGH word, or the incoming state if no TIME_HIGH has been seen yet.
    safe_marker = np.where(marker >= 0, marker, 0)
    th_from_stream = (words[safe_marker].astype(np.int64) & 0x0FFFFFFF)
    th_each = np.where(marker >= 0, th_from_stream, np.int64(time_high))

    # An event has a valid time_high if we've seen one in this chunk or carry
    # one in from prior state.
    has_th_each = (marker >= 0) | bool(has_time_high)

    # Select CD events with valid time_high.
    sel = is_cd & has_th_each
    cd_words = words[sel]
    cd_types = types[sel]
    cd_th = th_each[sel]

    ts_low = (cd_words >> 22) & np.uint32(0x3F)
    x_val = ((cd_words >> 11) & np.uint32(0x7FF)).astype(np.uint16)
    y_val = (cd_words & np.uint32(0x7FF)).astype(np.uint16)
    t_us = (cd_th << 6) | ts_low.astype(np.int64)
    p = (cd_types == EVT2_CD_ON).astype(np.uint8)

    # Update decoder state from the last TIME_HIGH in this chunk, if any.
    th_positions = np.flatnonzero(is_time_high)
    if th_positions.size > 0:
        last_idx = int(th_positions[-1])
        time_high = int(words[last_idx]) & 0x0FFFFFFF
        has_time_high = True

    # EXT_TRIGGER, OTHERS, CONTINUED: skip for now (unchanged from scalar path)

    state = {'time_high': time_high, 'has_time_high': has_time_high}
    return {
        'x': np.ascontiguousarray(x_val),
        'y': np.ascontiguousarray(y_val),
        't_us': np.ascontiguousarray(t_us),
        'p': np.ascontiguousarray(p),
    }, state


def encode_evt2_words(x: np.ndarray, y: np.ndarray, t_us: np.ndarray, p: np.ndarray) -> bytes:
    """Encode events as EVT2 32-bit little-endian words.

    A TIME_HIGH word precedes the first event and every event whose
    ``(t_us >> 6) & 0x0FFFFFFF`` differs from the previous one's, so the events
    should be in time order. x and y are masked to 11 bits (at most 2047),
    and timestamps wrap past 34 bits (about 4.8 hours).

    Parameters
    ----------
    x : np.ndarray
        Event columns.
    y : np.ndarray
        Event rows.
    t_us : np.ndarray
        Timestamps, microseconds (int64).
    p : np.ndarray
        Polarities: truthy is ON.

    Returns
    -------
    bytes
        The words; empty for no events.
    """
    n = len(x)
    if n == 0:
        return b''

    # Upper bound: one TIME_HIGH + one CD per event
    words = np.empty(n * 2, dtype='<u4')
    n_words = 0
    
    last_time_high = -1

    for i in range(n):
        t = int(t_us[i])
        th = (t >> 6) & 0x0FFFFFFF
        tl = t & 0x3F

        # Emit TIME_HIGH if high bits changed
        if th != last_time_high:
            words[n_words] = (EVT2_TIME_HIGH << 28) | th
            n_words += 1
            last_time_high = th

        # CD event
        typ = EVT2_CD_ON if p[i] else EVT2_CD_OFF
        words[n_words] = (typ << 28) | (tl << 22) | ((int(x[i]) & 0x7FF) << 11) | (int(y[i]) & 0x7FF)
        n_words += 1

    return words[:n_words].tobytes()


def _probe_evt2_content(path: Path) -> bool:
    """
    Probe file content to check if it looks like EVT2 binary data.
    
    Reads the first few 32-bit words and checks if their type tags
    are valid EVT2 types. EVT2 streams typically start with TIME_HIGH.
    """
    try:
        with open(path, 'rb') as f:
            header = f.read(32)  # 8 words

        if len(header) < 8:  # Need at least 2 words
            return False

        # Truncate to word boundary
        n_bytes = len(header) - (len(header) % 4)
        words = np.frombuffer(header[:n_bytes], dtype='<u4')

        # Check type tags
        types = set((words >> 28).astype(np.uint8))

        # All types must be valid EVT2 tags
        if not types.issubset(_VALID_EVT2_TYPES):
            return False

        # Should contain at least one TIME_HIGH or CD event
        if not types.intersection({EVT2_TIME_HIGH, EVT2_CD_OFF, EVT2_CD_ON}):
            return False

        return True
    except (OSError, IOError):
        return False


class PropheseeEVT2Codec(BaseCodec):
    """Codec for Prophesee EVT 2.0 event encoding."""

    @property
    def codec_info(self) -> CodecInfo:
        """``prophesee_evt2``: claims ``.evt2``, encodes, streams."""
        return CodecInfo(
            name="prophesee_evt2",
            # '.evt2' is what the RealisticSensors plugin writes for bare EVT2
            # words. Claiming it here makes detect_codec() resolve on pass 1
            # (extension) instead of pass 3 (reading bytes off disk to guess).
            # A .raw container is still handled by PropheseeRAWCodec, not this one.
            extensions=['.evt2'],
            can_encode=True,
            can_stream=True,
        )

    def can_detect(self, path: Path) -> bool:
        """Check whether a file is bare EVT2: by extension, else by content.

        ``.csv``, ``.dvs`` and ``.raw`` belong to other codecs and are refused.
        Any other file passes when its first 2 to 8 words all carry valid EVT2
        type tags and include a TIME_HIGH or CD word.

        Parameters
        ----------
        path : Path
            The file.

        Returns
        -------
        bool
            Whether it looks like EVT2 (False when it cannot be read).
        """
        info = self.codec_info

        # Extension match (standard path from base)
        if path.suffix.lower() in info.extensions:
            return True

        # Content probing for .bin or unknown extensions
        # Skip extensions claimed by other codecs
        ext = path.suffix.lower()
        if ext in ('.csv', '.dvs', '.raw'):
            return False

        return _probe_evt2_content(path)

    def load_file(self, path: Path, width: int = 0, height: int = 0) -> EventBatch:
        """Load a bare EVT2 file (no RAW header) whole.

        Parameters
        ----------
        path : Path
            The file.
        width : int
            Sensor width; 0 (or a 0 height) detects both from the events. Events
            outside the size are dropped. Default 0.
        height : int
            Sensor height, likewise. Default 0.

        Returns
        -------
        EventBatch
            The events, t in ns; the frame number from the file name, the
            capture window the events' own first and last timestamp.
        """
        with open(path, 'rb') as f:
            data = f.read()

        events, _ = decode_evt2_words(data)
        return _events_to_batch(events, width, height, str(path))

    def load_file_streaming(
        self, path: Path, width: int = 0, height: int = 0,
        chunk_duration_us: int = 0, chunk_size: int = 0,
    ) -> Iterator[EventBatch]:
        """Stream a bare EVT2 file in reads of 1,024,000 bytes.

        The TIME_HIGH state carries across reads. Each non-empty read is one
        batch whose frame number is its index among the non-empty batches (a
        chunk, not a frame); the size is detected per batch when not given.

        Parameters
        ----------
        path : Path
            The file.
        width : int
            Sensor width; 0 detects it per batch. Default 0.
        height : int
            Sensor height, likewise. Default 0.
        chunk_duration_us : int
            Ignored. Default 0.
        chunk_size : int
            Ignored. Default 0.

        Yields
        ------
        EventBatch
            Each non-empty chunk.
        """
        read_size = 4 * 256_000  # ~1MB at a time
        state = None
        batch_num = 0

        with open(path, 'rb') as f:
            while True:
                raw = f.read(read_size)
                if not raw:
                    break

                events, state = decode_evt2_words(raw, state)
                if len(events['x']) > 0:
                    batch = _events_to_batch(events, width, height, str(path))
                    batch.frame_number = batch_num
                    yield batch
                    batch_num += 1

    def decode_chunk(
        self, data: bytes, state: Optional[Dict[str, Any]] = None,
        width: int = 0, height: int = 0,
    ) -> Tuple[List[EventBatch], Dict[str, Any]]:
        """Decode a chunk of EVT2 bytes for live ingestion.

        Bytes short of a whole word are kept in ``state['leftover']`` and put in
        front of the next chunk.

        Parameters
        ----------
        data : bytes
            The raw bytes.
        state : Optional[Dict[str, Any]]
            The state the previous call returned; None for the first chunk. The
            ``leftover`` key is popped from it. Default None.
        width : int
            Sensor width; 0 detects it from the events. Default 0.
        height : int
            Sensor height, likewise. Default 0.

        Returns
        -------
        Tuple[List[EventBatch], Dict[str, Any]]
            No batch or one (frame number -1, no source path), and the new
            state.
        """
        # Handle leftover bytes from previous chunk
        if state is not None and 'leftover' in state:
            data = state.pop('leftover') + data

        # Save any trailing bytes that don't form a complete word
        remainder = len(data) % 4
        leftover = b''
        if remainder:
            leftover = data[-remainder:]
            data = data[:-remainder]

        events, state = decode_evt2_words(data, state)

        if leftover:
            state['leftover'] = leftover

        batches = []
        if len(events['x']) > 0:
            batches.append(_events_to_batch(events, width, height))

        return batches, state

    def encode_batch(self, batch: EventBatch) -> bytes:
        """Encode an EventBatch as bare EVT2 words, t floored from ns to us.

        Parameters
        ----------
        batch : EventBatch
            The events, in time order.

        Returns
        -------
        bytes
            The words.
        """
        # Convert nanoseconds to microseconds
        t_us = batch.t // 1000
        return encode_evt2_words(batch.x, batch.y, t_us, batch.p)

    def encode_file(self, path: Path, batch: EventBatch) -> None:
        """Write an EventBatch as bare EVT2 words (no RAW header).

        Parent directories are created.

        Parameters
        ----------
        path : Path
            The file to write.
        batch : EventBatch
            The events, in time order.
        """
        data = self.encode_batch(batch)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            f.write(data)


def _events_to_batch(
    events: dict, width: int = 0, height: int = 0,
    source_path: str = None,
) -> EventBatch:
    """Convert decoded events dict to EventBatch, converting us → ns."""
    x = events['x']
    y = events['y']
    t_us = events['t_us']
    p = events['p']

    # Convert microseconds to nanoseconds
    t_ns = t_us.astype(np.int64) * 1000

    # Auto-detect resolution
    if (width <= 0 or height <= 0) and len(x) > 0:
        from rsforge.dvs.core.resolution import detect_resolution
        width, height = detect_resolution(x, y)

    # Drop events whose coordinates lie outside the claimed sensor geometry.
    # EVT2's x/y fields are 11 bits wide (0..2047), so a corrupt or non-EVT2
    # stream can produce values beyond the actual sensor. Letting them through
    # crashes any downstream code that indexes into a (height, width) buffer.
    if width > 0 and height > 0 and len(x) > 0:
        in_bounds = (x < width) & (y < height)
        if not in_bounds.all():
            x = x[in_bounds]
            y = y[in_bounds]
            t_ns = t_ns[in_bounds]
            p = p[in_bounds]

    capture_start_ns = int(t_ns.min()) if len(t_ns) > 0 else 0
    capture_end_ns = int(t_ns.max()) if len(t_ns) > 0 else 0

    # Frame identity comes from the filename, as it does in load_csv. EVT2 words
    # carry no frame number, so without this a decoded batch is frame -1 and
    # cannot be joined to its per-frame metadata JSON (extrinsics, optics) —
    # which is the whole point of a per-frame capture. Streaming overrides this
    # with a chunk index; a chunk is not a frame.
    # NOTE: extract_frame_number is the dvs lane's permissive rule (trailing
    # digits), and that is deliberate, not drift: Phase 4 dvs#10 (a8b7b0d)
    # consolidated three extractors into this one and kept it LANE-LOCAL because
    # dvs accepts prefixed stems like dvs_events_000123, not only the pure-numeric
    # capture-input names. common/discovery.py's strict frame_number_from_stem
    # governs capture-input discovery and manifests — a different job. Using the
    # same helper as load_csv here also means two dvs readers cannot disagree
    # about one filename.
    from rsforge.dvs.io.batch import extract_frame_number

    return EventBatch(
        x=x, y=y, t=t_ns, p=p,
        width=width, height=height,
        capture_start_ns=capture_start_ns,
        capture_end_ns=capture_end_ns,
        source_path=source_path,
        # source_path is None for live/socket ingestion — no file, no frame.
        frame_number=(extract_frame_number(Path(source_path).name)
                      if source_path else -1),
    )
