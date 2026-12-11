"""Binary DVS2 format loader."""

from pathlib import Path
import struct
import numpy as np

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.io.formats import DVS2_MAGIC, DVS2_EVENT_SIZE


# Structured dtype for events (13 bytes, no padding)
EVENT_DTYPE = np.dtype([
    ('x', '<u2'),   # uint16 little-endian
    ('y', '<u2'),   # uint16 little-endian
    ('t', '<i8'),   # int64 little-endian
    ('p', '<u1'),   # uint8
], align=False)


def load_binary(path: str | Path) -> EventBatch:
    """Load one RealisticSensors DVS2 binary file (``.dvs``).

    Layout, little-endian: magic ``DVS2`` (4 bytes), frame number (int64),
    capture start ns (int64), capture end ns (int64), width (int32), height
    (int32), event count (int32), then that many 13-byte events (x u16,
    y u16, t i64, p u8). Bytes past the declared events are ignored. The
    size, frame number and capture window all come from the header.

    Parameters
    ----------
    path : str | Path
        The ``.dvs`` file.

    Returns
    -------
    EventBatch
        The events and the header's metadata.

    Raises
    ------
    ValueError
        If the magic is wrong or the file holds fewer event bytes than the
        header declares (a header cut short raises ``struct.error``).
    """
    path = Path(path)
    
    with open(path, 'rb') as f:
        # Read and verify magic
        magic = f.read(4)
        if magic != DVS2_MAGIC:
            raise ValueError(f"Invalid DVS2 magic: {magic!r}, expected {DVS2_MAGIC!r}")
        
        # Read header
        frame_number = struct.unpack('<q', f.read(8))[0]
        capture_start_ns = struct.unpack('<q', f.read(8))[0]
        capture_end_ns = struct.unpack('<q', f.read(8))[0]
        width = struct.unpack('<i', f.read(4))[0]
        height = struct.unpack('<i', f.read(4))[0]
        num_events = struct.unpack('<i', f.read(4))[0]
        
        # Read events using numpy for speed
        if num_events > 0:
            event_bytes = f.read(num_events * DVS2_EVENT_SIZE)
            expected_size = num_events * DVS2_EVENT_SIZE
            
            if len(event_bytes) != expected_size:
                raise ValueError(
                    f"Event data size mismatch: got {len(event_bytes)}, "
                    f"expected {expected_size} ({num_events} events * {DVS2_EVENT_SIZE} bytes)"
                )
            
            events = np.frombuffer(event_bytes, dtype=EVENT_DTYPE)
            
            x = events['x'].copy()
            y = events['y'].copy()
            t = events['t'].copy()
            p = events['p'].copy()
        else:
            x = np.array([], dtype=np.uint16)
            y = np.array([], dtype=np.uint16)
            t = np.array([], dtype=np.int64)
            p = np.array([], dtype=np.uint8)
    
    return EventBatch(
        x=x,
        y=y,
        t=t,
        p=p,
        frame_number=frame_number,
        capture_start_ns=capture_start_ns,
        capture_end_ns=capture_end_ns,
        width=width,
        height=height,
        source_path=str(path),
    )
