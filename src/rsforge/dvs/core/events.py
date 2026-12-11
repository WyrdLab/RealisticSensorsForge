"""EventBatch dataclass for DVS event data."""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class EventBatch:
    """DVS events from one frame (or one window, or one streamed chunk).

    Mirrors the plugin's FDVSEventBatch. The four event arrays have the same
    length (checked on construction). The loaders build x/y as uint16, t as
    int64 and p as uint8; ``load_continuous_chunked`` alone builds
    int32/int64/int8, which ``iter_event_chunks`` converts back.

    Attributes
    ----------
    x : np.ndarray
        Pixel column of each event.
    y : np.ndarray
        Pixel row of each event.
    t : np.ndarray
        Timestamp of each event, nanoseconds (world time; EVT2 input is
        microseconds times 1000).
    p : np.ndarray
        Polarity of each event: 1 ON (brighter), anything else OFF.
    frame_number : int
        The frame (or window or chunk index); -1 when unknown. Default -1.
    capture_start_ns : int
        Start of the capture window, ns: a DVS2 file's header value, a CSV or
        EVT2/RAW file's earliest event; 0 for a file with no events and for
        windowed, continuous and chunked batches as they are built (`dvs
        window` and `dvs convert` set a window's to its events' first and
        last before writing it as DVS2). Default 0.
    capture_end_ns : int
        End of the capture window, ns, likewise. Default 0.
    width : int
        Sensor width in pixels; 0 when unknown. Default 0.
    height : int
        Sensor height in pixels; 0 when unknown. Default 0.
    source_path : Optional[str]
        The file the events came from; None for built or streamed batches.
        Default None.
    """

    x: np.ndarray  # uint16 - pixel X coordinate
    y: np.ndarray  # uint16 - pixel Y coordinate
    t: np.ndarray  # int64 - timestamp in nanoseconds
    p: np.ndarray  # uint8 - polarity (0=OFF/negative, 1=ON/positive)
    
    # Metadata (from binary header or inferred)
    frame_number: int = -1
    capture_start_ns: int = 0
    capture_end_ns: int = 0
    width: int = 0
    height: int = 0
    source_path: Optional[str] = None
    
    def __post_init__(self):
        """Check that the four event arrays have one length.

        Raises
        ------
        ValueError
            If x, y, t and p differ in length.
        """
        n = len(self.x)
        if not (len(self.y) == len(self.t) == len(self.p) == n):
            raise ValueError(f"Array length mismatch: x={len(self.x)}, y={len(self.y)}, t={len(self.t)}, p={len(self.p)}")
    
    @property
    def num_events(self) -> int:
        """The number of events."""
        return len(self.x)
    
    @property
    def duration_ns(self) -> int:
        """``capture_end_ns - capture_start_ns``, ns."""
        return self.capture_end_ns - self.capture_start_ns
    
    @property
    def is_empty(self) -> bool:
        """Whether the batch holds no events."""
        return self.num_events == 0
    
    def filter_mask(self, mask: np.ndarray) -> 'EventBatch':
            """Return a new batch holding only the events where ``mask`` is True.

            The metadata (frame number, capture window, size, source path) is
            copied unchanged.

            Parameters
            ----------
            mask : np.ndarray
                Boolean keep-mask, one entry per event.

            Returns
            -------
            EventBatch
                The kept events.
            """
            return EventBatch(
                x=self.x[mask],
                y=self.y[mask],
                t=self.t[mask],
                p=self.p[mask],
                frame_number=self.frame_number,
                capture_start_ns=self.capture_start_ns,
                capture_end_ns=self.capture_end_ns,
                width=self.width,
                height=self.height,
                source_path=self.source_path,
            )