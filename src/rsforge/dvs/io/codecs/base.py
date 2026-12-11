"""Base codec interface for DVS event data formats."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from rsforge.dvs.core.events import EventBatch


@dataclass
class CodecInfo:
    """What a codec reads and can do.

    Attributes
    ----------
    name : str
        The registry name.
    extensions : List[str]
        The lower-case extensions it claims, with the dot (``['.raw']``).
    magic_bytes : Optional[bytes]
        Bytes a file of this format starts with (after ``magic_offset``);
        None for none. Default None.
    magic_offset : int
        Where the magic bytes start. Default 0.
    can_encode : bool
        Whether it writes the format. Default False.
    can_stream : bool
        Whether callers should read the file through ``load_file_streaming``
        rather than ``load_file`` (``quick_scan_resolution`` and ``dvs
        convert`` branch on it). It does not promise bounded chunks or a
        working ``decode_chunk``: DVS2 sets it, yields each file as one batch
        and has no decode_chunk. Default False.
    """

    name: str
    extensions: List[str]        # e.g. ['.raw', '.dat']
    magic_bytes: Optional[bytes] = None  # First N bytes to match
    magic_offset: int = 0        # Offset before magic (for headers)
    can_encode: bool = False
    can_stream: bool = False     # Prefer load_file_streaming (see the docstring)


class BaseCodec(ABC):
    """Abstract base for DVS event data codecs.

    A codec reads (and optionally writes) one event format. ``codec_info``
    and ``load_file`` are required; streaming, chunk decoding and encoding
    are optional and declared in ``codec_info``.
    """

    @property
    @abstractmethod
    def codec_info(self) -> CodecInfo:
        """The codec's metadata."""
        ...

    @abstractmethod
    def load_file(self, path: Path, width: int = 0, height: int = 0) -> EventBatch:
        """Load all events from a file into a single EventBatch.

        Parameters
        ----------
        path : Path
            The event file.
        width : int
            Sensor width; 0 detects it where the codec can. Default 0.
        height : int
            Sensor height; 0 detects it where the codec can. Default 0.

        Returns
        -------
        EventBatch
            The file's events.
        """
        ...

    def load_file_streaming(
        self, path: Path, width: int = 0, height: int = 0,
        chunk_duration_us: int = 0, chunk_size: int = 0,
    ) -> Iterator[EventBatch]:
        """Load a file's events as a sequence of batches.

        This default yields the whole file as one batch; streaming codecs
        override it. No codec in this package honours ``chunk_duration_us`` or
        ``chunk_size``.

        Parameters
        ----------
        path : Path
            The event file.
        width : int
            Sensor width; 0 detects it where the codec can. Default 0.
        height : int
            Sensor height, likewise. Default 0.
        chunk_duration_us : int
            Requested chunk duration, microseconds (unused). Default 0.
        chunk_size : int
            Requested events per chunk (unused). Default 0.

        Yields
        ------
        EventBatch
            The file's events.
        """
        yield self.load_file(path, width, height)

    def decode_chunk(
        self, data: bytes, state: Optional[Dict[str, Any]] = None,
        width: int = 0, height: int = 0,
    ) -> Tuple[List[EventBatch], Dict[str, Any]]:
        """Decode a chunk of raw bytes into events (for live/socket ingestion).

        The decoder state carries what a chunk boundary splits (an incomplete
        word, the current timestamp high bits) to the next call. This default
        raises.

        Parameters
        ----------
        data : bytes
            The raw bytes.
        state : Optional[Dict[str, Any]]
            The state the previous call returned; None for the first chunk.
            Default None.
        width : int
            Sensor width. Default 0.
        height : int
            Sensor height. Default 0.

        Returns
        -------
        Tuple[List[EventBatch], Dict[str, Any]]
            The decoded batches and the updated state.

        Raises
        ------
        NotImplementedError
            Always, unless a codec overrides it.
        """
        raise NotImplementedError(f"{self.codec_info.name} does not support chunk decoding")

    def encode_batch(self, batch: EventBatch) -> bytes:
        """Encode an EventBatch in this format (this default raises).

        Parameters
        ----------
        batch : EventBatch
            The events.

        Returns
        -------
        bytes
            The encoded data.

        Raises
        ------
        NotImplementedError
            Always, unless a codec overrides it.
        """
        raise NotImplementedError(f"{self.codec_info.name} does not support encoding")

    def encode_file(self, path: Path, batch: EventBatch) -> None:
        """Write an EventBatch to a file via :meth:`encode_batch`.

        Parent directories are created.

        Parameters
        ----------
        path : Path
            The file to write.
        batch : EventBatch
            The events.
        """
        data = self.encode_batch(batch)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            f.write(data)

    def can_detect(self, path: Path) -> bool:
        """Check whether this codec can handle a file: extension, then magic bytes.

        Parameters
        ----------
        path : Path
            The file.

        Returns
        -------
        bool
            Whether the extension is claimed or the magic bytes match (False when
            the file cannot be read).
        """
        info = self.codec_info

        # Extension match
        if path.suffix.lower() in info.extensions:
            return True

        # Magic bytes match
        if info.magic_bytes is not None:
            try:
                with open(path, 'rb') as f:
                    if info.magic_offset > 0:
                        f.seek(info.magic_offset)
                    magic = f.read(len(info.magic_bytes))
                    return magic == info.magic_bytes
            except (OSError, IOError):
                pass

        return False
