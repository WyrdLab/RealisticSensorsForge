"""DVS2 binary codec — wraps existing binary_loader and mirrors C++ export format."""

import struct
from pathlib import Path
from typing import Iterator

import numpy as np

from rsforge.dvs.io.codecs.base import BaseCodec, CodecInfo
from rsforge.dvs.io.formats import DVS2_MAGIC, DVS2_HEADER_SIZE
from rsforge.dvs.io.binary_loader import EVENT_DTYPE
from rsforge.dvs.core.events import EventBatch


class DVS2Codec(BaseCodec):
    """Codec for RealisticSensors DVS2 binary format."""

    @property
    def codec_info(self) -> CodecInfo:
        """``dvs2``: claims ``.dvs`` and the ``DVS2`` magic, encodes, streams."""
        return CodecInfo(
            name="dvs2",
            extensions=['.dvs'],
            magic_bytes=DVS2_MAGIC,
            can_encode=True,
            # FIXME: can_stream=True, but load_file_streaming yields the whole
            # file as one batch and decode_chunk is the base's
            # NotImplementedError -- the flag's old comment ("supports
            # decode_chunk for live ingestion") promised what this lacks.
            can_stream=True,
        )

    def load_file(self, path: Path, width: int = 0, height: int = 0) -> EventBatch:
        """Load a DVS2 file with :func:`~rsforge.dvs.io.binary_loader.load_binary`.

        The size comes from the file's header; ``width`` and ``height`` are
        ignored.

        Parameters
        ----------
        path : Path
            The ``.dvs`` file.
        width : int
            Ignored. Default 0.
        height : int
            Ignored. Default 0.

        Returns
        -------
        EventBatch
            The file's events.
        """
        from rsforge.dvs.io.binary_loader import load_binary
        return load_binary(path)

    def load_file_streaming(
        self, path: Path, width: int = 0, height: int = 0,
        chunk_duration_us: int = 0, chunk_size: int = 0,
    ) -> Iterator[EventBatch]:
        """Yield the file as one batch: a DVS2 file is one frame.

        Parameters
        ----------
        path : Path
            The ``.dvs`` file.
        width : int
            Ignored. Default 0.
        height : int
            Ignored. Default 0.
        chunk_duration_us : int
            Ignored. Default 0.
        chunk_size : int
            Ignored. Default 0.

        Yields
        ------
        EventBatch
            The file's events.
        """
        yield self.load_file(path, width, height)

    def encode_batch(self, batch: EventBatch) -> bytes:
        """Encode an EventBatch in DVS2 binary.

        Mirrors the C++ ExportEventsBinary layout:
        Magic(4) + FrameNumber(i64) + StartNs(i64) + EndNs(i64) +
        Width(i32) + Height(i32) + NumEvents(i32) +
        Events[](x:u16, y:u16, t:i64, p:u8), little-endian, the header values
        taken from the batch as they are.

        Parameters
        ----------
        batch : EventBatch
            The events and their metadata.

        Returns
        -------
        bytes
            The encoded file.
        """
        num_events = batch.num_events

        # Header
        header = bytearray(DVS2_HEADER_SIZE)
        header[0:4] = DVS2_MAGIC
        struct.pack_into('<q', header, 4, batch.frame_number)
        struct.pack_into('<q', header, 12, batch.capture_start_ns)
        struct.pack_into('<q', header, 20, batch.capture_end_ns)
        struct.pack_into('<i', header, 28, batch.width)
        struct.pack_into('<i', header, 32, batch.height)
        struct.pack_into('<i', header, 36, num_events)

        if num_events == 0:
            return bytes(header)

        # Pack events in one shot via a packed structured dtype (13 bytes, no
        # padding). Matches binary_loader.EVENT_DTYPE so load/encode are
        # symmetric.
        events = np.empty(num_events, dtype=EVENT_DTYPE)
        events['x'] = batch.x
        events['y'] = batch.y
        events['t'] = batch.t
        events['p'] = batch.p

        return bytes(header) + events.tobytes()
