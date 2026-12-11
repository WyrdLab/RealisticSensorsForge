"""
Prophesee RAW file container codec.

RAW files have a text header (lines starting with '% ') followed by raw
EVT2/EVT3 binary event data. The header contains metadata: format version,
sensor geometry, serial number, etc.

Reference: https://docs.prophesee.ai/stable/data/file_formats/raw.html
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


from rsforge.dvs.io.codecs.base import BaseCodec, CodecInfo
from rsforge.dvs.io.codecs.prophesee_evt2 import (
    PropheseeEVT2Codec, decode_evt2_words, encode_evt2_words, _events_to_batch,
)
from rsforge.dvs.core.events import EventBatch


@dataclass
class RAWHeader:
    """A Prophesee RAW file's parsed text header.

    Attributes
    ----------
    encoding_format : str
        ``EVT2``, ``EVT3``, ...: from ``format`` (its first field, upper
        case) or ``evt`` (``evt 2.0`` gives ``EVT20``), whichever comes last.
        Default ``""``.
    width : int
        From ``format``'s ``width=`` or ``geometry``, whichever comes last.
        Default 0.
    height : int
        Likewise. Default 0.
    sensor_name : str
        ``sensor_name``. Default ``""``.
    serial_number : str
        ``serial_number``. Default ``""``.
    date : str
        ``date``. Default ``""``.
    generation : str
        ``generation``. Default ``""``.
    integrator : str
        ``integrator_name`` or ``camera_integrator_name``. Default ``""``.
    raw_fields : Dict[str, str]
        Every ``% key value`` line. Default empty.
    header_size_bytes : int
        Where the event data begins. Default 0.
    """

    encoding_format: str = ""      # "EVT2", "EVT21", "EVT3"
    width: int = 0
    height: int = 0
    sensor_name: str = ""
    serial_number: str = ""
    date: str = ""
    generation: str = ""
    integrator: str = ""
    raw_fields: Dict[str, str] = field(default_factory=dict)
    header_size_bytes: int = 0     # Byte offset where event data begins


def parse_raw_header(path: Path) -> RAWHeader:
    """Parse the text header of a Prophesee RAW file.

    Header lines start with ``% ``. The header ends after a ``% end`` line,
    or before the first line that does not start with ``% ``; a file that is
    all header leaves ``header_size_bytes`` at 0.

    Parameters
    ----------
    path : Path
        The RAW file.

    Returns
    -------
    RAWHeader
        The parsed header.
    """
    header = RAWHeader()

    with open(path, 'rb') as f:
        while True:
            line_bytes = f.readline()
            if not line_bytes:
                break

            # Header lines start with '% '
            if not line_bytes.startswith(b'% '):
                # First non-header line — data starts at previous position
                # But we already read past it, so use current pos minus line length
                header.header_size_bytes = f.tell() - len(line_bytes)
                break

            line = line_bytes.decode('ascii', errors='replace').strip()
            # Remove leading '% '
            content = line[2:]

            # Check for end marker
            if content.strip() == 'end':
                header.header_size_bytes = f.tell()
                break

            # Parse key-value
            parts = content.split(' ', 1)
            if len(parts) == 2:
                key, value = parts[0].strip(), parts[1].strip()
                header.raw_fields[key] = value

                if key == 'format':
                    _parse_format_field(header, value)
                elif key == 'evt':
                    header.encoding_format = f"EVT{value.replace('.', '')}"
                elif key == 'geometry':
                    _parse_geometry(header, value)
                elif key == 'sensor_name':
                    header.sensor_name = value
                elif key == 'serial_number':
                    header.serial_number = value
                elif key == 'date':
                    header.date = value
                elif key == 'generation':
                    header.generation = value
                elif key in ('integrator_name', 'camera_integrator_name'):
                    header.integrator = value

    return header


def _parse_format_field(header: RAWHeader, value: str):
    """Parse 'format' field like 'EVT3;height=720;width=1280'."""
    parts = value.split(';')
    header.encoding_format = parts[0].strip().upper()
    for part in parts[1:]:
        if '=' in part:
            k, v = part.split('=', 1)
            k, v = k.strip(), v.strip()
            if k == 'width':
                header.width = int(v)
            elif k == 'height':
                header.height = int(v)


def _parse_geometry(header: RAWHeader, value: str):
    """Parse 'geometry' field like '1280x720'."""
    if 'x' in value:
        parts = value.split('x')
        if len(parts) == 2:
            try:
                header.width = int(parts[0])
                header.height = int(parts[1])
            except ValueError:
                pass


class PropheseeRAWCodec(BaseCodec):
    """Codec for Prophesee RAW container files.

    Parses the text header and decodes the event data that follows as EVT2;
    any other declared encoding (EVT3, EVT2.1) raises NotImplementedError.
    """

    @property
    def codec_info(self) -> CodecInfo:
        """``prophesee_raw``: claims ``.raw`` and the ``% `` magic, encodes, streams."""
        return CodecInfo(
            name="prophesee_raw",
            extensions=['.raw'],
            magic_bytes=b'% ',  # Header lines start with "% "
            can_encode=True,
            can_stream=True,
        )

    def load_file(self, path: Path, width: int = 0, height: int = 0) -> EventBatch:
        """Load a RAW file whole.

        Parameters
        ----------
        path : Path
            The RAW file.
        width : int
            Sensor width; 0 takes the header's (and a header without one detects
            it from the events). Events outside the size are dropped. Default 0.
        height : int
            Sensor height, likewise. Default 0.

        Returns
        -------
        EventBatch
            The events, t in ns, the frame number from the file name.

        Raises
        ------
        NotImplementedError
            If the header declares an encoding other than EVT2.
        """  # noqa: DOC502 -- raised by _check_format_supported
        header = parse_raw_header(path)
        w, h = _resolve_resolution(header, width, height)
        _check_format_supported(header)

        with open(path, 'rb') as f:
            f.seek(header.header_size_bytes)
            data = f.read()

        events, _ = decode_evt2_words(data)
        batch = _events_to_batch(events, w, h, str(path))
        return batch

    def load_file_streaming(
        self, path: Path, width: int = 0, height: int = 0,
        chunk_duration_us: int = 0, chunk_size: int = 0,
    ) -> Iterator[EventBatch]:
        """Stream a RAW file's event data in reads of 1,024,000 bytes.

        As :meth:`PropheseeEVT2Codec.load_file_streaming`, after the header.

        Parameters
        ----------
        path : Path
            The RAW file.
        width : int
            Sensor width; 0 takes the header's. Default 0.
        height : int
            Sensor height; 0 takes the header's. Default 0.
        chunk_duration_us : int
            Ignored. Default 0.
        chunk_size : int
            Ignored. Default 0.

        Yields
        ------
        EventBatch
            Each non-empty chunk, frame number its index.

        Raises
        ------
        NotImplementedError
            If the header declares an encoding other than EVT2.
        """  # noqa: DOC502 -- raised by _check_format_supported
        header = parse_raw_header(path)
        w, h = _resolve_resolution(header, width, height)
        _check_format_supported(header)

        read_size = 4 * 256_000  # ~1MB
        state = None
        batch_num = 0

        with open(path, 'rb') as f:
            f.seek(header.header_size_bytes)
            while True:
                raw = f.read(read_size)
                if not raw:
                    break

                events, state = decode_evt2_words(raw, state)
                if len(events['x']) > 0:
                    batch = _events_to_batch(events, w, h, str(path))
                    batch.frame_number = batch_num
                    yield batch
                    batch_num += 1

    def decode_chunk(
        self, data: bytes, state: Optional[Dict[str, Any]] = None,
        width: int = 0, height: int = 0,
    ) -> Tuple[List[EventBatch], Dict[str, Any]]:
        """Decode a chunk of a RAW stream, skipping the header on the first call.

        Intended: the first call (no ``header_parsed`` in the state) drops the
        header lines it holds, then the data is decoded as EVT2. NOTE: what the
        code does differs -- see the FIXME below: the first call raises
        KeyError.

        Parameters
        ----------
        data : bytes
            The raw bytes; the first chunk should begin with the header.
        state : Optional[Dict[str, Any]]
            The state the previous call returned; None for the first chunk.
            Default None.
        width : int
            Sensor width; 0 detects it from the events. Default 0.
        height : int
            Sensor height, likewise. Default 0.

        Returns
        -------
        Tuple[List[EventBatch], Dict[str, Any]]
            No batch or one, and the new state.
        """
        if state is None:
            state = {}

        if not state.get('header_parsed'):
            # Find end of header
            offset = _find_header_end(data)
            data = data[offset:]
            state['header_parsed'] = True

        # FIXME: the first call hands EVT2 a state of {'header_parsed': True},
        # with no 'time_high', and decode_evt2_words raises KeyError on it --
        # so decode_chunk fails on every RAW stream (re-run: encode_batch of
        # two events, then decode_chunk(data) -> KeyError: 'time_high').
        # Read from the code too: a header split across two chunks is marked
        # parsed after the first, so its rest is decoded as EVT2 words.
        # Delegate to EVT2
        evt2 = PropheseeEVT2Codec()
        return evt2.decode_chunk(data, state, width, height)

    def encode_batch(self, batch: EventBatch) -> bytes:
        """Encode as RAW: a minimal header (EVT2, the batch's size), then EVT2 words.

        Parameters
        ----------
        batch : EventBatch
            The events, in time order.

        Returns
        -------
        bytes
            The file contents.
        """
        header = _build_raw_header(batch)
        t_us = batch.t // 1000
        event_data = encode_evt2_words(batch.x, batch.y, t_us, batch.p)
        return header + event_data

    def get_header(self, path: Path) -> RAWHeader:
        """Read a RAW file's header only.

        Parameters
        ----------
        path : Path
            The RAW file.

        Returns
        -------
        RAWHeader
            The parsed header.
        """
        return parse_raw_header(path)


def _resolve_resolution(header: RAWHeader, width: int, height: int) -> Tuple[int, int]:
    """Use explicit args if provided, fall back to header."""
    w = width if width > 0 else header.width
    h = height if height > 0 else header.height
    return w, h


def _check_format_supported(header: RAWHeader):
    """Raise if the encoding format isn't supported yet."""
    fmt = header.encoding_format.upper()
    if fmt and fmt not in ('EVT2', 'EVT20', 'EVT2.0', ''):
        raise NotImplementedError(
            f"Encoding format '{header.encoding_format}' not yet supported. "
            f"Currently only EVT2 is implemented."
        )


def _find_header_end(data: bytes) -> int:
    """Find byte offset where event data begins in a RAW stream."""
    offset = 0
    while offset < len(data):
        # Header lines start with '% '
        if data[offset:offset + 2] != b'% ':
            return offset

        # Find end of line
        nl = data.find(b'\n', offset)
        if nl < 0:
            return len(data)  # Incomplete header, need more data

        line = data[offset:nl]
        # Check for '% end'
        if line.strip() == b'% end':
            return nl + 1

        offset = nl + 1

    return offset


def _build_raw_header(batch: EventBatch) -> bytes:
    """Build a minimal Prophesee RAW header for encoded output."""
    lines = [
        "% date generated_by_realistic_sensors",
        "% evt 2.0",
        f"% format EVT2;height={batch.height};width={batch.width}",
        f"% geometry {batch.width}x{batch.height}",
        "% integrator_name RealisticSensors",
        "% end",
    ]
    return ("\n".join(lines) + "\n").encode('ascii')
