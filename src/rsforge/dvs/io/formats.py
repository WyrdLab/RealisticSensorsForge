"""File format constants and detection."""

from enum import Enum
from pathlib import Path


class FileFormat(Enum):
    """The DVS file formats ``detect_format`` tells apart.

    Attributes
    ----------
    CSV
        ``x,y,t,p`` text (value ``"csv"``).
    BINARY
        RealisticSensors DVS2 binary, ``.dvs`` (value ``"dvs"``).
    PROPHESEE_RAW
        Prophesee RAW: a ``% `` text header, then EVT2/EVT3 words.
    PROPHESEE_EVT2
        Bare EVT2 words with no header, as RS writes ``.evt2``.
    UNKNOWN
        Anything else.
    """

    CSV = "csv"
    BINARY = "dvs"                    # RealisticSensors DVS2 binary
    PROPHESEE_RAW = "prophesee_raw"   # Prophesee RAW container (EVT2/EVT3)
    PROPHESEE_EVT2 = "prophesee_evt2" # Raw EVT2 binary (no container)
    UNKNOWN = "unknown"


# Binary format magic bytes
DVS2_MAGIC = b'DVS2'

# Binary format sizes
DVS2_HEADER_SIZE = 40  # 4 (magic) + 8 + 8 + 8 + 4 + 4 + 4
DVS2_EVENT_SIZE = 13   # 2 + 2 + 8 + 1


def detect_format(path: Path) -> FileFormat:
    """Tell a file's format from its extension, else its first bytes.

    ``.csv``, ``.dvs``, ``.raw`` and ``.evt2`` (any case) decide by name
    alone. Any other file is opened: ``DVS2`` magic is BINARY, a leading
    ``% `` is PROPHESEE_RAW. A file that cannot be read is UNKNOWN.

    Parameters
    ----------
    path : Path
        The file (a string works too).

    Returns
    -------
    FileFormat
        The format, or ``FileFormat.UNKNOWN``.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == '.csv':
        return FileFormat.CSV
    elif suffix == '.dvs':
        return FileFormat.BINARY
    elif suffix == '.raw':
        return FileFormat.PROPHESEE_RAW
    elif suffix == '.evt2':
        # Bare EVT2 words with no container, as written by the RealisticSensors
        # plugin's EventsEVT2 output. Distinct from '.raw', which carries the
        # Prophesee text header ahead of the same payload. Must return a
        # non-UNKNOWN format or scan_folder() filters the file straight back out.
        return FileFormat.PROPHESEE_EVT2
    else:
        # Try to detect by reading magic bytes
        try:
            with open(path, 'rb') as f:
                magic = f.read(4)
                if magic == DVS2_MAGIC:
                    return FileFormat.BINARY
                # Prophesee RAW files start with "% "
                if magic[:2] == b'% ':
                    return FileFormat.PROPHESEE_RAW
        except Exception:
            pass

        return FileFormat.UNKNOWN
