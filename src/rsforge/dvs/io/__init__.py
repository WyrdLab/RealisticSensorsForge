"""Data I/O for DVS events."""

from rsforge.dvs.io.formats import FileFormat, detect_format
from rsforge.dvs.io.csv_loader import load_csv
from rsforge.dvs.io.binary_loader import load_binary
from rsforge.dvs.io.batch import scan_folder, load_batch, filter_frames, parse_skip_file
from rsforge.dvs.io.config_loader import (
    SensorConfig, DVSConfig, VisualizationColors,
    load_sensor_config, find_sensor_config,
)
from rsforge.dvs.io.continuous import load_continuous, load_continuous_chunked
from rsforge.dvs.core.events import EventBatch
from pathlib import Path


def load_events(path: str | Path, width: int = 0, height: int = 0) -> EventBatch:
    """Load one event file of any supported format.

    CSV and DVS2 go to their loaders directly; anything else to the codec
    :func:`~rsforge.dvs.io.codecs.detect_codec` finds (bare EVT2, Prophesee
    RAW). A DVS2 file takes its size from its header and ignores
    ``width``/``height``.

    Parameters
    ----------
    path : str | Path
        The event file.
    width : int
        Sensor width; 0 detects it where the format allows. Default 0.
    height : int
        Sensor height, likewise. Default 0.

    Returns
    -------
    EventBatch
        The file's events.

    Raises
    ------
    ValueError
        If no loader or codec recognises the file (and from the loaders).
    """
    path = Path(path)
    fmt = detect_format(path)

    # Fast path for original formats
    if fmt == FileFormat.CSV:
        return load_csv(path, width, height)
    elif fmt == FileFormat.BINARY:
        return load_binary(path)

    # Try codec registry for new formats
    from rsforge.dvs.io.codecs import detect_codec
    codec = detect_codec(path)
    if codec is not None:
        return codec.load_file(path, width, height)

    raise ValueError(f"Unknown file format: {path}")


__all__ = [
    "FileFormat",
    "detect_format",
    "load_events",
    "load_csv",
    "load_binary",
    "scan_folder",
    "load_batch",
    "filter_frames",
    "parse_skip_file",
    "load_continuous",
    "load_continuous_chunked",
    "SensorConfig",
    "DVSConfig",
    "VisualizationColors",
    "load_sensor_config",
    "find_sensor_config",
]
