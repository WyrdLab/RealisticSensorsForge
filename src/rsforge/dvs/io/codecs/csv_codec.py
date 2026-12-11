"""CSV codec — wraps existing csv_loader."""

from pathlib import Path

from rsforge.dvs.io.codecs.base import BaseCodec, CodecInfo
from rsforge.dvs.core.events import EventBatch


class CSVCodec(BaseCodec):
    """Codec for CSV event files (x,y,t,p columns)."""

    @property
    def codec_info(self) -> CodecInfo:
        """``csv``: claims ``.csv``, encodes, does not stream."""
        return CodecInfo(
            name="csv",
            extensions=['.csv'],
            can_encode=True,
            can_stream=False,
        )

    def load_file(self, path: Path, width: int = 0, height: int = 0) -> EventBatch:
        """Load a CSV event file with :func:`~rsforge.dvs.io.csv_loader.load_csv`.

        Parameters
        ----------
        path : Path
            The CSV file.
        width : int
            Sensor width; 0 detects it. Default 0.
        height : int
            Sensor height; 0 detects it. Default 0.

        Returns
        -------
        EventBatch
            The file's events.
        """
        from rsforge.dvs.io.csv_loader import load_csv
        return load_csv(path, width, height)

    def encode_batch(self, batch: EventBatch) -> bytes:
        """Encode as CSV: an ``x,y,t,p`` header, one line per event, no final newline.

        Parameters
        ----------
        batch : EventBatch
            The events.

        Returns
        -------
        bytes
            The UTF-8 CSV text.
        """
        lines = ["x,y,t,p"]
        for i in range(batch.num_events):
            lines.append(f"{batch.x[i]},{batch.y[i]},{batch.t[i]},{batch.p[i]}")
        return "\n".join(lines).encode('utf-8')
