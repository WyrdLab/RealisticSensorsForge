"""CSV file loader for DVS events."""

from pathlib import Path
import numpy as np

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.resolution import detect_resolution


def load_csv(path: str | Path, width: int = 0, height: int = 0) -> EventBatch:
    """Load one CSV event file.

    The first line is a header naming the columns (any case, any order);
    ``x``, ``y``, ``t`` and ``p`` must be among them, and other columns are
    read and dropped. The capture window is the events' own first and last
    timestamp, and the frame number comes from the file name
    (:func:`~rsforge.dvs.io.batch.extract_frame_number`).

    Parameters
    ----------
    path : str | Path
        The CSV file.
    width : int
        Sensor width; 0 (or a 0 height) detects both from the events with
        :func:`~rsforge.dvs.core.resolution.detect_resolution`. Default 0.
    height : int
        Sensor height, likewise. Default 0.

    Returns
    -------
    EventBatch
        The events, x/y uint16, t int64 ns, p uint8.

    Raises
    ------
    ValueError
        If the header lacks x, y, t or p (and from numpy, on a row that does
        not parse).
    """
    path = Path(path)
    
    # Read header to get column mapping
    with open(path, 'r') as f:
        header = f.readline().strip().lower()
    
    columns = [c.strip() for c in header.split(',')]
    required = {'x', 'y', 't', 'p'}
    
    if not required.issubset(set(columns)):
        missing = required - set(columns)
        raise ValueError(f"CSV missing required columns: {missing}. Header: {header}")
    
    # Build dtype with column names
    dtype_map = {
        'x': np.uint16,
        'y': np.uint16,
        't': np.int64,
        'p': np.uint8,
    }
    
    # Load data with numpy.
    #
    # loadtxt, NOT genfromtxt — and do not "optimise" it back. Advice that
    # genfromtxt is the faster of the two predates numpy 1.23, where loadtxt
    # was pure Python; 1.23 rewrote it in C. Measured here on numpy 2.4.2 over
    # the three fixture frames (best of 7 each): loadtxt is 3.2-4.4x faster
    # (e.g. 121ms -> 27ms on a 48k-event frame), bit-identical on every real
    # capture frame tested.
    #
    # It also fixes a latent crash: genfromtxt returns a 0-DIMENSIONAL array
    # for a single-data-row file, so the len(t) guard below raised
    # "TypeError: len() of unsized object" on any frame carrying exactly one
    # event — reachable on sparse DVS frames. ndmin=1 keeps the result 1-D for
    # the 0- and 1-row cases alike. Pinned by
    # test_load_csv_single_event_frame / _empty_frame in test_dvs_unit.py.
    data = np.loadtxt(
        path,
        delimiter=',',
        skiprows=1,
        dtype=[(col, dtype_map.get(col, np.float64)) for col in columns],
        ndmin=1,
    )

    x = data['x'].astype(np.uint16)
    y = data['y'].astype(np.uint16)
    t = data['t'].astype(np.int64)
    p = data['p'].astype(np.uint8)
    
    # Detect resolution if not provided
    if width <= 0 or height <= 0:
        width, height = detect_resolution(x, y)
    
    # Infer timing from events
    capture_start_ns = int(t.min()) if len(t) > 0 else 0
    capture_end_ns = int(t.max()) if len(t) > 0 else 0
    
    # Try to extract frame number from filename (e.g., "000123.csv")
    from rsforge.dvs.io.batch import extract_frame_number
    frame_number = extract_frame_number(path.name)
    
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
