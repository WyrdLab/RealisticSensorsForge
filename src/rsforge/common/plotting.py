"""Plot styling shared by the lanes' matplotlib renderers (no matplotlib import)."""
import numpy as np
from numpy.typing import ArrayLike


def gap_style(y: ArrayLike) -> dict:
    """Line-style keywords that keep a gapped series' points visible.

    A NaN in a series is a gap (an empty or dropped frame), and a line joins
    neighbours only, so a finite point with a gap on each side draws nothing.
    A series with any gap therefore gets a small marker on every point; one
    without a gap gets nothing, so its plot is byte-identical to before.

    Parameters
    ----------
    y : ArrayLike
        The series' values, NaN where a frame has none.

    Returns
    -------
    dict
        ``{"marker": "o", "markersize": 3}`` when ``y`` holds a NaN, else
        empty; pass it to ``ax.plot`` as keywords.
    """
    if np.isnan(np.asarray(y, dtype=float)).any():
        return {"marker": "o", "markersize": 3}
    return {}
