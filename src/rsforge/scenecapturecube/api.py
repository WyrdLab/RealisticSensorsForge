"""Public API of the scenecapturecube lane (ADR 0003 d.2 / d.7).

The ONLY module of this lane a higher layer may import
(tests/test_architecture.py enforces the rule). It exposes the lane's FROZEN
combined-view tile layouts: cross/ and strip/ are pure tilings of the six
faces, and these tables ARE the contract — fusion translates projected boxes
by them. Changing a table is a consumer-visible break: it requires an ADR and
a deliberate re-baseline, never a casual edit. If the layout ever becomes
configurable, ADR 0003 d.3 applies instead: the layout actually used must
ride IN-BAND with each artifact, because artifacts outlive code.
"""
from __future__ import annotations

FACE_NAMES = ("PosX", "NegX", "PosY", "NegY", "PosZ", "NegZ")

# Tile positions in FACE-SIZE UNITS (col, row) + grid (cols, rows). FROZEN.
_LAYOUTS = {
    "cross": ({"PosZ": (1, 0),
               "NegY": (0, 1), "PosX": (1, 1), "PosY": (2, 1), "NegX": (3, 1),
               "NegZ": (1, 2)},
              (4, 3)),
    "strip": ({name: (i, 0) for i, name in enumerate(FACE_NAMES)},
              (6, 1)),
}
COMBINED_VIEWS = tuple(_LAYOUTS)


def _tables(layout: str):
    if layout not in _LAYOUTS:
        raise ValueError(f"unknown combined-view layout {layout!r} "
                         f"(published layouts: {sorted(_LAYOUTS)})")
    return _LAYOUTS[layout]


def tile_origin(face: str, face_size: int, layout: str) -> tuple[int, int]:
    """Return the pixel origin ``(x0, y0)`` of a face's tile in the combined image.

    Parameters
    ----------
    face : str
        One of ``FACE_NAMES``.
    face_size : int
        The square face's side, px.
    layout : str
        ``"cross"`` or ``"strip"`` (``COMBINED_VIEWS``).

    Returns
    -------
    tuple[int, int]
        The tile's top-left corner, px.

    Raises
    ------
    ValueError
        If the layout or the face is unknown.
    """
    tiles, _grid = _tables(layout)
    if face not in tiles:
        raise ValueError(f"unknown face {face!r} (faces: {sorted(tiles)})")
    col, row = tiles[face]
    return col * face_size, row * face_size


def canvas_size(face_size: int, layout: str) -> tuple[int, int]:
    """Return the ``(width, height)`` of the combined image.

    Parameters
    ----------
    face_size : int
        The square face's side, px.
    layout : str
        ``"cross"`` or ``"strip"`` (``COMBINED_VIEWS``).

    Returns
    -------
    tuple[int, int]
        Width and height, px: 4x3 faces for the cross, 6x1 for the strip.

    Raises
    ------
    ValueError
        If the layout is unknown.
    """  # noqa: DOC502 -- raised by _tables
    _tiles, (cols, rows) = _tables(layout)
    return cols * face_size, rows * face_size
