"""Pins for the cube lane's PUBLIC surface (ADR 0003 d.2/d.7).

The tile tables are FROZEN contract: consumers (fusion cross/strip annotation)
translate boxes by these origins. Lane goldens pin lane outputs, not these
numbers — so the literals below are the guard, and changing api.py without
tripping them is impossible. The literals were transcribed from the pre-api
hard-coded slices in core.py:327-355 (the independent anchor).
"""
from __future__ import annotations

import numpy as np
import pytest

from rsforge.scenecapturecube import api
from rsforge.scenecapturecube.core import render_face_strip, render_horizontal_cross

CROSS_512 = {"PosZ": (512, 0), "NegY": (0, 512), "PosX": (512, 512),
             "PosY": (1024, 512), "NegX": (1536, 512), "NegZ": (512, 1024)}
STRIP_512 = {"PosX": (0, 0), "NegX": (512, 0), "PosY": (1024, 0),
             "NegY": (1536, 0), "PosZ": (2048, 0), "NegZ": (2560, 0)}


def test_cross_origins_frozen():
    for face, xy in CROSS_512.items():
        assert api.tile_origin(face, 512, "cross") == xy, face
    assert api.canvas_size(512, "cross") == (2048, 1536)


def test_strip_origins_frozen():
    for face, xy in STRIP_512.items():
        assert api.tile_origin(face, 512, "strip") == xy, face
    assert api.canvas_size(512, "strip") == (3072, 512)


def test_origins_scale_linearly():
    assert api.tile_origin("NegX", 2, "cross") == (6, 2)
    assert api.canvas_size(2, "strip") == (12, 2)


def test_unknown_face_or_layout_raises():
    with pytest.raises(ValueError, match="layout"):
        api.tile_origin("PosX", 512, "diagonal")
    with pytest.raises(ValueError, match="face"):
        api.tile_origin("PosW", 512, "cross")


def test_renderers_consume_the_api():
    """Bind the lane's own renderers to the api tables: each face's pixels land
    at api.tile_origin, empty tiles stay zero. (Six distinct solid colours.)"""
    s = 4
    faces = {name: np.full((s, s, 3), i + 1, np.uint8)
             for i, name in enumerate(api.FACE_NAMES)}
    for layout, render in (("cross", render_horizontal_cross),
                           ("strip", render_face_strip)):
        canvas = render(faces)
        w, h = api.canvas_size(s, layout)
        assert canvas.shape == (h, w, 3), layout
        for i, name in enumerate(api.FACE_NAMES):
            x0, y0 = api.tile_origin(name, s, layout)
            assert (canvas[y0:y0 + s, x0:x0 + s] == i + 1).all(), (layout, name)
    assert (render_horizontal_cross(faces)[0:s, 0:s] == 0).all()  # empty corner
