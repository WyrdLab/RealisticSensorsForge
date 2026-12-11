"""Pins for the shared instance primitive (``common.instances``).

Why this file exists (ADR 0002). Before the extraction, the box math
lived twice — once in the seg lane, once in fusion — and
``test_bbox_parity_with_seg_lane`` cross-checked them. Unifying the two collapsed
that guard: both callers now invoke the same function, so a bug in it moves them
together and the parity assertion still passes. Deduplication *cannot* preserve an
independent cross-check; what it owes instead is a **direct** pin on the shared
code, which is what this file is.

The seg lane cannot supply that pin: it never persists ``bbox``, computing it only
to draw and to print (``segmentation/console.py:27``), so no seg golden contains a
box value. That blind spot predates the extraction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rsforge.common.instances import (
    all_instance_extents, decode_instance, instance_extent, instance_records,
    load_instance_raster,
)

FIXTURE_SEG = (Path(__file__).parent / "fixtures" / "captures" / "SimpleScene" /
               "SensorSystem" / "BP_TestSensor" / "SemanticSegmentationSensor")


def _raster(pairs, shape=(8, 10)):
    """Build a BGR instance raster: pairs is [(class_id, instance_id, (r0,r1,c0,c1))]."""
    img = np.zeros((*shape, 3), dtype=np.uint8)
    for cid, iid, (r0, r1, c0, c1) in pairs:
        img[r0:r1 + 1, c0:c1 + 1, 2] = cid            # R = class
        img[r0:r1 + 1, c0:c1 + 1, 1] = iid >> 8       # G = instance high
        img[r0:r1 + 1, c0:c1 + 1, 0] = iid & 0xFF     # B = instance low
    return img


def test_decode_instance_reassembles_split_id():
    """instance_id = G*256 + B — an id above 255 must survive the split."""
    cls, inst = decode_instance(_raster([(14, 300, (2, 4, 3, 6))]))
    assert inst.max() == 300 and cls.max() == 14
    assert inst[3, 4] == 300


def test_instance_extent_is_inclusive():
    mask = np.zeros((8, 10), dtype=bool)
    mask[2:5, 3:7] = True                              # rows 2..4, cols 3..6
    assert instance_extent(mask) == (3, 2, 6, 4)       # (cmin, rmin, cmax, rmax)


def test_instance_extent_raises_on_empty_mask():
    with pytest.raises(IndexError):
        instance_extent(np.zeros((4, 4), dtype=bool))


def _per_id_extents(instance_ids):
    """The per-id loop ``all_instance_extents`` replaces: two full passes per id."""
    out = {}
    for iid in np.unique(instance_ids):
        mask = instance_ids == iid
        out[int(iid)] = (instance_extent(mask), int(mask.sum()))
    return out


@pytest.mark.parametrize("seed", range(6))
def test_all_instance_extents_equals_instance_extent_per_id(seed):
    """Every one-pass extent is what instance_extent gives for that id: same four
    numbers, same order, inclusive. Scattered ids (holes, single pixels, ids that
    wrap the frame) and blocks, id 0 and an id above 255 among them."""
    rng = np.random.default_rng(seed)
    h, w = int(rng.integers(1, 40)), int(rng.integers(1, 50))
    pool = np.array([0, 1, 2, 7, 255, 256, 300, 65535], dtype=np.uint16)
    ids = rng.choice(pool, size=(h, w)).astype(np.uint16)
    if seed % 2:                                        # blocky, as a real frame is
        ids[: h // 2, : w // 3] = 42
    got_ids, extents, pixels = all_instance_extents(ids)
    want = _per_id_extents(ids)
    assert got_ids.tolist() == sorted(want)
    for iid, ext, px in zip(got_ids.tolist(), extents.tolist(), pixels.tolist()):
        assert (tuple(ext), px) == want[iid], iid


def test_all_instance_extents_on_committed_raster():
    """The same pin as EXPECTED_FRAME_10, through the one-pass path."""
    _cls, inst = load_instance_raster(FIXTURE_SEG / "raw_instance" / "000010.png")
    ids, extents, pixels = all_instance_extents(inst)
    got = {iid: (ext, px) for iid, ext, px in
           zip(ids.tolist(), extents.tolist(), pixels.tolist())}
    for rec in EXPECTED_FRAME_10:
        assert got[rec["instance_id"]] == (rec["bbox"], rec["pixels"])


def test_all_instance_extents_empty_raster():
    ids, extents, pixels = all_instance_extents(np.zeros((0, 5), dtype=np.uint16))
    assert ids.size == 0 and extents.shape == (0, 4) and pixels.size == 0


def test_instance_records_excludes_background_by_default():
    img = _raster([(14, 1, (1, 2, 1, 3))])             # rest of the frame is id 0
    recs = instance_records(*decode_instance(img))
    assert [r["instance_id"] for r in recs] == [1]
    with_bg = instance_records(*decode_instance(img), include_background=True)
    assert [r["instance_id"] for r in with_bg] == [0, 1]


def test_instance_records_pixels_and_fill():
    img = _raster([(14, 1, (1, 2, 1, 3))])             # 2 rows x 3 cols = 6 px, box is exact
    rec = instance_records(*decode_instance(img))[0]
    assert rec["bbox"] == [1, 1, 3, 2] and rec["pixels"] == 6 and rec["bbox_fill"] == 1.0


def test_instance_records_class_id_is_the_median():
    """One stray edge pixel of another class must not change the reported class."""
    img = _raster([(14, 1, (1, 3, 1, 4))])
    img[1, 1, 2] = 99                                   # stencil-edge bleed
    assert instance_records(*decode_instance(img))[0]["class_id"] == 14


# ── real-data pin: the values the shared math produces on a committed raster ──
# This is the guard the parity test can no longer be. Perturb instance_extent and
# it turns RED here, independently of the fusion pipeline's goldens.
EXPECTED_FRAME_10 = [
    {"instance_id": 3, "class_id": 14, "bbox": [0, 109, 61, 173], "pixels": 3077, "bbox_fill": 0.764},
    {"instance_id": 4, "class_id": 14, "bbox": [55, 268, 172, 358], "pixels": 9931, "bbox_fill": 0.925},
    {"instance_id": 6, "class_id": 1, "bbox": [85, 200, 133, 243], "pixels": 1691, "bbox_fill": 0.784},
    {"instance_id": 7, "class_id": 1, "bbox": [203, 200, 247, 243], "pixels": 1553, "bbox_fill": 0.784},
    {"instance_id": 8, "class_id": 4, "bbox": [0, 152, 639, 371], "pixels": 126650, "bbox_fill": 0.9},
]


def test_instance_records_on_committed_raster():
    cls, inst = load_instance_raster(FIXTURE_SEG / "raw_instance" / "000010.png")
    assert instance_records(cls, inst) == EXPECTED_FRAME_10


def test_load_instance_raster_fails_loud_on_missing_file(tmp_path):
    # ABSENT, not merely unreadable: since 2026-08-25 the shared read path
    # separates the two, and a caller that must tell them apart (fusion drops
    # one and not the other) can only do it on the exception type.
    with pytest.raises(FileNotFoundError):
        load_instance_raster(tmp_path / "nope.png")
