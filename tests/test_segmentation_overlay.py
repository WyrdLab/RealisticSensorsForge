"""Pins for the instance and actor overlays' one-pass pieces.

The overlays used to compare the whole frame with each id in view (twice), and
add one patch and one label per object, so their cost grew with the objects in
view. These tests pin each replacement against what it replaced.
"""
from __future__ import annotations

import numpy as np
import pytest

from rsforge.segmentation.renderers import frames as frames_mod
from rsforge.segmentation.renderers.frames import (
    MAX_LABELS, NO_COLOUR, box_collection, labelled_objects, paint_ids,
)


def _loop_paint(instance_ids, instance_colors):
    """The per-id loop paint_ids replaces (render_frame_instance_overlay, dba196c)."""
    h, w = instance_ids.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for iid in [int(x) for x in np.unique(instance_ids) if int(x) > 0]:
        rgb[instance_ids == iid] = instance_colors.get(iid, (128, 128, 128))
    return rgb


@pytest.mark.parametrize("seed", range(5))
def test_paint_ids_equals_the_per_id_loop(seed):
    """Ids with and without a colour, id 0, an id above 255 and 65535: the same
    image, the grey for an id with no colour included."""
    rng = np.random.default_rng(seed)
    pool = np.array([0, 1, 3, 9, 255, 256, 4000, 65535], dtype=np.uint16)
    ids = rng.choice(pool, size=(int(rng.integers(1, 30)), int(rng.integers(1, 30))))
    ids = ids.astype(np.uint16)
    # a palette that lists some ids, misses others, and lists ids not in view
    colours = {int(i): tuple(int(v) for v in rng.integers(0, 256, 3))
               for i in pool[rng.random(pool.size) < 0.5]}
    colours[12345] = (1, 2, 3)
    present = [int(i) for i in np.unique(ids) if int(i) > 0]
    got = paint_ids(ids, {iid: colours.get(iid, NO_COLOUR) for iid in present})
    want = _loop_paint(ids, colours)
    assert got.dtype == np.uint8 and got.shape == want.shape
    assert np.array_equal(got, want)


def test_paint_ids_leaves_unlisted_ids_black():
    ids = np.array([[0, 5], [7, 5]], dtype=np.uint16)
    got = paint_ids(ids, {5: (10, 20, 30)})
    assert got[0, 1].tolist() == [10, 20, 30] and got[1, 1].tolist() == [10, 20, 30]
    assert got[0, 0].tolist() == [0, 0, 0] and got[1, 0].tolist() == [0, 0, 0]


def test_box_collection_geometry():
    """One artist; box k is the rectangle (cmin, rmin)-(cmax, rmax) the old
    per-object Rectangle drew, edge width 1, no fill, in its own colour."""
    pytest.importorskip("matplotlib")
    extents = [(3, 2, 6, 4), (0, 0, 0, 0), (10, 5, 20, 5)]   # incl. one pixel, one row
    colours = [(1.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.2, 0.4, 0.6)]
    coll = box_collection(extents, colours)
    paths = coll.get_paths()
    assert len(paths) == 3
    for path, (cmin, rmin, cmax, rmax) in zip(paths, extents):
        xs, ys = path.vertices[:, 0], path.vertices[:, 1]
        assert (xs.min(), xs.max(), ys.min(), ys.max()) == (cmin, cmax, rmin, rmax)
        corners = {(float(x), float(y)) for x, y in path.vertices}
        assert corners == {(cmin, rmin), (cmax, rmin), (cmax, rmax), (cmin, rmax)}
    assert coll.get_linewidths().tolist() == [1.0]
    assert coll.get_facecolors().shape[0] == 0 or not coll.get_facecolors()[:, 3].any()
    assert np.allclose(coll.get_edgecolors()[:, :3], colours)
    assert coll.get_joinstyle() == "miter"


# ── the label rule (owner, 2026-11-24): the 40 largest, ties to the lower id ──

def test_max_labels_is_forty():
    assert MAX_LABELS == 40


def test_labelled_objects_takes_the_largest():
    keys = list(range(1, 101))
    pixels = [k * 10 for k in keys]                   # key 100 is the largest
    chosen = labelled_objects(keys, pixels)
    assert chosen.sum() == 40
    assert [k for k, c in zip(keys, chosen) if c] == list(range(61, 101))


def test_labelled_objects_tie_goes_to_the_lower_id():
    # 50 objects of one size: the 40 lowest ids win, in any input order
    keys = list(range(500, 450, -1))
    chosen = labelled_objects(keys, [7] * 50)
    assert sorted(k for k, c in zip(keys, chosen) if c) == list(range(451, 491))
    # a tie at the cut only: 39 large, then three of equal size for the last place
    keys = list(range(1, 40)) + [300, 200, 250]
    pixels = [1000] * 39 + [5, 5, 5]
    chosen = labelled_objects(keys, pixels)
    assert [k for k, c in zip(keys, chosen) if c] == list(range(1, 40)) + [200]


def test_labelled_objects_fewer_than_the_limit_all_labelled():
    assert labelled_objects([3, 1, 2], [1, 1, 900]).tolist() == [True, True, True]
    assert labelled_objects([], []).tolist() == []


# ── the rendered overlays: every object boxed, at most 40 plain labels ──

def _write_instance_frame(sensor_dir, frame, ids):
    """Write ids (H, W) as a raw_instance PNG (R=class 1, G=id>>8, B=id&255)."""
    import cv2
    img = np.zeros((*ids.shape, 3), dtype=np.uint8)
    img[..., 2] = np.where(ids > 0, 1, 0)
    img[..., 1] = ids >> 8
    img[..., 0] = ids & 0xFF
    (sensor_dir / "raw_instance").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sensor_dir / "raw_instance" / f"{frame:06d}.png"), img)


def _crowded_ids(n):
    """n separate squares, id ``300 + k`` of side ``2 + k % 30``.

    So every size occurs ``n / 30`` times: the rank is by size, then by id.
    """
    ids = np.zeros((480, 640), dtype=np.uint16)
    for k in range(n):
        r, c = divmod(k, 15)
        side = 2 + k % 30
        ids[r * 32 + 2:r * 32 + 2 + side, c * 42 + 2:c * 42 + 2 + side] = 300 + k
    return ids


def _render(monkeypatch, tmp_path, renderer, ids, instance_map, colours=None):
    """Render one frame, keep the figure instead of the file.

    ``colours`` defaults to the lane's palette over the ids present.
    """
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from rsforge.segmentation.core.colors import ThemeConfig, generate_instance_colors

    _write_instance_frame(tmp_path, 5, ids)
    kept = {}

    def keep(path, **kw):
        fig = plt.gcf()
        ax = fig.axes[0]
        kept["texts"] = [t for t in ax.texts]
        kept["colls"] = [c for c in ax.collections if isinstance(c, PatchCollection)]
        kept["patches"] = list(ax.patches)
    monkeypatch.setattr(plt, "savefig", keep)
    present = sorted(int(i) for i in np.unique(ids) if i)
    if colours is None:
        colours = generate_instance_colors(present)
    renderer(str(tmp_path), 5, tmp_path / "out.png", instance_map,
             colours, "raw_instance", ThemeConfig())
    return kept


def _boxes(coll):
    """``[(cmin, rmin, cmax, rmax), ...]`` of a box collection, in draw order."""
    out = []
    for path in coll.get_paths():
        xs, ys = path.vertices[:, 0], path.vertices[:, 1]
        out.append((float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))
    return out


def _outline(text):
    """The (linewidth, foreground) of a label's stroke outline, or None."""
    from matplotlib import patheffects
    strokes = [pe for pe in text.get_path_effects() if isinstance(pe, patheffects.Stroke)]
    if len(strokes) != 1:
        return None
    gc = strokes[0]._gc          # Stroke keeps its graphics-context keywords here
    return gc.get("linewidth"), gc.get("foreground")


# A 100x200 frame: one object low enough for its label to go ABOVE its box
# (rmin 20 > 5% of 100 rows), one too near the top, whose label goes INSIDE.
_TWO = {10: (20, 29, 30, 49), 11: (2, 9, 100, 119)}       # id: (r0, r1, c0, c1)
_TWO_COLOURS = {10: (255, 0, 0), 11: (0, 64, 255)}


def _two_objects():
    ids = np.zeros((100, 200), dtype=np.uint16)
    for iid, (r0, r1, c0, c1) in _TWO.items():
        ids[r0:r1 + 1, c0:c1 + 1] = iid
    return ids


def test_instance_box_has_its_objects_extent_and_colour(monkeypatch, tmp_path):
    kept = _render(monkeypatch, tmp_path, frames_mod.render_frame_instance_overlay,
                   _two_objects(), {}, colours=_TWO_COLOURS)
    (coll,) = kept["colls"]
    assert _boxes(coll) == [(30, 20, 49, 29), (100, 2, 119, 9)]       # ascending id
    want = [tuple(v / 255.0 for v in _TWO_COLOURS[i]) for i in (10, 11)]
    assert np.allclose(coll.get_edgecolors()[:, :3], want)


def test_label_text_colour_size_placement_and_outline(monkeypatch, tmp_path):
    """Above the box at (cmin, rmin - 2), bottom-aligned; inside at (cmin + 2,
    rmin + 2), top-aligned when too near the top; in the box's colour, font
    size 5, plain (no background) and with the thin dark outline."""
    instance_map = {10: {"actor_name": "Low"}, 11: {"actor_name": "High"}}
    kept = _render(monkeypatch, tmp_path, frames_mod.render_frame_instance_overlay,
                   _two_objects(), instance_map, colours=_TWO_COLOURS)
    by_text = {t.get_text(): t for t in kept["texts"]}
    assert set(by_text) == {"Low", "High"}
    low, high = by_text["Low"], by_text["High"]
    assert low.get_position() == (30, 18) and low.get_va() == "bottom"
    assert high.get_position() == (102, 4) and high.get_va() == "top"
    for t, iid in ((low, 10), (high, 11)):
        assert t.get_ha() == "left" and t.get_fontsize() == 5
        assert np.allclose(t.get_color(), [v / 255.0 for v in _TWO_COLOURS[iid]])
        assert t.get_bbox_patch() is None
        assert _outline(t) == (frames_mod.LABEL_OUTLINE_WIDTH,
                               frames_mod.LABEL_OUTLINE_COLOUR)


def test_actor_box_is_the_union_of_all_its_members(monkeypatch, tmp_path):
    """Each of three parts sets a different side of the union: the first its
    top and left, the second its bottom, the third its right."""
    ids = np.zeros((100, 200), dtype=np.uint16)
    ids[40:50, 10:20] = 20             # rows 40-49, cols 10-19
    ids[60:70, 50:60] = 21             # rows 60-69, cols 50-59
    ids[45:51, 70:80] = 22             # rows 45-50, cols 70-79
    instance_map = {i: {"actor_id": 7, "actor_name": "Three"} for i in (20, 21, 22)}
    kept = _render(monkeypatch, tmp_path, frames_mod.render_frame_actor_overlay, ids,
                   instance_map)
    (coll,) = kept["colls"]
    assert _boxes(coll) == [(10, 40, 79, 69)]
    assert [t.get_text() for t in kept["texts"]] == ["Three (3 parts)"]
    assert _outline(kept["texts"][0]) is not None


def test_actor_tie_key_is_its_lowest_member_id(monkeypatch, tmp_path):
    """39 large one-part actors, then two actors of equal size for the last
    label. Alpha's members are ids 5 and 900, Beta's is id 50; by the lowest
    member id Alpha (5) wins. A highest-member key (900 > 50) or an actor_id
    key (Alpha's 9 > Beta's 1) would label Beta instead."""
    ids = np.zeros((480, 640), dtype=np.uint16)
    instance_map = {}
    for k in range(39):                                    # 144 px each
        r, c = divmod(k, 13)
        ids[r * 20:r * 20 + 12, c * 40:c * 40 + 12] = 100 + k
        instance_map[100 + k] = {"actor_id": 1000 + k, "actor_name": f"Big{k}"}
    ids[200:205, 0:5] = 5                                  # Alpha: 25 + 25 px
    ids[200:205, 100:105] = 900
    ids[300:305, 0:10] = 50                                # Beta: 50 px
    instance_map.update({5: {"actor_id": 9, "actor_name": "Alpha"},
                         900: {"actor_id": 9, "actor_name": "Alpha"},
                         50: {"actor_id": 1, "actor_name": "Beta"}})
    kept = _render(monkeypatch, tmp_path, frames_mod.render_frame_actor_overlay, ids,
                   instance_map)
    texts = {t.get_text() for t in kept["texts"]}
    assert len(texts) == 40
    assert "Alpha (2 parts)" in texts and "Beta" not in texts


def test_instance_overlay_boxes_every_instance_labels_the_40_largest(monkeypatch, tmp_path):
    ids = _crowded_ids(150)
    kept = _render(monkeypatch, tmp_path, frames_mod.render_frame_instance_overlay, ids, {})
    assert kept["patches"] == []                       # no per-object patch
    assert len(kept["colls"]) == 1 and len(kept["colls"][0].get_paths()) == 150
    texts = kept["texts"]
    assert len(texts) == 40
    assert all(t.get_bbox_patch() is None for t in texts)        # plain text
    # 150 squares, five of each side 2..31: the 40 largest are sides 24..31
    expected = sorted(f"inst_{300 + k}" for k in range(150) if k % 30 >= 22)
    assert len(expected) == 40
    assert sorted(t.get_text() for t in texts) == expected


def test_instance_overlay_few_objects_all_labelled(monkeypatch, tmp_path):
    ids = _crowded_ids(12)
    kept = _render(monkeypatch, tmp_path, frames_mod.render_frame_instance_overlay, ids, {})
    assert len(kept["colls"][0].get_paths()) == 12 and len(kept["texts"]) == 12


def test_actor_overlay_labels_the_40_largest_actors(monkeypatch, tmp_path):
    """Actors are ranked by all their visible parts: two parts that are each
    below the cut together outrank one-part actors larger than either."""
    ids = _crowded_ids(120)                # four of each side 2..31
    # ids 318 and 348 (side 20, 400 px each) are one actor: 800 px together
    instance_map = {318: {"actor_id": 1, "actor_name": "Pair"},
                    348: {"actor_id": 1, "actor_name": "Pair"}}
    kept = _render(monkeypatch, tmp_path, frames_mod.render_frame_actor_overlay, ids,
                   instance_map)
    assert len(kept["colls"]) == 1 and len(kept["colls"][0].get_paths()) == 119
    texts = sorted(t.get_text() for t in kept["texts"])
    assert len(texts) == 40
    assert all(t.get_bbox_patch() is None for t in kept["texts"])
    # sides 23..31 (36 actors), the pair, and three of the four side-22 actors
    # (ids 320, 350, 380, 410): the tie at the cut goes to the lower ids
    expected = sorted([f"inst_{300 + k}" for k in range(120) if k % 30 >= 21]
                      + ["Pair (2 parts)", "inst_320", "inst_350", "inst_380"])
    assert texts == expected and "inst_410" not in texts


def test_absent_frame_writes_nothing(tmp_path):
    from rsforge.segmentation.core.colors import ThemeConfig
    (tmp_path / "raw_instance").mkdir()
    for renderer in (frames_mod.render_frame_instance_overlay,
                     frames_mod.render_frame_actor_overlay):
        out = tmp_path / "out.png"
        renderer(str(tmp_path), 9, out, {}, {}, "raw_instance", ThemeConfig())
        assert not out.exists()
