"""fuse-annotate's rows and the TrackedActors ``removed`` key (capture-input §6a).

A removed actor or part gets NO box: its lookup gives no record, and a part
without a record would otherwise fall back to the ``instance_map`` reference
pose, putting a part that is gone back into the picture. A part that was never
written keeps that reference pose, as before.
"""
from __future__ import annotations

import pytest

from rsforge.fusion import actors
from rsforge.fusion.annotate_rows import (
    _component_geometry, _metadata_rows, _raster_row)

from tests.test_fusion_actors_removed import _frame, _rec, _stream


# ── fuse-annotate's rows: a removed part gets no box ───────────────────────

def _cam():
    """A camera at the origin looking down +X, the parts placed in front of it."""
    import numpy as np
    return ({"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 240.0,
             "width": 640, "height": 480}, np.eye(4))


_REF = {"location": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1]}


def _imap():
    """Two parts of one actor; both have a reference pose in the map."""
    actor = {"actor_name": "Fork",
             "initial_transform": {"location": [1000, 0, 0], "rotation": [0, 0, 0],
                                   "scale": [1, 1, 1]},
             "bounding_box_local": {"center": [0, 0, 0], "extent": [20, 20, 20]}}
    return {iid: {"instance_id": iid, "actor_name": "Fork", "actor": actor,
                  "component_name": f"Part{iid}", "class_id": 1, "class_name": "Fork",
                  "bounding_box_local": {"center": [0, 0, 0], "extent": [10, 10, 10]},
                  "relative_transform": _REF}
            for iid in (41, 42)}


def _fork_stream():
    """Fork streams with part 41 only; 41 is removed at frame 2; 42 is never written."""
    return _stream(
        (0, _frame(0, {"Fork": {**_rec([1000, 0, 0]), "components": [
            {"instance_id": 41, "relative_transform": {
                "location": [0, 0, 5], "rotation_pyr": [0, 0, 0], "scale": [1, 1, 1]}}]}})),
        (2, _frame(2, removed_parts=[{"actor": "Fork", "instance_id": 41}])))


def test_metadata_rows_give_a_removed_part_no_box_and_a_never_written_one_its_reference():
    cam, m_cam = _cam()
    imap, tr = _imap(), _fork_stream()

    rows, behind, offscreen, absent = _metadata_rows(imap, tr, 1, cam, m_cam,
                                                     lambda r: True)
    assert (behind, offscreen, absent) == (0, 0, 0)
    assert sorted(r["instance_id"] for r in rows) == [41, 42]

    rows, behind, offscreen, absent = _metadata_rows(imap, tr, 2, cam, m_cam,
                                                     lambda r: True)
    assert [r["instance_id"] for r in rows] == [42], "a removed part must get no box"
    assert absent == 1, "it is counted with the actors outside their lifetime"
    # 42 was never written: it stays at the map's reference pose, as before
    assert _component_geometry(imap[42], tr, 2)[1] == _REF


def test_metadata_rows_give_a_removed_actors_parts_no_box():
    cam, m_cam = _cam()
    tr = _stream((0, _frame(0, {"Fork": _rec([1000, 0, 0])})),
                 (2, _frame(2, removed_actors=["Fork"])))
    rows, _b, _o, absent = _metadata_rows(_imap(), tr, 2, cam, m_cam, lambda r: True)
    assert rows == [] and absent == 2


def test_a_raster_row_of_a_removed_part_keeps_its_pixels_and_gets_no_box():
    cam, m_cam = _cam()
    imap, tr = _imap(), _fork_stream()

    def raster_box(iid):
        return {"instance_id": iid, "actor_name": "Fork", "component_name": f"Part{iid}",
                "class_id": 1, "class_name": "Fork", "bbox_2d": [1, 2, 3, 4],
                "pixels": 4, "bbox_fill": 1.0}

    gone = _raster_row(raster_box(41), cam, imap, tr, 2, m_cam)
    assert gone["bbox_2d"] == [1, 2, 3, 4] and gone["pixels"] == 4
    assert gone["box_3d"] is None and gone["box_3d_source"] is None
    assert gone["corners_2d"] is None and gone["distance_cm"] is None

    here = _raster_row(raster_box(41), cam, imap, tr, 1, m_cam)
    assert here["box_3d_source"] == "metadata" and here["box_3d"] is not None
    never = _raster_row(raster_box(42), cam, imap, tr, 2, m_cam)
    assert never["box_3d_source"] == "metadata" and never["box_3d"] is not None


def test_resolve_box_names_a_removed_actor():
    tr = _stream((0, _frame(0, {"Car": _rec([1, 0, 0])})),
                 (2, _frame(2, removed_actors=["Car"])))
    entry = {"initial_transform": _REF, "bounding_box_local": {"center": [0, 0, 0],
                                                                "extent": [1, 1, 1]}}
    with pytest.raises(ValueError, match="removed"):
        actors.resolve_box(tr, entry, "Car", 2)


def test_a_never_written_part_listed_removed_gets_no_box_not_its_reference():
    """The static part: 42 is never in a record (its reference pose stands),
    then removed at 3. From 3 it is culled, not drawn at its reference pose."""
    cam, m_cam = _cam()
    tr = _stream((0, _frame(0, {"Fork": _rec([1000, 0, 0])})),
                 (3, _frame(3, removed_parts=[{"actor": "Fork", "instance_id": 42}])))
    rows, _b, _o, absent = _metadata_rows(_imap(), tr, 2, cam, m_cam, lambda r: True)
    assert sorted(r["instance_id"] for r in rows) == [41, 42] and absent == 0
    rows, _b, _o, absent = _metadata_rows(_imap(), tr, 3, cam, m_cam, lambda r: True)
    assert [r["instance_id"] for r in rows] == [41] and absent == 1


def test_a_raster_row_of_a_removed_actor_keeps_its_pixels_and_gets_no_box():
    cam, m_cam = _cam()
    tr = _stream((0, _frame(0, {"Fork": _rec([1000, 0, 0])})),
                 (2, _frame(2, removed_actors=["Fork"])))
    box = {"instance_id": 42, "actor_name": "Fork", "component_name": "Part42",
           "class_id": 1, "class_name": "Fork", "bbox_2d": [1, 2, 3, 4],
           "pixels": 4, "bbox_fill": 1.0}
    row = _raster_row(dict(box), cam, _imap(), tr, 2, m_cam)
    assert row["bbox_2d"] == [1, 2, 3, 4] and row["pixels"] == 4
    for k in ("box_3d", "box_3d_source", "corners_2d", "bbox_2d_unclipped",
              "truncated", "in_frame_fraction", "distance_cm"):
        assert row[k] is None, k
    before = _raster_row(dict(box), cam, _imap(), tr, 1, m_cam)
    assert before["box_3d"] is not None
