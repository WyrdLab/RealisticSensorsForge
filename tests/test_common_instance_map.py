"""Pins for the shared ``instance_map.json`` reader (``common.instance_map``).

Why this file exists (ADR 0002's rule, applied again). The reader replaced TWO
copies — ``segmentation.core.data.load_instance_map`` and
``fusion.annotate.load_instance_map``. Unifying them means neither can act as a
cross-check on the other any more, so the extraction owes a **direct** pin on the
extracted code. That is this file.

The lane goldens cannot supply it. They pin file TREES, not the map's semantics,
and the three ``SimpleScene*`` fixtures are 1:1 actor↔component, so nothing in
them can distinguish "read the actor's box" from "read the component's box". The
multi-component pins below run against ``SeriesMultiComponent``, cut from the
owner's 2026-08-05 ``series0`` re-capture, where those two boxes genuinely differ.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rsforge.common.instance_map import (
    SCHEMA_VERSION, InstanceMap, load_instance_map, read_instance_map,
)
from rsforge.common.instances import decode_instance

CAPTURES = Path(__file__).parent / "fixtures" / "captures"
MULTI = (CAPTURES / "SeriesMultiComponent" / "SensorSystem" / "BP_EventSensor"
         / "SemanticSegmentationSensor")
SIMPLE = (CAPTURES / "SimpleSceneOBB" / "SensorSystem" / "BP_TestSensor"
          / "SemanticSegmentationSensor")

FORKLIFT = "Vehicle_run1"   # renamed upstream: RS_Name: now wins in BOTH files


def _palette() -> dict:
    """class_id -> class_name from the capture's OWN sensor_config.

    Never hardcode class IDs. The palette was RENUMBERED between the two
    2026-08-05 captures (the forklift's forks moved 18 -> 8), so an ID pinned
    from any document or earlier capture is a trap. Read it from the file.
    """
    import json
    cfg = json.loads((MULTI / "sensor_config.json").read_text())
    return {c["class_id"]: c["class_name"]
            for c in cfg["semantic_config"]["class_list"]}


# ── schema gate: the two opposite responses ─────────────────────────────────

def test_absent_map_is_empty_not_an_error(tmp_path):
    """No map at all is a legitimate capture — the seg lane degrades to raster
    labels. This is the case that must NOT raise."""
    m = read_instance_map(tmp_path)
    assert m.schema_version is None
    assert not m and len(m) == 0
    assert load_instance_map(tmp_path) == {}


def _schema1(tmp_path) -> Path:
    """A minimal pre-b4ac2a9 map: unversioned, actor_name inside instances[]."""
    (tmp_path / "instance_map.json").write_text(json.dumps({
        "instance_count": 1, "instance_method": "dual_pass",
        "encoding": {"R": "class_id", "G": "instance_id_high",
                     "B": "instance_id_low"},
        "instances": [{"instance_id": 1, "class_id": 14, "class_name": "Car",
                       "actor_name": "CubeA2", "registered_frame": 0,
                       "initial_transform": {"location": [0, 0, 0],
                                             "rotation": [0, 0, 0]},
                       "bounding_box_extent": [50, 50, 50]}],
    }))
    return tmp_path


def test_schema1_capture_is_rejected_loudly(tmp_path):
    """A PRESENT-but-schema-1 map raises. Every such capture carries silently
    wrong class data (the Cylinder_30B erasure), which no consumer can repair —
    so this reader refuses rather than analysing corrupt input.

    This is the guard shown failing on its real target: the payload is the shape
    the three SimpleScene fixtures carried before conversion.
    """
    with pytest.raises(ValueError) as ei:
        read_instance_map(_schema1(tmp_path))
    msg = str(ei.value)
    assert "schema" in msg and "b4ac2a9" in msg, msg
    assert "instance_map.json" in msg, "the message must name the offending file"


def test_rejection_also_fires_through_the_lane_entry_points(tmp_path):
    """The gate must not be bypassable by using the compat wrapper."""
    with pytest.raises(ValueError):
        load_instance_map(_schema1(tmp_path))


def test_future_schema_is_rejected_too(tmp_path):
    """An UNKNOWN-forward schema is as unreadable as an old one; the check is
    equality, not a minimum, so a schema 3 cannot be silently misread as 2."""
    (tmp_path / "instance_map.json").write_text(json.dumps(
        {"schema_version": SCHEMA_VERSION + 1, "actors": [], "instances": []}))
    with pytest.raises(ValueError):
        read_instance_map(tmp_path)


# ── schema-2 shape ──────────────────────────────────────────────────────────

def test_multi_component_actor_yields_one_instance_per_component():
    """The whole point of schema 2: the forklift is THREE instances sharing one
    actor, not one. Under schema 1 these 13k pixels were a single 'Pallet'."""
    m = read_instance_map(MULTI)
    assert m.schema_version == SCHEMA_VERSION
    assert m.per_component and m.instance_unit == "component"

    fork = next(a for a in m.actors.values() if a["actor_name"] == FORKLIFT)
    parts = m.instances_of(fork["actor_id"])
    assert len(parts) == 3
    assert {p["component_name"] for p in parts} == {
        "SkeletalMesh", "SM_Fork", "PalletMesh"}
    # classes DERIVED from the capture's palette, never hardcoded
    palette = _palette()
    assert {p["class_name"] for p in parts} == {
        "ForkLift", "ForkLiftForks", "Pallet"}
    for p_ in parts:
        assert palette[p_["class_id"]] == p_["class_name"], p_["component_name"]
    assert len({p["instance_id"] for p in parts}) == 3, "component ids must differ"
    assert {p["actor_id"] for p in parts} == {fork["actor_id"]}


def test_actor_name_is_denormalised_onto_every_component():
    """schema 2 moved actor_name into actors[]; the reader joins it back so the
    ~12 label call sites keep reading one key."""
    m = read_instance_map(MULTI)
    for iid, e in m.instances.items():
        assert e["actor_name"], iid
        assert e["actor_name"] == m.actors[e["actor_id"]]["actor_name"]
    assert all(e["actor_name"] == FORKLIFT
               for e in m.instances.values()
               if e["actor_id"] == next(a["actor_id"] for a in m.actors.values()
                                        if a["actor_name"] == FORKLIFT))


def test_component_and_actor_local_boxes_do_not_clobber():
    """Both blocks carry a `bounding_box_local` under the SAME key and they are
    DIFFERENT boxes. Nesting the actor keeps them apart; a flat merge would make
    a part's extent silently stand in for its actor's.

    This is the assertion the 1:1 SimpleScene fixtures are structurally unable
    to make — there the two boxes coincide.
    """
    m = read_instance_map(MULTI)
    fork_id = next(a["actor_id"] for a in m.actors.values()
                   if a["actor_name"] == FORKLIFT)
    differing = 0
    for p in m.instances_of(fork_id):
        own = p["bounding_box_local"]
        actor = p["actor"]["bounding_box_local"]
        assert m.actor_of(p["instance_id"]) is p["actor"]
        if own != actor:
            differing += 1
    assert differing, "fixture no longer exercises the clobber case"


def test_actor_back_reference_round_trips():
    """`instance_ids` (undocumented upstream, present in the capture) must agree
    with the actor_id links, or the O(1) join it enables is a trap."""
    m = read_instance_map(MULTI)
    for aid, a in m.actors.items():
        assert sorted(a["instance_ids"]) == sorted(
            e["instance_id"] for e in m.instances.values() if e["actor_id"] == aid)


# ── the invariant that would have caught the original defect ────────────────

def test_every_raster_id_resolves_in_the_map():
    """Spec verification 2. Frame 1's warmup garbage (ids 5654-9509, absent from
    the map) fails this; the plugin now drops that frame entirely."""
    m = read_instance_map(MULTI)
    seen = 0
    for p in sorted((MULTI / "raw_instance").glob("*.png")):
        import cv2
        _cls, iid = decode_instance(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
        for i in np.unique(iid):
            if int(i) == 0:
                continue
            assert int(i) in m.instances, f"{p.name}: id {i} absent from map"
            seen += 1
    assert seen, "no instance ids found — fixture is not exercising this"


def test_class_raster_agrees_with_instance_raster_where_labelled():
    """Spec verification 1, scoped to LABELLED pixels.

    The spec states the two rasters agree pixel-for-pixel. Measured on the real
    capture they disagree on ~0.013% of pixels — every one of them a
    class-11 (Tree) pixel that the class pass drew and the instance pass left as
    background. Class 11 is exclusively SM_TreeWind*, wind-animated foliage whose
    thin silhouette resolves differently between the two passes. So the honest
    invariant is over pixels the instance pass CLAIMS: where an instance exists,
    its class must match the class raster. Written as a strict pixel-for-pixel
    assert this fires on every capture containing vegetation.
    """
    import cv2
    for p in sorted((MULTI / "raw_instance").glob("*.png")):
        cls_img = cv2.imread(str(MULTI / "raw" / p.name), cv2.IMREAD_UNCHANGED)
        cls = cls_img[:, :, 0] if cls_img.ndim == 3 else cls_img
        r, iid = decode_instance(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
        labelled = iid != 0
        assert np.array_equal(cls[labelled], r[labelled]), p.name


def test_instance_class_agrees_with_the_map():
    """The cross-check `instance_records`' median exists to provide. On a correct
    capture it holds for every instance; under the schema-1 defect it was false
    for every multi-class actor."""
    import cv2
    m = read_instance_map(MULTI)
    for p in sorted((MULTI / "raw_instance").glob("*.png")):
        r, iid = decode_instance(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
        for i in np.unique(iid):
            if int(i) == 0:
                continue
            assert int(np.median(r[iid == i])) == m.instances[int(i)]["class_id"]


# ── the converted 1:1 fixtures stay readable ───────────────────────────────

def test_converted_simple_fixture_is_one_component_per_actor():
    """SimpleScene* were converted to schema 2 in place. Each actor has exactly
    one mesh, so the bijection must hold — that is why every fusion golden
    stayed green across the conversion."""
    m = read_instance_map(SIMPLE)
    assert len(m.actors) == len(m.instances) == 8
    for a in m.actors.values():
        assert len(a["instance_ids"]) == 1
    assert {e["actor_id"] for e in m.instances.values()} == set(m.actors)


def test_empty_instance_map_is_falsey():
    assert not InstanceMap()
    assert len(InstanceMap()) == 0


# ── the median-vs-declared cross-check (owner decision, 2026-08-05) ─────────

def test_declared_class_agreement_emits_nothing_on_a_correct_capture():
    """Shape-preserving on correct data: no `class_id_declared` key anywhere, so
    a capture that agrees produces byte-identical records to before the guard."""
    import cv2
    from rsforge.common.instances import instance_records

    m = read_instance_map(MULTI)
    declared = {i: e["class_id"] for i, e in m.instances.items()}
    for p in sorted((MULTI / "raw_instance").glob("*.png")):
        cls, iid = decode_instance(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
        recs = instance_records(cls, iid, declared_classes=declared)
        assert recs, p.name
        assert not [r for r in recs if "class_id_declared" in r], p.name


def test_declared_class_disagreement_is_reported():
    """The guard shown FAILING on its target: this is the pre-b4ac2a9 defect in
    miniature — the map declares class 6 for pixels the raster paints class 1,
    which is precisely the Cylinder_30B erasure. The silent median would have
    reported class 1 and said nothing about the contradiction."""
    from rsforge.common.instances import instance_records

    cls = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    ids = np.array([[41, 41], [0, 0]], dtype=np.uint16)

    agree = instance_records(cls, ids, declared_classes={41: 1})
    assert "class_id_declared" not in agree[0]

    disagree = instance_records(cls, ids, declared_classes={41: 6})
    assert disagree[0]["class_id"] == 1, "median stays the pixel-derived value"
    assert disagree[0]["class_id_declared"] == 6


def test_declared_classes_absent_keeps_the_original_shape():
    """Default call path is untouched — this is why every existing pin stayed green."""
    from rsforge.common.instances import instance_records

    cls = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    ids = np.array([[41, 41], [0, 0]], dtype=np.uint16)
    rec = instance_records(cls, ids)[0]
    assert set(rec) == {"instance_id", "class_id", "bbox", "pixels", "bbox_fill"}


# ── actor grouping (the per-component -> per-actor view) ────────────────────

def test_actor_grouping_collapses_components_but_not_actors():
    """The actor overlay reassembles what schema 2 split.

    Expectations are derived from the frame, never hardcoded: a component is in
    the raster only when it is actually VISIBLE. The forklift declares three
    parts but its ``PalletMesh`` renders in 0 of series0's 447 frames, so a
    literal "three parts" assertion would pin an occlusion accident rather than
    the grouping rule.
    """
    import cv2
    from rsforge.segmentation.renderers.frames import group_ids_by_actor

    m = read_instance_map(MULTI)
    fork_id = next(a["actor_id"] for a in m.actors.values()
                   if a["actor_name"] == FORKLIFT)

    p = MULTI / "raw_instance" / "000359.png"
    _cls, iid = decode_instance(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
    visible = {int(i) for i in np.unique(iid) if int(i)}
    groups = group_ids_by_actor(iid, m.instances)

    assert len(groups) < len(visible), "grouping collapsed nothing"
    assert sum(len(v) for v in groups.values()) == len(visible), "an id was lost"

    # every visible part of the forklift, and nothing else, in one group
    expected = sorted(set(m.actors[fork_id]["instance_ids"]) & visible)
    assert len(expected) > 1, "fixture frame no longer shows a multi-part actor"
    assert groups[("actor", fork_id)] == expected

    # and the collapse is exactly the number of surplus parts across all actors
    surplus = sum(len(v) - 1 for v in groups.values())
    assert len(groups) == len(visible) - surplus


def test_unmapped_instance_becomes_its_own_group():
    """An id absent from the map must still be drawn, and must NOT be merged
    into another actor — silently dropping it would hide exactly the frame-1
    warmup garbage this project already met once."""
    from rsforge.segmentation.renderers.frames import group_ids_by_actor

    ids = np.array([[7, 7], [9, 0]], dtype=np.uint16)
    groups = group_ids_by_actor(ids, {7: {"actor_id": 3}})
    assert groups == {("actor", 3): [7], ("iid", 9): [9]}


def test_instance_label_qualifies_only_multi_component_actors():
    """Single-mesh actors keep their exact previous label — that is what makes
    the per-component switch behaviour-preserving on 1:1 captures."""
    from rsforge.segmentation.renderers.frames import instance_label

    solo = {"actor_name": "SM_TreeWind", "component_name": "StaticMeshComponent0",
            "actor": {"instance_ids": [12]}}
    part = {"actor_name": FORKLIFT, "component_name": "SM_Fork",
            "actor": {"instance_ids": [1425, 1426, 1427]}}
    assert instance_label(solo, 12) == "SM_TreeWind"
    assert instance_label(part, 1426) == f"{FORKLIFT}/SM_Fork"
    assert instance_label({}, 5) == "inst_5"
