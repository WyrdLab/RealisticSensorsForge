"""Unit guards for fusion.actors — the TrackedActors join + pose routing (§5b).

The join key is capture_end_ns — the frame's render instant — matched EXACTLY
(RS ADR-0034, plan §1 3b): the same integer on every sensor and on
TrackedActors for one tick (capture_start_ns begins a window and is never a
join key). Before ADR-0034 the two exports stamped different ends of the frame and a
nearest-stamp join landed nanosecond-exact on a frame six ticks stale on the
owner capture; the old form is converted onto the same key by
common.capture_reader. These tests pin the remaining failure modes (silent
nearest fallback, ambiguity, stale-pose fallback, the auto_track fence).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsforge.fusion import actors

FIX = Path(__file__).parent / "fixtures" / "captures" / "SimpleSceneOBB"
SEG = FIX / "SensorSystem" / "BP_TestSensor" / "SemanticSegmentationSensor"

TICK = 4_166_667  # ns — 1/240 s, the real minimum TrackedActors spacing


def _tracking(n=10):
    return actors.SessionTracking(
        {i: {"capture_end_ns": i * TICK, "actors": {}} for i in range(n)})


# ── the join ─────────────────────────────────────────────────────────────────

def test_join_exact_match():
    assert _tracking().join(2 * TICK) == 2


def test_join_has_no_nearest_fallback():
    """Half a tick away -> None (frame skipped+reported), NEVER the nearest.
    A nearest join is exactly the class of bug the 2026-07-09 box-annotation v2 review recorded (it lands
    'close' on the wrong tick)."""
    assert _tracking().join(2 * TICK + TICK // 2) is None


def test_join_is_exact_to_the_nanosecond():
    """One integer, one clock: there is no tolerance window any more. A start
    one ns off is a different instant (and on an old capture, the symptom of
    rounding where the old writer truncated — see test_capture_reader)."""
    assert _tracking().join(2 * TICK + 1) is None
    assert _tracking().join(2 * TICK - 1) is None


def test_join_ambiguous_raises_and_names_every_frame():
    tr = actors.SessionTracking({0: {"capture_end_ns": 10, "actors": {}},
                                 1: {"capture_end_ns": 10, "actors": {}},
                                 2: {"capture_end_ns": 20, "actors": {}}})
    with pytest.raises(ValueError, match=r"ambiguous.*\[0, 1\]"):
        tr.join(10)
    assert tr.join(20) == 2


def test_tracked_actors_record_without_capture_time_raises(tmp_path):
    ta = tmp_path / "TrackedActors"
    ta.mkdir()
    (ta / "000001.json").write_text(json.dumps({"frame": 1, "actors": []}))
    with pytest.raises(ValueError, match="no capture time"):
        actors.load_session_tracking(tmp_path, tmp_path)


# ── discovery + the auto_track fence ─────────────────────────────────────────

def test_load_session_tracking_reads_fixture():
    tr = actors.load_session_tracking(FIX, SEG)
    assert tr is not None
    assert set(tr.frames) == {1, 150, 300}
    assert "CubeA" in tr.tracked_names and "Plane" not in tr.tracked_names


def test_no_tracked_actors_dir_returns_none(tmp_path):
    (tmp_path / "S" / "metadata").mkdir(parents=True)
    assert actors.load_session_tracking(tmp_path, tmp_path / "S") is None


def test_auto_track_instances_false_refuses(tmp_path):
    """spec §5b fence: with the flag off, 'absent from TrackedActors' no longer
    implies 'static' — every untagged movable actor would be silently frozen."""
    ta = tmp_path / "TrackedActors"
    ta.mkdir()
    (ta / "000001.json").write_text(json.dumps(
        {"frame": 1, "capture_start_ns": 50_000_000,
         "capture_end_ns": 50_000_000, "actors": []}))
    seg = tmp_path / "Seg"
    seg.mkdir()
    (seg / "sensor_config.json").write_text(json.dumps(
        {"sensor_type": "ESensorType::SemanticCamera",
         "semantic_config": {"auto_track_instances": False}}))
    with pytest.raises(ValueError, match="auto_track_instances"):
        actors.load_session_tracking(tmp_path, seg)


# ── pose routing (§5b): TA-presence, never a per-frame fallback ──────────────

def _imap_entry():
    return {"initial_transform": {"location": [1, 2, 3], "rotation": [0, 0, 0],
                                  "scale": [1, 1, 1]},
            "bounding_box_local": {"center": [0, 0, 0], "extent": [50, 50, 50]}}


def test_resolve_box_tracked_uses_joined_frame():
    tr = actors.load_session_tracking(FIX, SEG)
    center, extent, position, pyr, scale = actors.resolve_box(
        tr, _imap_entry(), "CubeA", 300)
    assert abs(scale[0] - 0.5034) < 0.001     # frame 300's scale, not frame 0's
    assert abs(pyr[0] + 39.729) < 0.01        # pitch survives


def _rec(pos, scale=(1, 1, 1)):
    return {"transform": {"position": list(pos), "rotation_pyr": [0, 0, 0],
                          "scale": list(scale)},
            "bounding_box_local": {"center": [0, 0, 0], "extent": [7, 7, 7]}}


def test_resolve_box_carries_forward_an_unchanged_record():
    """TrackedActors is DELTA-COMPRESSED (capture-input §6a): a record absent
    from a frame means UNCHANGED, not gone. Frame 2 omits CubeA, so its frame-1
    record is still in force.

    This REPLACES a test that pinned the opposite. The bug that test guarded
    (spec §9) was `.get(name, initial_transform)` — silently substituting the
    instance_map frame-0 pose for a moved actor. Carry-forward is a different
    thing: it returns the actor's OWN most recent streamed pose. The assertion
    below is what keeps them distinct — the result must be the streamed [9,9,9],
    never the instance_map [1,2,3].
    """
    tr = actors.SessionTracking(
        {1: {"capture_end_ns": 50, "actors": {"CubeA": _rec([9, 9, 9])}},
         2: {"capture_end_ns": 100, "actors": {}}})
    _c, extent, position, _pyr, _scale = actors.resolve_box(
        tr, _imap_entry(), "CubeA", 2)
    assert position == [9, 9, 9], "carry-forward must use the STREAMED pose"
    assert extent == [7, 7, 7], "and the streamed box, not instance_map's"


def test_resolve_box_before_first_emission_is_an_error():
    """The error case that survives: no emission at or before this frame means
    the actor is not in the capture yet, so there is nothing to carry forward
    and inventing a pose is exactly the refused behaviour."""
    tr = actors.SessionTracking(
        {1: {"capture_end_ns": 50, "actors": {}},
         2: {"capture_end_ns": 100, "actors": {"CubeA": _rec([9, 9, 9])}}})
    with pytest.raises(ValueError, match="no TrackedActors emission at or before"):
        actors.resolve_box(tr, _imap_entry(), "CubeA", 1)


def test_carry_forward_is_a_noop_on_an_uncompressed_stream():
    """An uncompressed stream is the special case where every frame emits every
    actor — carry-forward then returns that frame's own record. This is why the
    pre-compression fixtures and every fusion golden stayed green."""
    tr = actors.SessionTracking(
        {n: {"capture_end_ns": n * TICK, "actors": {"CubeA": _rec([n, 0, 0])}}
         for n in range(5)})
    for n in range(5):
        assert tr.actor_at("CubeA", n)["transform"]["position"] == [n, 0, 0]


def test_component_carry_forward_and_reference_fallback():
    """Component poses replay independently of the actor's own record."""
    tr = actors.SessionTracking({
        0: {"capture_end_ns": 0, "actors": {"Fork": {
            **_rec([0, 0, 0]),
            "components": [{"instance_id": 42,
                            "relative_transform": {"location": [0, 0, 1]}}]}}},
        1: {"capture_end_ns": TICK, "actors": {}},
        2: {"capture_end_ns": 2 * TICK, "actors": {"Fork": {
            **_rec([0, 0, 0]),
            "components": [{"instance_id": 42,
                            "relative_transform": {"location": [0, 0, 9]}}]}}},
    })
    assert tr.component_at(42, 0)["location"] == [0, 0, 1]
    assert tr.component_at(42, 1)["location"] == [0, 0, 1]   # held
    assert tr.component_at(42, 2)["location"] == [0, 0, 9]   # updated
    assert tr.component_at(42, 5)["location"] == [0, 0, 9]   # held past the end
    # never emitted -> None, meaning "at the instance_map reference pose"
    assert tr.component_at(99, 2) is None


# ── lifetime (schema-2 periods / tracked_frames) ─────────────────────────────

def test_actor_present_at_defaults_to_true_without_lifetime_fields():
    """Captures predating the lifetime fields must behave exactly as before."""
    assert actors.actor_present_at({}, 5) is True
    assert actors.actor_present_at({"actor_name": "x"}, 0) is True


def test_actor_present_at_honours_periods():
    """Vehicle_run1's real shape: streams 210..447, period 210..448 exclusive."""
    a = {"periods": [{"start_frame": 210, "end_frame": 448,
                      "end_reason": "destroyed"}],
         "tracked_frames": {"first": 210, "last": 447}}
    assert not actors.actor_present_at(a, 209)
    assert actors.actor_present_at(a, 210)
    assert actors.actor_present_at(a, 447)
    assert not actors.actor_present_at(a, 448), "destroyed — must not be projected"
    assert not actors.actor_present_at(a, 449)


def test_actor_present_at_falls_back_to_tracked_frames():
    a = {"tracked_frames": {"first": 3, "last": 6}}
    assert [actors.actor_present_at(a, n) for n in range(2, 9)] == [
        False, True, True, True, True, False, False]


def test_resolve_box_untracked_uses_instance_map():
    tr = actors.load_session_tracking(FIX, SEG)
    center, extent, position, pyr, scale = actors.resolve_box(
        tr, _imap_entry(), "SphereHot", 150)   # SphereHot is not in TrackedActors
    assert position == [1, 2, 3] and extent == [50, 50, 50]


# ── replay against the real delta-compressed fixture ────────────────────────

MULTI = Path(__file__).parent / "fixtures" / "captures" / "SeriesMultiComponent"
MULTI_SEG = MULTI / "SensorSystem" / "BP_EventSensor" / "SemanticSegmentationSensor"


def test_real_stream_is_delta_compressed_and_replays():
    """The regression this whole change exists for.

    SeriesMultiComponent carries the 2026-08-05 delta-compressed stream: 450
    frames, most actors emitted only at the start. Before carry-forward,
    `frames[f]["actors"][name]` raised for every actor not re-emitted at the
    joined frame — on the full series0 that was 790 of 794 actors at frame 300.
    """
    tr = actors.load_session_tracking(MULTI, MULTI_SEG)
    assert tr is not None and len(tr.frames) == 450

    carried_total = 0
    for JF in (150, 300, 447):
        emitted_at_jf = set(tr.frames[JF]["actors"])
        # "carried forward" needs a PRIOR emission. An actor whose first
        # emission is later (Vehicle_run1 spawns at 210) is not carried — it is
        # not in the capture yet, and actor_at correctly returns None.
        carried = [n for n in tr.tracked_names
                   if n not in emitted_at_jf
                   and any(f <= JF for f in tr._actor_emits[n])]
        assert carried, f"frame {JF} is no longer delta-compressed — pin is dead"
        assert len(emitted_at_jf) < len(tr.tracked_names)

        for name in carried:
            rec = tr.actor_at(name, JF)
            assert rec is not None, f"{name} lost to carry-forward at {JF}"
            # not merely "some record": THE record from its last emission at or
            # before JF. A lookup returning a different frame's record would
            # still be non-None and still carry a transform.
            last = max(f for f in tr._actor_emits[name] if f <= JF)
            assert last != JF
            assert rec is tr.frames[last]["actors"][name], (name, JF, last)
            carried_total += 1
    assert carried_total > 20, carried_total


def test_real_stream_component_poses_carry_forward():
    """Vehicle_run1's forks ANIMATE — they re-emit across the run, while its
    SkeletalMesh emits once and is carried forward thereafter."""
    from rsforge.common.instance_map import read_instance_map

    tr = actors.load_session_tracking(MULTI, MULTI_SEG)
    m = read_instance_map(MULTI_SEG)
    v = next(a for a in m.actors.values() if a["actor_name"] == "Vehicle_run1")

    poses = {m.instances[i]["component_name"]: tr.component_at(i, 300)
             for i in v["instance_ids"]}
    assert all(p is not None for p in poses.values()), poses
    # the animating parts sit away from the actor origin; the body is at it
    assert poses["SM_Fork"]["location"] != poses["SkeletalMesh"]["location"]


def test_real_stream_destroyed_actor_is_not_present_after_its_period():
    """Vehicle_run1 streams 210..447 and is destroyed; frame 448 has a seg
    raster but the actor is gone. Projecting it there would emit a phantom box
    in a frame where it does not exist."""
    from rsforge.common.instance_map import read_instance_map

    m = read_instance_map(MULTI_SEG)
    v = next(a for a in m.actors.values() if a["actor_name"] == "Vehicle_run1")
    assert v["periods"][0]["end_reason"] == "destroyed"
    assert actors.actor_present_at(v, 447)
    assert not actors.actor_present_at(v, 448)


# ── join: old and new capture forms land on the same frames ────────────────
#
# The bisect-over-world_time join (2026-08-21) and its equivalence harness are
# gone with the float key: an exact integer join is a dict lookup, so the
# O(N^2) scan it replaced cannot come back through it.

def test_old_and_new_form_tracking_carry_the_old_writers_instant(
        new_format_captures):
    """Both the committed OLD stream (through the shim) and its ADR-0034
    rewrite index every frame at the instant the old writer stamped — read
    here straight from the committed files, not through any Forge code."""
    old = actors.load_session_tracking(FIX, SEG)
    new_root = new_format_captures / "SimpleSceneOBB"
    new = actors.load_session_tracking(
        new_root, new_root / SEG.relative_to(FIX))
    assert set(old.frames) == set(new.frames) == {1, 150, 300}
    for n in old.frames:
        raw = json.loads((FIX / "SensorSystem" / "TrackedActors"
                          / f"{n:06d}.json").read_text())["timestamp_ns"]
        assert old.frames[n]["capture_end_ns"] == raw, n
        assert new.frames[n]["capture_end_ns"] == raw, n


@pytest.mark.parametrize("sensor", ["SceneCaptureSensor",
                                    "SceneCaptureCubeSensor",
                                    "SemanticSegmentationSensor"])
def test_every_sensor_frame_joins_its_own_tick_in_both_forms(
        sensor, new_format_captures):
    """THE join, end to end on real captures: each sensor frame's
    capture_end_ns lands on the TrackedActors frame of the SAME number."""
    from rsforge.common.capture_reader import capture_end_ns
    for root in (FIX, new_format_captures / "SimpleSceneOBB"):
        seg = root / SEG.relative_to(FIX)
        tr = actors.load_session_tracking(root, seg)
        sdir = root / "SensorSystem" / "BP_TestSensor" / sensor
        for n in (1, 150, 300):
            assert tr.join(capture_end_ns(sdir, n)) == n, (root, sensor, n)


def test_tracking_is_indexed_on_end_even_for_a_window_record(tmp_path):
    """TrackedActors is an instant (end == start), but the index must be built
    on END, the join key: a record written as a window is found by its end and
    NOT by its start."""
    ta = tmp_path / "TrackedActors"
    ta.mkdir()
    for n, end in ((1, 1_000), (2, 2_000)):
        (ta / f"{n:06d}.json").write_text(json.dumps(
            {"frame": n, "capture_start_ns": end - 500, "capture_end_ns": end,
             "actors": []}))
    tr = actors.load_session_tracking(tmp_path, tmp_path)
    assert tr.join(2_000) == 2
    assert tr.join(1_500) is None               # the start is not a key


# ── component lookup is indexed, not scanned (2026-08-21) ──────────────────
#
# component_record_at answered "the component record for this id at this frame"
# by scanning EVERY actor and EVERY component in the frame. Profiled at 1.877s
# of tottime over 14,746 calls on a 447-frame capture -- the largest single
# Python cost in the annotation pass -- and it scaled with actor count (808 on
# the owner's capture) rather than with the work requested. It is now a dict
# lookup. These pin the behaviour the scan had.

def _scan_reference(tracking, instance_id, frame):
    """The pre-index implementation, kept verbatim as the oracle."""
    iid = int(instance_id)
    emits = tracking._comp_emits.get(iid)
    if not emits:
        return None
    at = tracking._last_at_or_before(emits, frame)
    if at is None:
        return None
    for rec in tracking.frames[at]["actors"].values():
        for c in rec.get("components") or []:
            if int(c["instance_id"]) == iid:
                return c
    return None


def _tracking_from(frames):
    return actors.SessionTracking(frames)


def test_component_record_at_matches_the_scan_it_replaced():
    """Carry-forward, absence, and first-match-wins must all be unchanged."""
    def comp(iid, tag):
        return {"instance_id": iid, "relative_transform": {"tag": tag}}
    frames = {
        0: {"capture_end_ns": 0, "actors": {
            "A": {"name": "A", "components": [comp(1, "a0"), comp(2, "b0")]},
            "B": {"name": "B", "components": [comp(3, "c0")]}}},
        2: {"capture_end_ns": 66_666_667, "actors": {
            "A": {"name": "A", "components": [comp(1, "a2")]}}},
        5: {"capture_end_ns": 166_666_667, "actors": {
            "B": {"name": "B", "components": [comp(3, "c5")]}}},
        # Frame 6 emits instance 4 under BOTH actors -- corrupt input, but the
        # scan resolved it by returning the FIRST match in actor insertion
        # order, so the index must too. Without this the guard is blind: a
        # last-wins index passed the whole oracle comparison (verified by
        # sabotage 2026-08-21) because no fixture had a duplicate id.
        6: {"capture_end_ns": 200_000_000, "actors": {
            "A": {"name": "A", "components": [comp(4, "dup-from-A")]},
            "B": {"name": "B", "components": [comp(4, "dup-from-B")]}}},
    }
    t = _tracking_from(frames)
    assert t.component_record_at(4, 6)["relative_transform"]["tag"] == "dup-from-A", \
        "a duplicate instance_id must resolve to the first actor, as the scan did"
    for iid in (1, 2, 3, 4, 99):
        for f in range(-1, 8):
            assert t.component_record_at(iid, f) == _scan_reference(t, iid, f), \
                f"diverged for instance {iid} at frame {f}"


def test_component_record_at_carries_forward_and_returns_none_before_first_emit():
    frames = {
        3: {"capture_end_ns": 100_000_000, "actors": {
            "A": {"name": "A",
                  "components": [{"instance_id": 7, "relative_transform": {"v": 1}}]}}},
    }
    t = _tracking_from(frames)
    assert t.component_record_at(7, 2) is None      # before the first emission
    assert t.component_record_at(7, 3)["relative_transform"] == {"v": 1}
    assert t.component_record_at(7, 99)["relative_transform"] == {"v": 1}   # carried
    assert t.component_record_at(8, 3) is None      # never emitted
