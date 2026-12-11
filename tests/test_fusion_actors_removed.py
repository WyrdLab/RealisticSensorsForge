"""The TrackedActors ``removed`` key: what a recording says is gone (capture-input §6a).

Every frame of a recording that can say "gone" carries ``removed: {actors,
components}``: from that frame on the listed actor, or part, is not in the
recording, until a later frame writes it again in full. A frame's removals come
before its records. A recording whose frames do not carry the key is an OLD
recording and replays exactly as before (``tests/test_fusion_actors.py``
pins that, unchanged).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from rsforge.fusion import actors

TICK = 4_166_667  # ns, as in test_fusion_actors


def _rec(pos, *components):
    return {"transform": {"position": list(pos), "rotation_pyr": [0, 0, 0],
                          "scale": [1, 1, 1]},
            "bounding_box_local": {"center": [0, 0, 0], "extent": [7, 7, 7]},
            "components": [{"instance_id": iid,
                            "relative_transform": {"location": [0, 0, z]}}
                           for iid, z in components]}


def _frame(n, actors_=None, removed_actors=(), removed_parts=(), *, key=True):
    """One parsed frame; ``key=False`` is a frame of an OLD recording."""
    f = {"capture_end_ns": n * TICK, "actors": dict(actors_ or {})}
    if key:
        # Through the reader's own parse, as load_session_tracking does.
        f["removed"] = actors._parse_removed(
            {"actors": [{"name": a, "reason": "destroyed"} for a in removed_actors],
             "components": [{**p, "reason": "untagged"} for p in removed_parts]})
    return f


def _stream(*frames):
    return actors.SessionTracking({n: f for n, f in frames})


# ── actors ──────────────────────────────────────────────────────────────────

def test_a_removed_actor_is_present_before_and_absent_from_its_frame_on():
    tr = _stream((0, _frame(0, {"Car": _rec([1, 0, 0])})),
                 (1, _frame(1)),
                 (2, _frame(2)),
                 (3, _frame(3, removed_actors=["Car"])),
                 (4, _frame(4)))
    assert tr.actor_at("Car", 2)["transform"]["position"] == [1, 0, 0]
    assert not tr.actor_removed_at("Car", 2)
    for n in (3, 4, 99):
        assert tr.actor_at("Car", n) is None, n
        assert tr.actor_removed_at("Car", n), n


def test_an_actor_written_again_is_present_from_that_frame_with_that_record():
    tr = _stream((0, _frame(0, {"Car": _rec([1, 0, 0])})),
                 (3, _frame(3, removed_actors=["Car"])),
                 (5, _frame(5)),
                 (6, _frame(6, {"Car": _rec([6, 0, 0])})),
                 (7, _frame(7)))
    assert tr.actor_at("Car", 5) is None and tr.actor_removed_at("Car", 5)
    for n in (6, 7, 50):
        assert tr.actor_at("Car", n)["transform"]["position"] == [6, 0, 0], n
        assert not tr.actor_removed_at("Car", n), n


def test_never_written_is_not_removed():
    """The distinction the caller needs: both give no record, only one is gone."""
    tr = _stream((0, _frame(0, {"Car": _rec([1, 0, 0], (41, 1))})),
                 (2, _frame(2, removed_actors=["Car"])))
    assert tr.actor_at("Truck", 5) is None
    assert not tr.actor_removed_at("Truck", 5)
    assert tr.component_record_at(99, 5) is None
    assert not tr.component_removed_at(99, 5)
    # before its first record an actor is "not in the capture yet", not removed
    late = _stream((0, _frame(0)), (4, _frame(4, {"Car": _rec([1, 0, 0])})))
    assert late.actor_at("Car", 2) is None and not late.actor_removed_at("Car", 2)


# ── parts ───────────────────────────────────────────────────────────────────

def test_a_removed_part_is_absent_and_comes_back_when_written_again():
    tr = _stream((0, _frame(0, {"Fork": _rec([0, 0, 0], (41, 1), (42, 2))})),
                 (2, _frame(2, removed_parts=[{"actor": "Fork",
                                               "instance_id": 41}])),
                 (4, _frame(4, {"Fork": {**_rec([0, 0, 0], (41, 9))}})))
    assert tr.component_at(41, 1) == {"location": [0, 0, 1]}
    assert tr.component_record_at(41, 2) is None
    assert tr.component_removed_at(41, 3)
    assert tr.component_at(41, 4) == {"location": [0, 0, 9]}
    assert not tr.component_removed_at(41, 4)
    # its sibling and its actor are untouched
    assert tr.component_at(42, 3) == {"location": [0, 0, 2]}
    assert not tr.component_removed_at(42, 3)
    assert tr.actor_at("Fork", 3) is not None and not tr.actor_removed_at("Fork", 3)


def test_an_actors_removal_takes_its_parts():
    """Rule 3: only the actor is listed; its parts go with it."""
    tr = _stream((0, _frame(0, {"Fork": _rec([0, 0, 0], (41, 1), (42, 2)),
                                "Box": _rec([5, 0, 0], (50, 0))})),
                 (2, _frame(2, removed_actors=["Fork"])))
    for iid in (41, 42):
        assert tr.component_record_at(iid, 1) is not None
        assert tr.component_record_at(iid, 2) is None, iid
        assert tr.component_removed_at(iid, 2), iid
    assert tr.component_record_at(50, 2) is not None
    assert not tr.component_removed_at(50, 2)


def test_an_actors_removal_takes_only_the_parts_it_held_last():
    """Part 41 moved to another actor's record before Fork left: it stays."""
    tr = _stream((0, _frame(0, {"Fork": _rec([0, 0, 0], (41, 1), (42, 2))})),
                 (1, _frame(1, {"Crane": _rec([0, 0, 0], (41, 7))})),
                 (3, _frame(3, removed_actors=["Fork"])))
    assert tr.component_at(41, 3) == {"location": [0, 0, 7]}
    assert not tr.component_removed_at(41, 3)
    assert tr.component_removed_at(42, 3)


def test_an_actor_back_in_full_brings_back_only_the_parts_it_writes():
    """Rule 4: a returning actor is written in full; a part it does not write
    again is still gone."""
    tr = _stream((0, _frame(0, {"Fork": _rec([0, 0, 0], (41, 1), (42, 2))})),
                 (2, _frame(2, removed_actors=["Fork"])),
                 (5, _frame(5, {"Fork": _rec([3, 0, 0], (41, 4))})))
    assert tr.component_at(41, 5) == {"location": [0, 0, 4]}
    assert tr.component_record_at(42, 5) is None
    assert tr.component_removed_at(42, 5)


# ── rule 5: removals first, then the frame's records ──────────────────────────

def test_removed_and_written_in_one_frame_means_a_new_holder():
    """Part 41 listed as removed and a record for 41 in the same frame: the old
    holder left, the new record is in force at that frame."""
    tr = _stream((0, _frame(0, {"Fork": _rec([0, 0, 0], (41, 1))})),
                 (3, _frame(3, {"Crane": _rec([9, 0, 0], (41, 5))},
                            removed_parts=[{"actor": "Fork", "instance_id": 41}])))
    assert tr.component_at(41, 2) == {"location": [0, 0, 1]}
    assert tr.component_at(41, 3) == {"location": [0, 0, 5]}
    assert not tr.component_removed_at(41, 3)
    # and the same for an actor removed and written again in one frame
    tr2 = _stream((0, _frame(0, {"Car": _rec([1, 0, 0])})),
                  (3, _frame(3, {"Car": _rec([8, 0, 0])}, removed_actors=["Car"])))
    assert tr2.actor_at("Car", 3)["transform"]["position"] == [8, 0, 0]
    assert not tr2.actor_removed_at("Car", 3)


def test_a_renumbering_removes_the_old_number_and_writes_the_new_one():
    """The plugin's renumbering: removed under 41, written under 57, one frame."""
    tr = _stream((0, _frame(0, {"Fork": _rec([0, 0, 0], (41, 1))})),
                 (3, _frame(3, {"Fork": {"components": [
                     {"instance_id": 57, "relative_transform": {"location": [0, 0, 1]}}]}},
                     removed_parts=[{"actor": "Fork", "instance_id": 41}])))
    assert tr.component_record_at(41, 3) is None and tr.component_removed_at(41, 3)
    assert tr.component_at(57, 3) == {"location": [0, 0, 1]}
    assert tr.component_at(41, 2) == {"location": [0, 0, 1]}
    assert tr.component_record_at(57, 2) is None
    assert not tr.component_removed_at(57, 2)


# ── can the recording say "gone" at all (rule 1) ─────────────────────────────

def test_a_recording_without_the_key_cannot_say_removed_and_replays_as_before():
    old = _stream((0, _frame(0, {"Car": _rec([1, 0, 0], (41, 1))}, key=False)),
                  (3, _frame(3, key=False)))
    assert old.can_say_removed is False
    assert old.actor_at("Car", 9)["transform"]["position"] == [1, 0, 0]
    assert old.component_at(41, 9) == {"location": [0, 0, 1]}
    assert not old.actor_removed_at("Car", 9)
    assert not old.component_removed_at(41, 9)


def test_a_recording_with_the_key_can_say_removed_even_when_nothing_left():
    tr = _stream((0, _frame(0, {"Car": _rec([1, 0, 0])})), (1, _frame(1)))
    assert tr.can_say_removed is True
    assert tr.actor_at("Car", 1) is not None


def test_a_mixed_recording_warns_once_and_reads_keyless_frames_as_nothing_left():
    frames = {0: _frame(0, {"Car": _rec([1, 0, 0])}),
              1: _frame(1, key=False),
              2: _frame(2, key=False),
              3: _frame(3, removed_actors=["Car"])}
    with pytest.warns(UserWarning, match=r"2 of 4 TrackedActors frames") as rec:
        tr = actors.SessionTracking(frames)
    assert len(rec) == 1
    assert tr.can_say_removed is True
    assert tr.actor_at("Car", 2) is not None
    assert tr.actor_at("Car", 3) is None


def test_no_warning_when_every_frame_or_no_frame_carries_the_key():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _stream((0, _frame(0)), (1, _frame(1)))
        _stream((0, _frame(0, key=False)), (1, _frame(1, key=False)))


# ── read from disk, and malformed input refused naming the file ──────────────

def _write(ta, n, **extra):
    ta.mkdir(exist_ok=True)
    rec = {"frame": n, "capture_start_ns": (n + 1) * TICK,
           "capture_end_ns": (n + 1) * TICK, "actors": [], **extra}
    (ta / f"{n:06d}.json").write_text(json.dumps(rec))


def test_load_reads_the_key_from_disk(tmp_path):
    ta = tmp_path / "TrackedActors"
    _write(ta, 0, actors=[{"name": "Car", **_rec([1, 0, 0], (41, 1))}],
           removed={"actors": [], "components": []})
    _write(ta, 1, removed={"actors": [{"name": "Car", "reason": "destroyed"}],
                           "components": [], "a_future_key": 1})
    tr = actors.load_session_tracking(tmp_path, tmp_path)
    assert tr.can_say_removed
    assert tr.actor_at("Car", 0) is not None
    assert tr.actor_at("Car", 1) is None and tr.actor_removed_at("Car", 1)
    assert tr.component_removed_at(41, 1)


def test_load_without_the_key_cannot_say_removed(tmp_path):
    ta = tmp_path / "TrackedActors"
    _write(ta, 0, actors=[{"name": "Car", **_rec([1, 0, 0])}])
    _write(ta, 1)
    tr = actors.load_session_tracking(tmp_path, tmp_path)
    assert not tr.can_say_removed
    assert tr.actor_at("Car", 1) is not None


@pytest.mark.parametrize("removed, match", [
    ([], r"'removed' is not an object"),
    ("Car", r"'removed' is not an object"),
    ({"actors": {"name": "Car"}}, r"'removed\.actors' is not a list"),
    ({"components": None}, r"'removed\.components' is not a list"),
    ({"actors": [{"reason": "destroyed"}]}, r"'removed\.actors' entry has no 'name'"),
    ({"actors": ["Car"]}, r"'removed\.actors' entry has no 'name'"),
    ({"actors": [{"name": 7}]}, r"'removed\.actors' entry has no 'name'"),
    ({"components": [{"instance_id": 41}]},
     r"'removed\.components' entry needs 'actor' and 'instance_id'"),
    ({"components": [{"actor": "Fork"}]},
     r"'removed\.components' entry needs 'actor' and 'instance_id'"),
    ({"components": [{"actor": "Fork", "instance_id": True}]},
     r"'removed\.components' entry: 'instance_id' is a boolean"),
    ({"components": [{"actor": "Fork", "instance_id": "forty-one"}]},
     r"'removed\.components' entry: 'instance_id' is not an instance id"),
    ({"components": [{"actor": "Fork", "instance_id": None}]},
     r"'removed\.components' entry: 'instance_id' is not an instance id"),
])
def test_a_malformed_removed_key_is_refused_naming_the_file(tmp_path, removed, match):
    ta = tmp_path / "TrackedActors"
    _write(ta, 0)
    _write(ta, 1, removed=removed)
    with pytest.raises(ValueError, match=match) as e:
        actors.load_session_tracking(tmp_path, tmp_path)
    assert "000001.json" in str(e.value)


# ── fix round: the cases the review found missing ───────────────────────────

def test_rule5_with_different_holders_of_one_number():
    """Removed part 41 and a record Crane{41} in one frame: 41 is Crane's from
    there, so Crane's removal takes it. Indexing the records before the
    removals would leave Fork holding it and 41 in force after frame 8."""
    tr = _stream((0, _frame(0, {"Fork": _rec([0, 0, 0], (41, 1))})),
                 (3, _frame(3, {"Crane": _rec([9, 0, 0], (41, 5))},
                            removed_parts=[{"actor": "Fork", "instance_id": 41}])),
                 (8, _frame(8, removed_actors=["Crane"])))
    assert tr.component_at(41, 7) == {"location": [0, 0, 5]}
    for n in (8, 9, 40):
        assert tr.component_record_at(41, n) is None, n
        assert tr.component_removed_at(41, n), n
        assert tr.part_removed_at(41, "Crane", n), n


def test_a_part_never_written_then_listed_removed_is_gone():
    """A static part: never in a record (it sits at its reference pose), then
    listed as removed. From that frame it is gone, not at its reference pose."""
    tr = _stream((0, _frame(0, {"Fork": _rec([0, 0, 0])})),
                 (2, _frame(2, removed_parts=[{"actor": "Fork", "instance_id": 41}])))
    assert tr.component_record_at(41, 1) is None
    assert not tr.component_removed_at(41, 1)
    assert not tr.part_removed_at(41, "Fork", 1)
    for n in (2, 5):
        assert tr.component_record_at(41, n) is None
        assert tr.component_removed_at(41, n), n
        assert tr.part_removed_at(41, "Fork", n), n


def test_part_removed_at_covers_a_never_written_part_whose_actor_left():
    """Part 2 of A has no record of its own, so the stream never tied id 2 to
    A: component_removed_at cannot know, part_removed_at (given A) does."""
    tr = _stream((0, _frame(0, {"A": _rec([0, 0, 0], (1, 1))})),
                 (5, _frame(5, removed_actors=["A"])))
    assert not tr.component_removed_at(2, 5)
    assert tr.part_removed_at(2, "A", 5)
    assert not tr.part_removed_at(2, "A", 4)
    assert tr.component_removed_at(1, 5) and tr.part_removed_at(1, "A", 5)
    # a part of an actor that is still here is not gone
    assert not tr.part_removed_at(2, "B", 5)


def test_a_number_moved_without_a_removal_does_not_crash_and_replays():
    """A broken or old writer: 41 moves from Fork to Crane with no removal
    entry; then Fork leaves, then 41 is removed. Read, not refused: 41 is
    Crane's from frame 1, so Fork's removal leaves it, and the part removal
    ends it."""
    tr = _stream((0, _frame(0, {"Fork": _rec([0, 0, 0], (41, 1))})),
                 (1, _frame(1, {"Crane": _rec([0, 0, 0], (41, 7))})),
                 (3, _frame(3, removed_actors=["Fork"])),
                 (4, _frame(4, removed_parts=[{"actor": "Fork", "instance_id": 41}])))
    assert tr.component_at(41, 3) == {"location": [0, 0, 7]}
    assert not tr.component_removed_at(41, 3)
    assert tr.component_record_at(41, 4) is None and tr.component_removed_at(41, 4)


def test_instance_id_follows_one_rule_in_records_and_removals(tmp_path):
    """What int() makes an integer, as a component record has always been
    read, and never a JSON true: 41.0 is accepted in both places."""
    ta = tmp_path / "TrackedActors"
    _write(ta, 0, actors=[{"name": "Fork", **_rec([0, 0, 0], (41.0, 1))}],
           removed={"actors": [], "components": []})
    _write(ta, 1, removed={"actors": [], "components": [
        {"actor": "Fork", "instance_id": 41.0, "reason": "untagged"}]})
    tr = actors.load_session_tracking(tmp_path, tmp_path)
    assert tr.component_at(41, 0) == {"location": [0, 0, 1]}
    assert tr.component_removed_at(41, 1)


def test_a_boolean_instance_id_in_a_record_is_refused_naming_the_frame():
    with pytest.raises(ValueError, match=r"frame 3, actor 'Fork'.*boolean"):
        _stream((3, _frame(3, {"Fork": _rec([0, 0, 0], (True, 1))})))


def test_the_mixed_recording_warning_names_the_folder(tmp_path):
    ta = tmp_path / "TrackedActors"
    _write(ta, 0, removed={"actors": [], "components": []})
    _write(ta, 1)
    with pytest.warns(UserWarning) as rec:
        actors.load_session_tracking(tmp_path, tmp_path)
    assert len(rec) == 1
    msg = str(rec[0].message)
    assert str(ta) in msg and "1 of 2" in msg, msg


# ── the real stream: a testbed recording that carries the key (RS ADR-0054) ──

# Outside fixtures/captures: conftest rewrites everything there from the
# pre-ADR-0034 form, and this stream is already in the new one.
REMOVED = Path(__file__).parent / "fixtures" / "removed" / "RemovedStream"
REMOVED_SEG = REMOVED / "L00_Host" / "Seg"


def test_real_stream_says_who_left():
    """Six frames of a testbed recording of 2026-11-30, copied as written.

    Frame 0 writes L00_Car (parts 8, 7, 6) and L00_Walker (part 1); frame 2
    removes the walker (destroyed); frame 4 removes the car's parts 6, 7 and 8
    and writes the car with parts 320 and 319, in that one frame.
    """
    tr = actors.load_session_tracking(REMOVED, REMOVED_SEG)
    assert tr is not None and sorted(tr.frames) == [0, 1, 2, 3, 4, 5]
    assert tr.can_say_removed

    for n in range(6):
        walker_here = n < 2
        assert (tr.actor_at("L00_Walker", n) is not None) is walker_here, n
        assert tr.actor_removed_at("L00_Walker", n) is not walker_here, n
        assert (tr.component_record_at(1, n) is not None) is walker_here, n
        assert tr.part_removed_at(1, "L00_Walker", n) is not walker_here, n

        assert tr.actor_at("L00_Car", n) is not None, n
        assert not tr.actor_removed_at("L00_Car", n), n

        old_parts_here = n < 4
        for iid in (6, 7, 8):
            assert (tr.component_record_at(iid, n) is not None) is old_parts_here, (iid, n)
            assert tr.part_removed_at(iid, "L00_Car", n) is not old_parts_here, (iid, n)
        for iid in (319, 320):
            assert (tr.component_record_at(iid, n) is not None) is not old_parts_here, (iid, n)
            assert not tr.part_removed_at(iid, "L00_Car", n), (iid, n)
