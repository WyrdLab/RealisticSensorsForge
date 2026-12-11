"""Session-level TrackedActors access + pose routing for the metadata box path.

``TrackedActors/`` lives at the sensors' BASE level, next to the actor dirs
(``SensorSystem/TrackedActors`` in the owner capture) — capture-input, one JSON
per frame: ``{frame, capture_start_ns, capture_end_ns, actors[], removed}``
(``removed`` only in a recording that can say "gone", capture-input §6a).

THE JOIN KEY IS ``capture_end_ns``, matched EXACTLY (RS ADR-0034, plan §1 3b):
the frame's render instant, the same integer on every sensor and on
TrackedActors for one tick — one clock, one integer, no tolerance.
(``capture_start_ns`` begins a window: == end for instant sensors and for
TrackedActors, the PREVIOUS render for DVS/IMU — never a join key.) It
replaced a float world-time join with a 1 µs window, which existed only
because the old sensor stamp marked frame END and the TrackedActors stamp
frame START (a nearest-stamp join landed nanosecond-exact on the
WRONG tick). Both sides
are read through ``common.capture_reader.capture_window``, which converts
pre-ADR-0034 captures onto the same key. The join has NO nearest fallback: an
unmatched frame is skipped and reported, a double match raises.
"""
from __future__ import annotations

import sys
import warnings
from bisect import bisect_right
from pathlib import Path
from typing import Optional, Union

from rsforge.common.tracked_actors import (find_tracked_actors_dir,
                                           read_tracked_actors)


class SessionTracking:
    """Parsed TrackedActors stream: frame table + capture_end_ns index + name set.

    THE STREAM IS DELTA-COMPRESSED (capture-input §6a, plugin 2026-08-05). A
    record — actor or component — is written only when it CHANGES; a record
    absent from a frame holds its last emitted value. On ``series0`` that is
    2,949 actor records where a repeated stream would carry 356,876, so
    "absent from frame N" is the overwhelmingly common case and means
    "unchanged", not "gone".

    ``frames`` therefore stays SPARSE — exactly what each file contained — and
    lookups resolve through a per-name emission index (:meth:`actor_at`).
    Materialising the full frame x actor table instead would rebuild the 317 MB
    the compression exists to avoid.

    An UNCOMPRESSED stream is just the special case where every frame emits
    every actor, and carry-forward returns that frame's own record — which is
    why this change is behaviour-preserving on the pre-compression fixtures.

    What absence cannot say, the ``removed`` key does (capture-input §6a): from
    the frame that lists an actor, or a part by instance id, it has no record in
    force until a later frame writes it again. An actor's removal takes the
    parts whose last record was written under it. Within one frame the
    removals come first, then that frame's records, so a record written in the
    frame of its own removal is in force. A recording without the key replays
    exactly as before. :meth:`part_removed_at` is the one lookup that answers
    "is this part gone" in every case.

    Parameters
    ----------
    frames : dict
        ``{frame_number: {"capture_end_ns": int, "actors": {name: record},
        "removed": {"actors": [name], "components": [instance_id]}}}``: the
        records each TrackedActors file EMITTED, not the resolved world state
        (the shape :func:`load_session_tracking` builds). ``removed`` is absent
        on a frame of an old recording.
    source : Optional[Union[str, Path]]
        Where the frames were read from (the ``TrackedActors/`` folder), named
        in the mixed-recording Warning; None when they were not read from
        disk.

    Raises
    ------
    ValueError
        If a component record's ``instance_id`` is not an instance id
        (``_instance_id``), naming the frame.

    Attributes
    ----------
    can_say_removed : bool
        True when the recording's frames carry ``removed``, so a part or an
        actor that left is marked; False for an old recording, whose replay
        carries every record forward for ever. A recording where only some
        frames carry it warns once, and a frame without it removes nothing.
    """

    can_say_removed: bool

    def __init__(self, frames: dict, *,
                 source: Optional[Union[str, Path]] = None):
        # frames: {frame_number: {"capture_end_ns": int, "actors": {name: actor},
        # "removed": {"actors": [name], "components": [iid]}}} — the records
        # EMITTED at that frame, not the resolved world state.
        self.frames = frames
        # capture_end_ns -> every frame stamped with it (normally one; more
        # than one is corrupt input, raised at join time so it names them).
        self._by_end: dict[int, list[int]] = {}
        for n in sorted(frames):
            self._by_end.setdefault(int(frames[n]["capture_end_ns"]),
                                    []).append(n)
        self.tracked_names = {name for f in frames.values() for name in f["actors"]}

        # name -> ascending frames at which a record was emitted, and
        # instance_id -> likewise for component relative poses.
        self._actor_emits: dict[str, list[int]] = {}
        self._comp_emits: dict[int, list[int]] = {}
        # (frame, instance_id) -> the component record emitted there.
        #
        # component_record_at used to answer this by SCANNING every actor and
        # every component in the frame, once per annotation row: profiled
        # 2026-08-21 at 1.877s of tottime over 14,746 calls on a 447-frame
        # capture -- the single largest Python cost in the annotation pass, and
        # it grows with actor count (808 actors on the owner's series0), not
        # with the work being asked for. The records are already held in
        # ``frames``; this stores REFERENCES to them, so the index costs one
        # dict entry per emitted component, not a second copy of the data.
        #
        # ``setdefault`` keeps the FIRST occurrence, which is what the scan
        # returned: this loop walks actors in the same insertion order the scan
        # did, so a duplicate instance_id inside one frame resolves identically.
        self._comp_rec: dict[tuple[int, int], dict] = {}

        # name -> ascending frames that list the actor under ``removed``, and
        # instance_id -> likewise for a part (an actor's removal is entered for
        # each part it held). Empty on an old recording, which is what keeps
        # its replay exactly as it was.
        self._actor_removals: dict[str, list[int]] = {}
        self._comp_removals: dict[int, list[int]] = {}
        # instance_id -> the actor whose record last carried it, and back: the
        # parts an actor's removal takes (rule 3). A part another actor wrote
        # since is that actor's, so it stays.
        holder: dict[int, str] = {}
        held: dict[str, set[int]] = {}

        carrying = sum(1 for f in frames.values() if "removed" in f)
        self.can_say_removed = carrying > 0
        if 0 < carrying < len(frames):
            warnings.warn(
                f"{source if source is not None else 'TrackedActors'}: "
                f"{len(frames) - carrying} of {len(frames)} TrackedActors frames "
                "carry no 'removed' key while the others do; a frame without it "
                "is read as removing nothing", stacklevel=2)

        for n in sorted(frames):
            # Removals FIRST, then this frame's records (capture-input §6a rule
            # 5): a part removed under 41 and written under 41 in one frame has
            # a new holder, in force from this frame.
            gone = frames[n].get("removed")
            if gone:
                for name in gone["actors"]:
                    _add_frame(self._actor_removals, name, n)
                    for iid in held.pop(name, ()):
                        _add_frame(self._comp_removals, iid, n)
                        del holder[iid]
                for iid in gone["components"]:
                    _add_frame(self._comp_removals, iid, n)
                    owner = holder.pop(iid, None)
                    if owner is not None:
                        held[owner].discard(iid)
            for name, rec in frames[n]["actors"].items():
                self._actor_emits.setdefault(name, []).append(n)
                for c in rec.get("components") or []:
                    try:
                        iid = _instance_id(c["instance_id"])
                    except ValueError as e:
                        raise ValueError(f"TrackedActors frame {n}, actor "
                                         f"{name!r}: {e}") from e
                    self._comp_emits.setdefault(iid, []).append(n)
                    if (n, iid) not in self._comp_rec:
                        # The holder follows the record the lookup returns:
                        # the first in the frame (see _comp_rec above).
                        owner = holder.get(iid)
                        if owner is not None:
                            held[owner].discard(iid)
                        holder[iid] = name
                        held.setdefault(name, set()).add(iid)
                    self._comp_rec.setdefault((n, iid), c)

    @staticmethod
    def _last_at_or_before(emits: list[int], frame: int) -> Optional[int]:
        i = bisect_right(emits, frame)
        return emits[i - 1] if i else None

    def _in_force(self, emits: Optional[list[int]],
                  removals: Optional[list[int]], frame: int) -> Optional[int]:
        """Find the frame whose record is in force at ``frame``, or None.

        None when there is no emission at or before ``frame``, or the latest
        removal at or before it is LATER than that emission. A removal in the
        same frame as the emission came first (rule 5), so the record stands.
        """
        if not emits:
            return None
        at = self._last_at_or_before(emits, frame)
        if at is None or not removals:
            return at
        gone = self._last_at_or_before(removals, frame)
        return None if gone is not None and gone > at else at

    def _removed(self, emits: Optional[list[int]],
                 removals: Optional[list[int]], frame: int) -> bool:
        """Say whether the latest event at or before ``frame`` is a removal."""
        if not removals:
            return False
        gone = self._last_at_or_before(removals, frame)
        if gone is None:
            return False
        at = self._last_at_or_before(emits, frame) if emits else None
        return at is None or gone > at

    def actor_at(self, name: str, frame: int) -> Optional[dict]:
        """Return the actor's record in force at ``frame``.

        That is its latest emission at or before ``frame``, unless a later
        frame at or before ``frame`` lists it under ``removed``.

        Parameters
        ----------
        name : str
            The actor's name.
        frame : int
            A TrackedActors frame number.

        Returns
        -------
        dict or None
            The actor record (``transform``, ``bounding_box_local``, ...);
            None when the actor had not been emitted yet, i.e. it is not in the
            capture at that instant (consult its ``periods``), or when it was
            removed (:meth:`actor_removed_at` tells the two apart).
        """
        at = self._in_force(self._actor_emits.get(name),
                            self._actor_removals.get(name), frame)
        return None if at is None else self.frames[at]["actors"][name]

    def actor_removed_at(self, name: str, frame: int) -> bool:
        """Say whether the stream lists the actor as gone at ``frame``.

        This tells the two None of :meth:`actor_at` apart: "removed" against
        "not written yet". Always False on a recording without ``removed``.

        Parameters
        ----------
        name : str
            The actor's name.
        frame : int
            A TrackedActors frame number.

        Returns
        -------
        bool
            True when a frame at or before ``frame`` lists the actor under
            ``removed`` and no later frame at or before it writes it again.
        """
        return self._removed(self._actor_emits.get(name),
                             self._actor_removals.get(name), frame)

    def component_record_at(self, instance_id: int, frame: int) -> Optional[dict]:
        """Return the component's whole streamed record in force at ``frame``.

        Carries ``relative_transform`` and — since 2026-08-05 — the component's
        own ``bounding_box_local``. Reading the box from HERE rather than from
        ``instance_map`` matters for animated meshes: the map's copy is a single
        registration-time snapshot, while this one is per-frame by construction.
        (On the 2026-08-05 capture the plugin still writes the same static value
        into both, so the two agree today; this reads the one that can improve.)

        ``None`` means the component has not been emitted yet — per the contract
        it is then at its ``instance_map`` reference pose, which the caller
        supplies; this class does not read the map — OR that it was removed,
        and then it is nowhere. Ask :meth:`part_removed_at` (with the part's
        actor) before falling back to the reference pose:
        :meth:`component_removed_at` alone misses a part with no record of its
        own whose actor left.

        Parameters
        ----------
        instance_id : int
            The component's instance id (cast with ``int()``).
        frame : int
            A TrackedActors frame number.

        Returns
        -------
        dict or None
            The component record emitted at its latest emission at or before
            ``frame``; None when it has none, or it was removed since.
        """
        iid = int(instance_id)
        at = self._in_force(self._comp_emits.get(iid),
                            self._comp_removals.get(iid), frame)
        if at is None:
            return None
        return self._comp_rec.get((at, iid))

    def component_removed_at(self, instance_id: int, frame: int) -> bool:
        """Say whether the stream removed this instance id at ``frame``.

        Covers a part listed under ``removed.components`` (a part never
        written included), and a part whose own record was written under an
        actor that ``removed.actors`` lists since. It does NOT cover a part
        with no record of its own whose actor left: the stream never tied
        that id to the actor, so only :meth:`part_removed_at`, which is given
        the actor's name, can say it is gone. Always False on a recording
        without ``removed``.

        Parameters
        ----------
        instance_id : int
            The component's instance id (cast with ``int()``).
        frame : int
            A TrackedActors frame number.

        Returns
        -------
        bool
            True when a frame at or before ``frame`` removes the component and
            no later frame at or before it writes it again.
        """
        iid = int(instance_id)
        return self._removed(self._comp_emits.get(iid),
                             self._comp_removals.get(iid), frame)

    def part_removed_at(self, instance_id: int, actor_name: str,
                        frame: int) -> bool:
        """Say whether this part of this actor is gone at ``frame``.

        The lookup for a part as ``instance_map.json`` names it (its id and
        its actor). True when the actor is removed (:meth:`actor_removed_at`;
        an actor takes its parts, written or not), or the part's id is
        (:meth:`component_removed_at`). False means the part is in the
        recording: at its record in force (:meth:`component_record_at`), or,
        with none, at its ``instance_map`` reference pose. Always False on a
        recording without ``removed``.

        Parameters
        ----------
        instance_id : int
            The part's instance id (cast with ``int()``).
        actor_name : str
            The name of the actor ``instance_map.json`` gives the part.
        frame : int
            A TrackedActors frame number.

        Returns
        -------
        bool
            True when the actor or the part is removed at ``frame``.
        """
        return (self.actor_removed_at(actor_name, frame)
                or self.component_removed_at(instance_id, frame))

    def component_at(self, instance_id: int, frame: int) -> Optional[dict]:
        """Return the component's ``relative_transform`` in force at ``frame``.

        Parameters
        ----------
        instance_id : int
            The component's instance id.
        frame : int
            A TrackedActors frame number.

        Returns
        -------
        dict or None
            The ``relative_transform`` of :meth:`component_record_at`'s record;
            None when that is None.
        """
        rec = self.component_record_at(instance_id, frame)
        return None if rec is None else rec["relative_transform"]

    def join(self, capture_end_ns: int) -> Optional[int]:
        """Find the frame stamped with exactly this ``capture_end_ns``.

        None means "no TrackedActors sample at this instant" — the caller skips
        and reports the frame. More than one frame with the same
        ``capture_end_ns`` is corrupt input and raises, naming every colliding
        frame. NEVER falls back to nearest (that is the wrong-tick bug
        the 2026-07-09 box-annotation v2 review recorded).

        Parameters
        ----------
        capture_end_ns : int
            The render instant to match (cast with ``int()``).

        Returns
        -------
        int or None
            The TrackedActors frame number; None when no frame carries it.

        Raises
        ------
        ValueError
            If more than one frame carries it.
        """
        hits = self._by_end.get(int(capture_end_ns), [])
        if len(hits) > 1:
            raise ValueError(
                f"ambiguous TrackedActors join at capture_end_ns "
                f"{capture_end_ns}: frames {hits} carry the same instant")
        return hits[0] if hits else None


def load_session_tracking(session_dir: Union[str, Path],
                          seg_dir: Union[str, Path], *,
                          quiet: bool = True) -> Optional[SessionTracking]:
    """Load TrackedActors and enforce the auto_track_instances fence.

    Returns None when the session exports no TrackedActors — the metadata box
    path is then simply unavailable (raster annotation still works; ``box_3d``
    stays null). Raises when TrackedActors exists but
    ``semantic_config.auto_track_instances`` is false: then "absent from
    TrackedActors" no longer implies "static", and the static route would
    silently freeze every untagged movable actor at its initial pose (§5b).

    Every ``NNNNNN.json`` (numeric stem) is read, the whole stream even when
    the caller will use part of it: the stream is delta-compressed, so a
    partial read is wrong. The files are read concurrently by
    :func:`~rsforge.common.tracked_actors.read_tracked_actors`, and each
    record's ``capture_end_ns`` comes through
    :func:`~rsforge.common.capture_reader.capture_window`, which also converts
    pre-ADR-0034 records.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session; searched by
        :func:`~rsforge.common.tracked_actors.find_tracked_actors_dir`.
    seg_dir : Union[str, Path]
        The segmentation sensor, whose ``sensor_config.json`` carries
        ``semantic_config.auto_track_instances``.
    quiet : bool
        False prints a ``loading TrackedActors: i/N`` progress line. Default
        True.

    Returns
    -------
    SessionTracking or None
        The parsed stream; None when there is no TrackedActors directory or
        it holds no numeric-stem JSON file.

    Raises
    ------
    ValueError
        If ``auto_track_instances`` is false, a record carries no capture
        time, or its ``removed`` is malformed (named with its file; a file
        that is not JSON raises its decode error, also a ValueError).
    """
    from rsforge.common.config import load_sensor_config

    ta_dir = find_tracked_actors_dir(session_dir)
    if ta_dir is None:
        return None
    cfg = load_sensor_config(seg_dir) or {}
    if (cfg.get("semantic_config") or {}).get("auto_track_instances") is False:
        raise ValueError(
            "semantic_config.auto_track_instances is false: TrackedActors does "
            "not cover all movable actors, so metadata boxes cannot be derived "
            "safely (an untracked movable actor would be frozen at its initial "
            "pose). Re-capture with auto_track_instances=true.")

    def _parse(record, end_ns):
        frame = {
            "capture_end_ns": end_ns,
            "actors": {a["name"]: a for a in record.get("actors", [])},
        }
        # Only a frame that CARRIES the key gets it: its absence is what marks
        # an old recording (SessionTracking.can_say_removed).
        if "removed" in record:
            frame["removed"] = _parse_removed(record["removed"])
        return frame

    frames = read_tracked_actors(ta_dir, _parse,
                                 progress=None if quiet else sys.stdout)
    return SessionTracking(frames, source=ta_dir) if frames else None


def _add_frame(index: dict, key, frame: int) -> None:
    """Append ``frame`` to ``index[key]`` unless it is already the last entry."""
    frames = index.setdefault(key, [])
    if not frames or frames[-1] != frame:
        frames.append(frame)


def _parse_removed(removed) -> dict:
    """Check a frame's ``removed`` object and keep what the replay needs.

    Every ``reason`` is treated alike and keys the reader does not know are
    ignored (capture-input §6a rules 6 and 7).

    Parameters
    ----------
    removed : object
        The record's ``removed`` value, as decoded from JSON.

    Returns
    -------
    dict
        ``{"actors": [name], "components": [instance_id]}``; a list the
        object leaves out is empty.

    Raises
    ------
    ValueError
        If ``removed`` is not an object, one of its lists is not a list, an
        actor entry has no string ``name``, or a component entry lacks
        ``actor`` or an ``instance_id`` the record rule accepts
        (``_instance_id``).
    """
    if not isinstance(removed, dict):
        raise ValueError(f"'removed' is not an object: {removed!r}")
    lists = {}
    for key in ("actors", "components"):
        entries = removed.get(key, [])
        if not isinstance(entries, list):
            raise ValueError(f"'removed.{key}' is not a list: {entries!r}")
        lists[key] = entries
    names = []
    for e in lists["actors"]:
        if not isinstance(e, dict) or not isinstance(e.get("name"), str):
            raise ValueError(f"a 'removed.actors' entry has no 'name': {e!r}")
        names.append(e["name"])
    iids = []
    for e in lists["components"]:
        if not isinstance(e, dict) or "actor" not in e or "instance_id" not in e:
            raise ValueError("a 'removed.components' entry needs 'actor' and "
                             f"'instance_id': {e!r}")
        # The same rule as a component record's instance_id. `actor` is
        # required but not read: a part is keyed by its instance id alone.
        try:
            iids.append(_instance_id(e["instance_id"]))
        except ValueError as err:
            raise ValueError(f"a 'removed.components' entry: {err}") from err
    return {"actors": names, "components": iids}


def _instance_id(value) -> int:
    """Read an instance id, the one rule for a component record and a removal.

    What ``int()`` makes an integer, as the component records have always been
    read (``41``, ``41.0``, ``"41"``; a fraction is truncated), except a JSON
    ``true``/``false``: Python counts a bool as an int, and no writer means an
    instance id by it.
    """
    # type(), not isinstance: a JSON `true` is a Python bool, which is an int.
    if type(value) is bool:
        raise ValueError(f"'instance_id' is a boolean, not an instance id: {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"'instance_id' is not an instance id: {value!r}") from e


def resolve_box(tracking: Optional[SessionTracking], imap_entry: dict,
                actor_name: str, joined_frame: Optional[int]):
    """``(center, extent, position, pyr, scale)`` for one actor at one instant.

    §5b routing: an actor present in ANY TrackedActors frame is movable — pose
    AND scale come from the record IN FORCE at the joined frame. An actor
    present in NO frame is static — ``instance_map``'s initial_transform +
    bounding_box_local (valid only because ``load_session_tracking`` enforces
    auto_track_instances). Always ``bounding_box_local``, never
    ``bounding_box_extent`` (spec §2.3).

    What "absent" means CHANGED with delta compression (capture-input §6a).
    Absent from frame N now means UNCHANGED, so carry-forward is the correct
    read, not a stale-pose bug — the bug this guard was built against was
    ``.get(name, initial_transform)``, silently substituting the frame-0 pose
    for a moved actor. Carry-forward substitutes the actor's own most recent
    pose, which is what the stream states. The error case survives, narrowed to
    what is genuinely unreadable: NO emission at or before this frame, i.e. the
    actor is not in the capture yet. Callers should test
    :func:`actor_present_at` and skip out-of-lifetime actors rather than reach
    here at all.

    Parameters
    ----------
    tracking : Optional[SessionTracking]
        The session's TrackedActors; None when it exports none (every actor
        is then static).
    imap_entry : dict
        The actor's ``instance_map`` actor record (``initial_transform``,
        ``bounding_box_local``).
    actor_name : str
        The actor's name, the TrackedActors key.
    joined_frame : Optional[int]
        The TrackedActors frame joined to this instant; None when there is
        none.

    Returns
    -------
    tuple
        ``(center, extent, position, pyr, scale)`` as stored: the local box's
        centre and half-extent, and the actor's location, rotation
        (pitch, yaw, roll, degrees) and scale, UE centimetres.

    Raises
    ------
    ValueError
        If the actor is tracked and ``joined_frame`` is None, or it has no
        emission at or before ``joined_frame``, or the stream removed it
        (callers skip a removed actor before reaching here).
    """
    if tracking is not None and actor_name in tracking.tracked_names:
        if joined_frame is None:
            raise ValueError(
                f"tracked actor {actor_name!r} needs a joined TrackedActors "
                "frame, but this instant has none")
        a = tracking.actor_at(actor_name, joined_frame)
        if a is None and tracking.actor_removed_at(actor_name, joined_frame):
            raise ValueError(
                f"tracked actor {actor_name!r} was removed from the recording "
                f"at or before frame {joined_frame} and not written again; "
                "refusing to invent a pose")
        if a is None:
            raise ValueError(
                f"tracked actor {actor_name!r} has no TrackedActors emission at "
                f"or before frame {joined_frame} — it is not in the capture yet "
                "(check its instance_map periods/tracked_frames); refusing to "
                "invent a pose")
        t, bbl = a["transform"], a["bounding_box_local"]
        return (bbl["center"], bbl["extent"], t["position"],
                t["rotation_pyr"], t["scale"])
    it = imap_entry["initial_transform"]
    bbl = imap_entry["bounding_box_local"]
    return (bbl["center"], bbl["extent"], it["location"],
            it["rotation"], it["scale"])


def actor_present_at(imap_actor: dict, frame: Optional[int]) -> bool:
    """Say whether this actor is part of the scene at ``frame``.

    Reads the schema-2 lifetime fields on an ``instance_map`` **actor** record
    (capture 2026-08-05). They answer two different questions and both are
    optional; when neither is present — the pre-lifetime fixtures — this returns
    True and every caller behaves exactly as before.

    ``tracked_frames {first,last}``
        the frames over which the actor was OBSERVED in the stream. This is the
        one that decides whether an absence is legitimate.
    ``periods [{start_frame,end_frame,end_reason}]``
        the spans over which its instance IDs were VALID. ``end_reason`` is
        ``"destroyed"``/``"untagged"``/``"reclassified"``/``"unlabeled"``/``"unresolved"``/null. Re-tagging appends a period and
        reuses ``actor_id``; destruction is terminal, so a later same-named
        actor gets a NEW ``actor_id``.

    A destroyed actor projected from its initial_transform would be a phantom
    box in every frame after it left the scene, which is precisely the class of
    false positive the annotation contract forbids emitting silently.

    ``periods`` wins when present and non-empty (``end_frame`` exclusive, a
    missing ``start_frame`` read as 0, a null ``end_frame`` open); an empty
    ``periods: []`` is treated as absent. ``tracked_frames`` is read only
    without it, both ends inclusive.

    Parameters
    ----------
    imap_actor : dict
        The ``instance_map`` actor record.
    frame : Optional[int]
        The joined TrackedActors frame; None answers True.

    Returns
    -------
    bool
        True when the frame falls in a period (or the tracked span), or the
        record carries neither field.
    """
    if frame is None:
        return True
    periods = imap_actor.get("periods")
    if periods:
        # end_frame is exclusive: Vehicle_run1 streams 210..447 and its period
        # reads 210..448.
        return any(p.get("start_frame", 0) <= frame
                   and (p.get("end_frame") is None or frame < p["end_frame"])
                   for p in periods)
    tf = imap_actor.get("tracked_frames")
    if tf:
        return tf["first"] <= frame <= tf["last"]
    return True
