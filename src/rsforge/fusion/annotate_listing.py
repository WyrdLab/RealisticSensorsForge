"""The write-nothing answers: ``--list-classes``, ``--dry-run``, ``--list-targets``.

What the filters accept, what they select, and which targets a capture offers.

Part of ``fuse-annotate`` (:mod:`rsforge.fusion.annotate` is the orchestrator).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

from rsforge.common.capture_reader import camera_model, capture_end_ns
from rsforge.common.discovery import discover_frames
from rsforge.common.instance_map import read_instance_map
from rsforge.fusion.annotate_filters import (UNKNOWN_ACTOR, _keep,
                                             _validate_filters,
                                             capture_class_list)
from rsforge.fusion.annotate_overlay import _validate_label_fields
from rsforge.fusion.annotate_streams import _assert_aligned, _resolve_streams
from rsforge.fusion.annotate_targets import (_capture_sensors,
                                             _find_segmentation_dir,
                                             _qualified, _source_scope)


def list_filterable(session_dir: Union[str, Path],
                    source_sensor: Optional[str] = None) -> dict:
    """Report what this capture offers the filter flags. Reads JSON only; no rasters.

    Answers "what can I filter on?" without the two ways it was answerable
    before: triggering a validation error on purpose, or knowing that another
    lane's console mode reports classes.

    **Three tiers, and they disagree.** On the 2026-08-20 series0 capture: 20
    classes in the palette, 10 of them with registered instances, and — per the
    capture contract for that same capture family — only ~38 of 1427 instances
    ever appear in any raster. This function reports the first two, which are one
    JSON read each. It deliberately does NOT report the third: "which classes
    actually render" needs a decode of every instance PNG, and guessing it from
    the map would repeat the error the contract already warns about (presence in
    the map does not imply visibility). The caller says so out loud.

    Actor names are counted, not listed: 808 of them is not a list a human reads,
    and an actor name is something you copy out of an annotation row once you
    have seen it, not something you browse.

    The segmentation sensor is found as
    :func:`~rsforge.fusion.annotate.run_annotate` finds it, and
    raises the same ``ValueError`` when there is not exactly one and none is
    named, or the named one is not found or not a segmentation sensor.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session.
    source_sensor : Optional[str]
        The segmentation sensor to read, ``Sensor`` or ``Actor/Sensor``
        (``--source-sensor``); None takes the capture's one. Default None.

    Returns
    -------
    dict
        ``session_dir``, ``source_sensor``, ``palette_size``, ``actor_count``,
        ``instance_count`` and ``classes``: one ``{class_id, class_name,
        instances, actors}`` per palette class in id order, then any class id
        the map registers that the palette lacks, named
        ``<not in palette>``.
    """
    seg_dir = _find_segmentation_dir(session_dir, source_sensor=source_sensor)
    class_list = capture_class_list(seg_dir)
    imap = read_instance_map(seg_dir)

    registered: dict = {}
    for inst in (imap.instances or {}).values():
        cid = inst.get("class_id")
        e = registered.setdefault(cid, {"instances": 0, "actors": set()})
        e["instances"] += 1
        if inst.get("actor_name"):
            e["actors"].add(inst["actor_name"])

    classes = []
    for c in sorted(class_list, key=lambda c: c["class_id"]):
        r = registered.get(c["class_id"], {"instances": 0, "actors": set()})
        classes.append({"class_id": c["class_id"], "class_name": c["class_name"],
                        "instances": r["instances"], "actors": len(r["actors"])})
    # a class id present in the map but absent from the palette is a capture bug,
    # not a user error — surface it rather than dropping it silently.
    palette_ids = {c["class_id"] for c in class_list}
    for cid in sorted(k for k in registered if k not in palette_ids):
        r = registered[cid]
        classes.append({"class_id": cid, "class_name": "<not in palette>",
                        "instances": r["instances"], "actors": len(r["actors"])})

    return {"session_dir": str(session_dir),
            "source_sensor": Path(seg_dir).name,
            "palette_size": len(class_list),
            "classes": classes,
            "actor_count": len({a.get("actor_name")
                                for a in (imap.actors or {}).values()
                                if a.get("actor_name")}),
            "instance_count": len(imap.instances or {})}


def dry_run_filters(session_dir: Union[str, Path], *,
                    classes: Sequence[str] = (),
                    exclude_classes: Sequence[str] = (),
                    actors: Sequence[str] = (),
                    exclude_actors: Sequence[str] = (),
                    instances: Sequence[str] = (),
                    components: Sequence[str] = (),
                    label: Sequence[str] = (),
                    source_sensor: Optional[str] = None) -> dict:
    """Resolve the filters against the capture and say what they select. WRITES NOTHING.

    Answers "did that pattern mean what I think?" before paying for a full run —
    `--actors 'Cylinder_00*'` on the series0 capture is 56 actors (measured
    2026-08-20), and finding
    that out from the output directory is finding out too late.

    **REGISTERED, NOT RENDERED.** Every count here is over ``instance_map``
    registrations. Per the capture contract, this capture family renders only a
    fraction of its registered instances (1389 of 1427 series0 instances appear
    in no raster at all), and this function decodes no PNG, so it CANNOT promise
    box counts. A dry run that implied them would be worse than no dry run — the
    caller says so out loud, in the output.

    Selection reuses ``_keep`` rather than re-deriving the membership rule: two
    implementations of one rule only drift, and a dry run that disagrees with the
    run it previews is the one defect this feature cannot have.

    A usage error raises ``ValueError`` as the run would (the same filter and
    ``--label`` validation, and the same choice of segmentation sensor).

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session.
    classes : Sequence[str]
        ``--classes`` tokens. Default ().
    exclude_classes : Sequence[str]
        ``--exclude-classes`` tokens. Default ().
    actors : Sequence[str]
        ``--actors`` tokens. Default ().
    exclude_actors : Sequence[str]
        ``--exclude-actors`` tokens. Default ().
    instances : Sequence[str]
        ``--instances`` tokens. Default ().
    components : Sequence[str]
        ``--components`` tokens. Default ().
    label : Sequence[str]
        ``--label`` fields, validated only. Default ().
    source_sensor : Optional[str]
        The segmentation sensor to read, ``Sensor`` or ``Actor/Sensor``
        (``--source-sensor``); None takes the capture's one. Default None.

    Returns
    -------
    dict
        The capture's counts, ``filters`` (the raw and resolved record),
        ``label``, ``notes``, ``classes`` (the palette classes passing the
        class filters, with their selected instance and actor counts),
        ``actors`` (names passing the actor filters),
        ``actors_with_selected_instances`` and ``instances_selected``.
    """
    # --label is validated HERE too: a dry run exists to catch a usage error
    # before the run is paid for, and it exited 0 on `--label colour` while the
    # real run exited 1 — the one thing a preview must not do.
    label_fields = _validate_label_fields(label)
    seg_dir = _find_segmentation_dir(session_dir, source_sensor=source_sensor)
    class_list = capture_class_list(seg_dir)
    imap = read_instance_map(seg_dir)
    f = _validate_filters(class_list, imap.actors, classes=classes,
                          exclude_classes=exclude_classes,
                          exclude_actors=exclude_actors, actors_filter=actors,
                          instances_map=imap.instances,
                          instances_filter=instances, components=components)

    def _row(actor=None, cid=None, cname="", iid=None, comp=None):
        # min_pixels/min_bbox_area are not applied: they are per-PIXEL facts a
        # registration cannot answer, and guessing them here would be the
        # registered-vs-rendered error in a second costume.
        return {"actor_name": actor, "class_id": cid, "class_name": cname,
                "instance_id": iid, "component_name": comp,
                "pixels": None, "bbox_2d": None}

    def _kept(row, **axes):
        base = dict(exclude_actors=set(), exclude_classes=set(), classes=set(),
                    actors=set(), instances=set(), components=set(),
                    min_pixels=0, min_bbox_area=0)
        base.update(axes)
        return _keep(row, **base)

    class_axes = dict(exclude_classes=f.exclude_classes, classes=f.classes)
    actor_axes = dict(exclude_actors=f.exclude_actors, actors=f.actors)
    # The two per-COMPONENT axes ride with the actor axes wherever a whole
    # registration is being tested, and are absent from the palette walk below:
    # a class is not an instance and has neither an id nor a component name, so
    # feeding them there would drop every class the moment either flag is used.
    comp_axes = dict(instances=f.instances, components=f.components)

    selected: dict = {}
    n_instances = 0
    kept_actors: set = set()
    for iid, inst in (imap.instances or {}).items():
        row = _row(inst.get("actor_name") or UNKNOWN_ACTOR, inst.get("class_id"),
                   inst.get("class_name") or "", iid,
                   inst.get("component_name"))
        if not _kept(row, **class_axes, **actor_axes, **comp_axes):
            continue
        n_instances += 1
        e = selected.setdefault(inst.get("class_id"),
                                {"instances": 0, "actors": set()})
        e["instances"] += 1
        if inst.get("actor_name"):
            e["actors"].add(inst["actor_name"])
            kept_actors.add(inst["actor_name"])

    # A palette class that survives the class filters is listed even with zero
    # instances: `Truck` is a real (empty) query, not a typo, and conflating
    # "not in the palette" with "no instances here" is the exact rewrite a
    # guard already caught once.
    classes_out = []
    for c in sorted(class_list, key=lambda c: int(c["class_id"])):
        if not _kept(_row(cid=c["class_id"], cname=str(c["class_name"])),
                     **class_axes):
            continue
        e = selected.get(c["class_id"], {"instances": 0, "actors": set()})
        classes_out.append({"class_id": c["class_id"],
                            "class_name": c["class_name"],
                            "instances": e["instances"],
                            "actors": len(e["actors"])})

    all_actors = {a.get("actor_name") for a in (imap.actors or {}).values()
                  if a.get("actor_name")}
    actors_out = sorted(a for a in all_actors if _kept(_row(actor=a), **actor_axes))

    return {"session_dir": str(session_dir),
            "source_sensor": Path(seg_dir).name,
            "palette_size": len(class_list),
            "actor_count": len(all_actors),
            "instance_count": len(imap.instances or {}),
            "filters": f.record,
            "label": list(label_fields),
            "notes": f.notes,
            "classes": classes_out,
            "actors": actors_out,
            "actors_with_selected_instances": len(kept_actors),
            "instances_selected": n_instances}


# ── target listing (the selection API a future picker would render) ────────

def _first_pair(seg_dir, seg_frames, inst, d_sub, d_exts, tol, cache):
    """One matched (target_frame, seg_frame) pair, cheaply.

    Reading every seg timestamp costs one metadata file per frame (~426 on a 9p
    mount ≈ seconds). Same-clock cameras almost always match frame N to frame N or
    a close neighbour, so probe a small window first. Fall back to a full scan when
    the window misses — streams CAN be far offset (the committed SimpleScene fixture
    has seg 10-12 vs rgb 1-3), and a fast-but-wrong "no overlap" would be worse.
    """
    tgt_frames = discover_frames(inst.path, d_sub, d_exts)   # dir listing, no metadata
    if not tgt_frames:
        return None, 0
    seg_set = set(seg_frames)
    probes = tgt_frames[:5]
    for tf in probes:
        tt = capture_end_ns(inst.path, tf)        # THE join key — see _prepare_target
        for sf in (tf, tf - 1, tf + 1, tf - 2, tf + 2, tf - 3, tf + 3):  # N first
            if sf in seg_set and abs(capture_end_ns(seg_dir, sf) - tt) <= tol:
                return (tf, sf, 0), len(tgt_frames)
    if cache.get("seg_ts") is None:                          # pay the full scan once
        cache["seg_ts"] = {f: capture_end_ns(seg_dir, f) for f in seg_frames}
    seg_ts = cache["seg_ts"]
    for tf in probes:
        tt = capture_end_ns(inst.path, tf)
        sf = min(seg_ts, key=lambda s: abs(seg_ts[s] - tt))
        if abs(seg_ts[sf] - tt) <= tol:
            return (tf, sf, 0), len(tgt_frames)
    return None, len(tgt_frames)


def list_targets(session_dir: Union[str, Path],
                 tolerance_ns: Optional[int] = None,
                 source_sensor: Optional[str] = None) -> list[dict]:
    """Enumerate annotatable targets and probe alignment on the FIRST matched pair.

    Deliberately sampled: the full guard reads a pose per matched frame (~2x426
    metadata files per candidate). One pair answers "will this work?" in a moment.
    Reported as ``aligned (sampled)`` so the claim stays honest.

    Every discovered sensor is a row, the segmentation sensor included, except
    a cube: it gives one row per declared face (none when it declares no
    face), ``misaligned (metadata path)`` when the face has frames; its
    alignment is not probed. A named ``source_sensor`` limits the rows to its
    actor's sensors, the set ``--all-targets`` would then run.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session.
    tolerance_ns : Optional[int]
        Largest seg/target ``capture_end_ns`` gap, ns; None is 0. Default
        None.
    source_sensor : Optional[str]
        The segmentation sensor to read, ``Sensor`` or ``Actor/Sensor``
        (``--source-sensor``); None takes the capture's one. Default None.

    Returns
    -------
    list[dict]
        One row per target: ``target``, ``kind``, ``status`` and, when known,
        ``data_stream``, ``overlay_stream``, ``data_frames`` and ``detail``.

    Raises
    ------
    ValueError
        If the segmentation sensor has no instance frames (and when there is
        not exactly one segmentation sensor and none is named, or the named
        one is not found or not a segmentation sensor).
    """
    sensors = _capture_sensors(session_dir)       # one walk, as run_annotate
    seg_dir = _find_segmentation_dir(session_dir, sensors, source_sensor)
    seg_frames = discover_frames(seg_dir, "raw_instance", ("png",))
    if not seg_frames:
        raise ValueError(f"no instance frames under {seg_dir}/raw_instance")
    seg_cam = camera_model(seg_dir)
    tol = 0 if tolerance_ns is None else int(tolerance_ns)
    cache: dict = {}

    rows = []
    for inst in _source_scope(sensors, seg_dir, source_sensor):
        # The source segmentation sensor is NOT skipped here. This is the
        # selection API an interactive picker would render (v1 spec §8), so it
        # must offer every candidate --all-targets would run; when the two
        # diverged, a picker built on this could never offer the seg camera.
        if inst.kind == "scenecapturecube":
            from rsforge.common.config import load_sensor_config
            cfg = load_sensor_config(inst.path) or {}
            for face in (cfg.get("faces") or []):
                sub = face.get("subfolder") if isinstance(face, dict) else None
                if not sub:
                    continue
                frow = {"target": _qualified(inst), "kind": inst.kind,
                        "data_stream": sub, "overlay_stream": sub}
                n = len(discover_frames(inst.path, sub, ("png", "jpg", "jpeg")))
                frow["data_frames"] = n
                if not n:
                    frow.update(status="no data frames")
                else:
                    frow.update(status="misaligned (metadata path)")
                rows.append(frow)
            continue
        row = {"target": _qualified(inst), "kind": inst.kind}
        try:
            d_sub, d_exts, o_sub, _o_ext = _resolve_streams(inst.path, inst.kind)
        except ValueError as exc:
            row.update(status="unsupported", detail=str(exc).split(").", 1)[-1].strip())
            rows.append(row)
            continue
        row.update(data_stream=d_sub, overlay_stream=o_sub)
        try:
            pair, n = _first_pair(seg_dir, seg_frames, inst, d_sub, d_exts, tol, cache)
            row["data_frames"] = n
            if not n:
                row.update(status="no data frames")
            elif pair is None:
                row.update(status="no timestamp overlap")
            else:
                _assert_aligned(seg_dir, inst.path, seg_cam, camera_model(inst.path), [pair])
                row.update(status="aligned (sampled)")
        except ValueError as exc:
            row.update(status="not aligned", detail=str(exc).split(".")[0])
        rows.append(row)
    return rows
