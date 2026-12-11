"""Which sensors: capture discovery, the segmentation source, and target selection.

Part of ``fuse-annotate`` (:mod:`rsforge.fusion.annotate` is the orchestrator).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

from rsforge.common.output_paths import ANALYSIS_DIRNAME
from rsforge.common.sensor_discovery import SensorInstance, discover_sensors
from rsforge.fusion.annotate_streams import _KIND_STREAMS


def _capture_sensors(session_dir) -> list:
    """``discover_sensors`` with the capture's OWN analysis output pruned.

    Discovery already refuses to descend into a sensor dir, which bounds the
    walk over capture DATA. It does not prune ``analysis_output/`` unless the
    caller asks -- and that directory sits inside the capture, holds everything
    every previous lane and fusion run wrote, and is where fuse-annotate's own
    default ``-o`` points (``common/output_paths.py``). So each run walked the
    output of every run before it, and grew its own startup cost.

    Measured 2026-08-21 on the 447-frame series0 capture: ``analysis_output``
    is 37,674 of the tree's 42,615 entries -- 88% -- and the three walks a
    default run makes cost 4.567 s unpruned against 0.623 s pruned. On the
    owner's 100k-frame server capture a bare ``find`` over that directory did
    not finish in five minutes, and the run spent 20+ minutes before printing
    its first line.

    ``run_all_analysis`` has always passed ``exclude`` here
    (run_all_analysis.py:296); fusion never did. This closes that gap without
    touching ``discover_sensors``'s signature, which is a PUBLISHED surface
    with an out-of-repo caller (rsviewer) -- the ``exclude`` parameter already
    existed and is simply now used.
    """
    return discover_sensors(session_dir,
                            exclude=[Path(session_dir) / ANALYSIS_DIRNAME])


def _find_segmentation_dir(session_dir, instances=None,
                           source_sensor: Optional[str] = None) -> Path:
    """Find the segmentation sensor whose boxes the run draws.

    With ``source_sensor`` (``--source-sensor``) it is that sensor, resolved by
    :func:`_resolve_name`'s rule (exactly one match, never a guess) and refused
    when it is not a segmentation sensor. Without it, the capture's one
    segmentation sensor; a capture with several (one per sensor set) is refused,
    and the message ends with the way out: the candidates, named as
    ``--source-sensor`` takes them.
    """
    if instances is None:
        instances = _capture_sensors(session_dir)
    segs = [i for i in instances if i.kind == "segmentation"]
    if source_sensor is not None:
        try:
            inst = _resolve_name(instances, source_sensor, session_dir)
        except ValueError as exc:
            # Prefixed: the same message from --target-sensor would not say
            # which of the two flags it is about.
            raise ValueError(f"--source-sensor: {exc}") from None
        if inst.kind != "segmentation":
            raise ValueError(
                f"--source-sensor {source_sensor!r} is {_qualified(inst)}, a "
                f"{inst.kind} sensor, not a segmentation sensor; the "
                f"segmentation sensors under {session_dir}: "
                f"{sorted(_qualified(i) for i in segs)}")
        return inst.path
    if not segs:
        raise ValueError(f"no segmentation sensor found under {session_dir}")
    if len(segs) > 1:
        raise ValueError(f"multiple segmentation sensors under {session_dir}: "
                         f"{[str(s.path) for s in segs]}; name one with "
                         "--source-sensor <Actor>/<Sensor>: "
                         f"{sorted(_qualified(i) for i in segs)}")
    return segs[0].path


def _source_scope(instances, seg_dir, source_sensor: Optional[str]) -> list:
    """List the sensors a run may annotate: all of them, or the source actor's.

    Without ``--source-sensor``, every sensor -- the rule before the option
    existed. With it, only the sensors of the segmentation sensor's own actor:
    a capture with two sensor sets has one segmentation sensor per set, and
    boxes from one set's segmentation drawn on another set's camera would be
    wrong. ``seg_dir`` is one of ``instances`` (both come from one discovery).
    """
    if source_sensor is None:
        return list(instances)
    actor = _source_actor(instances, seg_dir)
    return [i for i in instances if i.actor == actor]


def _source_actor(instances, seg_dir) -> str:
    """Name the actor that owns the segmentation sensor at ``seg_dir``.

    ``seg_dir`` must be one of the discovered paths as discovery spelled it
    (:func:`_find_segmentation_dir` returns one). The match is by path, so a
    library caller passing the same folder by a relative or symlinked path
    gets an error that names it, not a bare ``StopIteration``.
    """
    for i in instances:
        if i.path == Path(seg_dir):
            return i.actor
    raise ValueError(f"segmentation folder {seg_dir} is not one of the "
                     "discovered sensors (pass the path _find_segmentation_dir "
                     f"returns); discovered: {sorted(str(i.path) for i in instances)}")


def _qualified(inst) -> str:
    """``Actor/Sensor`` — the capture's own addressing (contract §1)."""
    return f"{inst.actor}/{inst.path.name}"


def _resolve_name(instances, name: str, session_dir):
    """Resolve ``Sensor`` or ``Actor/Sensor`` to exactly ONE sensor. Never guesses.

    A bare name matching two actors is an error, not a silent first-pick: MultiCamera
    puts an identically-named SceneCaptureSensor on each actor, and picking one would
    annotate the wrong viewpoint and clobber the other's output.
    """
    if "/" in name:
        actor, sensor = name.split("/", 1)
        matches = [i for i in instances if i.actor == actor and i.path.name == sensor]
    else:
        matches = [i for i in instances if i.path.name == name]
    if not matches:
        raise ValueError(f"no sensor {name!r} under {session_dir}; available: "
                         f"{sorted(_qualified(i) for i in instances)}")
    if len(matches) > 1:
        raise ValueError(f"{name!r} is ambiguous across actors: "
                         f"{sorted(_qualified(i) for i in matches)}. "
                         "Qualify it as <Actor>/<Sensor>.")
    return matches[0]


def _annotatable(instances, seg_dir) -> list:
    """List the `--all-targets` candidates.

    They are the known planar kinds + the cube camera (its faces are
    per-stream targets) — INCLUDING the source segmentation sensor.

    ``seg_dir`` is kept in the signature (callers pass it) but no longer filters.
    The v1 spec §8 excluded it, reasoning "boxes on its own colorized image are
    what the seg lane already draws". That is TRUE of images — the seg lane's
    ``renderers/frames.py`` really does draw instance boxes and labels — but it
    was never reasoned about for LABEL FILES, which are the point of the ML
    export. A consumer training on annotations/ wants the seg camera's rows as
    much as any other camera's. Corrected in the spec rather than contradicted
    silently (plan 2026-08-19 task 7).
    """
    return [i for i in instances
            if (i.kind in _KIND_STREAMS or i.kind == "scenecapturecube")]


def _expand_units(targets, target_stream, overlay_stream) -> list[tuple]:
    """``(inst, target_stream, overlay_stream)`` work units.

    A cube face is a stream (spec §7): a cube target with no explicit
    ``--target-stream`` expands to every face its sensor_config declares — one
    rule for --all-targets and for an explicitly named cube. Other sensors pass
    through unchanged.
    """
    from rsforge.common.config import load_sensor_config

    units = []
    for inst in targets:
        if inst.kind == "scenecapturecube" and not target_stream:
            cfg = load_sensor_config(inst.path) or {}
            subs = [f["subfolder"] for f in (cfg.get("faces") or [])
                    if isinstance(f, dict) and f.get("subfolder")]
            if not subs:
                raise ValueError(f"{_qualified(inst)} declares no faces[] streams")
            units += [(inst, s, overlay_stream or s) for s in subs]
        else:
            units.append((inst, target_stream, overlay_stream))
    return units


def select_targets(session_dir: Union[str, Path], seg_dir: Union[str, Path],
                   target_sensors: Sequence[str] = (), all_targets: bool = False,
                   instances: Optional[list[SensorInstance]] = None,
                   source_sensor: Optional[str] = None):
    """Select the targets, and say whether a guard failure is fatal.

    Default = the planar RGB camera **iff exactly one exists** — a named convention
    (the human-viewable reference modality), not an arbitrary first-found pick. Zero
    or many => the human chooses, and we show them the candidates.

    A named ``source_sensor`` bounds all three by its actor: ``all_targets`` and
    the default look at that actor's cameras only, and a named target on another
    actor is refused. Names still resolve across the whole capture, so such a
    target is refused for what it is rather than reported missing.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session (discovered when ``instances`` is None, and
        named in messages).
    seg_dir : Union[str, Path]
        The segmentation sensor; it bounds the selection only when
        ``source_sensor`` is given.
    target_sensors : Sequence[str]
        Names, each ``Sensor`` or ``Actor/Sensor``, resolved to exactly one
        sensor. Default ().
    all_targets : bool
        Every annotatable camera, the segmentation sensor included. Default
        False.
    instances : Optional[list[SensorInstance]]
        The run's discovery result; None discovers again. Default None.
    source_sensor : Optional[str]
        The ``--source-sensor`` name that chose ``seg_dir``, or None when the
        capture's one segmentation sensor was taken. Default None.

    Returns
    -------
    tuple
        ``(targets, explicit)``: the sensor instances, and True when they
        were named or are the one default camera (a failure is then an
        error), False under ``all_targets`` (a failure is a skip).

    Raises
    ------
    ValueError
        If ``all_targets`` and ``target_sensors`` are both given,
        ``all_targets`` finds nothing, a name matches no sensor or several,
        a named target is on another actor than a named ``source_sensor``,
        ``seg_dir`` is not one of the discovered sensors (with
        ``source_sensor``; matched by path as discovery spells it), or the
        default finds no planar RGB camera or more than one (the
        message says "two" for any number over one).
    """
    if instances is None:
        instances = _capture_sensors(session_dir)
    if all_targets and target_sensors:
        raise ValueError("--all-targets and --target-sensor are mutually exclusive")
    scope = _source_scope(instances, seg_dir, source_sensor)
    # Where the messages say the search looked: unchanged without the option.
    where = (f"{session_dir}" if source_sensor is None else
             f"actor {_source_actor(instances, seg_dir)!r} (the --source-sensor's)")

    if all_targets:
        targets = _annotatable(scope, seg_dir)
        if not targets:
            raise ValueError(f"no annotatable camera under {where}")
        return targets, False           # discovery: guard failures are expected -> skip

    if target_sensors:
        named = [_resolve_name(instances, n, session_dir) for n in target_sensors]
        if source_sensor is not None:
            actor = _source_actor(instances, seg_dir)
            for t in named:
                if t.actor != actor:
                    raise ValueError(
                        f"--target-sensor {_qualified(t)} is on actor "
                        f"{t.actor!r}, but --source-sensor {source_sensor!r} is "
                        f"on actor {actor!r}: boxes from one actor's "
                        "segmentation drawn on another actor's camera would be "
                        f"wrong. Name a camera of {actor!r}, or run once per "
                        "actor with that actor's own --source-sensor.")
        return named, True

    cams = [i for i in scope if i.kind == "scenecapture"]
    if len(cams) == 1:
        return cams, True               # a contract of one: its failure must be loud
    cands = sorted(_qualified(i) for i in _annotatable(scope, seg_dir))
    if not cams:
        raise ValueError(
            f"no planar RGB camera under {where}. Annotatable targets: {cands}. "
            "Pass --target-sensor <name>, or --all-targets.")
    # FIXME: says "two RGB cameras" for any count over one; the list that
    # follows has them all.
    raise ValueError(
        f"ambiguous default — two RGB cameras: {sorted(_qualified(i) for i in cams)}. "
        "Qualify with --target-sensor <Actor>/<Sensor>, or use --all-targets.")
