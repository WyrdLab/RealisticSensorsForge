"""``instance_map.json`` reader — the **one** home for the schema-2 shape.

Capture contract §3a. The map is the segmentation sensor's registry of what the
instance raster's ``G,B`` channel means. Schema 2 (plugin commit ``b4ac2a9``,
2026-08-05) split it into two blocks:

``actors[]``
    Actor-level identity + geometry: ``actor_id``, ``actor_name``,
    ``initial_transform``, ``bounding_box_extent``, ``bounding_box_local``,
    ``registered_frame``, and an ``instance_ids`` back-reference.
``instances[]``
    One record **per labeled component** (not per actor): ``instance_id`` —
    which is what the raster carries — plus ``actor_id``, ``class_id``,
    ``class_name``, ``component_name``, the component's own
    ``bounding_box_local``, and its ``relative_transform`` (the reference pose,
    relative to the actor).

Why this lives in ``common``
---------------------------
Both the segmentation lane and fusion read this file; before this module each
had its own copy of the reader (``segmentation.core.data``,
``fusion.annotate``). Two readers of one contract is the duplication that lets a
schema change fix one consumer and silently break the other. The arrow points
**down**: lanes and fusion depend on ``common``; neither depends on the other
(ADR 0003, ADR 0002).

Why schema 1 is rejected rather than read
-----------------------------------------
Every capture written before ``b4ac2a9`` carries **silently wrong class data**:
a multi-class actor had one class written into every one of its meshes, which
the sensor's own resync heuristic then read back as an external remap and
aliased away. On the ``series0`` capture that erased class 1 (``Cylinder_30B``)
from 448 of 448 class rasters. The data is not merely old-shaped, it is
incorrect, and no consumer can repair it — so this reader fails loud instead of
producing a plausible analysis of corrupt input (owner decision, 2026-08-05).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

SCHEMA_VERSION = 2

#: Message shown when a pre-``b4ac2a9`` capture is loaded. Names the defect so
#: the reader of the traceback does not have to go find it.
_SCHEMA1_HELP = (
    "instance_map.json is schema {found} — rsforge requires schema {want}.\n"
    "Captures written before RealisticSensors commit b4ac2a9 (2026-08-05) carry "
    "silently WRONG class data: every mesh of a multi-class actor was assigned "
    "the actor's first class, and the sensor's resync heuristic then aliased the "
    "real class away for the whole recording. Such a capture cannot be repaired "
    "downstream — re-capture with a current plugin build.\n"
    "  file: {path}"
)


@dataclass(frozen=True)
class InstanceMap:
    """Parsed ``instance_map.json``. Empty when the file is absent.

    Attributes
    ----------
    schema_version : int | None
        The file's ``schema_version`` (always 2 once read); None when the file
        is absent. A present schema-2 file with no instances gives an empty
        map whose ``schema_version`` is 2.
    instance_method : str
        How the capture produced instance ids (e.g. ``"dual_pass"``); ``""``
        when absent.
    instance_unit : str
        ``"component"`` or ``"actor"``: what one instance id addresses;
        ``""`` when absent.
    actors : dict[int, dict]
        ``actor_id`` -> its ``actors[]`` record.
    instances : dict[int, dict]
        ``instance_id`` -> its ``instances[]`` record, enriched with
        ``actor_name`` and the nested ``actor`` record.
    """

    schema_version: int | None = None
    instance_method: str = ""
    instance_unit: str = ""
    actors: dict[int, dict] = field(default_factory=dict)
    instances: dict[int, dict] = field(default_factory=dict)

    def __bool__(self) -> bool:
        """Tell whether the map has any instance.

        Returns
        -------
        bool
            True when ``instances`` is non-empty.
        """
        return bool(self.instances)

    def __len__(self) -> int:
        """Return the number of instance records.

        Returns
        -------
        int
            ``len(instances)``.
        """
        return len(self.instances)

    @property
    def per_component(self) -> bool:
        """Whether ``instance_id`` addresses a component, not a whole actor.

        Single-pass captures declare ``instance_unit: "actor"``; the raster's
        ids are then actor-level and ``component_name`` is null. Read this
        rather than assuming (capture contract §3a).
        """
        return self.instance_unit == "component"

    def actor_of(self, instance_id: int) -> dict:
        """Return the ``actors[]`` record owning ``instance_id``.

        Parameters
        ----------
        instance_id : int
            A raster instance id.

        Returns
        -------
        dict
            The actor record; ``{}`` when the id or its actor is unknown.
        """
        e = self.instances.get(int(instance_id))
        return {} if e is None else e.get("actor", {})

    def instances_of(self, actor_id: int) -> list[dict]:
        """Return every component record belonging to ``actor_id``.

        Parameters
        ----------
        actor_id : int
            The actor's id.

        Returns
        -------
        list[dict]
            Its ``instances`` records, ascending by instance id; ids its
            ``instance_ids`` names but ``instances`` lacks are skipped.
        """
        return [self.instances[i] for i in
                sorted(self.actors.get(int(actor_id), {}).get("instance_ids", []))
                if i in self.instances]


def read_instance_map(sensor_dir: Union[str, Path]) -> InstanceMap:
    """Parse ``<sensor_dir>/instance_map.json``.

    An absent file yields an empty :class:`InstanceMap` — the segmentation lane
    treats the map as optional and degrades to raster-only labels. A file that
    is *present* but not schema 2 raises ``ValueError``: absent means "this
    capture has no map", schema 1 means "this capture's classes are wrong", and
    those two deserve opposite responses (failure semantics follow
    explicitness).

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The segmentation sensor's output directory.

    Returns
    -------
    InstanceMap
        The parsed map, or an empty one when the file is absent.

    Raises
    ------
    ValueError
        If the file is present but its ``schema_version`` is not 2, or is not
        valid JSON (``json.JSONDecodeError``, a ValueError, not caught).
    KeyError
        If an actor record lacks ``actor_id``, or an instance record lacks
        ``instance_id`` or ``actor_id`` (not caught).
    """  # noqa: DOC503 -- JSONDecodeError and KeyError come from json.loads / indexing
    path = Path(sensor_dir) / "instance_map.json"
    if not path.exists():
        return InstanceMap()
    data = json.loads(path.read_text())

    found = data.get("schema_version")
    if found != SCHEMA_VERSION:
        raise ValueError(_SCHEMA1_HELP.format(
            found=found if found is not None else "1 (unversioned)",
            want=SCHEMA_VERSION, path=path))

    actors = {int(a["actor_id"]): a for a in data.get("actors", [])}
    instances: dict[int, dict] = {}
    for e in data.get("instances", []):
        iid = int(e["instance_id"])
        actor = actors.get(int(e["actor_id"]), {})
        # Denormalise the actor JOIN onto the component record: consumers want a
        # human label (`actor_name`) far more often than the actor's geometry,
        # and nesting the actor keeps the two `bounding_box_local` fields — the
        # component's own and the actor's — from clobbering each other.
        instances[iid] = {**e, "actor_name": actor.get("actor_name", ""),
                          "actor": actor}

    return InstanceMap(
        schema_version=found,
        instance_method=data.get("instance_method", ""),
        instance_unit=data.get("instance_unit", ""),
        actors=actors, instances=instances)


def load_instance_map(sensor_dir: Union[str, Path]) -> dict[int, dict]:
    """Return ``{instance_id: component record}`` from ``instance_map.json``.

    The historical shape, kept because its callers index it by raster id and
    read ``actor_name`` / ``class_id`` / ``class_name``. Callers needing the
    actor blocks or ``instance_unit`` want :func:`read_instance_map`.

    Parameters
    ----------
    sensor_dir : Union[str, Path]
        The segmentation sensor's output directory.

    Returns
    -------
    dict[int, dict]
        Each record enriched with ``actor_name`` and a nested ``actor``; empty
        when no map is present. :func:`read_instance_map`'s ``ValueError``
        for a non-schema-2 file propagates.
    """
    return read_instance_map(sensor_dir).instances
