"""Structure-based sensor discovery, shared by run-all and the fusion module.

A **sensor instance** is any directory containing ``sensor_config.json`` (the
C++ exporter writes one per sensor when ``export_sensor_config`` is on). The
export path is always ``<base>/<Actor>/<Sensor>`` (capture-input contract §1),
so a sensor dir's parent is its actor. ``<base>`` is either the capture root
(independently-controlled sensors) or a controller/group folder such as
``SensorSystem/`` (session-recorded sensors); both shapes can coexist. Discovery
is therefore **by structure, never by fixed depth or folder name** (contract §1)
— folder names are renameable, and captures from before the thermal host project's export-contract fixes (2026-09-25)
stripped numeric/Blueprint suffixes (a host is now its RS_Name or full FName, a
sensor its full component name).

Sensors are classified by ``sensor_config.json``'s ``sensor_type``, not the
folder name. RS writes the bare enum name (``"RGBCamera"``, ``"RGBCubeCamera"``,
``"DepthCamera"``, …), and each sensor's own name maps to one canonical
``kind``; ``Custom`` and ``None`` have no kind, so a config carrying one is
warned about and skipped like any unknown type. Old
captures wrote the C++-prefixed name (``"ESensorType::LiDAR"``) and are still
read: the prefix is dropped, old depth is ``RGBDepthCamera``, and old
``ESensorType::RGBCamera`` was shared by the planar SceneCapture (publishes
``rgb/``) and the cube camera (publishes per-face ``rgb_<Face>/``), so that one
value alone is resolved by a structural tiebreak.

``discover_sensors(path)`` accepts **any** entry level — a single sensor dir, an
actor dir, a controller/group dir, or a whole session root — and returns the
sensor instances beneath it. Anything that cannot be classified (unreadable
config, unknown ``sensor_type``) is **warned about, not silently absorbed**, so
malformed or hand-moved data is surfaced rather than masked.
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

SENSOR_CONFIG = "sensor_config.json"

#: Directories between ``on_progress`` callbacks. Small captures never reach it,
#: so ordinary callers see a single completion call; a large tree gets a
#: heartbeat it can report.
PROGRESS_INTERVAL = 1000

# Bare ESensorType name (after the ``::`` an old capture carries) -> canonical
# kind. Old data, not old code: RGBDepthCamera is how old captures name depth,
# and an old prefixed RGBCamera never reaches this table (see _classify).
TYPE_TO_KIND = {
    "DVSCamera":         "dvs",
    "DepthCamera":       "depth",
    "RGBDepthCamera":    "depth",              # old captures
    "IMU":               "imu",
    "LiDAR":             "lidar",
    "OpticalFlowCamera": "flow",
    "SemanticCamera":    "segmentation",
    "ThermalCamera":     "thermal",
    "RGBCamera":         "scenecapture",
    "RGBCubeCamera":     "scenecapturecube",
}

# The one value old captures gave two sensors: the planar camera AND the cube.
_OLD_SHARED_RGB = "ESensorType::RGBCamera"


@dataclass(frozen=True)
class SensorInstance:
    """One discovered sensor: its dir, owning actor, raw type, canonical kind.

    Attributes
    ----------
    path : Path
        The sensor dir (the one holding ``sensor_config.json``).
    actor : str
        The sensor dir's parent's name (contract: ``<base>/<Actor>/<Sensor>``).
    sensor_type : str
        The raw ``sensor_type``: ``"LiDAR"``, or an old capture's
        ``"ESensorType::LiDAR"``.
    kind : str
        The canonical kind: dvs, depth, imu, lidar, flow, segmentation,
        thermal, scenecapture or scenecapturecube.
    """

    path: Path
    actor: str          # the sensor dir's parent (contract: <base>/<Actor>/<Sensor>)
    sensor_type: str    # raw: "LiDAR", or an old capture's "ESensorType::LiDAR"
    kind: str           # canonical: dvs/depth/imu/lidar/flow/segmentation/
    #                     thermal/scenecapture/scenecapturecube


def _read_sensor_type(sensor_dir: Path) -> Optional[str]:
    """Return the config's ``sensor_type`` string, or None when it cannot be read.

    None covers every shape that is not a JSON object with a string
    ``sensor_type``: an unreadable file, bytes that are not UTF-8, invalid JSON,
    a JSON array or scalar, a non-string type. The caller warns and skips on
    None, so one malformed file costs its own sensor, never the walk. Until
    2026-10-26 a decode error, a non-object and a non-string type each RAISED
    out of discover_sensors instead (the text was read in the locale encoding
    and only JSONDecodeError was caught).
    """
    try:
        cfg = json.loads((sensor_dir / SENSOR_CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError):   # ValueError: JSONDecodeError, UnicodeDecodeError
        return None
    stype = cfg.get("sensor_type") if isinstance(cfg, dict) else None
    return stype if isinstance(stype, str) else None


def _bare_type(sensor_type: str) -> str:
    """Strip an old capture's prefix: ``ESensorType::LiDAR`` -> ``LiDAR``."""
    return sensor_type.split("::")[-1] if sensor_type else sensor_type


def _classify(sensor_dir: Path, sensor_type: str) -> Optional[str]:
    """Map a sensor_type to a canonical kind.

    NOTE: the decision is on the RAW value. Only the old prefixed
    ``ESensorType::RGBCamera`` is ambiguous and goes to the folder tiebreak; a
    bare ``RGBCamera`` is the planar camera by its type alone (the cube writes
    ``RGBCubeCamera``). Stripping the prefix first would send a new flat camera
    through the tiebreak. Pinned by
    ``test_new_format_rgbcamera_is_the_flat_camera_without_a_folder_tiebreak``.
    """
    if sensor_type == _OLD_SHARED_RGB:
        if (sensor_dir / "rgb").is_dir():
            return "scenecapture"
        if any(c.is_dir() and c.name.startswith("rgb_") for c in sensor_dir.iterdir()):
            return "scenecapturecube"
        return None  # RGBCamera but neither planar nor cube output present
    return TYPE_TO_KIND.get(_bare_type(sensor_type))


def discover_sensors(path: Union[str, Path], *, warn: bool = True,
                     on_progress: Optional[Callable[[int, int], None]] = None,
                     exclude: Optional[Iterable[Union[str, Path]]] = None,
                     ) -> list[SensorInstance]:
    """Find and classify every sensor instance at or beneath ``path``.

    ``path`` may be a single sensor dir, an actor dir, a controller/group dir, or
    a session root — discovery keys on ``sensor_config.json`` presence, so the
    entry level does not matter. Returns instances sorted by path. Unclassifiable
    dirs are warned about (``warn=True``) and skipped: a missing or
    non-string ``sensor_type``, a config that is not UTF-8, not valid JSON or
    not a JSON object, or an unknown type. The walk continues past them.

    **The walk stops at a sensor dir and does not enter its subtree.** A sensor's
    children are its output streams (``raw/``, ``metadata/``, ``rgb_<Face>/``, …),
    never another sensor, because the export path is ``<base>/<Actor>/<Sensor>``
    (contract §1). This is the same rule discovery has always applied at depth 0
    — an entry path that is itself a sensor dir returned ``[root]`` and was never
    searched further — now applied at every depth. It is what bounds the cost: an
    unbounded walk stats every frame file in the capture, which on a 27,900-frame
    capture over NFS was measured at 43 seconds of silence before the first lane
    started, and locally at 107 ms against 0.5 ms for the bounded walk over a
    108k-path tree (identical results). Pinned by
    ``test_discovery_does_not_descend_below_a_sensor_dir``.

    Parameters
    ----------
    path : Union[str, Path]
        The entry point, at any of the four supported levels.
    warn : bool
        Emit a warning for a dir that cannot be classified. Default True.
    on_progress : Optional[Callable[[int, int], None]]
        ``callable(dirs_scanned, sensors_found)``, invoked every
        :data:`PROGRESS_INTERVAL` directories and once when the walk finishes.
        Exists so a long scan is distinguishable from a hang. Default None.
    exclude : Optional[Iterable[Union[str, Path]]]
        Paths whose subtrees are not searched (compared resolved). run-all
        passes its own output directory: that defaults to ``<capture>/
        analysis_output``, so it sits INSIDE the tree being scanned and a
        re-run would otherwise enumerate every frame a previous run
        rendered — which is most of the files present, and exactly the
        situation (a re-run over populated output) that made the scan slow
        enough to look like a hang. Nothing under a lane's output is a
        sensor. Default None.

    Returns
    -------
    list[SensorInstance]
        The classified instances, sorted by path.

    Raises
    ------
    ValueError
        If ``path`` is not an existing directory.
    """
    root = Path(path)
    if not root.is_dir():
        raise ValueError(f"path does not exist or is not a directory: {path}")

    excluded = {Path(p).resolve() for p in (exclude or ())}

    sensor_dirs: list[Path] = []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        scanned += 1
        here = Path(dirpath)
        if SENSOR_CONFIG in filenames and (here / SENSOR_CONFIG).is_file():
            sensor_dirs.append(here)
            dirnames[:] = []          # do not descend into a sensor's own output
        elif excluded:
            # Resolve only the children about to be descended into; after the
            # prune above there are few of them.
            dirnames[:] = [d for d in dirnames
                           if (here / d).resolve() not in excluded]
        if on_progress is not None and scanned % PROGRESS_INTERVAL == 0:
            on_progress(scanned, len(sensor_dirs))
    sensor_dirs.sort()
    if on_progress is not None:
        on_progress(scanned, len(sensor_dirs))

    instances: list[SensorInstance] = []
    for d in sensor_dirs:
        stype = _read_sensor_type(d)
        if not stype:
            if warn:
                warnings.warn(f"{d}: {SENSOR_CONFIG} missing/unreadable sensor_type; skipping",
                              stacklevel=2)
            continue
        kind = _classify(d, stype)
        if kind is None:
            if warn:
                warnings.warn(f"{d}: unrecognized sensor_type {stype!r}; skipping "
                              "(not a known sensor, or malformed/moved data)",
                              stacklevel=2)
            continue
        instances.append(SensorInstance(path=d, actor=d.parent.name,
                                         sensor_type=stype, kind=kind))
    return instances


def actor_names(instances: list[SensorInstance]) -> list[str]:
    """Return the distinct actor names among the instances.

    Parameters
    ----------
    instances : list[SensorInstance]
        Instances from :func:`discover_sensors`.

    Returns
    -------
    list[str]
        The actor names, sorted, each once.
    """
    return sorted({i.actor for i in instances})
