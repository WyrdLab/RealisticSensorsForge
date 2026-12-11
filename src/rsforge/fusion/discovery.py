"""Locate the LiDAR and planar-RGB sensor directories under a capture session.

Thin fusion-side layer over the shared structure-based discovery in
``common.sensor_discovery`` (which finds sensors by ``sensor_config.json`` and
classifies them by ``sensor_type``, never by folder name or fixed depth —
capture contract §1). The fusion proof joins exactly one LiDAR + one planar RGB,
so its two finders fail loud on zero or many; ``find_kind_dirs`` lists every
sensor of one kind, for a caller that chooses among them (cam-cam).
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

from rsforge.common.output_paths import ANALYSIS_DIRNAME
from rsforge.common.sensor_discovery import discover_sensors


def _sensors(session_dir):
    """Discovery with the capture's own analysis_output pruned.

    Same defect, same cure as ``annotate_targets._capture_sensors`` -- swept here
    because a walk that does not prune the output directory re-enumerates
    every file every previous run wrote. Not the path the 2026-08-21
    server stall was on (that was fuse-annotate), but identical in shape.
    """
    return discover_sensors(session_dir,
                            exclude=[Path(session_dir) / ANALYSIS_DIRNAME])


def find_kind_dirs(session_dir: Union[str, Path], kind: str) -> list[Path]:
    """List the sensor directories of one kind under ``session_dir``.

    The kind is ``sensor_config.json``'s ``sensor_type`` classified by
    :func:`~rsforge.common.sensor_discovery.discover_sensors`, not the files
    a sensor writes: thermal and flow write ``raw/*.exr`` like depth does, and
    depth and DVS write ``rgb/*.png`` like the planar camera does. The one
    exception is the classifier's own: an OLD capture's shared
    ``ESensorType::RGBCamera`` is ``scenecapture`` when the sensor has
    ``rgb/`` and ``scenecapturecube`` when it has ``rgb_<Face>/``. A sensor
    whose config cannot be classified is warned about and skipped.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session; its ``analysis_output/`` is not searched.
    kind : str
        A canonical kind (``SensorInstance.kind``): ``depth``,
        ``scenecapture``, ``lidar``, ...

    Returns
    -------
    list[Path]
        The matching sensor directories, in discovery's sorted order.
    """
    return [i.path for i in _sensors(session_dir) if i.kind == kind]


def _find_one_kind(session_dir, kind: str, label: str) -> Path:
    matches = find_kind_dirs(session_dir, kind)
    if not matches:
        raise ValueError(f"no {label} sensor found under {session_dir}")
    if len(matches) > 1:
        raise ValueError(
            f"multiple {label} sensors found under {session_dir}; the proof joins "
            f"exactly one pair: {[str(m) for m in matches]}"
        )
    return matches[0]


def find_lidar_dir(session_dir: Union[str, Path]) -> Path:
    """Find the single LiDAR sensor directory under the session.

    Raises ``ValueError`` (from the shared helper) when there is none or more
    than one.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session.

    Returns
    -------
    Path
        The LiDAR sensor directory.
    """
    return _find_one_kind(session_dir, "lidar", "LiDAR")


def find_rgb_dir(session_dir: Union[str, Path]) -> Path:
    """Find the single planar RGB-camera sensor directory under the session.

    The cube camera classifies as ``scenecapturecube`` (its own ``sensor_type``
    RGBCubeCamera; in old captures the shared ESensorType::RGBCamera, told apart
    by its per-face output), so filtering on the ``scenecapture`` kind already
    excludes it. Fails loud (``ValueError``) if zero or many.

    Parameters
    ----------
    session_dir : Union[str, Path]
        The capture session.

    Returns
    -------
    Path
        The planar RGB sensor directory.
    """
    return _find_one_kind(session_dir, "scenecapture", "planar RGB")
