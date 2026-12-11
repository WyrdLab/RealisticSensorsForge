"""Locate every planar-RGB and LiDAR lane under a capture session.

Thin layer over ``common.sensor_discovery``. Unlike the fusion proof (which joins
exactly one LiDAR + one RGB), splat export consumes **all** posed RGB views and
**all** LiDAR sweeps in the session — every view feeds the model. Fails loud only
when there are zero RGB cameras (nothing to train on); LiDAR is optional (the
seed cloud).
"""
from __future__ import annotations

from pathlib import Path

from rsforge.common.sensor_discovery import SensorInstance, discover_sensors


def find_rgb_lanes(session_dir: str | Path) -> list[SensorInstance]:
    """List every planar RGB-camera lane (kind ``scenecapture``), sorted by path.

    The cube camera classifies as ``scenecapturecube`` (its own ``sensor_type``
    RGBCubeCamera; in old captures the shared ESensorType::RGBCamera, told apart
    by its per-face output), so it is excluded here.

    Parameters
    ----------
    session_dir : str | Path
        The capture session folder.

    Returns
    -------
    list[SensorInstance]
        The lanes; never empty.

    Raises
    ------
    ValueError
        If there is none.
    """
    lanes = [i for i in discover_sensors(session_dir) if i.kind == "scenecapture"]
    if not lanes:
        raise ValueError(f"no planar RGB camera lane found under {session_dir}")
    return lanes


def find_lidar_lanes(session_dir: str | Path) -> list[SensorInstance]:
    """List every LiDAR lane (kind ``lidar``), sorted by path.

    Parameters
    ----------
    session_dir : str | Path
        The capture session folder.

    Returns
    -------
    list[SensorInstance]
        The lanes; may be empty.
    """
    return [i for i in discover_sensors(session_dir) if i.kind == "lidar"]
