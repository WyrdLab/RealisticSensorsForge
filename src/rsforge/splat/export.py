"""Export a capture session into COLMAP + Nerfstudio splat-trainer inputs.

Walks every planar-RGB lane (each frame = one posed view) and every LiDAR lane
(accumulated into the seed cloud, each frame placed in world by its **own** pose
— G3), then writes a COLMAP manual sparse model and a Nerfstudio
``transforms.json`` into ``out_dir``. Reads only published lane output and
capture-input geometry (per-frame ``metadata`` poses, ``sensor_config``
intrinsics, LiDAR CSVs) — no lane internals (doctrine §6.3). All coordinate math
is in ``geometry.py`` (validated against the fusion chain).
"""
from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from rsforge.common.capture_reader import camera_model, pose_matrix as _pose_matrix
from rsforge.common.config import load_sensor_config
from rsforge.common.discovery import discover_frames
from rsforge.common.geometry import lidar_to_world
from rsforge.splat import colmap, discovery, nerfstudio
from rsforge.splat.geometry import (
    ue_extrinsic_to_c2w_opengl,
    ue_extrinsic_to_colmap_pose,
    ue_world_to_rh_meters,
)

# Initial colour for LiDAR-seeded points (neutral grey; 3DGS optimises colour).
_SEED_GREY = (128, 128, 128)


def _image_filename(actor: str, sensor: str, frame: int) -> str:
    """Collision-free flat name for the COLMAP/Nerfstudio image set."""
    return f"{actor}_{sensor}_{frame:06d}.png"


def _load_lidar_points(lidar_dir: Path, frame: int) -> np.ndarray:
    """First three CSV columns (x,y,z, KITTI metres) of a LiDAR frame."""
    path = lidar_dir / "raw" / f"{frame:06d}.csv"
    if not path.is_file():
        raise ValueError(f"no LiDAR point file: {path}")
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2)).reshape(-1, 3)


def _build_cameras_and_images(rgb_lanes):
    """Build the cameras, image poses and copy list of every RGB lane's frames.

    Returns (cameras, cameras_by_id, images, frames_meta, image_copies).
    """
    cameras, cameras_by_id, images, frames_meta, image_copies = [], {}, [], [], []
    img_id = 0
    for cam_id, lane in enumerate(rgb_lanes, start=1):
        cfg = load_sensor_config(lane.path) or {}
        cam = {"id": cam_id, **camera_model(lane.path)}
        cameras.append(cam)
        cameras_by_id[cam_id] = cam

        subfolder = (cfg.get("output") or {}).get("subfolder", "rgb")
        frames = discover_frames(lane.path, subfolder, ("png",))
        if not frames:
            raise ValueError(f"RGB lane {lane.path} has no frames under {subfolder}/")
        for fr in frames:
            M = _pose_matrix(lane.path, fr)
            qvec, tvec = ue_extrinsic_to_colmap_pose(M)
            c2w = ue_extrinsic_to_c2w_opengl(M)
            fname = _image_filename(lane.actor, lane.path.name, fr)
            img_id += 1
            images.append({"id": img_id, "qvec": qvec, "tvec": tvec,
                           "camera_id": cam_id, "name": fname})
            frames_meta.append({"name": f"images/{fname}", "camera_id": cam_id,
                                "c2w": c2w})
            image_copies.append((lane.path / subfolder / f"{fr:06d}.png", fname))
    return cameras, cameras_by_id, images, frames_meta, image_copies


def _build_seed_cloud(lidar_lanes, max_points: Optional[int]):
    """Accumulate all LiDAR frames into one RH-metre cloud (each by its own pose)."""
    parts = []
    for lane in lidar_lanes:
        for fr in discover_frames(lane.path, "raw", ("csv",)):
            world_ue = lidar_to_world(_load_lidar_points(lane.path, fr),
                                      _pose_matrix(lane.path, fr))
            parts.append(ue_world_to_rh_meters(world_ue))
    xyz = np.concatenate(parts) if parts else np.zeros((0, 3))
    if max_points and len(xyz) > max_points:
        # deterministic uniform decimation (no RNG -> reproducible golden)
        idx = np.unique(np.linspace(0, len(xyz) - 1, max_points).astype(int))
        xyz = xyz[idx]
    rgb = np.tile(np.array(_SEED_GREY, dtype=np.uint8), (len(xyz), 1))
    return xyz, rgb


def run_export(session_dir: str | Path, out_dir: str | Path, *,
               max_points: Optional[int] = None,
               copy_images: bool = True) -> dict:
    """Export ``session_dir`` to ``out_dir`` (COLMAP + transforms.json).

    Returns the provenance/summary record (also written to ``splat_export.json``).
    Fails loud on zero RGB lanes; warns (and emits an empty cloud) on zero LiDAR.

    Every frame of every planar RGB lane is one posed image (one PINHOLE
    camera per lane); every LiDAR CSV frame, placed by its own pose, joins the
    grey seed cloud in RH metres. Writes ``sparse/0/``, ``transforms.json``,
    ``images/`` (copies named ``<actor>_<sensor>_NNNNNN.png``, unless
    ``copy_images`` is off) and ``splat_export.json``.

    Parameters
    ----------
    session_dir : str | Path
        The capture session folder.
    out_dir : str | Path
        The output folder; created if absent.
    max_points : Optional[int]
        Cap the seed cloud by evenly spaced decimation (deterministic). Default
        None; None and 0 keep every point.
    copy_images : bool
        Copy the images into ``out_dir/images/``. Default True.

    Returns
    -------
    dict
        The record written to ``splat_export.json``: the lanes, the cameras,
        the counts, ``max_points`` and ``images_copied``.

    Raises
    ------
    ValueError
        If there is no RGB lane or an RGB lane has no frames; the capture
        readers' ValueError (a frame without a pose, a camera without
        intrinsics) propagates too.
    """  # noqa: DOC502 -- raised by discovery, the private builders and readers
    rgb_lanes = discovery.find_rgb_lanes(session_dir)
    lidar_lanes = discovery.find_lidar_lanes(session_dir)
    if not lidar_lanes:
        warnings.warn(
            f"no LiDAR lane under {session_dir}; writing an empty seed cloud "
            "(the trainer must random-initialise or run point_triangulator)",
            stacklevel=2,
        )

    cameras, cameras_by_id, images, frames_meta, image_copies = \
        _build_cameras_and_images(rgb_lanes)
    xyz, rgb = _build_seed_cloud(lidar_lanes, max_points)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if copy_images:
        images_dir = out / "images"
        images_dir.mkdir(exist_ok=True)
        for src, dst_name in image_copies:
            shutil.copy2(src, images_dir / dst_name)

    colmap.write_model(out, cameras, images, xyz, rgb)
    nerfstudio.write_transforms(out / "transforms.json", cameras_by_id, frames_meta)

    record = {
        "session_dir": str(session_dir),
        "rgb_lanes": [str(lane.path) for lane in rgb_lanes],
        "lidar_lanes": [str(lane.path) for lane in lidar_lanes],
        "world_frame": "right-handed metres (Phi: UE LH cm, Y-flip + /100)",
        "formats": ["colmap", "nerfstudio"],
        "cameras": cameras,
        "counts": {
            "cameras": len(cameras),
            "images": len(images),
            "points": int(len(xyz)),
        },
        "max_points": max_points,
        "images_copied": bool(copy_images),
    }
    (out / "splat_export.json").write_text(json.dumps(record, indent=2, sort_keys=True))
    return record
