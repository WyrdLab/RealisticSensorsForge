"""splat-seed: deterministic geometry PLY from GT depth (rung 1, spec §9).

Backprojects every valid depth pixel through its frame's OWN pose (G3) into UE
world cm, thins incrementally through a voxel-hash mean (the un-thinned cloud is
never materialized — arch review: ~300k pts/frame x hundreds of frames is
multi-GB), then writes a standard-3DGS PLY in RH metres. CPU-only, no RNG.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from rsforge.common import capture_reader as cr
from rsforge.common.config import load_sensor_config
from rsforge.common.discovery import discover_frames, filter_frame_range
from rsforge.common.sensor_discovery import discover_sensors
from rsforge.common import geometry
from rsforge.splat.gaussians import geometry_fingerprint, write_gaussian_ply
from rsforge.splat.geometry import ue_world_to_rh_meters


def seed_points_from_depth(depth_cm: np.ndarray, cam: dict, pose4x4: np.ndarray,
                           *, sensor_cfg: Optional[dict] = None,
                           stride: int = 1) -> np.ndarray:
    """Back-project one depth frame to UE world points by this frame's pose.

    Pure function (no I/O) so Tier-1 guards can drive it with synthetic maps.
    Only surface hits are kept
    (:func:`~rsforge.common.capture_reader.valid_depth_mask`).

    Parameters
    ----------
    depth_cm : np.ndarray
        (H, W) planar optical-z depth, cm.
    cam : dict
        ``fx``, ``fy``, ``cx``, ``cy``, pixels.
    pose4x4 : np.ndarray
        The frame's ``transform_matrix_4x4`` (UE row-vector convention, cm).
    sensor_cfg : Optional[dict]
        The depth sensor's config; its ``depth_config.max_depth`` caps the
        valid depths. Default None.
    stride : int
        Use only every ``stride``-th row and column. Default 1.

    Returns
    -------
    np.ndarray
        (N, 3) float32 UE world points, cm.
    """
    mask = cr.valid_depth_mask(depth_cm, sensor_cfg)
    if stride > 1:
        keep = np.zeros_like(mask)
        keep[::stride, ::stride] = True
        mask = mask & keep
    vv, uu = np.nonzero(mask)
    if len(vv) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = np.asarray(depth_cm)[vv, uu].astype(np.float64)
    optical = geometry.backproject_depth(z, uu, vv,
                                         cam["fx"], cam["fy"], cam["cx"], cam["cy"])
    world = geometry.transform_points(geometry.optical_to_ue_camera(optical), pose4x4)
    return world.astype(np.float32)


class VoxelAccumulator:
    """Incremental voxel-hash mean. Order-independent (sums), memory O(voxels).

    Points are binned by ``floor(p / voxel_cm)``; each voxel keeps its sum and
    count.

    Parameters
    ----------
    voxel_cm : float
        The voxel edge, cm.

    Raises
    ------
    ValueError
        If ``voxel_cm`` is not positive.
    """

    def __init__(self, voxel_cm: float):
        if voxel_cm <= 0:
            raise ValueError(f"voxel_cm must be > 0, got {voxel_cm}")
        self.voxel_cm = float(voxel_cm)
        self._sums: dict[bytes, np.ndarray] = {}
        self._counts: dict[bytes, int] = {}

    def add(self, points_cm: np.ndarray) -> None:
        """Add points to their voxels' sums.

        Parameters
        ----------
        points_cm : np.ndarray
            (N, 3) points, cm.

        Returns
        -------
        None
            Nothing; the sums are updated.
        """
        if len(points_cm) == 0:
            return
        pts = np.asarray(points_cm, dtype=np.float64)
        keys = np.floor(pts / self.voxel_cm).astype(np.int64)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        sums = np.zeros((len(uniq), 3))
        np.add.at(sums, inv, pts)
        counts = np.bincount(inv, minlength=len(uniq))
        for k, s, c in zip(uniq, sums, counts):
            kb = k.tobytes()
            if kb in self._sums:
                self._sums[kb] += s
                self._counts[kb] += int(c)
            else:
                self._sums[kb] = s.copy()
                self._counts[kb] = int(c)

    def __len__(self) -> int:
        """Count the occupied voxels.

        Returns
        -------
        int
            The number of voxels holding at least one point.
        """
        return len(self._sums)

    def centroids_cm(self) -> np.ndarray:
        """Return each voxel's mean point.

        Ordered by the bytes of the voxel key: deterministic regardless of
        insertion order, though not spatial.

        Returns
        -------
        np.ndarray
            (V, 3) float32, cm; (0, 3) when empty.
        """
        if not self._sums:
            return np.zeros((0, 3), dtype=np.float32)
        out = np.stack([self._sums[k] / self._counts[k] for k in sorted(self._sums)])
        return out.astype(np.float32)


def run_seed(session_dir: str | Path, out_dir: str | Path, *, voxel_cm: float = 5.0, stride: int = 1,
             start: Optional[int] = None, end: Optional[int] = None,
             max_frames: int = 0, scale_factor: float = 0.5,
             opacity: float = 0.9) -> dict:
    """Seed a geometry PLY from every depth sensor across ALL actors (spec §9).

    Walks kind=="depth" sensors (multi-actor day one), accumulates each frame by
    its own pose, writes ``seed.ply`` (RH metres; gaussian scale =
    ``scale_factor * voxel_cm``, converted to metres) + ``splat_seed_summary.json``
    carrying the geometry fingerprint and content stats (the golden pins content
    through the summary — arch review #5). Returns the summary record.

    Parameters
    ----------
    session_dir : str | Path
        The capture session folder.
    out_dir : str | Path
        The output folder; created if absent.
    voxel_cm : float
        The thinning voxel's edge, cm. Default 5.0.
    stride : int
        Pixel stride before back-projection. Default 1.
    start : Optional[int]
        The first frame (inclusive). Default None.
    end : Optional[int]
        The last frame (inclusive). Default None.
    max_frames : int
        The most frames per sensor, the first after the range cut; 0 for all.
        Default 0.
    scale_factor : float
        The gaussians' scale as a fraction of ``voxel_cm``. Default 0.5.
    opacity : float
        The gaussians' opacity, in (0, 1). Default 0.9.

    Returns
    -------
    dict
        The record written to ``splat_seed_summary.json``.

    Raises
    ------
    ValueError
        If there is no depth sensor; also from the PLY writer (opacity, scale)
        and the capture readers.
    """
    depth_sensors = [s for s in discover_sensors(session_dir) if s.kind == "depth"]
    if not depth_sensors:
        raise ValueError(f"no depth sensor found under {session_dir}")

    acc = VoxelAccumulator(voxel_cm)
    per_sensor, n_frames, n_raw = [], 0, 0
    for s in depth_sensors:
        frames = filter_frame_range(discover_frames(s.path, "raw", ("exr",)),
                                    start, end, max_frames)
        if not frames:
            per_sensor.append({"actor": s.actor, "sensor": s.path.name, "frames": []})
            continue
        cam = cr.camera_model(s.path)
        cfg = load_sensor_config(s.path)
        for fr in frames:
            depth = cr.load_exr_channel(s.path / "raw" / f"{fr:06d}.exr")
            pts = seed_points_from_depth(depth, cam, cr.pose_matrix(s.path, fr),
                                         sensor_cfg=cfg, stride=stride)
            n_raw += len(pts)
            acc.add(pts)
        n_frames += len(frames)
        per_sensor.append({"actor": s.actor, "sensor": s.path.name, "frames": frames})

    xyz_cm = acc.centroids_cm()
    xyz_m = ue_world_to_rh_meters(xyz_cm) if len(xyz_cm) else np.zeros((0, 3))
    fp = geometry_fingerprint(xyz_m)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_gaussian_ply(out / "seed.ply", xyz_m,
                       scale_m=scale_factor * voxel_cm / 100.0, opacity=opacity)

    bounds_m = ([[float(v) for v in xyz_m.min(axis=0)],
                 [float(v) for v in xyz_m.max(axis=0)]] if len(xyz_m) else None)
    record = {
        "source_dir": str(session_dir),      # key name matches harness volatile-strip
        "world_frame": "right-handed metres (Phi: UE LH cm, Y-flip + /100)",
        "geometry_fingerprint": fp,
        "params": {"voxel_cm": voxel_cm, "stride": stride, "start": start,
                   "end": end, "max_frames": max_frames,
                   "scale_factor": scale_factor, "opacity": opacity},
        "sensors": per_sensor,
        "counts": {"sensors": len(depth_sensors), "frames": n_frames,
                   "raw_points": int(n_raw), "points": fp["count"]},
        "bounds_m": bounds_m,
    }
    (out / "splat_seed_summary.json").write_text(
        json.dumps(record, indent=2, sort_keys=True))
    return record
