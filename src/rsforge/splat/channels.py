"""splat-channels: assigned per-modality channels on any standard splat PLY.

Rung-1 mechanism (spec §5): project gaussian centers through each paired
frame's own pose; visibility = z-test against the SAME-RIG GT depth map in UE
CENTIMETRES (PLY metres converted once via inverse Phi — arch review: the
silent-100x vector); sample the modality pixel; aggregate (categorical: vote;
continuous: mean+variance). Deterministic, CPU-only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from rsforge.common import capture_reader as cr
from rsforge.common.config import load_sensor_config
from rsforge.common.discovery import discover_frames
from rsforge.common.sensor_discovery import discover_sensors
from rsforge.common import geometry
from rsforge.splat.gaussians import (check_fingerprint, geometry_fingerprint,
                                     read_gaussian_ply, write_gaussian_ply)
from rsforge.splat.geometry import rh_meters_to_ue_world


def _pixel_indices(proj: dict, mask: np.ndarray, width: int, height: int):
    """Integer pixel coords for masked projections (floor; in_frame guarantees range)."""
    u = np.clip(np.floor(proj["u"][mask]).astype(int), 0, width - 1)
    v = np.clip(np.floor(proj["v"][mask]).astype(int), 0, height - 1)
    return u, v


def visible_mask(xyz_world_cm: np.ndarray, depth_cm: np.ndarray,
                 depth_pose4x4: np.ndarray, depth_cam: dict, *,
                 sensor_cfg: Optional[dict] = None,
                 z_tol_frac: float = 0.01, z_tol_min_cm: float = 2.0) -> np.ndarray:
    """Mark the gaussians lying ON the surface this depth frame observed.

    Projects centers into the depth camera; accepts ``|z - depth[v,u]| <=
    max(z_tol_min_cm, z_tol_frac*z)``. Rejects occluded (z >> map) AND floating
    (z << map) gaussians: an assigned sample must come from a view that actually
    saw that surface point. A depth pixel that is not a surface hit
    (:func:`~rsforge.common.capture_reader.valid_depth_mask`) accepts nothing.

    Parameters
    ----------
    xyz_world_cm : np.ndarray
        (N, 3) gaussian centres, UE world cm.
    depth_cm : np.ndarray
        (H, W) the depth frame, planar optical-z cm.
    depth_pose4x4 : np.ndarray
        The depth frame's ``transform_matrix_4x4``.
    depth_cam : dict
        The depth camera's ``fx``, ``fy``, ``cx``, ``cy``, ``width`` and
        ``height``.
    sensor_cfg : Optional[dict]
        The depth sensor's config (its ``max_depth``). Default None.
    z_tol_frac : float
        The tolerance as a fraction of z. Default 0.01.
    z_tol_min_cm : float
        The tolerance's floor, cm. Default 2.0.

    Returns
    -------
    np.ndarray
        (N,) bool.
    """
    proj = geometry.project_world_to_rgb(xyz_world_cm, depth_pose4x4, depth_cam,
                                         depth_cam["width"], depth_cam["height"])
    ok = proj["in_frame"].copy()
    if not ok.any():
        return ok
    u, v = _pixel_indices(proj, ok, depth_cam["width"], depth_cam["height"])
    d = np.asarray(depth_cm)[v, u]
    z = proj["depth"][ok]
    tol = np.maximum(z_tol_min_cm, z_tol_frac * z)
    hit = cr.valid_depth_mask(d, sensor_cfg) & (np.abs(z - d) <= tol)
    out = np.zeros_like(ok)
    out[np.nonzero(ok)[0][hit]] = True
    return out


def sample_frame(xyz_world_cm: np.ndarray, image: np.ndarray,
                 mod_pose4x4: np.ndarray, mod_cam: dict,
                 vis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample the modality image at each visible gaussian's projected pixel.

    A gaussian is sampled when ``vis`` is set and it projects inside this
    image, at the pixel its projection floors to.

    Parameters
    ----------
    xyz_world_cm : np.ndarray
        (N, 3) gaussian centres, UE world cm.
    image : np.ndarray
        The modality frame, (H, W) or (H, W, C).
    mod_pose4x4 : np.ndarray
        The modality frame's ``transform_matrix_4x4``.
    mod_cam : dict
        The modality camera's intrinsics, ``width`` and ``height``.
    vis : np.ndarray
        (N,) bool, from :func:`visible_mask`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(gaussian_indices, values)``; values are (M,) or (M, C) matching the
        image's channel count.
    """
    proj = geometry.project_world_to_rgb(xyz_world_cm, mod_pose4x4, mod_cam,
                                         mod_cam["width"], mod_cam["height"])
    take = vis & proj["in_frame"]
    idx = np.nonzero(take)[0]
    if len(idx) == 0:
        return idx, np.zeros((0,) + np.asarray(image).shape[2:])
    u, v = _pixel_indices(proj, take, mod_cam["width"], mod_cam["height"])
    return idx, np.asarray(image)[v, u]


class ContinuousAggregate:
    """Per-gaussian streaming mean/std/count (order-independent sums).

    Parameters
    ----------
    n : int
        The number of gaussians.
    dims : int
        Values per sample (3 for RGB, 1 for a scalar).
    """

    def __init__(self, n: int, dims: int):
        self.dims = dims
        self._sum = np.zeros((n, dims))
        self._sumsq = np.zeros((n, dims))
        self.count = np.zeros(n, dtype=np.int64)

    def add(self, idx: np.ndarray, vals: np.ndarray) -> None:
        """Add one frame's samples; a sample with a non-finite value is skipped.

        Parameters
        ----------
        idx : np.ndarray
            (M,) gaussian indices.
        vals : np.ndarray
            (M,) or (M, dims) values.

        Returns
        -------
        None
            Nothing; the sums are updated.
        """
        if len(idx) == 0:
            return
        v = np.asarray(vals, dtype=np.float64).reshape(len(idx), self.dims)
        finite = np.isfinite(v).all(axis=1)
        if not finite.all():
            idx = np.asarray(idx)[finite]
            v = v[finite]
        if len(idx) == 0:
            return
        np.add.at(self._sum, idx, v)
        np.add.at(self._sumsq, idx, v * v)
        np.add.at(self.count, idx, 1)

    def result(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return each gaussian's mean, standard deviation and sample count.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            ``(mean, std, count)``: (n, dims) float32 mean and population std
            (both 0 for an unsampled gaussian), (n,) int64 count.
        """
        c = np.maximum(self.count, 1)[:, None].astype(np.float64)
        mean = self._sum / c
        var = np.maximum(self._sumsq / c - mean * mean, 0.0)
        return mean.astype(np.float32), np.sqrt(var).astype(np.float32), self.count


class CategoricalAggregate:
    """Per-gaussian class votes over the classes actually seen.

    v1: class ids only, owner decision — instance ids wait on the cross-actor
    consistency check.

    Parameters
    ----------
    n : int
        The number of gaussians.
    """

    def __init__(self, n: int):
        self.n = n
        self._votes: dict[int, np.ndarray] = {}

    def add(self, idx: np.ndarray, vals: np.ndarray) -> None:
        """Add one frame's votes: each sampled gaussian votes for its pixel's class.

        Parameters
        ----------
        idx : np.ndarray
            (M,) gaussian indices.
        vals : np.ndarray
            (M,) class ids.
        """
        vals = np.asarray(vals)
        for cid in np.unique(vals):
            arr = self._votes.setdefault(int(cid), np.zeros(self.n, dtype=np.int32))
            np.add.at(arr, idx[vals == cid], 1)

    def result(self) -> dict:
        """Return the votes and each gaussian's winning class.

        Returns
        -------
        dict
            ``class_ids`` (uint16, sorted), ``votes`` ((n, K) int32),
            ``argmax_class`` ((n,) uint16; a tie goes to the lower id, and an
            unsampled gaussian gets the lowest id seen, or 0 when none was),
            ``count`` ((n,) int64 votes) and ``confidence`` ((n,) float32, the
            winner's share; 0 when unsampled).
        """
        class_ids = np.array(sorted(self._votes), dtype=np.uint16)
        if len(class_ids) == 0:
            return {"class_ids": class_ids,
                    "votes": np.zeros((self.n, 0), dtype=np.int32),
                    "argmax_class": np.zeros(self.n, dtype=np.uint16),
                    "count": np.zeros(self.n, dtype=np.int64),
                    "confidence": np.zeros(self.n, dtype=np.float32)}
        votes = np.stack([self._votes[int(c)] for c in class_ids], axis=1)
        count = votes.sum(axis=1).astype(np.int64)
        arg = votes.argmax(axis=1)
        argmax_class = class_ids[arg].astype(np.uint16)
        conf = np.zeros(self.n, dtype=np.float32)
        nz = count > 0
        conf[nz] = votes[nz, arg[nz]] / count[nz]
        return {"class_ids": class_ids, "votes": votes,
                "argmax_class": argmax_class, "count": count, "confidence": conf}


# Channel registry: kind(s) that provide the modality, stream location, decode.
# subfolder=None means "read output.subfolder from sensor_config (default rgb)"
# like splat/export does. dims: value channels per sample (categorical: 1).
CHANNEL_SPECS = {
    "rgb":     {"kinds": ("scenecapture",), "subfolder": None, "ext": "png",
                "loader": cr.load_rgb_png, "aggregation": "continuous", "dims": 3},
    "thermal": {"kinds": ("thermal",), "subfolder": "raw", "ext": "exr",
                "loader": cr.load_exr_channel, "aggregation": "continuous", "dims": 1},
    "class":   {"kinds": ("segmentation",), "subfolder": "raw", "ext": "png",
                "loader": cr.load_class_png, "aggregation": "categorical", "dims": 1},
}


def _stream_subfolder(sensor_dir, spec) -> str:
    if spec["subfolder"]:
        return spec["subfolder"]
    cfg = load_sensor_config(sensor_dir) or {}
    return (cfg.get("output") or {}).get("subfolder", "rgb")


def run_channels(session_dir: str | Path, ply_path: str | Path, out_dir: str | Path, *,
                 channels: tuple = ("rgb", "thermal", "class"),
                 tolerance_ns: int = 0,
                 z_tol_frac: float = 0.01, z_tol_min_cm: float = 2.0) -> dict:
    """Attach assigned channels to ``ply_path``'s gaussians from ``session_dir``.

    Pairing per spec §5: each modality sensor z-tests against the depth sensor
    on its OWN actor, joined by frame number under a timestamp-tolerance guard;
    unpairable frames/actors are skipped AND reported. Writes
    ``channels/<name>.npz`` sidecars + ``channels_manifest.json`` (both carrying
    the geometry fingerprint) + the Tier-2 ``channel_report.json`` (a scored
    diagnostic — it never gates, owner decision #3).

    Parameters
    ----------
    session_dir : str | Path
        The capture session folder.
    ply_path : str | Path
        The splat PLY (seeded or trained), RH metres.
    out_dir : str | Path
        The output folder; ``channels/`` is created under it.
    channels : tuple
        Names from :data:`CHANNEL_SPECS` (another name raises KeyError).
        Default all three.
    tolerance_ns : int
        The largest ``capture_end_ns`` gap a frame pair may have. Default 0.
    z_tol_frac : float
        Visibility tolerance as a fraction of z. Default 0.01.
    z_tol_min_cm : float
        Visibility tolerance floor, cm. Default 2.0.

    Returns
    -------
    dict
        The record written to ``splat_channels_summary.json``: the PLY's name
        and fingerprint, each channel's manifest entry and the report's
        summary.
    """
    ply = read_gaussian_ply(ply_path)
    xyz_m = ply["xyz"]
    fp = geometry_fingerprint(xyz_m)
    xyz_cm = rh_meters_to_ue_world(xyz_m)          # ALL z-testing in UE cm
    n = len(xyz_cm)

    sensors = discover_sensors(session_dir)
    depth_by_actor = {}
    for s in sensors:
        if s.kind == "depth":
            depth_by_actor.setdefault(s.actor, s)

    out = Path(out_dir)
    (out / "channels").mkdir(parents=True, exist_ok=True)
    manifest, report = {}, {}

    for name in channels:
        spec = CHANNEL_SPECS[name]
        agg = (CategoricalAggregate(n) if spec["aggregation"] == "categorical"
               else ContinuousAggregate(n, spec["dims"]))
        mods = [s for s in sensors if s.kind in spec["kinds"]]
        used, skipped, skipped_actors, frame_data = [], [], [], []

        for mod in mods:
            depth_sensor = depth_by_actor.get(mod.actor)
            if depth_sensor is None:
                skipped_actors.append({"actor": mod.actor,
                                       "reason": "no depth sensor on this actor"})
                continue
            sub = _stream_subfolder(mod.path, spec)
            mod_frames = discover_frames(mod.path, sub, (spec["ext"],))
            d_frames = discover_frames(depth_sensor.path, "raw", ("exr",))
            # capture_end_ns: the render instant, THE guard key (ADR-0034)
            mod_ts = {f: cr.capture_end_ns(mod.path, f) for f in mod_frames}
            d_ts = {f: cr.capture_end_ns(depth_sensor.path, f) for f in d_frames}
            paired, skip = cr.pair_frames_by_number(mod_ts, d_ts, tolerance_ns)
            skipped.extend({"actor": mod.actor, "sensor": mod.path.name, **s2}
                           for s2 in skip)
            mod_cam = cr.camera_model(mod.path)
            d_cam = cr.camera_model(depth_sensor.path)
            d_cfg = load_sensor_config(depth_sensor.path)
            for fr in paired:
                depth = cr.load_exr_channel(depth_sensor.path / "raw" / f"{fr:06d}.exr")
                vis = visible_mask(xyz_cm, depth, cr.pose_matrix(depth_sensor.path, fr),
                                   d_cam, sensor_cfg=d_cfg,
                                   z_tol_frac=z_tol_frac, z_tol_min_cm=z_tol_min_cm)
                image = spec["loader"](mod.path / sub / f"{fr:06d}.{spec['ext']}")
                idx, vals = sample_frame(xyz_cm, image,
                                         cr.pose_matrix(mod.path, fr), mod_cam, vis)
                agg.add(idx, vals)
                used.append({"actor": mod.actor, "sensor": mod.path.name, "frame": fr})
                frame_data.append((mod, fr, idx, vals))

        # ---- persist the channel sidecar ----
        npz_path = out / "channels" / f"{name}.npz"
        if spec["aggregation"] == "categorical":
            res = agg.result()
            np.savez(npz_path, **res,
                     fingerprint_count=fp["count"], fingerprint_sha256=fp["sha256"])
            count = res["count"]
        else:
            mean, std, count = agg.result()
            np.savez(npz_path, mean=mean, std=std, count=count,
                     fingerprint_count=fp["count"], fingerprint_sha256=fp["sha256"])

        # ---- Tier-2: re-project the ASSIGNED values, score agreement ----
        per_frame = []
        for mod, fr, idx, vals in frame_data:
            if len(idx) == 0:
                continue
            if spec["aggregation"] == "categorical":
                assigned = agg.result()["argmax_class"][idx]
                score = float(np.mean(assigned == np.asarray(vals).astype(np.uint16)))
                per_frame.append({"actor": mod.actor, "frame": fr,
                                  "n": int(len(idx)), "match_fraction": score})
            else:
                v = np.asarray(vals, dtype=np.float64).reshape(len(idx), spec["dims"])
                finite = np.isfinite(v).all(axis=1)
                idx_f, v = np.asarray(idx)[finite], v[finite]
                if len(idx_f) == 0:
                    continue
                assigned = agg.result()[0][idx_f]
                mae = float(np.mean(np.abs(assigned - v)))
                per_frame.append({"actor": mod.actor, "frame": fr,
                                  "n": int(len(idx_f)), "mae": mae})
        key = "match_fraction" if spec["aggregation"] == "categorical" else "mae"
        vals_all = [d[key] for d in per_frame]
        report[name] = {"per_frame": per_frame,
                        "overall": (float(np.mean(vals_all)) if vals_all else None),
                        "metric": key}

        manifest[name] = {
            "aggregation": spec["aggregation"],
            "sensors": sorted({f"{u['actor']}/{u['sensor']}" for u in used}),
            "frames_paired": len(used),
            "frames_skipped": len(skipped),
            "skipped": skipped,
            "skipped_actors": skipped_actors,
            "coverage": float(np.mean(count > 0)) if n else 0.0,
            "params": {"tolerance_ns": tolerance_ns, "z_tol_frac": z_tol_frac,
                       "z_tol_min_cm": z_tol_min_cm},
        }

    record = {
        "source_dir": str(session_dir),
        "ply": Path(ply_path).name,
        "geometry_fingerprint": fp,
        "channels": manifest,
        "report": {k: {"metric": v["metric"], "overall": v["overall"],
                       "frames": len(v["per_frame"])} for k, v in report.items()},
    }
    (out / "channels_manifest.json").write_text(json.dumps(
        {"geometry_fingerprint": fp, "ply": Path(ply_path).name,
         "channels": manifest}, indent=2, sort_keys=True))
    (out / "channel_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    (out / "splat_channels_summary.json").write_text(json.dumps(record, indent=2,
                                                                sort_keys=True))
    return record


def _load_channel(channels_dir: Path, name: str, xyz: np.ndarray) -> dict:
    """Load a sidecar NPZ and verify its fingerprint against ``xyz`` (fail loud)."""
    path = Path(channels_dir) / "channels" / f"{name}.npz"
    if not path.is_file():
        raise ValueError(f"no channel sidecar: {path}")
    data = dict(np.load(path))
    check_fingerprint(xyz, {"count": int(data["fingerprint_count"]),
                            "sha256": str(data["fingerprint_sha256"])})
    return data


def bake_channel(ply_path: str | Path, channels_dir: str | Path, name: str,
                 out_ply: str | Path) -> dict:
    """Bake a channel into a colorized standard PLY.

    Consumer packaging is an export step, spec §8 — any 3DGS viewer can then
    eyeball the channel. A 3-value channel (rgb) bakes as its mean colour; a
    scalar one as inferno over the 1st-99th percentile of its sampled
    gaussians; ``class`` as a fixed 20-colour palette by winning class.
    Unsampled gaussians are near-black (32). The PLY is written with
    :func:`~rsforge.splat.gaussians.write_gaussian_ply`'s defaults: only the
    positions are kept from ``ply_path``.

    Parameters
    ----------
    ply_path : str | Path
        The PLY the channels were built against.
    channels_dir : str | Path
        The :func:`run_channels` output folder.
    name : str
        The channel.
    out_ply : str | Path
        The PLY to write.

    Returns
    -------
    dict
        ``baked`` (the name), ``count`` (gaussians), ``sampled`` and ``out``.

    Raises
    ------
    ValueError
        If the sidecar is missing or its fingerprint does not match the PLY.
    """  # noqa: DOC502 -- raised by _load_channel and check_fingerprint
    ply = read_gaussian_ply(ply_path)
    data = _load_channel(channels_dir, name, ply["xyz"])
    sampled = data["count"] > 0
    if "mean" in data:                       # continuous
        mean = data["mean"]
        if mean.shape[1] == 3:               # rgb channel bakes directly
            rgb = np.clip(mean, 0, 255).astype(np.uint8)
        else:                                # scalar -> percentile-normalized inferno
            import matplotlib.cm as cm
            v = mean[:, 0].astype(np.float64)
            lo, hi = (np.percentile(v[sampled], [1, 99]) if sampled.any() else (0, 1))
            t = np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1)
            rgb = (cm.inferno(t)[:, :3] * 255).astype(np.uint8)
    else:                                    # categorical -> fixed palette by class
        import matplotlib.cm as cm
        pal = (cm.tab20(np.linspace(0, 1, 20))[:, :3] * 255).astype(np.uint8)
        rgb = pal[data["argmax_class"].astype(int) % 20]
    rgb[~sampled] = 32                       # unsampled gaussians: near-black
    write_gaussian_ply(out_ply, ply["xyz"], rgb_uint8=rgb)
    return {"baked": name, "count": int(len(ply["xyz"])),
            "sampled": int(sampled.sum()), "out": str(out_ply)}


def extract_class(ply_path: str | Path, channels_dir: str | Path, class_id: int,
                  out_ply: str | Path) -> dict:
    """Write the gaussians voted into one class as a standalone standard PLY.

    Asset extraction (spec §8), re-fingerprinted. Only sampled gaussians
    count; the PLY is written with
    :func:`~rsforge.splat.gaussians.write_gaussian_ply`'s defaults (positions
    only, grey).

    Parameters
    ----------
    ply_path : str | Path
        The PLY the channels were built against.
    channels_dir : str | Path
        The :func:`run_channels` output folder.
    class_id : int
        The class.
    out_ply : str | Path
        The PLY to write.

    Returns
    -------
    dict
        ``class_id``, ``count``, ``fingerprint`` (of the extracted positions)
        and ``out``.

    Raises
    ------
    ValueError
        If no sampled gaussian won ``class_id``; also as :func:`bake_channel`.
    """
    ply = read_gaussian_ply(ply_path)
    data = _load_channel(channels_dir, "class", ply["xyz"])
    mask = (data["argmax_class"].astype(int) == int(class_id)) & (data["count"] > 0)
    if not mask.any():
        raise ValueError(f"no gaussians assigned to class {class_id}")
    xyz = ply["xyz"][mask]
    write_gaussian_ply(out_ply, xyz)
    return {"class_id": int(class_id), "count": int(mask.sum()),
            "fingerprint": geometry_fingerprint(xyz), "out": str(out_ply)}
