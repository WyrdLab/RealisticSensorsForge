"""Every capture-time join site keys on ``capture_end_ns`` (RS ADR-0034,
plan of the thermal host project, docs/plans/2026-09-25-capture-time-fields.md §1 3b).

``capture_end_ns`` is the frame's render instant — one integer for every
sensor and for TrackedActors of one frame. ``capture_start_ns`` begins a
window: equal to end for an instant sensor, the PREVIOUS render for DVS/IMU.
A join on start therefore silently puts a window sensor one frame early.

Each test below takes the ADR-0034 rewrite of a committed fixture, turns ONE
side of a join site into a window (``start = end - 200 ms``: more than any
default tolerance these fixtures derive, less than nothing a real window could
be), and requires the join to land exactly where the instant version does. A
site that keys on start finds no partner inside its tolerance and goes red.
(fuse-annotate's site is the same test in test_fusion_annotate_v2.py,
TrackedActors' in test_fusion_actors.py.)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

WINDOW_NS = 200_000_000


def _windowize(sensor_dir: Path) -> int:
    """Rewrite a new-form sensor's metadata as windows ending where they did."""
    n = 0
    for f in sorted((sensor_dir / "metadata").glob("*.json")):
        rec = json.loads(f.read_text())
        rec["capture_start_ns"] = rec["capture_end_ns"] - WINDOW_NS
        f.write_text(json.dumps(rec))
        n += 1
    assert n, f"no metadata under {sensor_dir} — this guard would be vacuous"
    return n


def _copy(new_format_captures, name, tmp_path) -> Path:
    dst = tmp_path / name
    shutil.copytree(new_format_captures / name, dst)
    return dst


def test_fuse_lidar_rgb_joins_on_end(tmp_path, new_format_captures):
    from rsforge.fusion.project import run_projection

    base = run_projection(new_format_captures / "SimpleScene", tmp_path / "a",
                          write_image=False)
    cap = _copy(new_format_captures, "SimpleScene", tmp_path)
    _windowize(cap / "SensorSystem" / "BP_TestSensor" / "LiDARSensor")
    got = run_projection(cap, tmp_path / "b", write_image=False)
    for k in ("rgb_frame", "lidar_frame", "timestamp_delta_ns",
              "rgb_capture_end_ns", "lidar_capture_end_ns", "counts"):
        assert got[k] == base[k], k


def test_fuse_cam_cam_joins_on_end(tmp_path, new_format_captures):
    from rsforge.fusion.camcam import run_camcam

    base = run_camcam(new_format_captures / "MultiCamera", tmp_path / "a",
                      write_image=False)
    cap = _copy(new_format_captures, "MultiCamera", tmp_path)
    # the SOURCE side of the join is a depth sensor, the target an RGB camera:
    # window every depth sensor, so whichever actor is picked as source, one
    # side of the join (and only one) is a window
    for actor in ("BP_TestSensor_XAxis", "BP_TestSensor_YAxis"):
        _windowize(cap / actor / "DepthSensor")
    got = run_camcam(cap, tmp_path / "b", write_image=False)
    for k in ("source_frame", "target_frame", "timestamp_delta_ns",
              "source_capture_end_ns", "target_capture_end_ns", "counts"):
        assert got[k] == base[k], k


def test_splat_channels_pair_on_end(tmp_path, new_format_captures):
    from rsforge.splat.channels import run_channels
    from rsforge.splat.seed import run_seed

    cap = _copy(new_format_captures, "SimpleScene", tmp_path)
    run_seed(cap, tmp_path / "seed", voxel_cm=20, stride=4)
    ply = tmp_path / "seed" / "seed.ply"
    base = run_channels(cap, ply, tmp_path / "a", channels=("rgb",))
    assert base["channels"]["rgb"]["frames_paired"] > 0, \
        "the instant capture pairs nothing — this guard would be vacuous"
    _windowize(cap / "SensorSystem" / "BP_TestSensor" / "DepthSensor")
    got = run_channels(cap, ply, tmp_path / "b", channels=("rgb",))
    assert got["channels"]["rgb"]["frames_paired"] == \
        base["channels"]["rgb"]["frames_paired"]
    assert got["channels"]["rgb"]["skipped"] == base["channels"]["rgb"]["skipped"]


def test_timestamps_tool_compares_on_end(new_format_captures, capsys):
    """``rsforge timestamps`` measures drift on capture_end_ns. On the new-form
    SimpleScene, with the DVS (a window) as reference, every instant sensor
    sits at drift 0; compared on start, each would show one frame of false
    drift (+33 ms here) — the coordinator's repro."""
    from rsforge.sensor_tools import analyze_timestamps as at

    analysis = at.discover_and_load(
        [new_format_captures / "SimpleScene" / "SensorSystem"])
    analysis.reference_sensor = at.select_reference(
        analysis, "BP_TestSensor/DVSSensor")
    assert analysis.reference_sensor == "BP_TestSensor/DVSSensor"
    at.compute_statistics(analysis)
    assert analysis.sensor_stats, "no sensor compared — vacuous"
    assert analysis.max_drift_seconds == 0.0, analysis.max_drift_seconds
