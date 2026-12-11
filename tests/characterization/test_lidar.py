"""Characterization: pin current lidar-lane output.

Two pins, matching the lane's distinct stages: the run pipeline
(process -> analyze -> manifest) and the geometry export. Fixture is 4 frames =
2 complete sweeps (sweep_id 0 = frames 0,1; 1 = frames 2,3), so --per-sweep
exercises the 2-frames-to-1-sweep merge. The capture is CSV-only (no .bin), so
--verify has nothing to cross-check; --colorize/--animate are not pinned
(colorize output isn't fingerprinted; animate is a heavy GIF).
"""
from pathlib import Path

import pytest

from rsforge.lidar import cli as lidar_cli
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
GOLD = Path(__file__).parent / "golden"
INST = "SimpleScene/SensorSystem/BP_TestSensor/LiDARSensor"


def test_lidar_run_pins(tmp_path, captures):
    # run-all-style pipeline minus --colorize (no cubemap fixture) and --animate
    # (slow GIF, not fingerprinted): process (world + per-sweep) -> analyze
    # (report) -> sweep manifest.
    harness.run_lane(lidar_cli.main,
                     ["lidar-analysis", "run", str(captures / INST), "-o",
                      str(tmp_path),
                      "--world", "--per-sweep", "--report", "--quiet"])
    fp = harness.fingerprint(tmp_path)
    harness.assert_fingerprint(fp, GOLD / "lidar_run_ss.json")


def test_lidar_export_pins(tmp_path):
    # Geometry export (KITTI convention, per-frame .las) — a lidar-unique stage
    # with no counterpart in the common shape.
    # laspy is in the `all` extra, not the base deps, and write_las degrades to a
    # printed ERROR + no file rather than raising — so on a base install this pin
    # fails on an empty output tree, which reads as a lane regression rather than
    # a missing optional dependency. Skip instead; the full-extra run still pins it.
    pytest.importorskip("laspy", reason="LAS export needs the `all` extra (laspy)")
    harness.run_lane(lidar_cli.main,
                     ["lidar-analysis", "export", str(FIX / INST), "--format", "las",
                      "-o", str(tmp_path)])
    fp = harness.fingerprint(tmp_path)
    harness.assert_fingerprint(fp, GOLD / "lidar_export_ss.json")
