"""An unusable capture time costs its FRAME, never the lane (RS ADR-0034).

``common.capture_reader.capture_window`` raises ``CaptureTimeError`` on a
corrupt new-form record (one field without the other, a float, start after
end) or an old one it cannot convert. Every manifest writer contains it the
way it contains an undecodable metadata file (the 2026-08-25 rule,
``common.manifest.build_frame_rows``): the frame gets NO row, is a recorded
drop at stage ``read``, one warning names the frame and the reason, and the
lane still writes its manifests, summary and ledger and exits non-zero.
imu keeps no ledger: a bad per-frame sample is skipped and named; a bad
``imu_data.csv`` is a named failure, never a quiet fall-through.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES, DropLedger
from tests.characterization import harness

SS = "SimpleScene/SensorSystem/BP_TestSensor"


def _corrupt(sensor_dir: Path, frame: int) -> Path:
    """start after end: present, decodable JSON, unusable time."""
    f = sensor_dir / "metadata" / f"{frame:06d}.json"
    rec = json.loads(f.read_text())
    rec["capture_start_ns"] = rec["capture_end_ns"] + 1
    f.write_text(json.dumps(rec))
    return f


def _copy(new_format_captures, rel, tmp_path) -> Path:
    dst = tmp_path / Path(rel).name
    shutil.copytree(new_format_captures / rel, dst)
    return dst


def test_build_frame_rows_drops_a_frame_with_a_corrupt_time(tmp_path, capsys):
    from rsforge.common import manifest

    stream = tmp_path / "rgb"
    stream.mkdir()
    for n in (1, 2, 3):
        (stream / f"{n:06d}.png").write_text("x")
    (tmp_path / "metadata").mkdir()
    for n, (s, e) in {1: (10, 10), 2: (30, 20), 3: (40, 40)}.items():
        (tmp_path / "metadata" / f"{n:06d}.json").write_text(json.dumps(
            {"frame": n, "capture_start_ns": s, "capture_end_ns": e,
             "extrinsics": None}))
    dropped = DropLedger()
    rows = manifest.build_frame_rows(stream, tmp_path, dropped=dropped)
    assert [r["frame_number"] for r in rows] == [1, 3]
    assert dropped.drops == [(2, "read",
                              str(tmp_path / "metadata" / "000002.json"))]
    err = capsys.readouterr().err
    assert "frame 2" in err and "is after capture_end_ns" in err, err
    # a second stream of the same sensor: the frame is not counted or
    # announced twice
    manifest.build_frame_rows(stream, tmp_path, dropped=dropped)
    assert len(dropped.drops) == 1
    assert capsys.readouterr().err == ""


def test_a_lane_runs_to_completion_around_a_corrupt_time(
        tmp_path, capsys, new_format_captures):
    from rsforge.thermal import cli as th_cli

    sensor = _copy(new_format_captures, f"{SS}/ThermalSensor", tmp_path)
    victim = _corrupt(sensor, 3)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(th_cli.main,
                         ["thermal-analysis", str(sensor), "-o", str(out),
                          "--start-frame", "2", "--end-frame", "4", "--light"])
    assert exc.value.code == EXIT_DROPPED_FRAMES
    man = json.loads((out / "frames" / "colorized" / "_frame_manifest.json")
                     .read_text())
    assert [r["frame_number"] for r in man["frames"]] == [2, 4]
    assert (out / "frames" / "colorized" / "000003.png").is_file(), \
        "the rendered frame stays on disk; only its row is withheld"
    summary = json.loads((out / "_summary.json").read_text())
    assert summary["frames_dropped"] == 1
    assert summary["dropped_frames"][0]["path"] == str(victim)


def test_dvs_manifest_contains_a_corrupt_time(tmp_path, capsys,
                                              new_format_captures):
    from rsforge.dvs.cli import commands as dvs_cmd

    sensor = _copy(new_format_captures, f"{SS}/DVSSensor", tmp_path)
    _corrupt(sensor, 3)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(dvs_cmd.main,
                         ["dvs-analysis", "viz", str(sensor / "raw"), "-o",
                          str(out), "--start-frame", "2", "--end-frame", "4",
                          "--light"])
    assert exc.value.code == EXIT_DROPPED_FRAMES
    manifests = sorted(out.rglob("_frame_manifest.json"))
    assert manifests
    for m in manifests:
        assert [r["frame_number"] for r in json.loads(m.read_text())["frames"]] \
            == [2, 4], m
    assert "frame 3" in capsys.readouterr().err


def test_lidar_manifest_contains_a_corrupt_time(tmp_path, capsys,
                                                new_format_captures):
    pytest.importorskip("matplotlib")
    from rsforge.lidar import cli as lidar_cli

    sensor = _copy(new_format_captures, f"{SS}/LiDARSensor", tmp_path)
    _corrupt(sensor, 3)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(lidar_cli.main,
                         ["lidar-analysis", "run", str(sensor), "-o", str(out),
                          "--world", "--per-sweep", "--report", "--quiet"])
    assert exc.value.code == EXIT_DROPPED_FRAMES
    (m,) = sorted(out.rglob("_frame_manifest.json"))
    assert [r["frame_number"] for r in json.loads(m.read_text())["frames"]] \
        == [0, 1, 2]
    assert "frame 3" in capsys.readouterr().err


def test_imu_metadata_fallback_skips_and_names_a_corrupt_sample(
        tmp_path, capsys, new_format_captures):
    from rsforge.imu.core import load_imu_from_metadata

    sensor = _copy(new_format_captures, f"{SS}/IMUSensor", tmp_path)
    _corrupt(sensor, 1)
    data = load_imu_from_metadata(str(sensor))
    assert len(data["capture_end_ns"]) == 2          # frames 0 and 2
    err = capsys.readouterr().err
    assert "000001.json" in err and "unusable capture time" in err, err


def test_imu_csv_time_error_is_surfaced_not_swallowed(tmp_path, capsys,
                                                      new_format_captures):
    """Falling back to per-frame metadata would hide a broken imu_data.csv
    behind a different, smaller data source."""
    from rsforge.imu import cli as imu_cli

    sensor = _copy(new_format_captures, f"{SS}/IMUSensor", tmp_path)
    csv = sensor / "imu_data.csv"
    lines = csv.read_text().splitlines()
    first = lines[1].split(",")
    first[0] = str(int(first[1]) + 1)                # start after end
    lines[1] = ",".join(first)
    csv.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(imu_cli.main,
                         ["imu-analysis", str(sensor), "-o", str(tmp_path / "o"),
                          "--quiet"])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "error:" in err and "capture_start_ns after capture_end_ns" in err, err
