"""lidar run keeps its records when a step stops.

When the process step drops every frame it still writes ``processing.json``;
export then stops on purpose ("No frames found", exit 1: it will not export
raw points where processed ones were asked for). That exit used to come
before ``run_pipeline`` saved ``pipeline_config.json`` and printed the drop
report, so the run lost both. A clean run must not change.
"""
import json

import numpy as np
import pytest

from rsforge.lidar import cli as lidar_cli

pytest.importorskip("matplotlib")

HEADER = ("x,y,z,nx,ny,nz,intensity,incidence_angle,class_id,instance_id,"
          "channel_id,r,g,b,a\n")


def _capture(tmp_path, decodable):
    """A LiDAR folder of three raw frames, decodable or not."""
    root = tmp_path / "LidarSensor"
    raw = root / "raw"
    raw.mkdir(parents=True)
    for i in range(3):
        if decodable:
            rows = "".join(",".join([str(v)] * 15) + "\n" for v in (1, 2))
            (raw / f"{i:06d}.csv").write_text(HEADER + rows)
        else:
            (raw / f"{i:06d}.csv").write_bytes(HEADER.encode() + b"\xff\xfe\x00bad,\xff\n" * 3)
        np.ones((2, 4), np.float32).tofile(raw / f"{i:06d}.bin")
    return root


def _run(monkeypatch, argv):
    """Run ``lidar-analysis`` with ``argv``; return its exit code (0: returned)."""
    monkeypatch.setattr("sys.argv", ["lidar-analysis", *argv])
    try:
        lidar_cli.main()
    except SystemExit as exc:
        return exc.code
    return 0


def test_a_stopped_export_keeps_the_config_and_the_drop_report(tmp_path, monkeypatch, capsys):
    root = _capture(tmp_path, decodable=False)
    out = tmp_path / "analysis"

    code = _run(monkeypatch, ["run", str(root), "-o", str(out),
                              "--colorize", "--report", "--export", "ply"])

    printed = capsys.readouterr().out
    assert code not in (0, None)
    assert "ERROR: No frames found" in printed
    assert "DROPPED 3 of 3 frames" in printed
    config = json.loads((out / "pipeline_config.json").read_text())
    assert config["process"]["colorize"] is True
    assert config["analyze"]["report"] is True
    assert config["export"]["format"] == "ply"


def test_a_clean_run_exits_zero_with_its_config(tmp_path, monkeypatch, capsys):
    root = _capture(tmp_path, decodable=True)
    out = tmp_path / "analysis"

    code = _run(monkeypatch, ["run", str(root), "-o", str(out),
                              "--report", "--export", "ply"])

    printed = capsys.readouterr().out
    assert code in (0, None)
    assert "DROPPED" not in printed
    assert "Pipeline complete." in printed
    assert json.loads((out / "pipeline_config.json").read_text()) == {
        "process": {},
        "analyze": {"report": True, "animate": False, "verify": False},
        "export": {"format": "ply", "fields": "xyz,normals,intensity,rgba", "ascii": False,
                   "accumulate": False},
    }


def test_a_step_that_raises_keeps_its_exception_over_the_drop_exit(tmp_path, monkeypatch, capsys):
    """Precedence: the step's own failure propagates, not the drop exit."""
    root = _capture(tmp_path, decodable=False)
    out = tmp_path / "analysis"

    def broken_export(args):
        raise RuntimeError("export broke")
    monkeypatch.setattr("rsforge.lidar.export.run_export", broken_export)

    with pytest.raises(RuntimeError, match="export broke"):
        _run(monkeypatch, ["run", str(root), "-o", str(out),
                           "--colorize", "--report", "--export", "ply"])

    assert "DROPPED 3 of 3 frames" in capsys.readouterr().out
    assert json.loads((out / "pipeline_config.json").read_text())["export"]["format"] == "ply"
