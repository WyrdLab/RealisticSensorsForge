"""lidar analyze: a processed set with a manifest but no .npz falls back to raw.

A process step that drops every frame still writes ``processing.json``. analyze
then chose the processed source, found no items, and unpacked raw frame
numbers as ``(id, path)`` pairs: TypeError. analyze now analyses the raw
frames. export does not fall back: it stops, on purpose (the NOTE in
``lidar/export.py:run_export``); ``lidar run`` keeps its records either way
(``test_lidar_run_keeps_records.py``).
"""
import json
import types

import numpy as np
import pytest

from rsforge.common.frame_drops import DropLedger
from rsforge.lidar.analyze import run_analyze

pytest.importorskip("matplotlib")

HEADER = ("x,y,z,nx,ny,nz,intensity,incidence_angle,class_id,instance_id,"
          "channel_id,r,g,b,a\n")


def _capture(tmp_path, n_frames):
    """A LiDAR folder of ``n_frames`` two-point raw frames, processed/ empty.

    The manifest says ``per_sweep``, so a run that still believed the
    processed source would label its units sweeps.
    """
    root = tmp_path / "LidarSensor"
    raw = root / "raw"
    raw.mkdir(parents=True)
    for i in range(n_frames):
        rows = "".join(",".join([str(v)] * 15) + "\n" for v in (1, 2))
        (raw / f"{i:06d}.csv").write_text(HEADER + rows)
        np.ones((2, 4), np.float32).tofile(raw / f"{i:06d}.bin")
    processed = root / "analysis" / "processed"
    processed.mkdir(parents=True)
    (processed / "processing.json").write_text(json.dumps(
        {"colorize": False, "world_space": False, "per_sweep": True}))
    return root


def test_empty_processed_set_analyses_the_raw_frames(tmp_path, capsys):
    root = _capture(tmp_path, 2)
    args = types.SimpleNamespace(
        path=str(root), output=None, raw=False, frame=None, report=True,
        verify=False, animate=False, light=False, quiet=False, dpi=40,
        workers=1, start_frame=None, end_frame=None, max_frames=None)
    dropped = DropLedger()

    run_analyze(args, dropped=dropped)

    out = capsys.readouterr().out
    assert "processed set is empty" in out
    assert "LiDAR Analysis (raw)" in out
    assert "Frames: 2" in out
    assert "Per-frame Statistics:" in out
    assert not dropped

    analysis = root / "analysis"
    assert not (analysis / "sweeps").exists()
    frames_dir = analysis / "frames"
    assert sorted(p.name for p in frames_dir.glob("*.png")) == ["000000.png", "000001.png"]
    manifest = json.loads((frames_dir / "_frame_manifest.json").read_text())
    assert [(r["frame_number"], r["files"]) for r in manifest["frames"]] == [
        (0, ["000000.png"]), (1, ["000001.png"])]
