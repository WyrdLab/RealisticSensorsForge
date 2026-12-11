"""Unit/regression tests for the lidar lane (no golden fixture).

Covers the Phase-4 conformance additions:
  - frame-range flags (--start-frame/--end-frame/--max-frames) actually filter
    the discovered frame list (lidar#4)
  - `view` honors -o for its renders/ output dir (lidar#5)
"""
import types
from pathlib import Path

import pytest

from rsforge.lidar import export as lidar_export
from rsforge.lidar import viewer as lidar_viewer

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
INST = FIX / "SimpleScene/SensorSystem/BP_TestSensor/LiDARSensor"


def _export_args(tmp_path, **overrides):
    base = dict(
        path=str(INST), format="las", fields="xyz", ascii=False,
        frame=None, accumulate=False, list=False, workers=1, raw=True,
        output=str(tmp_path), start_frame=None, end_frame=None, max_frames=None,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def _exported_frames(out_dir):
    return sorted(p.name for p in (Path(out_dir) / "export").glob("*.las"))


def _require_laspy():
    """Skip a LAS-writing test when the `all` extra is absent.

    write_las degrades to a printed ERROR and writes nothing rather than raising,
    so without laspy these assertions fail on an empty export/ dir — a missing
    optional dependency wearing the costume of a lane regression. Only the LAS
    tests need it; the frame-range logic they exercise is shared, but there is no
    laspy-free format these particular tests could assert on without changing
    what they pin.
    """
    pytest.importorskip("laspy", reason="LAS export needs the `all` extra (laspy)")


def test_start_end_frame_filters_export(tmp_path):
    # Fixture has 4 raw frames (000000..000003). --start-frame 1 --end-frame 2
    # must export exactly frames 1 and 2.
    _require_laspy()
    lidar_export.run_export(_export_args(tmp_path, start_frame=1, end_frame=2))
    assert _exported_frames(tmp_path) == ["000001.las", "000002.las"]


def test_max_frames_caps_export(tmp_path):
    # --max-frames 2 must keep only the first two discovered frames.
    _require_laspy()
    lidar_export.run_export(_export_args(tmp_path, max_frames=2))
    assert _exported_frames(tmp_path) == ["000000.las", "000001.las"]


def test_no_range_flags_exports_all(tmp_path):
    # Additive: no range flags -> all 4 frames (behavior preserved).
    _require_laspy()
    lidar_export.run_export(_export_args(tmp_path))
    assert _exported_frames(tmp_path) == [
        "000000.las", "000001.las", "000002.las", "000003.las"]


def test_view_honors_output_dir_for_renders(tmp_path, monkeypatch):
    # lidar#5: `view --render -o <dir>` must write renders/ under the given
    # output dir, not under <sensor_dir>/analysis/. We stub the heavy Open3D
    # offline render and just assert the out_dir it is handed.
    captured = {}

    def fake_render(frames, frame_loader, out_dir, **kw):
        captured["out_dir"] = out_dir
        return out_dir

    monkeypatch.setattr(lidar_viewer, "HAS_O3D", True)
    monkeypatch.setattr(lidar_viewer, "render_frames_offline", fake_render)

    args = types.SimpleNamespace(
        path=str(INST), output=str(tmp_path), frame=None, color="intensity",
        accumulate=False, world=False, window=0, point_size=2.0,
        no_trajectory=False, render=True, video=False, fps=10.0,
        max_frames=None, raw=True,
    )
    lidar_viewer.run_view(args)

    assert captured["out_dir"] == str(tmp_path / "renders")
