"""Characterization: pin the LiDAR->RGB fusion proof on the SimpleScene fixture.

Smoke/regression pin of the real pipeline (join + projection counts + artifact
tree). NOTE: in this fixture the matched LiDAR/RGB frames share an identical
``capture_start_ns`` and the sensors are near-boresighted, so this test does NOT by
itself prove the per-stream-pose / timestamp-join logic — that proof is
``tests/test_common_geometry.py`` (the G3 guard).
"""
import json
from pathlib import Path

import pytest

from rsforge.fusion import cli as fusion_cli
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
GOLD = Path(__file__).parent / "golden"

# Absolute-path fields are non-portable across machines/checkouts — not pinned.
VOLATILE_RECORD_KEYS = {"session_dir", "lidar_dir", "rgb_dir", "overlay_image"}

# mode key -> (extra CLI args, golden filename)
MODES = {
    "single": ([], "fusion_lidar_rgb_ss.json"),
    "fullsweep": (["--full-sweep"], "fusion_lidar_rgb_fullsweep_ss.json"),
}


@pytest.mark.parametrize("mode", list(MODES))
def test_fusion_lidar_rgb_pins(mode, tmp_path, captures):
    extra, golden = MODES[mode]
    harness.run_lane(
        fusion_cli.main,
        ["fuse-lidar-rgb", str(captures / "SimpleScene"), "-o", str(tmp_path),
         *extra],
    )
    record = json.loads((tmp_path / "projection.json").read_text())
    record = {k: v for k, v in record.items() if k not in VOLATILE_RECORD_KEYS}
    tree = sorted(
        p.relative_to(tmp_path).as_posix()
        for p in tmp_path.rglob("*") if p.is_file()
    )
    fp = {"record": record, "tree": tree}
    harness.assert_fingerprint(fp, GOLD / golden)


def test_a_truncated_metadata_json_is_a_named_decode_error(tmp_path, capsys):
    """``fuse-lidar-rgb`` names the file, not a codec, when metadata will not decode.

    Sibling of the same guard on ``fuse-annotate``
    (tests/test_fusion_drop_reporting.py): this CLI reaches
    ``load_frame_metadata`` through ``fusion/project.py`` and caught only
    ``ValueError``, so a corrupt metadata file exited on a traceback naming no
    file. ``FrameDecodeError`` is a RuntimeError, so the clause is separate on
    purpose -- a decode fault is not a usage error.
    """
    import shutil

    capture = tmp_path / "capture"
    shutil.copytree(FIX / "SimpleScene", capture)
    victim = (capture / "SensorSystem" / "BP_TestSensor" / "LiDARSensor"
              / "metadata" / "000001.json")
    full = victim.read_text()
    victim.write_text(full[:len(full) // 2])

    with pytest.raises(SystemExit) as exc:
        harness.run_lane(
            fusion_cli.main,
            ["fuse-lidar-rgb", str(capture), "-o", str(tmp_path / "out")])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "decode error:" in err, err
    assert str(victim) in err, err
