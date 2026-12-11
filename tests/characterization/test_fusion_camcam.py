"""Characterization: pin the camera-to-camera depth reprojection (MultiCamera).

Back-projects actor XAxis's depth into actor YAxis's camera (two separated
actors → genuine parallax). Pins the join + reprojection counts + artifact tree.
Planar-z depth convention confirmed correct by visual inspection 2026-06-19
(reprojected points land on YAxis's actual scene geometry). Geometry round-trips
are pinned independently in ``tests/test_common_geometry.py``.
"""
import json
from pathlib import Path

import pytest

from rsforge.fusion import cli_camcam
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
GOLD = Path(__file__).parent / "golden"

# Absolute-path fields are non-portable — not pinned.
VOLATILE_RECORD_KEYS = {"session_dir", "source_dir", "target_dir", "overlay_image"}


def test_fusion_camcam_pins(tmp_path, captures):
    harness.run_lane(
        cli_camcam.main,
        ["fuse-cam-cam", str(captures / "MultiCamera"), "-o", str(tmp_path)],
    )
    record = json.loads((tmp_path / "reprojection.json").read_text())
    record = {k: v for k, v in record.items() if k not in VOLATILE_RECORD_KEYS}
    tree = sorted(
        p.relative_to(tmp_path).as_posix()
        for p in tmp_path.rglob("*") if p.is_file()
    )
    fp = {"record": record, "tree": tree}
    harness.assert_fingerprint(fp, GOLD / "fusion_camcam_mc.json")


def test_a_truncated_metadata_json_is_a_named_decode_error(tmp_path, capsys):
    """``fuse-cam-cam`` names the file, not a codec, when metadata will not decode.

    Same hole as ``fuse-lidar-rgb``'s (see tests/characterization/test_fusion.py):
    this CLI reaches ``load_frame_metadata`` through ``camcam._pose_matrix`` and
    caught only ``ValueError``, so a corrupt metadata file exited on a traceback
    naming no file.
    """
    import shutil

    capture = tmp_path / "capture"
    shutil.copytree(FIX / "MultiCamera", capture)
    victim = (capture / "BP_TestSensor_XAxis" / "DepthSensor"
              / "metadata" / "000001.json")
    full = victim.read_text()
    victim.write_text(full[:len(full) // 2])

    with pytest.raises(SystemExit) as exc:
        harness.run_lane(
            cli_camcam.main,
            ["fuse-cam-cam", str(capture), "-o", str(tmp_path / "out")])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "decode error:" in err, err
    assert str(victim) in err, err
