"""Unit/regression tests for the scenecapturecube lane (no golden fixture)."""
import numpy as np
import pytest

from rsforge.scenecapturecube import core


def _square_faces(size: int = 8) -> dict:
    return {name: np.zeros((size, size, 3), dtype=np.uint8)
            for name in core.FACE_NAMES}


def test_validate_face_geometry_accepts_valid_faces():
    # Six square, equal-size faces must pass silently (the real fixture case).
    core.validate_face_geometry(_square_faces(16))


def test_validate_face_geometry_rejects_non_square_face():
    # A non-square face must fail loudly instead of silently mis-stacking
    # (scenecapturecube#6).
    faces = _square_faces(16)
    faces["PosZ"] = np.zeros((16, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="square"):
        core.validate_face_geometry(faces)


def test_validate_face_geometry_rejects_mismatched_sizes():
    # Square but differently-sized faces must fail loudly (scenecapturecube#6).
    faces = _square_faces(16)
    faces["NegX"] = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="mismatched"):
        core.validate_face_geometry(faces)


def test_a_non_square_face_still_aborts_the_lane_loud(tmp_path):
    """cube#6 is a CONTRACT violation, not a dropped frame.

    Since 2026-08-25 the six face reads run under the shared per-item guard,
    which catches ``Exception``. If ``validate_face_geometry`` ran INSIDE that
    guard, a non-square face would become one ledger line labelled ``read`` with
    no path -- a systematic asset fault filed as a per-frame count, with the run
    continuing over it and exiting 1 for the wrong reason. It runs outside, so it
    still raises the way it did before the guard existed.
    """
    cv2 = pytest.importorskip("cv2")
    from pathlib import Path
    from rsforge.scenecapturecube import cli as cube_cli
    from tests.characterization import harness
    from tests.test_lane_drop_reporting import copy_capture

    FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
    cube_sensor = FIX / "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureCubeSensor"
    if not cube_sensor.is_dir():
        pytest.skip("cube fixture absent")

    capture = copy_capture(cube_sensor, tmp_path / "capture")
    victim = sorted((capture / "rgb_NegZ").glob("*.png"))[0]
    # 16x8: non-square, and the file decodes perfectly -- the fault is geometry,
    # not the read, which is exactly the distinction under test.
    cv2.imwrite(str(victim), np.zeros((8, 16, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="not square"):
        harness.run_lane(cube_cli.main,
                         ["scenecapturecube-analysis", str(capture),
                          "-o", str(tmp_path / "out"), "-w", "1"])
