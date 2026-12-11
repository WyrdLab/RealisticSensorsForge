"""Characterization: pin current scenecapturecube-lane output."""
from pathlib import Path

import pytest

from rsforge.scenecapturecube import cli as cube_cli
from tests.characterization import harness

GOLD = Path(__file__).parent / "golden"
INSTANCES = {
    "ss": "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureCubeSensor",
}


@pytest.mark.parametrize("key", list(INSTANCES))
def test_cube_pins(key, tmp_path, captures):
    inst = captures / INSTANCES[key]
    harness.run_lane(cube_cli.main,
                     ["scenecapturecube-analysis", str(inst), "-o", str(tmp_path),
                      "--start-frame", "0", "--end-frame", "2", "--light"])
    fp = harness.fingerprint(tmp_path)
    harness.assert_fingerprint(fp, GOLD / f"cube_{key}.json")
