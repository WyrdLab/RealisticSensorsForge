"""Characterization: pin current rgb (scenecapture) lane output."""
from pathlib import Path

import pytest

from rsforge.scenecapture import cli as sc_cli
from tests.characterization import harness

GOLD = Path(__file__).parent / "golden"
INSTANCES = {
    "mcx": "MultiCamera/BP_TestSensor_XAxis/SceneCaptureSensor",
    "mcy": "MultiCamera/BP_TestSensor_YAxis/SceneCaptureSensor",
    "ss": "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureSensor",
}


@pytest.mark.parametrize("key", list(INSTANCES))
def test_rgb_pins(key, tmp_path, captures):
    inst = captures / INSTANCES[key]
    harness.run_lane(sc_cli.main,
                     ["scenecapture-analysis", str(inst), "-o", str(tmp_path), "--light"])
    fp = harness.fingerprint(tmp_path)
    harness.assert_fingerprint(fp, GOLD / f"rgb_{key}.json")
