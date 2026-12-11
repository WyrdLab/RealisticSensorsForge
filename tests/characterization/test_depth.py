"""Characterization: pin current depth-lane output."""
from pathlib import Path

import pytest

from rsforge.depth import cli as depth_cli
from tests.characterization import harness

GOLD = Path(__file__).parent / "golden"
INSTANCES = {
    "mcx": "MultiCamera/BP_TestSensor_XAxis/DepthSensor",
    "mcy": "MultiCamera/BP_TestSensor_YAxis/DepthSensor",
    "ss": "SimpleScene/SensorSystem/BP_TestSensor/DepthSensor",
}


@pytest.mark.parametrize("key", list(INSTANCES))
def test_depth_pins(key, tmp_path, captures):
    inst = captures / INSTANCES[key]
    harness.run_lane(depth_cli.main,
                     ["depth-analysis", str(inst), "-o", str(tmp_path), "--light"])
    fp = harness.fingerprint(tmp_path)
    harness.assert_fingerprint(fp, GOLD / f"depth_{key}.json")
