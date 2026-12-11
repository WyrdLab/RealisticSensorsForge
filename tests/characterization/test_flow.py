"""Characterization: pin current flow-lane output."""
from pathlib import Path

import pytest

from rsforge.flow import cli as flow_cli
from tests.characterization import harness

GOLD = Path(__file__).parent / "golden"
INSTANCES = {
    "ss": "SimpleScene/SensorSystem/BP_TestSensor/OpticalFlowSensor",
}


@pytest.mark.parametrize("key", list(INSTANCES))
def test_flow_pins(key, tmp_path, captures):
    inst = captures / INSTANCES[key]
    harness.run_lane(flow_cli.main,
                     ["flow-analysis", str(inst), "-o", str(tmp_path),
                      "--start-frame", "2", "--end-frame", "4", "--light"])
    fp = harness.fingerprint(tmp_path)
    harness.assert_fingerprint(fp, GOLD / f"flow_{key}.json")
