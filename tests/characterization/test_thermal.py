"""Characterization: pin current thermal-lane output."""
from pathlib import Path

import pytest

from rsforge.thermal import cli as th_cli
from tests.characterization import harness

GOLD = Path(__file__).parent / "golden"
INSTANCES = {
    "ss": "SimpleScene/SensorSystem/BP_TestSensor/ThermalSensor",
}


@pytest.mark.parametrize("key", list(INSTANCES))
def test_thermal_pins(key, tmp_path, captures):
    inst = captures / INSTANCES[key]
    harness.run_lane(th_cli.main,
                     ["thermal-analysis", str(inst), "-o", str(tmp_path),
                      "--start-frame", "2", "--end-frame", "4", "--light"])
    fp = harness.fingerprint(tmp_path)
    harness.assert_fingerprint(fp, GOLD / f"thermal_{key}.json")
