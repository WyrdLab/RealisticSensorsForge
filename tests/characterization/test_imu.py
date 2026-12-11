"""Characterization: pin current imu-lane output."""
from pathlib import Path

import pytest

from rsforge.imu import cli as imu_cli
from tests.characterization import harness

GOLD = Path(__file__).parent / "golden"
INSTANCES = {
    "ss": "SimpleScene/SensorSystem/BP_TestSensor/IMUSensor",
}


@pytest.mark.parametrize("key", list(INSTANCES))
def test_imu_pins(key, tmp_path, captures):
    inst = captures / INSTANCES[key]
    harness.run_lane(imu_cli.main,
                     ["imu-analysis", str(inst), "-o", str(tmp_path), "--quiet"])
    fp = harness.fingerprint(tmp_path)
    # TWO goldens, on purpose: an IMU sample is a WINDOW under RS ADR-0034
    # (previous -> this capture) and an old capture cannot say so — the shim
    # reads it as an instant. The summary's capture_start_ns_min (and nothing
    # else) therefore differs by one step between the forms; every other lane
    # shares one golden across both.
    new = captures != harness.FIXTURES
    harness.assert_fingerprint(
        fp, GOLD / (f"imu_{key}_adr0034.json" if new else f"imu_{key}.json"))
