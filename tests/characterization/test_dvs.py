"""Characterization: pin current dvs-lane output."""
from pathlib import Path

import pytest

from rsforge.dvs.cli import commands as dvs_cmd
from tests.characterization import harness

GOLD = Path(__file__).parent / "golden"
INSTANCES = {
    "ss": "SimpleScene/SensorSystem/BP_TestSensor/DVSSensor",
}


@pytest.mark.parametrize("key", list(INSTANCES))
def test_dvs_pins(key, tmp_path, captures):
    inst = captures / INSTANCES[key]
    harness.run_lane(dvs_cmd.main,
                     ["dvs-analysis", "viz", str(inst / "raw"), "-o", str(tmp_path),
                      "--start-frame", "2", "--end-frame", "4", "--all-outputs",
                      "--light"])
    fp = harness.fingerprint(tmp_path)
    harness.assert_fingerprint(fp, GOLD / f"dvs_{key}.json")


def test_dvs_manifest_rows_carry_the_dvs_window(tmp_path, captures):
    """The golden pins manifest row KEYS; this pins the VALUES (RS ADR-0034).

    Expected values are computed here from the committed OLD fixture files by
    the old writer's rule (render instant = timestamp_ns - int(delta_time*1e9)),
    independently of Forge's reader and of tests.new_format:

    * new form: a DVS frame is a window previous render -> this render, so
      end = this frame's render instant and start = the previous frame's (the
      instants read off the optical-flow sensor, an instant peer with frames
      1-4 of the same capture);
    * old form: the window is not recoverable — an instant at the DVS record's
      own conversion (3 ns off its peers: the fixture's quirk, see
      test_capture_reader).
    """
    import json

    rel = INSTANCES["ss"]
    harness.run_lane(dvs_cmd.main,
                     ["dvs-analysis", "viz", str(captures / rel / "raw"), "-o",
                      str(tmp_path), "--start-frame", "2", "--end-frame", "4",
                      "--light"])
    old = harness.FIXTURES / rel

    def meta(sensor_dir, n):
        return json.loads((sensor_dir / "metadata" / f"{n:06d}.json").read_text())

    def instant(rec):
        return rec["timestamp_ns"] - int(rec["delta_time"] * 1e9)

    flow = old.parent / "OpticalFlowSensor"
    new = captures != harness.FIXTURES
    rows = json.loads((tmp_path / "polarity_frame" / "_frame_manifest.json")
                      .read_text())["frames"]
    assert [r["frame_number"] for r in rows] == [2, 3, 4]
    for r in rows:
        n = r["frame_number"]
        if new:
            want = (instant(meta(flow, n - 1)), instant(meta(flow, n)))
            assert want[1] - want[0] > 0
        else:
            want = (instant(meta(old, n)),) * 2
        assert (r["capture_start_ns"], r["capture_end_ns"]) == want, (n, new)
