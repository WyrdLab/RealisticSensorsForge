"""Unit/regression tests for the imu lane conformance changes (no golden).

Covers the behavior-preserving doctrine fixes that the golden does not exercise
(it passes neither --start-frame nor -w): imu#4 (reject -w>1 loudly) and imu#3
(reject --start-frame/--end-frame loudly rather than silently no-op'ing).
"""
from pathlib import Path

import pytest

from rsforge.imu import cli as imu_cli
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
INST = FIX / "SimpleScene/SensorSystem/BP_TestSensor/IMUSensor"


def test_workers_gt_one_rejected_loudly(tmp_path):
    # imu#4: sequential lane must reject -w>1, not accept-and-ignore (§2).
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(
            imu_cli.main,
            ["imu-analysis", str(INST), "-o", str(tmp_path), "-w", "2", "--quiet"],
        )
    assert exc.value.code not in (0, None)
    # No output should have been written before the parse error.
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("flag", ["--start-frame", "--end-frame"])
def test_frame_range_rejected_loudly(tmp_path, flag):
    # imu#3: frame-range flags were silent no-ops (no loader sets `frame`).
    # imu is a VP4 time-series with no frame index → reject loudly, not silent.
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(
            imu_cli.main,
            ["imu-analysis", str(INST), "-o", str(tmp_path), flag, "5", "--quiet"],
        )
    assert exc.value.code not in (0, None)
    assert not any(tmp_path.iterdir())


def test_workers_one_is_accepted(tmp_path):
    # -w 1 / 0 / unset are honored as "sequential" (run-all passes the global -w).
    harness.run_lane(
        imu_cli.main,
        ["imu-analysis", str(INST), "-o", str(tmp_path), "-w", "1", "--quiet"],
    )
    assert (tmp_path / "_summary.json").exists()


def test_summary_persists_motion_events_and_timestamp_range(tmp_path):
    # imu#7: motion-event stats + timestamp range now land in _summary.json.
    import json

    harness.run_lane(
        imu_cli.main,
        ["imu-analysis", str(INST), "-o", str(tmp_path), "--quiet"],
    )
    summary = json.loads((tmp_path / "_summary.json").read_text())
    for key in ("motion_event_count", "motion_event_threshold", "motion_events",
                "capture_start_ns_min", "capture_end_ns_max"):
        assert key in summary, f"missing {key} in _summary.json"
    assert isinstance(summary["motion_events"], list)
    assert summary["capture_end_ns_max"] >= summary["capture_start_ns_min"]
