"""Unit/regression tests for the flow lane (no golden fixture)."""
from rsforge.flow.core import (
    compute_temporal_diffs,
    assemble_sequence_result,
)


def _stat(frame: int, mean_mag: float) -> dict:
    """Minimal frame-stat dict for temporal-diff exercising."""
    return {
        "frame": frame,
        "mean_magnitude": mean_mag,
        "image_size": [4, 4],
        "timestamp": None,
    }


def test_temporal_diff_skips_gap():
    # flow#8: frames 2 and 5 are NOT consecutive (gap of 3). The diff must NOT
    # be emitted across the gap — otherwise a hole reads as one frame-to-frame
    # change. Expect zero diffs for [2, 5].
    stats = [_stat(2, 1.0), _stat(5, 4.0)]
    diffs = compute_temporal_diffs(stats)
    assert diffs == [], f"gap [2,5] must emit no temporal diff, got {diffs}"


def test_temporal_diff_emits_on_consecutive():
    # No-op guarantee: a fully-consecutive run (matches the fixture 2,3,4) emits
    # a diff for every adjacent pair, identical to the old gap-blind logic.
    stats = [_stat(2, 1.0), _stat(3, 1.5), _stat(4, 4.0)]
    diffs = compute_temporal_diffs(stats)
    assert [d["frame"] for d in diffs] == [3, 4]
    assert diffs[0]["magnitude_change"] == 0.5
    assert diffs[1]["magnitude_change"] == 2.5


def test_temporal_diff_partial_gap():
    # Mixed: 2->3 consecutive (emit), 3->6 gap (skip), 6->7 consecutive (emit).
    stats = [_stat(2, 1.0), _stat(3, 2.0), _stat(6, 5.0), _stat(7, 6.0)]
    diffs = compute_temporal_diffs(stats)
    assert [d["frame"] for d in diffs] == [3, 7]
    assert diffs[0]["magnitude_change"] == 1.0
    assert diffs[1]["magnitude_change"] == 1.0


def test_assemble_sequence_result_uses_gap_aware_diffs():
    # The shared assembler (flow#2) routes through the gap-aware diff helper.
    stats = [_stat(2, 1.0), _stat(5, 4.0)]
    result = assemble_sequence_result(
        frames=[2, 5], frame_stats=stats, fmt="exr",
        flow_dir="raw", sensor_dir="/tmp/x")
    assert result["temporal_diffs"] == []
    assert result["frame_stats"] == stats
    assert result["flow_format"] == "exr"
