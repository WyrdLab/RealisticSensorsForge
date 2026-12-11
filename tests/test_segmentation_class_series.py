"""Each class's pixel series lines up with ``frames``; a dropped frame is a gap.

Until 2026-10-27 ``merge_frame_results`` built ``class_pixel_counts`` by
appending one count per frame that HAD a semantic result, front-padding a new
class by its list position. A frame with none (a read drop, a frame the pool
lost) appended nothing, so every class seen before it slid one frame early:
frames 0 {1: 10}, 1 (error), 2 {1: 30, 2: 5} gave {1: [10, 30, 0], 2: [0, 0, 5]}.
A dropped frame's entry is now None (a missing count, never a 0, which is a
real count), and every consumer reads it as a gap.
"""
import json

import pytest


def _sem(frame, classes):
    """A compacted per-frame result with a semantic block."""
    return {"frame": frame, "semantic": {"classes": [
        {"class_id": c, "pixels": p} for c, p in classes]}}


def _error(frame):
    """A frame that failed, shaped as guarded_item returns it."""
    return {"frame": frame, "success": False, "error": "decode failed",
            "error_path": f"raw/{frame:06d}.png"}


def _merge(raw, frames):
    from rsforge.segmentation.core.analysis import merge_frame_results
    return merge_frame_results(raw, frames, {1: "car", 2: "tree"}, {},
                               has_semantic=True, has_instance=False)


def test_dropped_frame_is_a_gap_and_later_counts_stay_put():
    data = _merge([_sem(0, [(1, 10)]), _error(1), _sem(2, [(1, 30), (2, 5)])],
                  [0, 1, 2])
    assert data["class_pixel_counts"] == {1: [10, None, 30], 2: [0, None, 5]}
    assert data["total_pixels"] == 10


def test_drop_before_a_class_first_appears():
    data = _merge([_error(0), _sem(1, [(1, 10)]), _sem(2, [(1, 20), (2, 4)])],
                  [0, 1, 2])
    assert data["class_pixel_counts"] == {1: [None, 10, 20], 2: [None, 0, 4]}
    # One frame's pixel count, from the first frame that HAS one.
    assert data["total_pixels"] == 10


def test_no_drops_is_unchanged():
    # Expected values are the pre-fix code's output on this input (86653c3).
    data = _merge([_sem(0, [(0, 60), (1, 30), (2, 10)]),
                   _sem(1, [(0, 50), (1, 25), (2, 15), (3, 10)]),
                   _sem(2, [(0, 70), (3, 30)]),
                   _sem(3, [(0, 40), (1, 40), (3, 20)])],
                  [0, 1, 2, 3])
    cpc = data["class_pixel_counts"]
    assert cpc == {0: [60, 50, 70, 40], 1: [30, 25, 0, 40],
                   2: [10, 15, 0, 0], 3: [0, 10, 30, 20]}
    assert list(cpc) == [0, 1, 2, 3]
    assert data["total_pixels"] == 100


def test_consumers_skip_the_gap(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from rsforge.common.frame_drops import DropLedger
    from rsforge.segmentation.console import print_sequence_summary
    from rsforge.segmentation.core.colors import ThemeConfig
    from rsforge.segmentation.renderers.sequence import (
        render_class_distribution, render_class_timeseries)
    from rsforge.segmentation.renderers.summary import (
        build_summary_json, render_summary_composite)

    data = _merge([_sem(0, [(1, 10)]), _error(1), _sem(2, [(1, 30), (2, 5)])],
                  [0, 1, 2])

    summary = build_summary_json(data, DropLedger())
    json.dumps(summary, allow_nan=False)
    car = summary["classes"]["1"]
    assert (car["avg_pixels"], car["min_pixels"], car["max_pixels"]) == \
        (20.0, 10, 30)
    assert car["avg_percent"] == 200.0  # of total_pixels 10, frame 0's count
    assert summary["classes"]["2"]["avg_pixels"] == 2.5

    print_sequence_summary(data, {})
    out = capsys.readouterr().out
    car_row = next(line for line in out.splitlines()
                   if line.split()[:2] == ["1", "car"])
    assert car_row.split()[2] == "20"
    assert car_row.split()[-2:] == ["10", "30"]

    theme = ThemeConfig()
    colors = {1: (255, 0, 0), 2: (0, 255, 0)}
    render_class_distribution(data, tmp_path / "dist.png", colors, theme)
    render_class_timeseries(data, tmp_path / "ts.png", colors, theme)
    render_summary_composite(data, tmp_path / "_summary.png", colors, {},
                             theme)
    for name in ("dist.png", "ts.png", "_summary.png"):
        assert (tmp_path / name).is_file(), name


def test_first_frame_dropped_total_pixels_comes_from_a_read_frame(tmp_path):
    # Reviewer's case (2026-10-27): with frame 0 dropped every class's FIRST
    # count was a pad 0, so total_pixels was 0 and the class plots wrote
    # nothing while _summary.json's avg_percent read 0.
    from rsforge.common.frame_drops import DropLedger
    from rsforge.segmentation.renderers.summary import build_summary_json

    data = _merge([_error(0), _sem(1, [(0, 90), (1, 10)])], [0, 1])
    assert data["class_pixel_counts"] == {0: [None, 90], 1: [None, 10]}
    assert data["total_pixels"] == 100
    assert build_summary_json(data, DropLedger())["classes"]["1"][
        "avg_percent"] == 10.0

    pytest.importorskip("matplotlib")
    from rsforge.segmentation.core.colors import ThemeConfig
    from rsforge.segmentation.renderers.sequence import (
        render_class_distribution, render_class_timeseries)
    render_class_distribution(data, tmp_path / "dist.png", {}, ThemeConfig())
    render_class_timeseries(data, tmp_path / "ts.png", {}, ThemeConfig())
    assert (tmp_path / "dist.png").is_file()
    assert (tmp_path / "ts.png").is_file()


def test_absent_png_is_a_gap_like_a_read_error():
    # analyze_frame_semantic returns {} for an absent raw/ PNG: no error, and
    # no result either -- the same gap as a drop.
    absent = {"frame": 1, "semantic": {}}
    data = _merge([_sem(0, [(1, 10)]), absent, _sem(2, [(1, 30), (2, 5)])],
                  [0, 1, 2])
    assert data["class_pixel_counts"] == {1: [10, None, 30], 2: [0, None, 5]}
    assert data["total_pixels"] == 10
