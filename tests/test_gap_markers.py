"""A lone point between two gaps must still draw on the over-time plots.

Empty thermal frames and dropped segmentation frames are NaN gaps in their
series (2026-10-27). A line plot joins neighbours only, so a finite point with
a gap on each side drew NOTHING: the reviewer measured 0 line pixels for
[nan, 1, nan, 2]. Each test renders the plot twice, the point present and the
point gone, and counts pixels of the series colour; equal counts mean the
point drew nothing (the legend, the same in both, cancels out).
"""
import numpy as np
import pytest

pytest.importorskip("matplotlib")


def _count(png, rgb, tol=40, box=(0.0, 1.0, 0.0, 1.0)):
    """Pixels within ``tol`` of ``rgb``, inside ``box`` = (x0, x1, y0, y1)
    as fractions of the image (y from the top)."""
    import cv2
    img = cv2.imread(str(png))[:, :, ::-1].astype(int)
    h, w = img.shape[:2]
    x0, x1, y0, y1 = box
    img = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return int((np.abs(img - np.array(rgb)).sum(axis=2) < tol).sum())


def test_thermal_temporal_plot_draws_an_isolated_frame(tmp_path):
    from rsforge.thermal.core import FrameStats, ThermalConfig
    from rsforge.thermal.renderers import render_summary_plots

    def st(n, t):
        if t is None:
            return FrameStats(n, None, None, None, None, None, 0)
        return FrameStats(n, t - 1, t + 1, t, 0.5, t, 10)

    counts = []
    for name, mid in (("point", 20.0), ("none", None)):
        out = tmp_path / name
        out.mkdir()
        render_summary_plots([st(0, None), st(1, mid), st(2, None)],
                             ThermalConfig(), out, 50, [])
        counts.append(_count(out / "temporal_temperature.png", (76, 114, 176)))
    assert counts[0] > counts[1], counts


def test_thermal_composite_draws_an_isolated_frame(tmp_path):
    from rsforge.thermal.core import FrameStats, ThermalConfig
    from rsforge.thermal.renderers import render_summary_composite

    def st(n, t):
        if t is None:
            return FrameStats(n, None, None, None, None, None, 0)
        return FrameStats(n, t - 1, t + 1, t, 0.5, t, 10)

    # Only the right (over-time) panel is counted.
    counts = []
    for name, mid in (("point", 20.0), ("none", None)):
        png = tmp_path / f"{name}.png"
        render_summary_composite(
            [st(0, 25.0), st(1, None), st(2, mid), st(3, None)],
            ThermalConfig(), png, 50)
        counts.append(_count(png, (76, 114, 176), box=(0.5, 1.0, 0.0, 1.0)))
    assert counts[0] > counts[1], counts


@pytest.mark.parametrize("which", ["sequence", "summary"])
def test_segmentation_class_timeseries_draws_an_isolated_frame(tmp_path, which):
    from rsforge.segmentation.core.colors import ThemeConfig
    from rsforge.segmentation.renderers.sequence import render_class_timeseries
    from rsforge.segmentation.renderers.summary import render_summary_composite

    magenta = (255, 0, 255)
    counts = []
    for name, series in (("point", [None, 10, None]),
                         ("none", [None, None, None])):
        data = {"frames": [0, 1, 2], "class_pixel_counts": {1: series},
                "total_pixels": 100, "class_names": {1: "car"},
                "frame_timestamps": {}, "instance_visibility": {},
                "instance_pixel_counts": {}, "frame_instance_counts": [],
                "image_size": [10, 10], "instance_map": {}}
        png = tmp_path / f"{name}.png"
        if which == "sequence":
            render_class_timeseries(data, png, {1: magenta}, ThemeConfig())
            box = (0.0, 1.0, 0.0, 1.0)
        else:
            render_summary_composite(data, png, {1: magenta}, {},
                                     ThemeConfig())
            # Only the top-middle "Class Over Time" panel: the class
            # distribution bars (top-left) are magenta too.
            box = (0.37, 0.63, 0.05, 0.5)
        counts.append(_count(png, magenta, box=box))
    assert counts[0] > counts[1], counts


def test_gap_style_only_marks_a_gapped_series():
    from rsforge.common.plotting import gap_style

    assert gap_style([1.0, 2.0, 3.0]) == {}
    assert gap_style(np.array([np.nan, 1.0, np.nan]))["marker"]
