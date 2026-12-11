"""A depth frame with no valid pixel carries no depth statistics, never 0 cm.

Depth EXR is planar optical-z in CENTIMETRES and saturates at 65504 where
nothing was hit (sky); ``valid_depth_mask`` rejects that, so an all-sky frame
has no valid pixel at all. Until 2026-10-27 ``compute_frame_stats`` returned
0.0 for such a frame's min / max / mean depth and the pipeline reduced it as
data: frames of 500 cm, 1500 cm and all-sky gave a colour range of [0, 1500],
global_min 0.0 and mean_of_means 666.67. The thermal lane had the same bug
(tests/test_thermal_empty_frames.py). These run the real pipeline over
synthesised EXRs and read what it wrote.
"""
import csv
import json
import math

import numpy as np
import pytest

OpenEXR = pytest.importorskip("OpenEXR")
Imath = pytest.importorskip("Imath")

H, W = 64, 96
SKY = 65504.0  # the half-float no-hit saturation, cm


def _write_exr(path, value):
    arr = np.full((H, W), value, dtype=np.float32)
    header = OpenEXR.Header(W, H)
    header["channels"] = {
        "R": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))}
    out = OpenEXR.OutputFile(str(path), header)
    out.writePixels({"R": arr.tobytes()})
    out.close()


def _sensor(tmp_path, values, depth_config=None):
    sensor = tmp_path / "DepthSensor"
    raw = sensor / "raw"
    raw.mkdir(parents=True)
    for n, v in enumerate(values):
        _write_exr(raw / f"{n:06d}.exr", v)
    if depth_config is not None:
        (sensor / "sensor_config.json").write_text(
            json.dumps({"depth_config": depth_config}))
    return sensor


def _no_nan(token):
    raise AssertionError(f"_summary.json holds {token}, which is not JSON")


def _run(tmp_path, values, light, depth_config=None):
    from rsforge.depth.pipeline import run_pipeline
    out = tmp_path / "out"
    dropped = run_pipeline(_sensor(tmp_path, values, depth_config), out,
                           light=light, workers=1, quiet=True)
    assert dropped is not None and not dropped, "no frame may drop here"
    summary = json.loads((out / "_summary.json").read_text(),
                         parse_constant=_no_nan)
    with open(out / "frame_statistics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return out, summary, rows


@pytest.mark.parametrize("light", [True, False], ids=["light", "full"])
def test_first_frame_all_sky_is_listed_and_skipped(tmp_path, light):
    out, summary, rows = _run(tmp_path, [SKY, 500.0, 1500.0], light)

    assert summary["depth_range_used"] == {"min": 500.0, "max": 1500.0}
    assert summary["depth_stats"] == {
        "global_min": 500.0, "global_max": 1500.0,
        "mean_of_means": 1000.0, "std_of_means": 500.0}
    assert summary["frames_analyzed"] == 3
    assert summary["frames_empty"] == 1
    # Coverage is a real measurement of every frame: 0 for the sky frame.
    assert summary["coverage"]["min"] == 0.0

    assert [r["frame"] for r in rows] == ["0", "1", "2"]
    sky = rows[0]
    for col in ("min_depth", "max_depth", "mean_depth", "std_depth",
                "median_depth"):
        assert math.isnan(float(sky[col])), col
    assert sky["valid_pixels"] == "0"
    assert float(sky["coverage"]) == 0.0
    assert float(rows[1]["mean_depth"]) == 500.0

    assert (out / "frames" / "colorized" / "000000.png").is_file()
    if not light:
        assert (out / "_summary.png").is_file()
        assert (out / "sequence" / "depth_range.png").is_file()


def test_all_sky_run_has_no_range(tmp_path, capsys):
    out, summary, rows = _run(tmp_path, [SKY, SKY, SKY], light=False)

    assert summary["depth_range_used"] == {"min": None, "max": None}
    assert summary["depth_stats"] == {
        "global_min": None, "global_max": None,
        "mean_of_means": None, "std_of_means": None}
    assert summary["frames_analyzed"] == 3
    assert summary["frames_empty"] == 3
    assert len(rows) == 3
    assert all(math.isnan(float(r["mean_depth"])) for r in rows)
    assert "No depth range: every frame has no valid pixel" in \
        capsys.readouterr().out
    # The frames are still drawn: all black, which is what sky is.
    assert len(list((out / "frames" / "colorized").glob("*.png"))) == 3


def test_all_sky_run_with_a_configured_range_says_what_it_used(tmp_path,
                                                              capsys):
    out, summary, rows = _run(tmp_path, [SKY, SKY], light=True,
                              depth_config={"min_depth": 0,
                                            "max_depth": 1000})
    text = capsys.readouterr().out
    assert "No depth range" not in text
    assert "sensor_config" in text
    assert summary["depth_range_used"] == {"min": 0, "max": 1000}
    assert summary["depth_stats"]["global_min"] is None


def test_console_table_skips_all_sky_frames(capsys):
    from rsforge.depth.console import print_stats_table
    from rsforge.depth.core import compute_frame_stats

    frames = [np.full((H, W), v, dtype=np.float32)
              for v in (SKY, 500.0, 1500.0)]
    print_stats_table([compute_frame_stats(a, n) for n, a in enumerate(frames)])
    out = capsys.readouterr().out
    mean_row = next(line for line in out.splitlines()
                    if line.startswith("Mean depth"))
    assert mean_row.split()[-3:] == ["500.0", "1000.0", "1500.0"]
    assert "1 of 3 frames empty" in out


def test_compute_frame_stats_all_sky_carries_no_depths():
    from rsforge.depth.core import compute_frame_stats

    st = compute_frame_stats(np.full((H, W), SKY, dtype=np.float32), 4)
    assert st.empty
    assert (st.valid_pixels, st.total_pixels, st.coverage) == (0, H * W, 0.0)
    for name in ("min_depth", "max_depth", "mean_depth", "std_depth",
                 "median_depth"):
        assert getattr(st, name) is None, name


def test_depth_range_plot_draws_an_isolated_frame(tmp_path):
    pytest.importorskip("matplotlib")
    import cv2
    from rsforge.depth.core import compute_frame_stats
    from rsforge.depth.renderers import render_sequence_plots

    def count(png):
        img = cv2.imread(str(png))[:, :, ::-1].astype(int)
        return int((np.abs(img - np.array((76, 114, 176))).sum(axis=2)
                    < 40).sum())

    # 70 % at 400 cm, 30 % at 1000 cm: the mean (580) and the median (400)
    # sit apart, so the median's marker cannot cover the mean's.
    point = np.full((H, W), 400.0, dtype=np.float32)
    point[: int(H * 0.3)] = 1000.0
    counts = []
    for name, mid in (("point", point),
                      ("none", np.full((H, W), SKY, dtype=np.float32))):
        seq = tmp_path / name
        seq.mkdir()
        sky = np.full((H, W), SKY, dtype=np.float32)
        stats = [compute_frame_stats(a, n)
                 for n, a in enumerate([sky, mid, sky])]
        render_sequence_plots(stats, seq, 50)
        counts.append(count(seq / "depth_range.png"))
    assert counts[0] > counts[1], counts
