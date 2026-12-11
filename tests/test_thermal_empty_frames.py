"""An all-NaN thermal frame carries no statistics, and no reduction reads it as 0 °C.

Thermal marks no-hit as NaN, and a frame can be 100 % NaN (a view of open sky,
mind.md #2). Until 2026-10-27 ``compute_frame_stats`` returned 0.0 for such a
frame's min / max / mean, and every caller took it as a temperature: frames of
25 °C, 35 °C and all-NaN gave a colour range of [0, 35] and a mean of means of
20.0. These run the real pipeline over synthesised EXRs and read what it wrote.
Correction 2026-11-02: mind.md is an agent record, archived and not in the public repository.
"""
import csv
import json
import math

import numpy as np
import pytest

OpenEXR = pytest.importorskip("OpenEXR")
Imath = pytest.importorskip("Imath")

# Big enough for the legend bar (renderers.render_frame_with_legend: ~52 px
# tall, 12 px side margins); a smaller frame fails to render, not to analyse.
H, W = 64, 96


def _write_exr(path, value):
    """Write an (H, W) float32 R-channel EXR filled with ``value`` (°C or NaN)."""
    arr = np.full((H, W), value, dtype=np.float32)
    header = OpenEXR.Header(W, H)
    header["channels"] = {
        "R": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))}
    out = OpenEXR.OutputFile(str(path), header)
    out.writePixels({"R": arr.tobytes()})
    out.close()


def _sensor(tmp_path, values):
    """A thermal sensor folder whose raw/ frame n is uniformly ``values[n]``."""
    sensor = tmp_path / "ThermalSensor"
    raw = sensor / "raw"
    raw.mkdir(parents=True)
    for n, v in enumerate(values):
        _write_exr(raw / f"{n:06d}.exr", v)
    return sensor


def _no_nan(token):
    raise AssertionError(f"_summary.json holds {token}, which is not JSON")


def _run(tmp_path, values, light, **kw):
    from rsforge.thermal.pipeline import run_pipeline
    out = tmp_path / "out"
    dropped = run_pipeline(_sensor(tmp_path, values), out, light=light,
                           workers=1, quiet=True, **kw)
    assert dropped is not None and not dropped, "no frame may drop here"
    summary = json.loads((out / "_summary.json").read_text(),
                         parse_constant=_no_nan)
    with open(out / "frame_statistics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return out, summary, rows


@pytest.mark.parametrize("light", [True, False], ids=["light", "full"])
def test_empty_frame_is_listed_and_skipped_in_every_reduction(tmp_path, light):
    out, summary, rows = _run(tmp_path, [25.0, 35.0, np.nan], light)

    assert summary["color_range"]["min_c"] == 25.0
    assert summary["color_range"]["max_c"] == 35.0
    ts = summary["temperature_stats"]
    assert ts["global_min_c"] == 25.0
    assert ts["global_max_c"] == 35.0
    assert ts["mean_of_means_c"] == 30.0
    assert ts["std_of_means_c"] == 5.0
    assert summary["frames_analyzed"] == 3
    assert summary["frames_empty"] == 1

    # Every frame is a row; the empty one says nan, which float() parses.
    assert [r["frame"] for r in rows] == ["0", "1", "2"]
    assert float(rows[0]["mean_temp_c"]) == 25.0
    empty = rows[2]
    for col in ("min_temp_c", "max_temp_c", "mean_temp_c", "std_temp_c",
                "median_temp_c"):
        assert math.isnan(float(empty[col])), col

    # The colorized stream still holds the empty frame (all black).
    assert (out / "frames" / "colorized" / "000002.png").is_file()
    if not light:
        assert (out / "frames" / "colorized_legend" / "000002.png").is_file()
        assert (out / "_summary.png").is_file()


def test_all_empty_run_has_no_range(tmp_path, capsys):
    out, summary, rows = _run(tmp_path, [np.nan, np.nan, np.nan], light=False)

    assert summary["color_range"]["min_c"] is None
    assert summary["color_range"]["max_c"] is None
    assert summary["color_range"]["log_scale"] is False
    assert summary["temperature_stats"] == {
        "global_min_c": None, "global_max_c": None,
        "mean_of_means_c": None, "std_of_means_c": None}
    assert summary["frames_analyzed"] == 3
    assert summary["frames_empty"] == 3
    assert len(rows) == 3
    assert all(math.isnan(float(r["mean_temp_c"])) for r in rows)

    out_text = capsys.readouterr().out
    assert "No temperature range: every frame is empty" in out_text
    assert "legend frames not written" in out_text
    # Black frames are still written; a legend would label a scale nothing has.
    assert len(list((out / "frames" / "colorized").glob("*.png"))) == 3
    assert not (out / "frames" / "colorized_legend").exists()


def test_console_table_skips_empty_frames(capsys):
    from rsforge.thermal.console import print_stats_table
    from rsforge.thermal.core import compute_frame_stats

    frames = [np.full((H, W), v, dtype=np.float32)
              for v in (25.0, 35.0, np.nan)]
    print_stats_table([compute_frame_stats(a, n) for n, a in enumerate(frames)])
    out = capsys.readouterr().out
    mean_row = next(line for line in out.splitlines()
                    if line.startswith("Mean temp"))
    assert mean_row.split()[-3:] == ["25.00", "30.00", "35.00"]
    assert "1 of 3 frames empty" in out


def test_compute_frame_stats_all_nan_carries_no_statistics():
    from rsforge.thermal.core import compute_frame_stats

    st = compute_frame_stats(np.full((H, W), np.nan, dtype=np.float32), 7)
    assert st.frame_number == 7
    assert st.pixel_count == 0
    assert st.empty
    for name in ("min_temp", "max_temp", "mean_temp", "std_temp",
                 "median_temp"):
        assert getattr(st, name) is None, name


def test_all_empty_run_with_a_temp_range_says_what_it_used(tmp_path, capsys):
    out, summary, rows = _run(tmp_path, [np.nan, np.nan], light=False,
                              temp_range=(0.0, 50.0))
    text = capsys.readouterr().out
    assert "No temperature range" not in text
    assert "every frame is empty" in text.lower()
    assert "--temp-range" in text
    assert summary["color_range"]["min_c"] == 0.0
    assert summary["color_range"]["max_c"] == 50.0
    # The range was given, so the legend has a scale to label.
    assert len(list((out / "frames" / "colorized_legend").glob("*.png"))) == 2


def test_all_empty_run_with_log_temp_records_no_log_scale(tmp_path):
    out, summary, rows = _run(tmp_path, [np.nan, np.nan], light=True,
                              log_temp=True)
    assert summary["color_range"] == {"min_c": None, "max_c": None,
                                      "log_scale": False}
