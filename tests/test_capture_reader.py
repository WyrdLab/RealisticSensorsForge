"""Unit guards for the shared capture-input access layer."""
import json
from pathlib import Path

import numpy as np
import pytest

from rsforge.common import capture_reader as cr

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
DEPTH_SS = FIX / "SimpleScene" / "SensorSystem" / "BP_TestSensor" / "DepthSensor"


def _write_sensor(tmp_path, frame=1, ts=300000015):
    """A sensor dir in the RS ADR-0034 form (an instant: end == start)."""
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / f"{frame:06d}.json").write_text(json.dumps({
        "capture_start_ns": ts, "capture_end_ns": ts,
        "extrinsics": {"transform_matrix_4x4": list(np.eye(4).flatten())},
    }))
    (tmp_path / "sensor_config.json").write_text(json.dumps({
        "sensor_type": "ESensorType::RGBDepthCamera",
        "intrinsics": {"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 240.0},
        "resolution": {"width": 640, "height": 480},
        "depth_config": {"max_depth": 50000},
    }))
    return tmp_path


def test_pose_timestamp_camera_model(tmp_path):
    s = _write_sensor(tmp_path)
    assert np.allclose(cr.pose_matrix(s, 1), np.eye(4))
    assert cr.capture_end_ns(s, 1) == 300000015
    assert cr.frame_window(s, 1) == (300000015, 300000015)
    cam = cr.camera_model(s)
    assert cam == {"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 240.0,
                   "width": 640, "height": 480}
    with pytest.raises(ValueError):
        cr.pose_matrix(s, 99)          # missing frame fails loud
    with pytest.raises(ValueError):
        cr.capture_end_ns(s, 99)


def test_camera_model_refuses_a_non_perspective_camera(tmp_path):
    """From the thermal host project's export-contract fixes (2026-09-25): an orthographic camera has no pinhole. RS writes
    "intrinsics": null for one; even an intrinsics object beside "orthographic" is refused."""
    s = _write_sensor(tmp_path)
    cfg = json.loads((s / "sensor_config.json").read_text())
    for intr in (None, cfg["intrinsics"]):
        cfg.update(projection="orthographic", intrinsics=intr,
                   ortho={"ortho_width": 450.0, "ortho_height": 337.5, "cm_per_pixel": 0.703125,
                          "cx": 320.0, "cy": 240.0})
        (s / "sensor_config.json").write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="orthographic"):
            cr.camera_model(s)
    # "perspective" and a config that predates the field (above) both read as a pinhole.
    cfg.update(projection="perspective", intrinsics={"fx": 1.0, "fy": 1.0, "cx": 2.0, "cy": 3.0},
               ortho=None)
    (s / "sensor_config.json").write_text(json.dumps(cfg))
    assert cr.camera_model(s)["cx"] == 2.0


def test_camera_model_warns_once_per_capture_when_projection_is_missing(tmp_path, capsys):
    """Review F5: old data (no "projection") reads as perspective, with ONE warning per capture."""
    cr._NO_PROJECTION_NOTED.clear()
    root = tmp_path / "Session"
    a = root / "Host" / "CamA"
    b = root / "Host" / "CamB"
    for d in (a, b):
        d.mkdir(parents=True)
        _write_sensor(d)
    cr.camera_model(a)
    cr.camera_model(b)
    cr.camera_model(a)
    err = capsys.readouterr().err
    assert err.count("without \"projection\"") == 1 and str(root) in err


def test_valid_depth_mask_masks_saturation_and_config_max():
    d = np.array([[0.0, 100.0, 65504.0],
                  [np.inf, 60000.0, 5000.0]], dtype=np.float32)
    cfg = {"depth_config": {"max_depth": 50000}}
    m = cr.valid_depth_mask(d, cfg)
    # 0 -> no; 100 -> yes; 65504 (no-hit saturation) -> no; inf -> no;
    # 60000 > max_depth -> no; 5000 -> yes
    assert m.tolist() == [[False, True, False], [False, False, True]]
    # without config, saturation still masks
    m2 = cr.valid_depth_mask(d, None)
    assert m2.tolist() == [[False, True, False], [False, True, True]]


def test_pair_frames_by_number_owner_rule():
    ts_a = {1: 100, 2: 200, 4: 400}
    ts_b = {1: 100, 2: 260, 3: 300}
    paired, skipped = cr.pair_frames_by_number(ts_a, ts_b, tolerance_ns=10)
    assert paired == [1]                       # 2 exceeds tolerance, 4 has no partner
    reasons = {s["frame"]: s["reason"] for s in skipped}
    assert 2 in reasons and "tolerance" in reasons[2]
    assert 4 in reasons and "no partner" in reasons[4]


def test_load_exr_channel_matches_depth_lane_on_fixture():
    # Consistency pin: the shared reader reproduces the (pinned) lane reader.
    from rsforge.depth.core import load_frame
    path = DEPTH_SS / "raw" / "000001.exr"
    ours = cr.load_exr_channel(path)
    lane = load_frame(path)
    assert ours.dtype == np.float32 and np.array_equal(ours, lane)
    with pytest.raises(Exception):
        cr.load_exr_channel(DEPTH_SS / "raw" / "does_not_exist.exr")  # fail loud


def test_png_loaders_return_rgb_and_class(tmp_path):
    import cv2
    # BGR on disk: B=10, G=20, R=200 -> loader must return RGB (200, 20, 10)
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2] = 10, 20, 200
    p = tmp_path / "rgb.png"
    cv2.imwrite(str(p), bgr)
    rgb = cr.load_rgb_png(p)
    assert rgb.shape == (4, 4, 3) and tuple(rgb[0, 0]) == (200, 20, 10)
    # class PNG: class id lives in the R channel (contract §3), BGRA on disk
    bgra = np.zeros((4, 4, 4), dtype=np.uint8)
    bgra[:, :, 2] = 14      # R = class 14
    bgra[:, :, 3] = 255
    p2 = tmp_path / "class.png"
    cv2.imwrite(str(p2), bgra)
    cls = cr.load_class_png(p2)
    assert cls.shape == (4, 4) and cls.dtype == np.uint8 and int(cls[0, 0]) == 14


# ── read_image: the ONE decode path (plan 2026-08-25 §1) ───────────────────

def test_read_image_absent_file_raises_file_not_found(tmp_path):
    """ABSENT != WRONG. Discovery legitimately enumerates a shorter frame set;
    a caller that NAMES a frame gets a loud miss, and — the point of the
    distinction — a miss its handler can tell from corruption without parsing a
    message."""
    missing = tmp_path / "nope.png"
    with pytest.raises(FileNotFoundError) as exc:
        cr.read_image(missing)
    # .filename, not just the message: a handler that never saw the call reads
    # the FILE from here. Without it an absent frame's drop carried the sentence
    # "no image file at ..." in the ledger's PATH column.
    assert exc.value.filename == str(missing)


def test_read_image_undecodable_file_raises_frame_decode_error(tmp_path):
    """Present but undecodable is the 2026-08-10 fault, reproduced rather than
    mocked: the same broken IDAT CRC, through the shared loader that the
    2026-08-10 sweep did not reach."""
    import shutil

    from rsforge.common.frame_drops import FrameDecodeError
    from tests.test_lane_drop_reporting import break_idat_crc

    src = sorted((FIX / "SimpleScene" / "SensorSystem" / "BP_TestSensor"
                  / "SceneCaptureSensor" / "rgb").glob("*.png"))[0]
    victim = tmp_path / src.name
    shutil.copy(src, victim)
    assert cr.read_image(victim) is not None    # decodes before we break it
    break_idat_crc(victim)

    with pytest.raises(FrameDecodeError) as exc:
        cr.read_image(victim)
    # .path, not the message: a handler records the file without re-parsing prose.
    assert exc.value.path == str(victim)


def test_read_image_recovers_a_flaky_read_and_says_so(tmp_path, monkeypatch, capsys):
    """A read that fails once and then succeeds is NOT a drop — but it is
    reported, because it is evidence the reading HOST is faulty (the 2026-08-10
    cause was a poisoned NFS page cache over a byte-perfect file). Without the
    retry, `read_image` would raise on the first None and the recoverable case
    would be indistinguishable from real corruption."""
    import cv2

    target = tmp_path / "000001.png"
    cv2.imwrite(str(target), np.zeros((4, 4, 3), dtype=np.uint8))
    calls = []

    def flaky(path, flags):
        calls.append(path)
        return None if len(calls) == 1 else np.zeros((4, 4, 3), dtype=np.uint8)

    monkeypatch.setattr(cv2, "imread", flaky)
    img = cr.read_image(target)
    assert img.shape == (4, 4, 3)
    assert len(calls) == 2
    assert "RECOVERED" in capsys.readouterr().out


# ── capture time: the ONE reader (RS ADR-0034; plan 2026-09-25 §3) ─────────
#
# Every branch of capture_window, plus the two facts the old-form rule rests
# on, pinned against the committed OLD fixtures (which stay committed for
# exactly this). The new form's end-to-end proof is every lane pin running on
# tests.new_format's rewrite of those fixtures (the ``captures`` fixture).

OLD_TA_CAPTURES = ("SimpleSceneOBB", "SeriesMultiComponent")


def test_new_form_is_read_as_written_exact_past_2_pow_53():
    big = 2 ** 53 + 1                        # a double cannot hold this
    assert cr.capture_window({"capture_start_ns": big,
                              "capture_end_ns": big + 7}) == (big, big + 7)


def test_new_form_wins_over_any_old_field():
    rec = {"capture_start_ns": 10, "capture_end_ns": 10,
           "timestamp_ns": 999, "delta_time": 0.5}
    assert cr.capture_window(rec) == (10, 10)


@pytest.mark.parametrize("rec", [
    {"capture_start_ns": 10},                              # end omitted
    {"capture_end_ns": 10},                                # start omitted
    {"capture_start_ns": 10.0, "capture_end_ns": 10},      # lost precision
    {"capture_start_ns": 10, "capture_end_ns": None},
    {"capture_start_ns": True, "capture_end_ns": 10},
    {"capture_start_ns": 11, "capture_end_ns": 10},        # start after end
    {"capture_end_ns": 10, "timestamp_ns": 5, "delta_time": 0.1},  # no fallback
])
def test_corrupt_new_form_raises(rec):
    with pytest.raises(cr.CaptureTimeError, match="corrupt capture time"):
        cr.capture_window(rec)


def test_a_window_is_read_as_written():
    assert cr.capture_window({"capture_start_ns": 10,
                              "capture_end_ns": 60}) == (10, 60)


def test_neither_form_is_none():
    assert cr.capture_window({"frame": 3}) is None
    assert cr.capture_window({"frame": 3}, tracked_actors=True) is None


def test_old_sensor_record_start_is_truncated_not_rounded():
    """The old writer did ``end = start + int64(double(dt) * 1e9)`` — a
    truncating cast. 0.05 s is float32 0.05000000074505806 s ->
    50000000.745 ns: round() would give a start 1 ns early."""
    rec = {"timestamp_ns": 300000013, "world_time": 0.25,
           "delta_time": 0.05000000074505806}
    assert cr.capture_window(rec) == (250000013, 250000013)


def test_old_sensor_record_shaped_like_real_rs_output():
    """Real RS output at a 0.2 s step (the thermal host project's M2Demo_1790327525, 39/39
    frames): float32 0.2 written %.17g is 0.20000000298023224 s, the writer's
    int64 cast made the step 200000002 ns, and round() would be 1 ns early."""
    start = 1790327525
    rec = {"timestamp_ns": start + 200000002, "world_time": 1.790327525,
           "delta_time": 0.20000000298023224}
    assert round(rec["delta_time"] * 1e9) == 200000003     # the trap
    assert cr.capture_window(rec) == (start, start)


def test_old_tracked_actors_is_recognised_by_shape_not_by_delta_time():
    """Old TrackedActors records carry delta_time too. A record with an
    ``actors`` key is TrackedActors even if the caller did not say so, and its
    timestamp_ns is already the start — nothing is subtracted."""
    rec = {"frame": 1, "timestamp_ns": 250000013, "world_time": 0.25,
           "delta_time": 0.05000000074505806, "actors": []}
    assert cr.capture_window(rec) == (250000013, 250000013)


def test_old_sensor_record_without_delta_time_raises():
    with pytest.raises(ValueError, match="delta_time"):
        cr.capture_window({"timestamp_ns": 300000013})


def test_old_tracked_actors_record_is_already_the_start():
    rec = {"frame": 1, "timestamp_ns": 250000013, "world_time": 0.25,
           "delta_time": 0.05000000074505806, "actors": []}
    assert cr.capture_window(rec, tracked_actors=True) == (250000013, 250000013)


@pytest.mark.parametrize("capture", OLD_TA_CAPTURES)
def test_old_sensor_instant_joins_old_tracked_actors_exactly(capture):
    """The join ADR-0034 makes exact holds on OLD captures through the shim.
    Expected values are the committed TrackedActors ``timestamp_ns`` read RAW
    (the old writer stamped TrackedActors at the frame's instant), not
    anything the shim computed. With round() this is 0 for 13."""
    root = FIX / capture
    ta_raw = {int(f.stem): json.loads(f.read_text())["timestamp_ns"]
              for f in root.rglob("TrackedActors/*.json")}
    checked = 0
    for meta in root.rglob("metadata/*.json"):
        rec = json.loads(meta.read_text())
        n = int(meta.stem)
        if n in ta_raw:
            assert cr.capture_window(rec) == (ta_raw[n], ta_raw[n]), meta
            assert int(rec["timestamp_ns"]) - round(rec["delta_time"] * 1e9) \
                != ta_raw[n], "fixture no longer tells trunc from round"
            checked += 1
    assert checked >= 3, checked
    for f in root.rglob("TrackedActors/*.json"):
        assert cr.capture_window(json.loads(f.read_text()),
                                 tracked_actors=True) == \
            (ta_raw[int(f.stem)], ta_raw[int(f.stem)])


def test_old_form_is_announced_once_per_capture(tmp_path, capsys):
    """Once per CAPTURE (the dir holding the actor dirs and TrackedActors/),
    not once per stream: nine sensors of one recording say it once."""
    cap = tmp_path / "SensorSystem"
    sensors = []
    for name in ("DepthSensor", "ThermalSensor"):
        d = cap / "BP_Actor" / name
        d.mkdir(parents=True)
        (d / "sensor_config.json").write_text(json.dumps(
            {"sensor_type": "ESensorType::ThermalCamera"}))
        sensors.append(d)
    (cap / "TrackedActors").mkdir()
    rec = {"timestamp_ns": 300000013, "delta_time": 0.05}
    for _ in range(3):
        for d in sensors:
            cr.capture_window(rec, source=d)
    cr.capture_window({"timestamp_ns": 5, "actors": []},
                      source=cap / "TrackedActors")
    err = capsys.readouterr().err
    assert err.count("old-form capture timing") == 1, err
    assert str(cap) in err
    new = {"capture_start_ns": 1, "capture_end_ns": 1}
    cr.capture_window(new, source=tmp_path / "other")
    assert capsys.readouterr().err == ""          # the new form is silent


@pytest.mark.parametrize("stype,flag", [("ESensorType::DVSCamera", "DVS"),
                                        ("ESensorType::IMU", "IMU")])
def test_old_dvs_and_imu_are_flagged_best_effort(tmp_path, capsys, stype, flag):
    d = tmp_path / "cap" / "Actor" / "S"
    d.mkdir(parents=True)
    (d / "sensor_config.json").write_text(json.dumps({"sensor_type": stype}))
    rec = {"timestamp_ns": 350000013, "delta_time": 0.05000000074505806}
    assert cr.capture_window(rec, source=d) == (300000013, 300000013)
    err = capsys.readouterr().err
    assert f"old-form {flag} window NOT recoverable" in err, err


def test_the_simplescene_dvs_fixture_quirk_is_the_fixtures_not_the_shims():
    """The committed SimpleScene DVS metadata carries delta_time
    0.049999997019767761 while every peer sensor of the same frames carries
    0.05000000074505806 — the fixture is internally inconsistent. The shim is
    exact to what RS WROTE: timestamp_ns - int(delta_time*1e9). So the DVS
    frame's converted instant lands 3 ns off its peers' (and off its own
    ``dvs_stats.capture_start_ns``). This pins the quirk as a quirk, so no
    one "fixes" the shim to it; tests.new_format derives the ADR-0034 DVS
    window from the peers' render instants instead."""
    base = FIX / "SimpleScene" / "SensorSystem" / "BP_TestSensor"
    dvs = json.loads((base / "DVSSensor" / "metadata" / "000002.json").read_text())
    rgb = json.loads((base / "SceneCaptureSensor" / "metadata"
                      / "000002.json").read_text())
    assert dvs["timestamp_ns"] == rgb["timestamp_ns"] == 350000015
    assert (dvs["delta_time"], rgb["delta_time"]) == \
        (0.049999997019767761, 0.05000000074505806)
    assert cr.capture_window(dvs) == (350000015 - 49999997,) * 2     # as written
    assert cr.capture_window(rgb) == (300000015,) * 2
    assert dvs["dvs_stats"]["capture_start_ns"] == 300000015          # the peers'


def test_frame_window_of_an_old_fixture_frame():
    """The committed fixtures ARE the old-capture proof: they read."""
    assert cr.frame_window(DEPTH_SS, 1) == (266666680, 266666680)


def _imu_table(tmp_path, header, rows):
    p = tmp_path / "imu_data.csv"
    p.write_text(header + "\n" + "\n".join(rows) + "\n")
    return np.genfromtxt(p, delimiter=",", names=True, dtype=None,
                         encoding="utf-8")


def test_imu_csv_new_form(tmp_path):
    t = _imu_table(tmp_path, "capture_start_ns,capture_end_ns,accel_x",
                   ["100,150,1.0", "150,200,2.0"])
    start, end = cr.imu_csv_windows(t, tmp_path)
    assert start.tolist() == [100, 150] and end.tolist() == [150, 200]


def test_imu_csv_old_form_uses_the_sensors_delta_time(tmp_path, capsys):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "000000.json").write_text(json.dumps(
        {"timestamp_ns": 283333345, "delta_time": 0.05000000074505806}))
    t = _imu_table(tmp_path, "timestamp_ns,accel_x",
                   ["283333345,1.0", "316666680,2.0"])
    start, end = cr.imu_csv_windows(t, tmp_path)
    assert start.tolist() == end.tolist() == [233333345, 266666680]
    assert "IMU window NOT recoverable" in capsys.readouterr().err


@pytest.mark.parametrize("header,rows,match", [
    ("capture_start_ns,capture_end_ns,accel_x", ["100,150,1.0", "200,150,2.0"],
     "after capture_end_ns on 1 row"),
    ("capture_end_ns,accel_x", ["150,1.0"], "only one of"),
    ("accel_x,accel_y", ["1.0,2.0"], "no capture-time columns"),
])
def test_imu_csv_unusable_time_raises(tmp_path, header, rows, match):
    t = _imu_table(tmp_path, header, rows)
    with pytest.raises(cr.CaptureTimeError, match=match):
        cr.imu_csv_windows(t, tmp_path)


def test_imu_csv_old_form_without_metadata_raises(tmp_path):
    t = _imu_table(tmp_path, "timestamp_ns,accel_x", ["283333345,1.0"])
    with pytest.raises(ValueError, match="delta_time"):
        cr.imu_csv_windows(t, tmp_path)


def test_nothing_but_the_shim_reads_the_old_time_fields():
    """Plan §3: ONE reader decides both fields. A second module reading an old
    key is a second, drifting copy of the conversion — or a silent null on a
    new capture (``.get`` of a key that no longer exists)."""
    import re
    src = Path(cr.__file__).resolve().parents[1]           # src/rsforge
    old = re.compile(r"\b(timestamp_ns|world_time|delta_time|timestamp_span_ns)\b")
    hits = [f"{f.relative_to(src)}:{i}"
            for f in sorted(src.rglob("*.py")) if f.name != "capture_reader.py"
            or f.parent.name != "common"
            for i, line in enumerate(f.read_text().splitlines(), 1)
            if old.search(line)]
    assert not hits, hits


def test_the_time_reader_does_not_drag_in_opencv():
    """common.manifest imports this module for the time reader and
    common/__init__ imports manifest, so a module-level ``import cv2`` here
    made every ``rsforge.common`` import need OpenCV — including the rsviewer
    seam (common.sensor_discovery), whose environment has no cv2: its suite
    went 30 red on it (2026-09-25). Checked in a fresh interpreter, because
    this one has long since imported cv2."""
    import subprocess
    import sys
    code = ("import sys, rsforge.common.sensor_discovery, rsforge.common.manifest, "
            "rsforge.common.capture_reader; "
            "sys.exit(1 if 'cv2' in sys.modules else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr or "cv2 was imported at module level"
