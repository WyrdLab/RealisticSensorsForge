"""Unit guards for fuse-cam-cam's sensor choice (``camcam.select_actors``).

The depth source and the RGB target are chosen by sensor KIND (from
``sensor_config.json``'s ``sensor_type``, through ``discover_sensors``), not by
the files a sensor writes: thermal and optical flow also write ``raw/*.exr``,
and a depth sensor and a DVS sensor also write ``rgb/*.png``. The one place the
files count is inside the classifier: an OLD capture's shared
``ESensorType::RGBCamera`` is the planar camera when it has ``rgb/`` and the
cube when it has ``rgb_<Face>/`` (``sensor_discovery._classify``; the
MultiCamera fixture takes that path). Until 2026-10-30 camcam chose by files,
so a thermal sensor sorting first was back-projected as centimetres of depth.

Synthetic sessions only: ``select_actors`` reads names, never frame contents,
so the frame files are empty.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsforge.fusion.camcam import select_actors


def _sensor(session: Path, actor: str, name: str, sensor_type,
            streams: dict) -> Path:
    """Make ``<session>/<actor>/<name>`` with a config and empty frame files.

    ``sensor_type`` None writes a config that cannot be read (invalid JSON);
    ``streams`` maps a subfolder to the extension of its one frame.
    """
    d = session / actor / name
    d.mkdir(parents=True)
    cfg = d / "sensor_config.json"
    if sensor_type is None:
        cfg.write_text("{not json")
    else:
        cfg.write_text(json.dumps({"sensor_type": sensor_type}))
    for sub, ext in streams.items():
        (d / sub).mkdir()
        (d / sub / f"000001.{ext}").write_bytes(b"")
    return d


DEPTH_STREAMS = {"raw": "exr", "rgb": "png"}     # RS DepthSensor: raw depth + its RGB
RGB_STREAMS = {"rgb": "png"}


def test_a_thermal_sensor_sorting_first_is_not_the_depth_source(tmp_path):
    _sensor(tmp_path, "A_actor", "ThermalSensor", "ThermalCamera", {"raw": "exr"})
    depth = _sensor(tmp_path, "B_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    rgb = _sensor(tmp_path, "C_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)

    assert select_actors(tmp_path, None, None) == (depth, rgb)


def test_a_named_source_actor_without_a_depth_sensor_is_refused(tmp_path):
    _sensor(tmp_path, "A_actor", "ThermalSensor", "ThermalCamera", {"raw": "exr"})
    _sensor(tmp_path, "B_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    _sensor(tmp_path, "C_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)

    with pytest.raises(ValueError, match="no depth sensor on source actor 'A_actor'"):
        select_actors(tmp_path, "A_actor", None)


def test_thermal_and_flow_raw_exr_alone_is_no_depth_sensor(tmp_path):
    _sensor(tmp_path, "A_actor", "ThermalSensor", "ThermalCamera", {"raw": "exr"})
    _sensor(tmp_path, "B_actor", "OpticalFlowSensor", "OpticalFlowCamera",
            {"raw": "exr"})
    _sensor(tmp_path, "C_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)

    with pytest.raises(ValueError, match="no depth sensor"):
        select_actors(tmp_path, None, None)


def test_a_depth_sensor_without_raw_exr_frames_is_not_a_source(tmp_path):
    _sensor(tmp_path, "A_actor", "DepthSensor", "DepthCamera", {"metadata": "json"})
    depth = _sensor(tmp_path, "B_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    rgb = _sensor(tmp_path, "C_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)

    assert select_actors(tmp_path, None, None) == (depth, rgb)


def test_a_sensor_with_an_unreadable_config_is_warned_about_and_skipped(tmp_path):
    _sensor(tmp_path, "A_actor", "Mystery", None, DEPTH_STREAMS)
    depth = _sensor(tmp_path, "B_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    rgb = _sensor(tmp_path, "C_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)

    with pytest.warns(UserWarning, match="Mystery"):
        assert select_actors(tmp_path, None, None) == (depth, rgb)


# The RGB target: RS's DepthSensor and DVSSensor also publish rgb/*.png (their
# own colour view), so "has rgb/ PNGs" chose a depth sensor as the RGB camera —
# on MultiCamera itself, whose target was the other actor's DepthSensor.

def test_the_target_is_the_planar_camera_not_a_depth_sensor_beside_it(tmp_path):
    depth = _sensor(tmp_path, "A_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    _sensor(tmp_path, "A_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)
    _sensor(tmp_path, "B_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    rgb = _sensor(tmp_path, "B_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)

    assert select_actors(tmp_path, None, None) == (depth, rgb)


@pytest.mark.parametrize("name, sensor_type, streams", [
    ("DepthSensor", "DepthCamera", DEPTH_STREAMS),
    ("DVSSensor", "DVSCamera", {"raw": "csv", "rgb": "png"}),
])
def test_a_non_rgb_sensor_publishing_rgb_png_is_not_the_target(
        tmp_path, name, sensor_type, streams):
    depth = _sensor(tmp_path, "A_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    _sensor(tmp_path, "B_actor", name, sensor_type, streams)
    rgb = _sensor(tmp_path, "C_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)

    assert select_actors(tmp_path, None, None) == (depth, rgb)


def test_rgb_png_from_depth_and_dvs_alone_is_no_rgb_camera(tmp_path):
    _sensor(tmp_path, "A_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    _sensor(tmp_path, "B_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    _sensor(tmp_path, "B_actor", "DVSSensor", "DVSCamera", {"raw": "csv", "rgb": "png"})

    with pytest.raises(ValueError, match="no RGB camera"):
        select_actors(tmp_path, None, None)


# Selection is by KIND, so a sensor whose folder name and stream layout both
# point one way and whose sensor_type points the other must follow the type.
# These kill two plausible wrong fixes that the tests above let through:
# choosing by folder name ("Depth" / "SceneCapture" in the name) and choosing
# by a finer layout (depth = raw/ EXR AND rgb/ PNG; camera = rgb/ and no raw/).

def test_the_depth_source_follows_the_type_not_the_name_or_the_layout(tmp_path):
    # Named DepthSensor, with a depth sensor's raw+rgb layout, sorting first --
    # but a thermal camera.
    _sensor(tmp_path, "A_actor", "DepthSensor", "ThermalCamera", DEPTH_STREAMS)
    depth = _sensor(tmp_path, "B_actor", "Probe", "DepthCamera", {"raw": "exr"})
    rgb = _sensor(tmp_path, "C_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)

    assert select_actors(tmp_path, None, None) == (depth, rgb)


def test_the_rgb_target_follows_the_type_not_the_name_or_the_layout(tmp_path):
    depth = _sensor(tmp_path, "A_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    # rgb/ PNGs and no raw/, sorting first -- but a DVS sensor.
    _sensor(tmp_path, "B_actor", "Aux", "DVSCamera", RGB_STREAMS)
    rgb = _sensor(tmp_path, "B_actor", "Cam", "RGBCamera", RGB_STREAMS)

    assert select_actors(tmp_path, None, None) == (depth, rgb)


def test_old_capture_spellings_select_by_kind(tmp_path):
    # Before RS wrote bare names: depth was ESensorType::RGBDepthCamera, and the
    # planar camera and the cube shared ESensorType::RGBCamera (told apart by
    # rgb/ against rgb_<Face>/, sensor_discovery's one structural tiebreak).
    depth = _sensor(tmp_path, "A_actor", "Probe", "ESensorType::RGBDepthCamera",
                    DEPTH_STREAMS)
    _sensor(tmp_path, "B_actor", "Cube", "ESensorType::RGBCamera", {"rgb_PosX": "png"})
    rgb = _sensor(tmp_path, "B_actor", "View", "ESensorType::RGBCamera", RGB_STREAMS)

    assert select_actors(tmp_path, None, None) == (depth, rgb)



def test_a_named_target_actor_without_a_planar_camera_is_named(tmp_path):
    _sensor(tmp_path, "A_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    _sensor(tmp_path, "B_actor", "DepthSensor", "DepthCamera", DEPTH_STREAMS)
    _sensor(tmp_path, "C_actor", "SceneCaptureSensor", "RGBCamera", RGB_STREAMS)

    with pytest.raises(ValueError, match="'B_actor'"):
        select_actors(tmp_path, None, "B_actor")
