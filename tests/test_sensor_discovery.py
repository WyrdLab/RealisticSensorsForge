"""Unit tests for structure-based sensor discovery (common.sensor_discovery)."""
from pathlib import Path

import pytest

from rsforge.common import sensor_discovery as sd

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
SIMPLE = FIX / "SimpleScene"
MULTI = FIX / "MultiCamera"


def _kinds(instances):
    return sorted(i.kind for i in instances)


def test_session_root_with_group_level_finds_all(recwarn):
    """SimpleScene nests sensors under SensorSystem/<Actor>/ — discovery from the
    session ROOT must still find all 9, classified by sensor_type not depth."""
    inst = sd.discover_sensors(SIMPLE)
    assert _kinds(inst) == sorted([
        "dvs", "depth", "imu", "lidar", "flow",
        "segmentation", "thermal", "scenecapture", "scenecapturecube",
    ])
    assert sd.actor_names(inst) == ["BP_TestSensor"]


def test_old_data_rgbcamera_ambiguity_resolved_structurally():
    """OLD DATA. Captures from before RS wrote bare names (the committed
    fixtures) give SceneCapture and SceneCaptureCube the SAME prefixed type,
    ``ESensorType::RGBCamera``; the planar one (rgb/) -> scenecapture, the cube
    (rgb_<Face>/) -> scenecapturecube, by folder layout."""
    by_path = {i.path.name: i.kind for i in sd.discover_sensors(SIMPLE)}
    assert by_path["SceneCaptureSensor"] == "scenecapture"
    assert by_path["SceneCaptureCubeSensor"] == "scenecapturecube"
    # both really do carry the same raw type
    types = {i.path.name: i.sensor_type for i in sd.discover_sensors(SIMPLE)}
    assert types["SceneCaptureSensor"] == types["SceneCaptureCubeSensor"] == "ESensorType::RGBCamera"


# NEW DATA: RS writes the bare enum name, the cube has its own value and depth
# writes DepthCamera. Each type with the output folder its sensor publishes.
_NEW_FORMAT = {
    "DVSSensor":              ("DVSCamera",         ["raw"],          "dvs"),
    "DepthSensor":            ("DepthCamera",       ["raw"],          "depth"),
    "IMUSensor":              ("IMU",               ["metadata"],     "imu"),
    "LiDARSensor":            ("LiDAR",             ["raw"],          "lidar"),
    "OpticalFlowSensor":      ("OpticalFlowCamera", ["raw"],          "flow"),
    "SemanticSensor":         ("SemanticCamera",    ["raw"],          "segmentation"),
    "ThermalSensor":          ("ThermalCamera",     ["raw"],          "thermal"),
    "SceneCaptureSensor":     ("RGBCamera",         ["rgb"],          "scenecapture"),
    "SceneCaptureCubeSensor": ("RGBCubeCamera",     ["rgb_PosX", "rgb_NegX"],
                               "scenecapturecube"),
}


def _new_format_sensor(root, name, sensor_type, streams):
    d = root / "BP_Rig" / name
    for s in streams:
        (d / s).mkdir(parents=True)
    (d / "sensor_config.json").write_text(f'{{"sensor_type": "{sensor_type}"}}')
    return d


@pytest.mark.parametrize("name", sorted(_NEW_FORMAT))
def test_new_format_bare_types_map_to_their_kinds(tmp_path, recwarn, name):
    sensor_type, streams, kind = _NEW_FORMAT[name]
    _new_format_sensor(tmp_path, name, sensor_type, streams)
    inst = sd.discover_sensors(tmp_path)
    assert [(i.path.name, i.sensor_type, i.kind) for i in inst] == \
        [(name, sensor_type, kind)]
    assert not recwarn.list, [str(w.message) for w in recwarn.list]


def test_new_format_rgbcamera_is_the_flat_camera_without_a_folder_tiebreak(tmp_path):
    """A bare ``RGBCamera`` is the flat camera by its type alone: even laid out
    like a cube (rgb_<Face>/ only, no rgb/), it is scenecapture. The folder
    tiebreak exists only for the old prefixed type, which the cube shared."""
    _new_format_sensor(tmp_path, "OddCamera", "RGBCamera", ["rgb_PosX"])
    inst = sd.discover_sensors(tmp_path)
    assert [i.kind for i in inst] == ["scenecapture"]


def test_new_format_rgbcubecamera_is_the_cube_without_a_folder_tiebreak(tmp_path):
    """The mirror case: a bare ``RGBCubeCamera`` is the cube by its type alone,
    even laid out like a planar camera (rgb/ only, no rgb_<Face>/)."""
    _new_format_sensor(tmp_path, "OddCube", "RGBCubeCamera", ["rgb"])
    inst = sd.discover_sensors(tmp_path)
    assert [i.kind for i in inst] == ["scenecapturecube"]


def test_old_rgbcamera_with_neither_layout_is_warned_and_skipped(tmp_path):
    """OLD DATA. The prefixed ``ESensorType::RGBCamera`` is resolved only by its
    folders; with neither rgb/ nor rgb_<Face>/ there is nothing to resolve it by,
    so it is reported, not guessed."""
    _new_format_sensor(tmp_path, "BareCamera", "ESensorType::RGBCamera", ["metadata"])
    with pytest.warns(UserWarning, match="unrecognized sensor_type"):
        inst = sd.discover_sensors(tmp_path)
    assert inst == []


def test_old_rgbcamera_with_both_layouts_is_the_planar_camera(tmp_path):
    """OLD DATA, pinning today's tiebreak order: rgb/ is checked first, so a
    folder holding both rgb/ and rgb_<Face>/ classifies as the planar camera."""
    _new_format_sensor(tmp_path, "BothCamera", "ESensorType::RGBCamera",
                       ["rgb", "rgb_PosX"])
    inst = sd.discover_sensors(tmp_path)
    assert [i.kind for i in inst] == ["scenecapture"]


def test_multi_actor_discovery():
    """MultiCamera has two separated actors, each with the same sensor kinds."""
    inst = sd.discover_sensors(MULTI)
    assert sd.actor_names(inst) == ["BP_TestSensor_XAxis", "BP_TestSensor_YAxis"]
    # each actor: scenecapture + depth + segmentation
    per_actor = {}
    for i in inst:
        per_actor.setdefault(i.actor, []).append(i.kind)
    for a, kinds in per_actor.items():
        assert sorted(kinds) == ["depth", "scenecapture", "segmentation"], a


def test_entry_at_actor_level():
    """Pointing at an actor dir finds its sensors directly beneath."""
    inst = sd.discover_sensors(SIMPLE / "SensorSystem" / "BP_TestSensor")
    assert len(inst) == 9
    assert sd.actor_names(inst) == ["BP_TestSensor"]


def test_entry_at_single_sensor_dir():
    """Pointing at one sensor dir returns just that sensor."""
    inst = sd.discover_sensors(SIMPLE / "SensorSystem" / "BP_TestSensor" / "LiDARSensor")
    assert len(inst) == 1
    assert inst[0].kind == "lidar"
    assert inst[0].actor == "BP_TestSensor"


def test_unrecognized_sensor_warns_not_raises(tmp_path):
    """A sensor_config with an unknown type is warned about and skipped, not
    silently processed (surface malformed/moved data, don't mask it)."""
    bad = tmp_path / "WeirdActor" / "MysterySensor"
    bad.mkdir(parents=True)
    (bad / "sensor_config.json").write_text('{"sensor_type": "ESensorType::Bogus"}')
    with pytest.warns(UserWarning, match="unrecognized sensor_type"):
        inst = sd.discover_sensors(tmp_path)
    assert inst == []


@pytest.mark.parametrize("payload", [
    b'{"sensor_type": "\xff"}',          # not UTF-8: UnicodeDecodeError
    b'\xef\xbb\xbf{"sensor_type": "LiDAR"}',  # BOM: json rejects it as text
    b"[1]",                              # JSON, but not an object
    b'"LiDAR"',                          # JSON string, not an object
    b'{"sensor_type": 3}',               # sensor_type not a string
    b'{"sensor_type": ["LiDAR"]}',
    b'{"sensor_type": "LiD',             # truncated
], ids=["non_utf8", "bom", "json_list", "json_str", "type_int", "type_list",
        "truncated"])
def test_unreadable_config_warns_skips_and_discovery_continues(tmp_path, payload):
    """A sensor_config that cannot be read as an object with a string
    ``sensor_type`` is warned about and skipped, and the walk goes on: the
    good sibling sensor is still found. Before 2026-10-26 the first, third,
    fourth, fifth and sixth shapes RAISED out of discover_sensors (decode
    error / AttributeError), so one bad file hid every sensor in the capture
    from rsviewer and run-all."""
    good = tmp_path / "Actor" / "Good"
    good.mkdir(parents=True)
    (good / "sensor_config.json").write_text('{"sensor_type": "LiDAR"}',
                                            encoding="utf-8")
    bad = tmp_path / "Actor" / "Bad"
    bad.mkdir()
    (bad / "sensor_config.json").write_bytes(payload)
    with pytest.warns(UserWarning, match="missing/unreadable sensor_type"):
        inst = sd.discover_sensors(tmp_path)
    assert [(i.path.name, i.kind) for i in inst] == [("Good", "lidar")]


def test_missing_path_raises():
    with pytest.raises(ValueError, match="does not exist"):
        sd.discover_sensors("/no/such/capture/dir")


# ── the published surface (out-of-repo caller) ──────────────────────────────
#
# `SensorInstance` and `discover_sensors` are NOT internal. They are the WHOLE
# dependency of a separate repository — RealisticSensorsViewer (package
# `rsviewer`, CLI `rsview`), extracted from this one on 2026-08-17, which
# imports exactly these two names from `rsforge.common.sensor_discovery` and
# nothing else. See AGENTS.md, the published-surface paragraph:
#
#   "it consumes rsforge as a dependency through ONE adapter module — that is
#    common/sensor_discovery.py, whose SensorInstance / discover_sensors
#    signature is a PUBLISHED surface with an out-of-repo caller: changing it
#    breaks rsviewer, and no test here will say so."
#
# The second guard that used to watch this from the consumer side
# (tests/viewer/test_architecture_viewer.py) left with the viewer code, so this
# test is the only thing standing between a rename here and a broken import
# there. It pins names, order, parameter kinds and defaults — not behaviour,
# which the tests above already cover, and not annotation reprs, which drift
# across Python versions without breaking any caller.
#
# If this test fails you are changing a cross-repo contract. That is allowed —
# it is a tripwire, not a freeze — but it must be COORDINATED: land the change
# in RealisticSensorsViewer first, or update both repos together. Do not
# silence it and move on.

_RSVIEWER_WARNING = (
    "This is a PUBLISHED surface: RealisticSensorsViewer (out-of-repo, package "
    "`rsviewer`) imports SensorInstance and discover_sensors from "
    "rsforge.common.sensor_discovery and is its ONLY dependency on this repo. "
    "Nothing in THIS repo will otherwise flag the break at change time -- it "
    "surfaces later, in rsviewer's own runs against the changed rsforge. See "
    "AGENTS.md, the published-surface paragraph. Coordinate the change in "
    "rsviewer first, or update both repos together."
)


def test_published_surface_contract_rsviewer():
    import dataclasses
    import inspect

    # 1. SensorInstance's field names, IN ORDER. rsviewer reads these as
    #    ATTRIBUTES (verified against rsviewer's adapter.py/loading.py,
    #    2026-08-18 -- it never constructs the dataclass itself), so the names
    #    are the contract; order is pinned too because it costs nothing to hold
    #    and a reorder silently changes astuple()/positional construction for
    #    any future caller.
    fields = [f.name for f in dataclasses.fields(sd.SensorInstance)]
    assert fields == ["path", "actor", "sensor_type", "kind"], (
        f"SensorInstance fields changed to {fields}. {_RSVIEWER_WARNING}")

    # 2. discover_sensors' parameters: name, kind (positional vs keyword-only),
    #    and default. Compared as a tuple table rather than str(signature) --
    #    annotation reprs vary by Python version and break nothing downstream.
    params = [(p.name, p.kind, p.default)
              for p in inspect.signature(sd.discover_sensors).parameters.values()]
    P = inspect.Parameter
    assert params == [
        ("path", P.POSITIONAL_OR_KEYWORD, P.empty),
        ("warn", P.KEYWORD_ONLY, True),
        ("on_progress", P.KEYWORD_ONLY, None),
        ("exclude", P.KEYWORD_ONLY, None),
    ], (f"discover_sensors' signature changed to {params}. {_RSVIEWER_WARNING}")
