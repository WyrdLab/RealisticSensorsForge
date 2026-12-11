"""Unit guards for common.cube_faces: a face's direction and image axes come from its rotation.

The expected vectors are written out by hand from UE's FRotationMatrix (rows =
the rotated X / Y / Z axes; Pitch about Y, Yaw about Z, Roll about X), not
computed by the code under test. The missing-offset cases pin the decision in
the module NOTE: a face without its stored rotation is refused, never filled
in from its name, and the two lanes that read faces turn that refusal into a
usage error before any per-frame work.
"""
from __future__ import annotations

import copy
import json
import shutil
import types
from pathlib import Path

import numpy as np
import pytest

from rsforge.common.cube_faces import (
    cube_faces_from_config, direction_to_face, load_cube_faces)

RIG = (Path(__file__).parent / "fixtures" / "captures" / "SimpleScene"
       / "SensorSystem" / "BP_TestSensor")
CUBE = RIG / "SceneCaptureCubeSensor"

# RS bca30147 (ADR-0046): each face looks along its named axis.
FIXED = {"PosX": (0, 0, 0), "NegX": (0, 180, 0), "PosY": (0, 90, 0),
         "NegY": (0, -90, 0), "PosZ": (90, 0, 0), "NegZ": (-90, 0, 0)}
# The face table from RS 264a0685 to bca30147, as the committed fixture records it.
SWAPPED = {"PosX": (0, 180, 0), "NegX": (0, 0, 0), "PosY": (0, -90, 0),
           "NegY": (0, 90, 0), "PosZ": (90, 0, 0), "NegZ": (-90, 0, 0)}
AXIS = {"PosX": (1, 0, 0), "NegX": (-1, 0, 0), "PosY": (0, 1, 0),
        "NegY": (0, -1, 0), "PosZ": (0, 0, 1), "NegZ": (0, 0, -1)}


def _config(table: dict) -> dict:
    return {"faces": [{"name": n, "subfolder": f"rgb_{n}",
                       "rotation_offset": {"pitch": p, "yaw": y, "roll": r}}
                      for n, (p, y, r) in table.items()]}


def test_fixed_table_faces_look_along_their_names():
    faces = cube_faces_from_config(_config(FIXED), "t")
    for n, axis in AXIS.items():
        assert faces[n].forward == axis, n
    # Image up: +Z for the four side faces; PosZ's top edge is toward -X and
    # NegZ's toward +X (pitch +-90 carries the up axis with it).
    ups = {n: faces[n].up for n in faces}
    assert ups == {"PosX": (0, 0, 1), "NegX": (0, 0, 1), "PosY": (0, 0, 1),
                   "NegY": (0, 0, 1), "PosZ": (-1, 0, 0), "NegZ": (1, 0, 0)}
    rights = {n: faces[n].right for n in faces}
    assert rights == {"PosX": (0, 1, 0), "NegX": (0, -1, 0), "PosY": (-1, 0, 0),
                      "NegY": (1, 0, 0), "PosZ": (0, 1, 0), "NegZ": (0, 1, 0)}


def test_the_fixture_records_the_swapped_table():
    faces = load_cube_faces(CUBE)
    assert {n: f.rotation_pyr for n, f in faces.items()} == SWAPPED
    assert faces["PosX"].forward == (-1, 0, 0)
    assert faces["PosY"].forward == (0, -1, 0)


def test_direction_picks_the_face_that_looks_that_way():
    for table in (FIXED, SWAPPED):
        faces = cube_faces_from_config(_config(table), "t")
        seq = [faces[n] for n in AXIS]
        idx, s, t = direction_to_face(np.array([a for a in AXIS.values()], float), seq)
        got = [seq[i].forward for i in idx]
        assert got == list(AXIS.values())
        assert np.allclose(s, 0) and np.allclose(t, 0)


def test_uv_follows_the_face_axes():
    faces = cube_faces_from_config(_config(FIXED), "t")
    seq = [faces["PosX"]]
    # Toward +Y (right) and +Z (up) of a forward-looking face: right of centre, above it.
    _i, s, t = direction_to_face(np.array([[1.0, 0.5, 0.25]]), seq * 6)
    assert np.allclose(s, 0.5) and np.allclose(t, -0.25)


def test_roll_turns_the_image_and_is_not_assumed():
    """A rolled face's image axes come from the roll (UE: roll 90 -> right=-Z, up=+Y)."""
    table = dict(FIXED, PosX=(0, 0, 90))
    faces = cube_faces_from_config(_config(table), "t")
    assert faces["PosX"].forward == (1, 0, 0)
    assert faces["PosX"].right == (0, 0, -1) and faces["PosX"].up == (0, 1, 0)
    seq = [faces[n] for n in AXIS]
    idx, s, t = direction_to_face(np.array([[1.0, 0.5, 0.0], [1.0, 0.0, 0.5]]), seq)
    assert list(idx) == [0, 0]
    assert np.allclose(s, [0.0, -0.5]) and np.allclose(t, [-0.5, 0.0])


def test_a_tie_does_not_depend_on_the_face_order():
    faces = cube_faces_from_config(_config(SWAPPED), "t")
    d = np.array([[1.0, 1.0, 0.0], [-1.0, 0.0, -1.0]])
    for order in (list(AXIS), list(reversed(list(AXIS)))):
        seq = [faces[n] for n in order]
        idx, _s, _t = direction_to_face(d, seq)
        assert [seq[i].forward for i in idx] == [(1, 0, 0), (-1, 0, 0)]


@pytest.mark.parametrize("breakage, words", [
    (lambda c: c["faces"][2].pop("rotation_offset"), "PosY has no rotation_offset"),
    (lambda c: c["faces"][0]["rotation_offset"].pop("roll"), "PosX has no rotation_offset ['roll']"),
    (lambda c: c.pop("faces"), "no 'faces' list"),
    (lambda c: c["faces"].pop(), "lacks cube faces ['NegZ']"),
    (lambda c: c["faces"][1].update(name="PosX"), "repeated cube face 'PosX'"),
    (lambda c: c["faces"][1]["rotation_offset"].update(yaw=0), "six axes once each"),
])
def test_faces_without_a_usable_rotation_are_refused(breakage, words):
    cfg = copy.deepcopy(_config(FIXED))
    breakage(cfg)
    with pytest.raises(ValueError) as e:
        cube_faces_from_config(cfg, "somecube")
    assert words in str(e.value) and "somecube" in str(e.value)


def test_a_cube_folder_without_a_readable_config_has_no_faces(tmp_path):
    """ABSENT is not WRONG: no config, or one that will not parse, is None; the caller decides."""
    assert load_cube_faces(tmp_path) is None
    (tmp_path / "sensor_config.json").write_text("{ not json")
    assert load_cube_faces(tmp_path) is None


def _rig_without_offsets(tmp_path: Path) -> Path:
    for s in ("LiDARSensor", "SceneCaptureCubeSensor"):
        shutil.copytree(RIG / s, tmp_path / s)
    cfg_path = tmp_path / "SceneCaptureCubeSensor" / "sensor_config.json"
    cfg = json.loads(cfg_path.read_text())
    for f in cfg["faces"]:
        f.pop("rotation_offset")
    cfg_path.write_text(json.dumps(cfg))
    return tmp_path


def test_lidar_colorize_stops_on_a_cube_without_offsets(tmp_path, capsys):
    from rsforge.common.frame_drops import DropLedger
    from rsforge.lidar.process import run_process

    rig = _rig_without_offsets(tmp_path / "rig")
    args = types.SimpleNamespace(
        path=str(rig / "LiDARSensor"), output=str(tmp_path / "out"), colorize=True,
        cubemap_dir=None, world=False, per_sweep=False, workers=1,
        start_frame=None, end_frame=None, max_frames=None)
    with pytest.raises(SystemExit) as e:
        run_process(args, dropped=DropLedger())
    assert e.value.code == 1
    assert "ERROR: cannot colorize" in capsys.readouterr().out
    assert not (tmp_path / "out" / "processed" / "000000.npz").exists()


def test_cube_pipeline_stops_on_a_cube_without_offsets(tmp_path):
    from rsforge.scenecapturecube.pipeline import run_pipeline

    rig = _rig_without_offsets(tmp_path / "rig")
    with pytest.raises(ValueError, match="PosX has no rotation_offset"):
        run_pipeline(rig / "SceneCaptureCubeSensor", tmp_path / "out", light=True,
                     workers=1, quiet=True)
    assert not (tmp_path / "out" / "frames").exists()


def _rig_without_config(tmp_path: Path) -> Path:
    for s in ("LiDARSensor", "SceneCaptureCubeSensor"):
        shutil.copytree(RIG / s, tmp_path / s)
    (tmp_path / "SceneCaptureCubeSensor" / "sensor_config.json").unlink()
    return tmp_path


def _lidar_args(rig: Path, out: Path, cubemap_dir=None):
    return types.SimpleNamespace(
        path=str(rig / "LiDARSensor"), output=str(out), colorize=True,
        cubemap_dir=cubemap_dir, world=False, per_sweep=False, workers=1,
        start_frame=None, end_frame=None, max_frames=None)


def test_lidar_colorize_skips_a_discovered_cube_without_a_config(tmp_path, capsys):
    """Discovery skips and REPORTS (mind #10): warned, uncoloured, the run goes on.

    RS writes sensor_config.json only with bExportConfigMetadata on, and
    run-all always passes --colorize, so this is a real capture shape.
    """
    from rsforge.common.frame_drops import DropLedger
    from rsforge.lidar.process import run_process

    rig = _rig_without_config(tmp_path / "rig")
    dropped = DropLedger()
    run_process(_lidar_args(rig, tmp_path / "out"), dropped=dropped)
    assert not dropped
    out = capsys.readouterr().out
    assert "WARNING" in out and "sensor_config.json" in out and "uncoloured" in out
    manifest = json.loads((tmp_path / "out" / "processed" / "processing.json").read_text())
    assert manifest["colorize"] is False and manifest["cubemap_dir"] is None
    from rsforge.lidar.core.data import load_csv
    src = load_csv(rig / "LiDARSensor" / "raw" / "000001.csv")
    with np.load(tmp_path / "out" / "processed" / "000001.npz") as f:
        for k in ("r", "g", "b"):
            assert np.array_equal(f[k], src[k]), f"{k} was recoloured"


def test_lidar_colorize_stops_on_a_named_cube_without_a_config(tmp_path, capsys):
    """A named target is a contract (mind #10): --cubemap-dir without a config fails loud."""
    from rsforge.common.frame_drops import DropLedger
    from rsforge.lidar.process import run_process

    rig = _rig_without_config(tmp_path / "rig")
    args = _lidar_args(rig, tmp_path / "out",
                       cubemap_dir=str(rig / "SceneCaptureCubeSensor"))
    with pytest.raises(SystemExit) as e:
        run_process(args, dropped=DropLedger())
    assert e.value.code == 1
    assert "ERROR: cannot colorize" in capsys.readouterr().out
    assert not (tmp_path / "out" / "processed" / "000000.npz").exists()


def test_cube_pipeline_without_a_config_skips_only_the_panorama(tmp_path, capsys):
    """Stats, cross and strip need no rotations, so they go on; the panorama is skipped, and said so."""
    from rsforge.scenecapturecube.pipeline import run_pipeline

    rig = _rig_without_config(tmp_path / "rig")
    out = tmp_path / "out"
    dropped = run_pipeline(rig / "SceneCaptureCubeSensor", out, light=True,
                           workers=1, quiet=True)
    assert dropped is not None and not dropped
    printed = capsys.readouterr().out
    assert "equirectangular" in printed and "sensor_config.json" in printed
    assert not (out / "frames" / "equirectangular").exists()
    for view in ("cross", "strip"):
        assert sorted(p.name for p in (out / "frames" / view).glob("*.png")) == [
            "000000.png", "000001.png", "000002.png"], view
        assert (out / "frames" / view / "_frame_manifest.json").is_file()
    assert (out / "frame_statistics.csv").read_text().count("\n") == 4
    summary = json.loads((out / "_summary.json").read_text())
    assert summary["frames_analyzed"] == 3
    assert summary["equirect_width"] is None


def test_a_direction_with_no_length_or_a_nan_has_no_face():
    faces = cube_faces_from_config(_config(SWAPPED), "t")
    seq = [faces[n] for n in AXIS]
    d = np.array([[0.0, 0.0, 0.0], [np.nan, 1.0, 0.0], [1.0, np.inf, 0.0], [1.0, 0.0, 0.0]])
    idx, s, t = direction_to_face(d, seq)
    assert list(idx[:3]) == [-1, -1, -1] and np.isnan(s[:3]).all() and np.isnan(t[:3]).all()
    assert seq[idx[3]].forward == (1, 0, 0) and s[3] == 0 and t[3] == 0


def test_colorize_leaves_a_point_with_no_direction_uncoloured():
    """At the origin or NaN, a point gets no colour (white, as a face with no image), not a guess."""
    from rsforge.lidar.core.colorize import colorize_data

    faces = cube_faces_from_config(_config(FIXED), "t")
    imgs = {n: np.full((4, 4, 3), 10 * (i + 1), np.uint8) for i, n in enumerate(AXIS)}
    data = {"x": np.array([0.0, np.nan, 5.0, -5.0]),
            "y": np.array([0.0, 1.0, 0.0, 0.0]),
            "z": np.array([0.0, 0.0, 0.0, 0.0])}
    colorize_data(data, imgs, faces)
    assert list(data["r"]) == [255, 255, 10, 20]       # PosX image is 10, NegX 20
    assert list(data["a"]) == [255] * 4


def test_a_render_job_refuses_an_extra_field():
    """The cube worker's work item is named: an 8th item cannot be dropped silently."""
    from rsforge.scenecapturecube.core import RenderJob

    with pytest.raises(TypeError):
        RenderJob("{}", 0, None, "c", "s", None, None, "extra")
