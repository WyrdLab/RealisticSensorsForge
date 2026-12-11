"""rsforge pack's choosing options, a filtered pack (a PART), the frame table and rsforge extract.

The choosing function is shared by the packer and the checker, so a bug in it
is invisible to ``pack --verify``: its tests compare with file lists written
out by hand. Every recording here is made up in a temp folder.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from mcap.reader import make_reader

from rsforge.sensor_tools import pack as pk
from tests.test_pack import T0, _flip, _png, _put, _summary, _tree, recording  # noqa: F401  (a fixture)

STEP = 33_333_333


def _t(n):
    return T0 + n * STEP


def _s(n):
    """Frame ``n``'s time as the exact seconds text --start-s / --end-s take."""
    return pk._seconds(_t(n))


# ── the choosing function, against hand-written lists ───────────────────────

PATHS = [
    ".rs_session",
    "notes.txt",
    "l3_current/a.png",
    "TrackedActors/000000.json",
    "FrameCosts/000000.json",
    "H1/Cam/sensor_config.json",
    "H1/Cam/metadata/000000.json",
    "H1/Cam/rgb/000000.png",
    "H1/Depth/sensor_config.json",
    "H1/Depth/metadata/000000.json",
    "H1/Depth/raw/000000.exr",
    "H1/Depth/raw/sub/extra.bin",
    "H1/Depth/raw_colorized/000000.png",
    "H1/Lidar/sensor_config.json",
    "H1/Lidar/metadata/000000.json",
    "H1/Lidar/raw/000000.csv",
    "H1/Lidar/points/000000.bin",
    "H2/Cam/sensor_config.json",
    "H2/Cam/metadata/000000.json",
    "H2/Cam/rgb/000000.png",
    "H2/Imu/sensor_config.json",
    "H2/Imu/imu_data.csv",
    "H2/Imu/metadata/000000.json",
    "Site/Tower/Cam2/sensor_config.json",
    "Site/Tower/Cam2/metadata/000000.json",
    "Site/Tower/Cam2/rgb/000000.png",
]
OUTSIDE = [".rs_session", "notes.txt", "l3_current/a.png", "TrackedActors/000000.json", "FrameCosts/000000.json"]


def _kept(**terms):
    choice = pk.choose(PATHS, {k.replace("_", "-"): v for k, v in terms.items()})
    return sorted(p for p in PATHS if choice.keeps(p))


def _without(*dropped):
    return sorted(set(PATHS) - set(dropped))


def test_the_sensors_are_found_by_their_config_at_any_depth():
    choice = pk.choose(PATHS, None)
    assert choice.sensors == ("H1/Cam", "H1/Depth", "H1/Lidar", "H2/Cam", "H2/Imu", "Site/Tower/Cam2")
    assert not choice.filtered
    assert choice.place("H1/Depth/raw/sub/extra.bin") == ("H1/Depth", "raw")
    assert choice.place("H2/Imu/imu_data.csv") == ("H2/Imu", None)
    assert choice.place("TrackedActors/000000.json") == (None, None)


def test_no_term_keeps_everything():
    assert _kept() == sorted(PATHS)


def test_a_bare_output_term_drops_that_output_of_every_sensor():
    assert _kept(exclude_outputs="raw") == _without(
        "H1/Depth/raw/000000.exr", "H1/Depth/raw/sub/extra.bin", "H1/Lidar/raw/000000.csv")


def test_a_path_output_term_drops_only_that_sensor_s_output():
    assert _kept(exclude_outputs="Lidar/raw") == _without("H1/Lidar/raw/000000.csv")


def test_a_star_inside_a_part():
    assert _kept(exclude_outputs="raw*") == _without(
        "H1/Depth/raw/000000.exr", "H1/Depth/raw/sub/extra.bin", "H1/Depth/raw_colorized/000000.png",
        "H1/Lidar/raw/000000.csv")


def test_two_hosts_with_a_sensor_of_the_same_name():
    both = ["H1/Cam/sensor_config.json", "H1/Cam/metadata/000000.json", "H1/Cam/rgb/000000.png",
            "H2/Cam/sensor_config.json", "H2/Cam/metadata/000000.json", "H2/Cam/rgb/000000.png"]
    assert _kept(sensors="Cam") == sorted(OUTSIDE + both)
    assert _kept(sensors="H2/Cam") == sorted(OUTSIDE + both[3:])
    assert _kept(exclude_sensors="H1/Cam") == _without(*both[:3])


def test_include_and_exclude_together_the_exclude_wins():
    assert _kept(actors="H1", exclude_sensors="Lidar,Depth") == sorted(
        OUTSIDE + ["H1/Cam/sensor_config.json", "H1/Cam/metadata/000000.json", "H1/Cam/rgb/000000.png"])
    assert _kept(sensors="Cam", exclude_actors="H*") == sorted(OUTSIDE)


def test_a_deeper_host():
    cam2 = ["Site/Tower/Cam2/sensor_config.json", "Site/Tower/Cam2/metadata/000000.json",
            "Site/Tower/Cam2/rgb/000000.png"]
    assert _kept(actors="Tower") == _kept(actors="Site/Tower") == sorted(OUTSIDE + cam2)
    assert _kept(sensors="Tower/Cam2") == sorted(OUTSIDE + cam2)
    assert _kept(exclude_outputs="Site/Tower/Cam2/rgb") == _without("Site/Tower/Cam2/rgb/000000.png")


def test_a_sensor_with_no_output_keeps_its_metadata_and_files():
    assert _kept(outputs="rgb", sensors="H2/*") == sorted(OUTSIDE + [
        "H2/Cam/sensor_config.json", "H2/Cam/metadata/000000.json", "H2/Cam/rgb/000000.png",
        "H2/Imu/sensor_config.json", "H2/Imu/imu_data.csv", "H2/Imu/metadata/000000.json"])


def test_an_output_include_keeps_metadata_and_sensor_files():
    assert _kept(outputs="points") == sorted(OUTSIDE + [
        "H1/Cam/sensor_config.json", "H1/Cam/metadata/000000.json",
        "H1/Depth/sensor_config.json", "H1/Depth/metadata/000000.json",
        "H1/Lidar/sensor_config.json", "H1/Lidar/metadata/000000.json", "H1/Lidar/points/000000.bin",
        "H2/Cam/sensor_config.json", "H2/Cam/metadata/000000.json",
        "H2/Imu/sensor_config.json", "H2/Imu/imu_data.csv", "H2/Imu/metadata/000000.json",
        "Site/Tower/Cam2/sensor_config.json", "Site/Tower/Cam2/metadata/000000.json"])
    assert _kept(outputs="points,metadata") == _kept(outputs="points")


def test_files_outside_every_sensor_always_come_along():
    assert set(OUTSIDE) <= set(_kept(actors="H2", exclude_sensors="Imu", outputs="rgb"))


@pytest.mark.parametrize("term", ["metadata", "meta*", "H1/Depth/*", "*"])
def test_excluding_metadata_is_refused(term):
    with pytest.raises(pk.PackError, match="always comes along"):
        pk.choose(PATHS, {"exclude-outputs": term})


@pytest.mark.parametrize("option,term", [
    ("actors", "H3"), ("exclude-actors", "Cam"), ("sensors", "Thermal"), ("exclude-sensors", "H1"),
    ("outputs", "rgbx"), ("exclude-outputs", "Cam/raw"), ("sensors", "Tower/Site/Cam2")])
def test_a_term_that_matches_nothing_is_refused(option, term):
    with pytest.raises(pk.PackError, match=f"matches nothing in this recording: --{option} {term}"):
        pk.choose(PATHS, {option: term})


def test_an_unknown_option_is_refused():
    with pytest.raises(pk.PackError, match="unknown choosing options"):
        pk.choose(PATHS, {"exclude_outputs": "raw"})


def test_terms_are_comma_separated():
    assert pk.parse_terms(["raw, rgb", "points,,"]) == ["raw", "rgb", "points"]


# ── a filtered pack is a PART ───────────────────────────────────────────────

def _meta(path):
    with open(path, "rb") as f:
        return {m.name: m.metadata for m in make_reader(f).iter_metadata()}


def _attachments(path):
    with open(path, "rb") as f:
        return [a.name for a in make_reader(f).iter_attachments()]


DROP_COLORIZED = {"exclude-outputs": "raw_colorized"}


def _expected_part(recording):
    """The fixture recording minus Host/Depth/raw_colorized/ and the session marker, by hand."""
    tree = _tree(recording)
    gone = [f"Host/Depth/raw_colorized/{n:06d}.png" for n in range(8)] + [".rs_session"]
    assert all(g in tree for g in gone)
    return {k: v for k, v in tree.items() if k not in gone}


def test_a_filtered_pack_round_trips_to_exactly_the_chosen_files(recording, tmp_path):
    report = pk.pack(recording, tmp_path / "p.mcap", terms=DROP_COLORIZED, verify=True)
    assert report["verified"] and report["filtered_out"] == 9
    assert report["filter"]["exclude-outputs"] == ["raw_colorized"]
    assert ".rs_session" not in _attachments(tmp_path / "p.mcap")
    assert _meta(tmp_path / "p.mcap")[pk.METADATA_NAME]["filter"] == (
        '{"actors":[],"exclude-actors":[],"exclude-outputs":["raw_colorized"],'
        '"exclude-sensors":[],"outputs":[],"sensors":[]}')
    check = pk.check_pack(recording, tmp_path / "p.mcap")
    assert check["problems"] == [] and check["filtered_out"] == 9
    back = pk.unpack(tmp_path / "p.mcap", tmp_path / "back")
    assert back["part"] is True and back["filter"] == report["filter"]
    assert _tree(tmp_path / "back") == _expected_part(recording)


def test_a_filtered_pack_without_its_filter_key_fails_the_check(recording, tmp_path, monkeypatch):
    real = pk.Writer.add_metadata

    def without_filter(self, name, data):
        return real(self, name, {k: v for k, v in data.items() if k != "filter"})
    monkeypatch.setattr(pk.Writer, "add_metadata", without_filter)
    pk.pack(recording, tmp_path / "p.mcap", terms=DROP_COLORIZED)
    problems = pk.check_pack(recording, tmp_path / "p.mcap")["problems"]
    assert sorted(problems) == sorted([["missing", ".rs_session"]] + [
        ["missing", f"Host/Depth/raw_colorized/{n:06d}.png"] for n in range(8)])


def test_a_part_carrying_a_dropped_file_fails_the_check(recording, tmp_path, monkeypatch):
    real = pk.Choice.keeps
    monkeypatch.setattr(pk.Choice, "keeps", lambda self, rel: real(self, rel) or rel.endswith("000003.png"))
    pk.pack(recording, tmp_path / "p.mcap", terms=DROP_COLORIZED)
    monkeypatch.setattr(pk.Choice, "keeps", real)
    assert pk.check_pack(recording, tmp_path / "p.mcap")["problems"] == [
        ["extra", "Host/Depth/raw_colorized/000003.png"]]


def test_a_part_carrying_the_marker_fails_the_check(recording, tmp_path, monkeypatch):
    monkeypatch.setattr(pk, "SESSION_MARKER", "no such marker")
    pk.pack(recording, tmp_path / "p.mcap", terms=DROP_COLORIZED)
    monkeypatch.undo()
    assert pk.check_pack(recording, tmp_path / "p.mcap")["problems"] == [["extra", ".rs_session"]]


def test_two_filtered_packs_are_identical(recording, tmp_path):
    a = pk.pack(recording, tmp_path / "a.mcap", terms={"sensors": "RGB", "exclude-outputs": "rgb"})
    b = pk.pack(recording, tmp_path / "b.mcap", terms={"exclude-outputs": "rgb", "sensors": "RGB"})
    assert a["filtered_out"] == b["filtered_out"] == 8 * 4 + 2 + 1
    assert (tmp_path / "a.mcap").read_bytes() == (tmp_path / "b.mcap").read_bytes()


def test_a_whole_pack_has_no_filter_key_and_carries_the_marker(recording, tmp_path):
    report = pk.pack(recording, tmp_path / "w.mcap")
    assert "filter" not in report and "filter" not in _meta(tmp_path / "w.mcap")[pk.METADATA_NAME]
    assert ".rs_session" in _attachments(tmp_path / "w.mcap")
    assert "part" not in pk.unpack(tmp_path / "w.mcap", tmp_path / "back")


def test_pack_dry_run_writes_nothing(recording, tmp_path):
    before = sorted(p.name for p in tmp_path.iterdir())
    report = pk.pack(recording, tmp_path / "p.mcap", terms=DROP_COLORIZED, dry_run=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert report["dry_run"] and report["files_in"] == 60 - 9
    assert report["out"] == {"(outside)": {"(root)": [1, 7]},
                             "Host/Depth": {"raw_colorized": [8, sum(len(_png(100 + n)) for n in range(8))]}}
    assert report["in"]["Host/Depth"]["metadata"][0] == 8
    assert "raw_colorized" not in report["in"]["Host/Depth"]


@pytest.mark.parametrize("terms,match", [({"exclude-outputs": "metadata"}, "always comes along"),
                                         ({"sensors": "Thermal"}, "matches nothing")])
def test_pack_refuses_bad_terms_before_writing(recording, tmp_path, terms, match):
    with pytest.raises(pk.PackError, match=match):
        pk.pack(recording, tmp_path / "p.mcap", terms=terms)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Rec"]


def test_cli_pack_takes_the_options(recording, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rsforge pack", str(recording), "--out", str(tmp_path / "p.mcap"),
                                      "--exclude-outputs", "raw_colorized", "--verify"])
    pk.main_pack()
    assert json.loads(capsys.readouterr().out)["filtered_out"] == 9


# ── the frame-to-time table ─────────────────────────────────────────────────

def _gapped(tmp_path):
    """Frames 0..6 without 3; sensor B starts at frame 4."""
    r = tmp_path / "Gap"
    for n in (0, 1, 2, 4, 5, 6):
        _put(r, f"TrackedActors/{n:06d}.json", {"capture_end_ns": _t(n)})
        _put(r, f"H/A/metadata/{n:06d}.json", {"capture_end_ns": _t(n)})
        _put(r, f"H/A/rgb/{n:06d}.png", _png(n))
        if n >= 4:
            _put(r, f"H/B/metadata/{n:06d}.json", {"capture_end_ns": _t(n)})
            _put(r, f"H/B/raw/{n:06d}.exr", bytes([n]) * 9)
    for s in "AB":
        _put(r, f"H/{s}/sensor_config.json", {"sensor_type": s})
    return r


def test_the_table_holds_every_frame_a_message_carries_in_order(tmp_path):
    r = _gapped(tmp_path)
    report = pk.pack(r, tmp_path / "g.mcap", verify=True)
    assert report["frame_times"] == "table" and report["frames"] == 6
    meta = _meta(tmp_path / "g.mcap")
    assert list(meta) == [pk.METADATA_NAME, pk.FRAMES_NAME]
    assert meta[pk.METADATA_NAME]["frame_times"] == "table"
    assert list(meta[pk.FRAMES_NAME].items()) == [(str(n), str(_t(n))) for n in (0, 1, 2, 4, 5, 6)]
    pk.unpack(tmp_path / "g.mcap", tmp_path / "back")
    assert _tree(tmp_path / "back") == _tree(r)            # the table is no file


def test_a_filtered_pack_has_the_table_of_its_own_messages(tmp_path):
    r = _gapped(tmp_path)
    _put(r, "H/B/metadata/000001.json", {"capture_end_ns": _t(1) + 7})   # a second time for frame 1, in B only
    whole = pk.pack(r, tmp_path / "w.mcap")
    assert whole["frame_times"] == "inconsistent" and whole["inconsistent_frame"] == 1
    part = pk.pack(r, tmp_path / "p.mcap", terms={"exclude-sensors": "B"}, verify=True)
    assert part["frame_times"] == "table" and part["frames"] == 6


def _clashing(tmp_path):
    """Two sensors, frame 1 at two times."""
    r = tmp_path / "Clash"
    for n in range(4):
        _put(r, f"TrackedActors/{n:06d}.json", {"capture_end_ns": _t(n)})
        _put(r, f"H/A/metadata/{n:06d}.json", {"capture_end_ns": _t(n)})
        _put(r, f"H/B/metadata/{n:06d}.json", {"capture_end_ns": _t(n) + (5 if n == 1 else 0)})
        _put(r, f"H/B/raw/{n:06d}.exr", bytes([n]) * 9)
    for s in "AB":
        _put(r, f"H/{s}/sensor_config.json", {"sensor_type": s})
    return r


def test_two_times_for_one_frame_give_no_table(tmp_path):
    r = _clashing(tmp_path)
    report = pk.pack(r, tmp_path / "c.mcap", verify=True)
    assert report["frame_times"] == "inconsistent" and report["inconsistent_frame"] == 1
    meta = _meta(tmp_path / "c.mcap")
    assert list(meta) == [pk.METADATA_NAME] and meta[pk.METADATA_NAME]["frame_times"] == "inconsistent"
    with pytest.raises(pk.PackError, match="no frame table .* give the range in seconds"):
        pk.extract(tmp_path / "c.mcap", tmp_path / "x", start_frame=1)
    assert not (tmp_path / "x").exists()
    out = pk.extract(tmp_path / "c.mcap", tmp_path / "x", start_s=_s(1), end_s=_s(2))
    assert out["frames"] == {"H/A": 2, "H/B": 2}


def _planting(monkeypatch, change):
    """Make pack write its metadata records through ``change(name, data) -> data or None (not written)``."""
    real = pk.Writer.add_metadata

    def planted(self, name, data):
        data = change(name, dict(data))
        if data is not None:
            real(self, name, data)
    monkeypatch.setattr(pk.Writer, "add_metadata", planted)


def test_the_checker_reports_a_wrong_table(recording, tmp_path, monkeypatch):
    _planting(monkeypatch, lambda name, d: {**d, "3": str(int(d["3"]) + 1)} if name == pk.FRAMES_NAME else d)
    pk.pack(recording, tmp_path / "a.mcap")
    assert pk.check_pack(recording, tmp_path / "a.mcap")["problems"] == [
        ["frames", "the rs-frames record differs from the folder (first at frame 3, or in its entries or order)"]]


def test_the_checker_reports_a_table_out_of_order(recording, tmp_path, monkeypatch):
    _planting(monkeypatch, lambda name, d: dict(reversed(d.items())) if name == pk.FRAMES_NAME else d)
    pk.pack(recording, tmp_path / "a.mcap")
    assert pk.check_pack(recording, tmp_path / "a.mcap")["problems"] == [
        ["frames", "the rs-frames record differs from the folder (first at frame None, or in its entries or order)"]]


def test_the_checker_reports_a_missing_table(recording, tmp_path, monkeypatch):
    _planting(monkeypatch, lambda name, d: None if name == pk.FRAMES_NAME else d)
    pk.pack(recording, tmp_path / "a.mcap")
    assert pk.check_pack(recording, tmp_path / "a.mcap")["problems"] == [["frames", "no rs-frames record"]]


def test_the_checker_reports_an_extra_table(tmp_path, monkeypatch):
    r = _clashing(tmp_path)
    real = pk.Writer.add_metadata

    def with_table(self, name, data):
        real(self, name, {**data, "frame_times": "table"} if name == pk.METADATA_NAME else data)
        if name == pk.METADATA_NAME:
            real(self, pk.FRAMES_NAME, {"0": str(_t(0))})
    monkeypatch.setattr(pk.Writer, "add_metadata", with_table)
    pk.pack(r, tmp_path / "c.mcap")
    assert pk.check_pack(r, tmp_path / "c.mcap")["problems"] == [
        ["frames", "frame_times says 'table', the folder gives 'inconsistent'"],
        ["frames", "a rs-frames record, but frame 1 carries two times"]]


def test_an_unknown_metadata_record_is_refused(recording, tmp_path, monkeypatch):
    real = pk.Writer.add_metadata

    def plus_one(self, name, data):
        real(self, name, data)
        if name == pk.FRAMES_NAME:
            real(self, "other", {"a": "b"})
    monkeypatch.setattr(pk.Writer, "add_metadata", plus_one)
    pk.pack(recording, tmp_path / "a.mcap")
    for refused in (lambda: pk.unpack(tmp_path / "a.mcap", tmp_path / "back"),
                    lambda: pk.check_pack(recording, tmp_path / "a.mcap"),
                    lambda: pk.extract(tmp_path / "a.mcap", tmp_path / "x")):
        with pytest.raises(pk.PackError, match=r"metadata records this layout does not write: "
                                               r"\['rs-recording', 'rs-frames', 'other'\]"):
            refused()
    assert not (tmp_path / "back").exists() and not (tmp_path / "x").exists()


# ── extract ─────────────────────────────────────────────────────────────────

@pytest.fixture
def packed(recording, tmp_path):
    """The fixture recording plus a sensor whose frames start at 6, packed whole."""
    for n in (6, 7):
        _put(recording, f"Host/Late/metadata/{n:06d}.json", {"capture_end_ns": _t(n)})
        _put(recording, f"Host/Late/rgb/{n:06d}.png", _png(200 + n))
    _put(recording, "Host/Late/sensor_config.json", {"sensor_type": "Late"})
    pk.pack(recording, tmp_path / "rec.mcap", verify=True)
    return tmp_path / "rec.mcap"


def _expected_extract(recording, frames, sensors=("RGB", "Depth", "Late"), skip_outputs=()):
    """By hand: the chosen sensors' frames in range, TrackedActors from 0, FrameCosts in range, whole files."""
    want = {}
    tree = _tree(recording)
    for rel, data in tree.items():
        parts = rel.split("/")
        if rel == ".rs_session":
            continue
        if parts[0] == "TrackedActors":
            keep = int(parts[1][:6]) <= max(frames)
        elif parts[0] == "FrameCosts":
            keep = int(parts[1][:6]) in frames
        elif parts[1] not in sensors:
            keep = False
        elif len(parts) == 3:                      # the sensor's own files: whole
            keep = True
        else:
            keep = int(parts[3][:6]) in frames and parts[2] not in skip_outputs
        if keep:
            want[rel] = data
    return want


def test_extract_a_time_range_ends_inclusive(recording, packed, tmp_path):
    report = pk.extract(packed, tmp_path / "x", start_s=_s(2), end_s=_s(5))
    assert _tree(tmp_path / "x") == _expected_extract(recording, range(2, 6))
    assert report["frames"] == {"Host/Depth": 4, "Host/Late": 0, "Host/RGB": 4}     # zero included
    assert report["came_out"] == {"frames": [2, 5], "times_s": [_s(2), _s(5)]}
    assert report["file_time_s"] == [_s(0), _s(7)]
    assert report["whole_not_cut_to_the_range"] == [
        "Host/Depth/imu_data.csv", "Host/Depth/sensor_config.json", "Host/Late/sensor_config.json",
        "Host/RGB/sensor_config.json"]
    assert report["out"]["(outside)"]["TrackedActors"][0] == 6 and report["out"]["(outside)"]["FrameCosts"][0] == 4
    assert not (tmp_path / "x" / ".rs_session").exists()
    assert report["left_out"] == {"topics": {}, "attachments": [".rs_session"]}


def test_one_nanosecond_inside_each_end_drops_that_end(recording, packed, tmp_path):
    pk.extract(packed, tmp_path / "x", start_s=pk._seconds(_t(2) + 1), end_s=pk._seconds(_t(5) - 1))
    assert _tree(tmp_path / "x") == _expected_extract(recording, range(3, 5))


def test_extract_by_frame_equals_the_same_time_range(packed, tmp_path):
    by_frame = pk.extract(packed, tmp_path / "f", start_frame=2, end_frame=5)
    by_time = pk.extract(packed, tmp_path / "t", start_s=_s(2), end_s=_s(5))
    assert _tree(tmp_path / "f") == _tree(tmp_path / "t")
    assert by_frame["range_s"] == by_time["range_s"] == [_s(2), _s(5)]
    assert by_frame["range_frames"] == [2, 5] and by_time["range_frames"] is None


def test_an_end_frame_beyond_the_last_takes_what_exists(recording, packed, tmp_path):
    report = pk.extract(packed, tmp_path / "x", start_frame=6, end_frame=99)
    assert report["frames"] == {"Host/Depth": 2, "Host/Late": 2, "Host/RGB": 2}
    assert _tree(tmp_path / "x") == _expected_extract(recording, range(6, 8))


def test_a_frame_range_outside_the_table_is_refused(packed, tmp_path):
    with pytest.raises(pk.PackError, match=r"the file holds frames 0 to 7 \(8 frames\); nothing was written"):
        pk.extract(packed, tmp_path / "x", start_frame=20, end_frame=30)
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("kw", [dict(start_frame=1, end_s="5"), dict(end_frame=3, start_s="1")])
def test_frames_and_seconds_together_are_refused(packed, tmp_path, kw):
    with pytest.raises(pk.PackError, match="in frames or in seconds, not both"):
        pk.extract(packed, tmp_path / "x", **kw)


def test_extract_chooses_sensors_and_outputs(recording, packed, tmp_path):
    report = pk.extract(packed, tmp_path / "x", {"sensors": "RGB,Depth", "exclude-outputs": "raw_colorized"},
                        start_frame=1, end_frame=3)
    assert _tree(tmp_path / "x") == _expected_extract(recording, range(1, 4), ("RGB", "Depth"), ("raw_colorized",))
    assert report["frames"] == {"Host/Depth": 3, "Host/RGB": 3}
    assert report["left_out"]["topics"] == {"Host/Depth/raw_colorized.png": 8, "Host/Late/metadata.json": 2,
                                            "Host/Late/rgb.png": 2}


def test_nothing_in_the_range_is_refused_and_nothing_written(packed, tmp_path):
    with pytest.raises(pk.PackError, match=r"no frame of any chosen sensor .* run from .* nothing was written"):
        pk.extract(packed, tmp_path / "x", start_s="1000")
    assert not (tmp_path / "x").exists()
    with pytest.raises(pk.PackError, match="no frame of any chosen sensor"):
        pk.extract(packed, tmp_path / "x", {"sensors": "Late"}, end_frame=5)
    assert not (tmp_path / "x").exists()


def test_a_folder_that_is_not_empty_is_refused(packed, tmp_path):
    _put(tmp_path, "x/keep.txt", b"mine")
    with pytest.raises(pk.PackError, match="not an empty folder"):
        pk.extract(packed, tmp_path / "x")
    assert _tree(tmp_path / "x") == {"keep.txt": b"mine"}


def test_extract_dry_run_writes_nothing(packed, tmp_path):
    report = pk.extract(packed, tmp_path / "x", start_frame=2, end_frame=3, dry_run=True)
    assert not (tmp_path / "x").exists()
    assert report["dry_run"] and report["frames"] == {"Host/Depth": 2, "Host/Late": 0, "Host/RGB": 2}


def test_extract_refuses_a_term_that_matches_nothing_in_the_file(recording, tmp_path):
    pk.pack(recording, tmp_path / "p.mcap", terms={"exclude-sensors": "Depth"})
    with pytest.raises(pk.PackError, match="matches nothing in this recording: --sensors Depth"):
        pk.extract(tmp_path / "p.mcap", tmp_path / "x", {"sensors": "Depth"})
    report = pk.extract(tmp_path / "p.mcap", tmp_path / "x", end_frame=1)
    assert report["part"]["exclude-sensors"] == ["Depth"] and report["frames"] == {"Host/RGB": 2}


def _small_chunks(monkeypatch, recording, tmp_path):
    monkeypatch.setattr(pk, "CHUNK_SIZE", 1)                   # one message per chunk
    pk.pack(recording, tmp_path / "small.mcap")
    return tmp_path / "small.mcap"


def test_a_damaged_chunk_in_range_is_refused(recording, tmp_path, monkeypatch):
    out = _small_chunks(monkeypatch, recording, tmp_path)
    chunk = next(c for c in _summary(out).chunk_indexes if c.message_start_time == _t(3))
    _flip(out, chunk.chunk_start_offset + chunk.chunk_length - 20)
    with pytest.raises(pk.PackError, match="the file is damaged"):
        pk.extract(out, tmp_path / "x", start_frame=2, end_frame=4)
    assert not (tmp_path / "x").exists() and not (tmp_path / "x" / ".rs_session").exists()


def test_a_damaged_chunk_length_in_range_is_refused_before_writing(recording, tmp_path, monkeypatch):
    out = _small_chunks(monkeypatch, recording, tmp_path)
    chunk = next(c for c in _summary(out).chunk_indexes if c.message_start_time == _t(3))
    _flip(out, chunk.chunk_start_offset + 1 + 6)
    with pytest.raises(pk.PackError, match="disagrees with its index; nothing was written"):
        pk.extract(out, tmp_path / "x", start_frame=2, end_frame=4)
    assert not (tmp_path / "x").exists()


def test_a_damaged_chunk_out_of_range_is_not_read(recording, tmp_path, monkeypatch):
    out = _small_chunks(monkeypatch, recording, tmp_path)
    after = [c for c in _summary(out).chunk_indexes if c.message_start_time > _t(4)]
    assert after
    for chunk in after:
        _flip(out, chunk.chunk_start_offset + chunk.chunk_length - 20)       # every chunk after the range
        _flip(out, chunk.chunk_start_offset + 1 + 6)
    pk.extract(out, tmp_path / "x", start_frame=2, end_frame=4)
    assert _tree(tmp_path / "x") == _expected_extract(recording, range(2, 5), ("RGB", "Depth"))


def test_a_damaged_attachment_that_is_read_is_refused(recording, packed, tmp_path):
    index = next(i for i in _summary(packed).attachment_indexes if i.name == "Host/Depth/imu_data.csv")
    _flip(packed, index.offset + index.length - 6)
    with pytest.raises(pk.PackError, match="fails its CRC; nothing was written"):
        pk.extract(packed, tmp_path / "x")
    pk.extract(packed, tmp_path / "y", {"sensors": "RGB"})                # not read: no refusal


def test_cli_extract(packed, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rsforge extract", str(packed), str(tmp_path / "x"),
                                      "--start-frame", "6", "--sensors", "Late"])
    pk.main_extract()
    assert json.loads(capsys.readouterr().out)["frames"] == {"Host/Late": 2}
    monkeypatch.setattr(sys, "argv", ["rsforge extract", str(packed), str(tmp_path / "y"),
                                      "--start-frame", "6", "--start-s", "1"])
    with pytest.raises(SystemExit) as e:
        pk.main_extract()
    assert e.value.code == 1 and "refused:" in capsys.readouterr().err


@pytest.mark.parametrize("kw,match", [(dict(start_s="5", end_s="4.9"), "starts after it ends"),
                                      (dict(start_frame=5, end_frame=4), r"starts after it ends \(frame 5 > 4\)"),
                                      (dict(start_s="five"), "not a time in seconds"),
                                      (dict(end_s="nan"), "not a time in seconds")])
def test_a_range_that_is_no_range_is_refused(packed, tmp_path, kw, match):
    with pytest.raises(pk.PackError, match=match):
        pk.extract(packed, tmp_path / "x", **kw)
    assert not (tmp_path / "x").exists()


def test_a_filter_this_layout_does_not_write_is_refused_and_reported(recording, tmp_path, monkeypatch):
    _planting(monkeypatch, lambda name, d: {**d, "filter": '{"sensors":["RGB"]}'} if name == pk.METADATA_NAME else d)
    pk.pack(recording, tmp_path / "a.mcap")
    with pytest.raises(pk.PackError, match="a filter this layout does not write.*nothing was written"):
        pk.unpack(tmp_path / "a.mcap", tmp_path / "back")
    with pytest.raises(pk.PackError, match="a filter this layout does not write.*nothing was written"):
        pk.extract(tmp_path / "a.mcap", tmp_path / "x")
    assert pk.check_pack(recording, tmp_path / "a.mcap")["problems"] == [
        ["filter", "a filter this layout does not write: '{\"sensors\":[\"RGB\"]}'"]]


def test_terms_that_leave_no_file_are_refused(tmp_path):
    r = tmp_path / "OnlySensors"
    _put(r, "H/A/sensor_config.json", {})
    _put(r, "H/A/metadata/000001.json", {"capture_end_ns": 1})
    with pytest.raises(pk.PackError, match="the terms leave no file"):
        pk.pack(r, tmp_path / "a.mcap", terms={"exclude-sensors": "A"})
    assert not (tmp_path / "a.mcap").exists() and not (tmp_path / "a.mcap.partial").exists()


# ── a frame range is cut by SEQUENCE; the table only says where to look ─────

def _timed(tmp_path, times, verify=True):
    """Frames numbered by ``times``' keys at the given times: TrackedActors, FrameCosts, one sensor H/A."""
    r = tmp_path / "Timed"
    for n, t in times.items():
        _put(r, f"TrackedActors/{n:06d}.json", {"capture_end_ns": t})
        _put(r, f"FrameCosts/{n:06d}.json", {"frame": n})
        _put(r, f"H/A/metadata/{n:06d}.json", {"capture_end_ns": t})
        _put(r, f"H/A/rgb/{n:06d}.png", _png(n))
    _put(r, "H/A/sensor_config.json", {})
    pk.pack(r, tmp_path / "timed.mcap", verify=verify)
    return r, tmp_path / "timed.mcap"


def _names(folder):
    return sorted(_tree(folder))


def _frame_files(frames, ta_frames):
    return sorted([f"TrackedActors/{n:06d}.json" for n in ta_frames] + [
        p for n in frames for p in (f"FrameCosts/{n:06d}.json", f"H/A/metadata/{n:06d}.json",
                                    f"H/A/rgb/{n:06d}.png")] + ["H/A/sensor_config.json"])


def test_two_frames_at_one_time_a_frame_range_takes_only_its_frames(tmp_path):
    _, out = _timed(tmp_path, {0: _t(0), 1: _t(1), 2: _t(2), 3: _t(3), 4: _t(3), 5: _t(5)})
    report = pk.extract(out, tmp_path / "x", start_frame=3, end_frame=3)
    assert _names(tmp_path / "x") == _frame_files([3], range(4))
    assert report["frames"] == {"H/A": 1}


def test_a_frame_stamped_before_an_earlier_one_is_found_by_its_number(tmp_path):
    _, out = _timed(tmp_path, {0: _t(0), 1: _t(1), 2: _t(3), 3: _t(4), 4: _t(2), 5: _t(5)})
    pk.extract(out, tmp_path / "x", start_frame=4, end_frame=4)
    assert _names(tmp_path / "x") == _frame_files([4], range(5))
    pk.extract(out, tmp_path / "y", start_frame=2, end_frame=4)
    assert _names(tmp_path / "y") == _frame_files([2, 3, 4], range(5))


@pytest.mark.parametrize("frames", [(5, 5), (2, 5), (4, None)])
def test_a_table_that_lies_is_refused(tmp_path, monkeypatch, frames):
    _planting(monkeypatch, lambda name, d: {**d, "5": d["2"]} if name == pk.FRAMES_NAME else d)
    _, out = _timed(tmp_path, {n: _t(n) for n in range(7)}, verify=False)
    monkeypatch.undo()
    with pytest.raises(pk.PackError, match="the frame table disagrees with the messages"):
        pk.extract(out, tmp_path / "x", start_frame=frames[0], end_frame=frames[1])
    assert not (tmp_path / "x").exists()


def test_a_seconds_range_still_cuts_by_time(tmp_path):
    _, out = _timed(tmp_path, {0: _t(0), 1: _t(1), 2: _t(2), 3: _t(3), 4: _t(3), 5: _t(5)})
    pk.extract(out, tmp_path / "x", start_s=_s(3), end_s=_s(3))
    assert _names(tmp_path / "x") == _frame_files([3, 4], range(5))


# ── an extract is written into <folder>.partial and renamed when whole ──────

def test_a_refusal_part_way_leaves_only_the_partial_folder(recording, tmp_path, monkeypatch):
    out = _small_chunks(monkeypatch, recording, tmp_path)
    ta = next(c for c in _summary(out).chunk_indexes if c.message_start_time == _t(1)
              and any(_summary(out).channels[i].topic == "TrackedActors.json" for i in c.message_index_offsets))
    _flip(out, ta.chunk_start_offset + ta.chunk_length - 20)
    with pytest.raises(pk.PackError, match=r"files were written to .*x\.partial"):
        pk.extract(out, tmp_path / "x", start_frame=3, end_frame=4)
    assert not (tmp_path / "x").exists() and (tmp_path / "x.partial").is_dir()


def test_an_existing_partial_folder_is_refused(packed, tmp_path):
    (tmp_path / "x.partial").mkdir()
    with pytest.raises(pk.PackError, match=r"x\.partial exists"):
        pk.extract(packed, tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_a_whole_extract_is_renamed_into_an_empty_target(recording, packed, tmp_path):
    (tmp_path / "x").mkdir()
    pk.extract(packed, tmp_path / "x", start_frame=2, end_frame=5)
    assert _tree(tmp_path / "x") == _expected_extract(recording, range(2, 6))
    assert not (tmp_path / "x.partial").exists()


def test_a_dry_run_makes_neither_folder(packed, tmp_path):
    pk.extract(packed, tmp_path / "x", dry_run=True)
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial").exists()


# ── a session marker under another spelling ─────────────────────────────────

@pytest.mark.skipif(os.name == "nt", reason="these names collide with the marker on Windows")
@pytest.mark.parametrize("spelling", [".RS_SESSION", ".rs_session.", ".rs_session ", ".Rs_Session. ."])
def test_a_marker_under_another_spelling_is_refused(recording, tmp_path, spelling):
    _put(recording, spelling, b"marker\n")
    pk.pack(recording, tmp_path / "a.mcap")
    with pytest.raises(pk.PackError, match="a session marker under another spelling.*nothing was written"):
        pk.unpack(tmp_path / "a.mcap", tmp_path / "back")
    with pytest.raises(pk.PackError, match="a session marker under another spelling.*nothing was written"):
        pk.extract(tmp_path / "a.mcap", tmp_path / "x")
    assert not (tmp_path / "back").exists() and not (tmp_path / "x").exists()
    assert not (tmp_path / "x.partial").exists()


def test_a_part_carrying_the_marker_is_refused_by_unpack(recording, tmp_path, monkeypatch):
    monkeypatch.setattr(pk, "SESSION_MARKER", "no such marker")
    pk.pack(recording, tmp_path / "p.mcap", terms=DROP_COLORIZED)
    monkeypatch.undo()
    with pytest.raises(pk.PackError, match="a session marker .* in a part; nothing was written"):
        pk.unpack(tmp_path / "p.mcap", tmp_path / "back")
    assert not (tmp_path / "back").exists()


# ── only * is special in a term ─────────────────────────────────────────────

BRACKETS = ["H/Cam1/sensor_config.json", "H/Cam[1]/sensor_config.json", "H/Cam?/sensor_config.json",
            "H/CamX/sensor_config.json"]


@pytest.mark.parametrize("term,dropped", [("Cam[1]", ["H/Cam[1]"]), ("Cam?", ["H/Cam?"]),
                                          ("Cam*", sorted(["H/Cam1", "H/Cam[1]", "H/Cam?", "H/CamX"]))])
def test_only_a_star_is_special(term, dropped):
    choice = pk.choose(BRACKETS, {"exclude-sensors": term})
    assert sorted(set(choice.sensors) - choice.kept_sensors) == dropped


def test_a_term_longer_than_its_item_matches_nothing():
    with pytest.raises(pk.PackError, match="matches nothing in this recording: --sensors X/H1/Cam"):
        pk.choose(PATHS, {"sensors": "X/H1/Cam"})
    with pytest.raises(pk.PackError, match="matches nothing in this recording: --actors X/H1"):
        pk.choose(PATHS, {"actors": "X/H1"})
    with pytest.raises(pk.PackError, match=r"matches nothing in this recording: --sensors \*/\*/Cam$"):
        pk.choose(PATHS, {"sensors": "*/*/Cam"})               # H1/Cam has two parts, Site/Tower/Cam2 another name


@pytest.mark.parametrize("option,term", [("sensors", "cam"), ("exclude-outputs", "RAW"), ("actors", "h1")])
def test_matching_is_case_sensitive(option, term):
    with pytest.raises(pk.PackError, match="matches nothing"):
        pk.choose(PATHS, {option: term})


# ── no traceback: a crafted channel id, a missing file ──────────────────────

def _unknown_channel(tmp_path):
    rec, data = _two_frames_rec(tmp_path)
    path = tmp_path / "bad.mcap"
    with open(path, "wb") as f:
        w = pk.Writer(f, enable_data_crcs=True)
        w.start(library="rs-recording/1")
        good = w.register_channel("A/S/metadata.json", "json", 0)
        w.add_message(good, log_time=10, data=data["A/S/metadata/000001.json"], publish_time=10, sequence=1)
        w.add_message(good + 7, log_time=20, data=b"{}", publish_time=20, sequence=2)
        w.flush()
        w.add_attachment(0, 0, "A/S/sensor_config.json", "application/json", b"{}")
        w.add_metadata("rs-recording", {"layout": "rs-recording/1", "time_base": pk.TIME_BASE,
                                        "messages": "2", "attachments": "1", "frame_times": "table"})
        w.add_metadata("rs-frames", {"1": "10", "2": "20"})
        w.finish()
    return rec, path


def _two_frames_rec(tmp_path):
    """One sensor A/S with frame 1 at time 10: its metadata JSON (the message) and its config."""
    rec = tmp_path / "R"
    _put(rec, "A/S/metadata/000001.json", {"capture_end_ns": 10})
    _put(rec, "A/S/sensor_config.json", {})
    return rec, {"A/S/metadata/000001.json": (rec / "A/S/metadata/000001.json").read_bytes()}


def test_a_message_on_an_unknown_channel_is_refused_plainly(tmp_path):
    rec, path = _unknown_channel(tmp_path)
    with pytest.raises(pk.PackError, match="damaged"):
        pk.unpack(path, tmp_path / "back")
    with pytest.raises(pk.PackError, match="damaged"):
        pk.extract(path, tmp_path / "x")
    assert "crc" in {kind for kind, _ in pk.check_pack(rec, path)["problems"]}


def test_a_missing_file_is_refused_plainly(recording, tmp_path):
    for call in (lambda: pk.unpack(tmp_path / "none.mcap", tmp_path / "back"),
                 lambda: pk.extract(tmp_path / "none.mcap", tmp_path / "x"),
                 lambda: pk.check_pack(recording, tmp_path / "none.mcap")):
        with pytest.raises(pk.PackError, match="cannot open"):
            call()
    pk.pack(recording, tmp_path / "a.mcap")
    with pytest.raises(pk.PackError, match="not a folder"):
        pk.check_pack(tmp_path / "no folder", tmp_path / "a.mcap")


# ── pack --verify compares the file's filter with the terms asked for ───────

def test_verify_refuses_a_filter_other_than_the_terms_asked_for(recording, tmp_path, monkeypatch):
    real = pk.choose
    monkeypatch.setattr(pk, "choose", lambda paths, terms: real(paths, {**pk.normal_terms(terms),
                                                                        "exclude-sensors": ["Depth"]}))
    with pytest.raises(pk.PackError, match="the file's filter .* is not the one asked for"):
        pk.pack(recording, tmp_path / "a.mcap", terms=DROP_COLORIZED, verify=True)
    with pytest.raises(pk.PackError, match="the file's filter .* is not the one asked for"):
        pk.pack(recording, tmp_path / "b.mcap", verify=True)
    assert not (tmp_path / "a.mcap").exists() and not (tmp_path / "b.mcap").exists()


# ── per sensor: the frames and times that came out ──────────────────────────

def test_the_report_gives_each_sensor_s_first_and_last_frame_and_time(packed, tmp_path):
    report = pk.extract(packed, tmp_path / "x", start_frame=2, end_frame=5)
    assert report["per_sensor"] == {
        "Host/Depth": {"frames": [2, 5], "times_s": [_s(2), _s(5)]},
        "Host/Late": {"frames": None, "times_s": None},
        "Host/RGB": {"frames": [2, 5], "times_s": [_s(2), _s(5)]}}


# ── what extract refuses in a crafted file ──────────────────────────────────

@pytest.mark.parametrize("name,windows", [("../evil.json", False), ("a/../../evil.json", False),
                                          ("/tmp/evil.json", False), ("a//b.json", False), ("", False),
                                          ("..\\evil.json", True), ("C:evil.json", True)])
def test_extract_refuses_a_path_that_leaves_the_folder(tmp_path, monkeypatch, name, windows):
    rec, data = _two_frames_rec(tmp_path)
    if windows:
        monkeypatch.setattr(pk, "_WINDOWS_SEPARATORS", ("\\", ":"))
    path = tmp_path / "bad.mcap"
    with open(path, "wb") as f:
        w = pk.Writer(f, enable_data_crcs=True)
        w.start(library="rs-recording/1")
        good = w.register_channel("A/S/metadata.json", "json", 0)
        w.add_message(good, log_time=10, data=data["A/S/metadata/000001.json"], publish_time=10, sequence=1)
        w.flush()
        w.add_attachment(0, 0, "A/S/sensor_config.json", "application/json", b"{}")
        w.add_attachment(0, 0, name, "application/json", b"{}")
        w.add_metadata("rs-recording", {"layout": "rs-recording/1", "time_base": pk.TIME_BASE,
                                        "messages": "1", "attachments": "2", "frame_times": "table"})
        w.add_metadata("rs-frames", {"1": "10"})
        w.finish()
    with pytest.raises(pk.PackError, match="leave the folder"):
        pk.extract(path, tmp_path / "out" / "x")
    assert not (tmp_path / "out" / "evil.json").exists() and not (tmp_path / "evil.json").exists()
    assert not (tmp_path / "out" / "x").exists()


def test_extract_refuses_a_foreign_schema(tmp_path):
    rec, data = _two_frames_rec(tmp_path)
    path = tmp_path / "bad.mcap"
    with open(path, "wb") as f:
        w = pk.Writer(f, enable_data_crcs=True)
        w.start(library="rs-recording/1")
        schema = w.register_schema("other_msgs/msg/Picture", "ros2msg", b"uint8[] data\n")
        pic = w.register_channel("A/S/rgb.png", "cdr", schema)
        w.add_message(pic, log_time=10, data=pk.wrap_picture(_png(1), 10, "A"), publish_time=10, sequence=1)
        w.flush()
        w.add_attachment(0, 0, "A/S/sensor_config.json", "application/json", b"{}")
        w.add_metadata("rs-recording", {"layout": "rs-recording/1", "time_base": pk.TIME_BASE,
                                        "messages": "1", "attachments": "1", "frame_times": "table"})
        w.add_metadata("rs-frames", {"1": "10"})
        w.finish()
    with pytest.raises(pk.PackError, match="disagrees with its extension; nothing was written"):
        pk.extract(path, tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_cli_extract_passes_dry_run_and_the_ends_in_order(packed, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rsforge extract", str(packed), str(tmp_path / "x"), "--dry-run",
                                      "--start-s", _s(2), "--end-s", _s(5)])
    pk.main_extract()
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is True and report["range_s"] == [_s(2), _s(5)]
    assert report["frames"] == {"Host/Depth": 4, "Host/Late": 0, "Host/RGB": 4}
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.partial").exists()


# ── three streams, each in chunks of its own: TrackedActors, JSON, the rest ─

def _arranged(recording, path, arrange):
    """Write ``recording`` as pack does, except that the messages go in the groups ``arrange`` returns.

    ``arrange(tracked, json, other)`` gets pack's three sorted streams and returns a list of groups; each group
    is written and its last chunk closed. Attachments and metadata records follow as pack writes them.
    """
    root = Path(recording)
    files, _, _, _ = pk._walk(root)
    cache = {}
    messages, attachments = [], []
    for rel in files:
        t = pk._frame_time(root, rel, cache)
        if t is None:
            attachments.append(rel)
            continue
        folder, _, name = rel.rpartition("/")
        digits, ext = pk._FRAME_NAME.fullmatch(name).groups()
        messages.append((t, f"{folder}.{ext}", int(digits), ext, rel))
    messages.sort()
    tracked = sorted((m for m in messages if m[1] == pk.TRACKED_ACTORS_TOPIC), key=lambda m: (m[0], m[2]))
    json_ = [m for m in messages if m[1] != pk.TRACKED_ACTORS_TOPIC and m[1].endswith(".json")]
    other = [m for m in messages if not m[1].endswith(".json")]
    with open(path, "wb") as f:
        w = pk.Writer(f, chunk_size=pk.CHUNK_SIZE, compression=pk.COMPRESSION["zstd"],
                      index_types=pk.IndexType.ALL, enable_data_crcs=True)
        w.start(profile="", library=pk.LAYOUT)
        schema = w.register_schema(pk.PICTURE_SCHEMA, "ros2msg", pk.PICTURE_MSGDEF)
        channels = {topic: (w.register_channel(topic, "cdr", schema) if ext == "png"
                            else w.register_channel(topic, ext, 0))
                    for topic, ext in sorted({(m[1], m[3]) for m in messages})}
        for group in arrange(tracked, json_, other):
            for t, topic, number, ext, rel in group:
                data = (root / rel).read_bytes()
                if ext == "png":
                    data = pk.wrap_picture(data, t, rel.rpartition("/")[0].rpartition("/")[0])
                w.add_message(channels[topic], log_time=t, data=data, publish_time=t, sequence=number)
            w.flush()
        for rel in attachments:
            w.add_attachment(0, 0, rel, "application/octet-stream", (root / rel).read_bytes())
        table, _ = pk._frame_table((m[2], m[0]) for m in messages)
        w.add_metadata(pk.METADATA_NAME, {"layout": pk.LAYOUT, "time_base": pk.TIME_BASE,
                                          "messages": str(len(messages)), "attachments": str(len(attachments)),
                                          "unstamped": "0", "frame_times": "table"})
        w.add_metadata(pk.FRAMES_NAME, table)
        w.finish()
    return path


def _chunk_topics(path):
    """Per chunk in file order, the set of topics its messages carry."""
    with open(path, "rb") as f:
        summary = make_reader(f).get_summary()
    return [{summary.channels[i].topic for i in c.message_index_offsets}
            for c in sorted(summary.chunk_indexes, key=lambda c: c.chunk_start_offset)]


def _chunk_offsets(path):
    return sorted(c.chunk_start_offset for c in _summary(path).chunk_indexes)


def test_pack_writes_each_stream_in_chunks_of_its_own_in_order(recording, tmp_path, monkeypatch):
    monkeypatch.setattr(pk, "CHUNK_SIZE", 300)
    pk.pack(recording, tmp_path / "a.mcap", verify=True)
    streams = [{pk._stream(t) for t in c} for c in _chunk_topics(tmp_path / "a.mcap")]
    assert all(len(s) == 1 for s in streams)
    order = [s.pop() for s in streams]
    assert order == sorted(order) and set(order) == {0, 1, 2} and order.count(1) >= 2 and order.count(2) >= 2


def test_the_arranged_writer_in_pack_s_order_passes(recording, tmp_path):
    out = _arranged(recording, tmp_path / "a.mcap", lambda ta, js, ot: [ta, js, ot])
    assert pk.check_pack(recording, out)["problems"] == []


@pytest.mark.parametrize("arrange,streams", [
    (lambda ta, js, ot: [sorted(ta + js), ot], "tracked_actors, json"),
    (lambda ta, js, ot: [ta, sorted(js + ot)], "json, other"),
    (lambda ta, js, ot: [sorted(ta + js + ot)], "tracked_actors, json, other")], ids=["ta+json", "json+other", "all"])
def test_the_checker_reports_a_shared_chunk(recording, tmp_path, arrange, streams):
    out = _arranged(recording, tmp_path / "a.mcap", arrange)
    shared = next(at for at, topics in zip(_chunk_offsets(out), _chunk_topics(out))
                  if len({pk._stream(t) for t in topics}) > 1)
    assert pk.check_pack(recording, out)["problems"] == [
        ["shared-chunk", f"the chunk at {shared} holds messages of the streams {streams}"]]


@pytest.mark.parametrize("arrange", [lambda ta, js, ot: [ta[::-1], js, ot], lambda ta, js, ot: [ta, js[::-1], ot],
                                     lambda ta, js, ot: [ta, js, ot[::-1]]], ids=["tracked_actors", "json", "other"])
def test_the_checker_reports_a_stream_out_of_its_order(recording, tmp_path, arrange):
    out = _arranged(recording, tmp_path / "a.mcap", arrange)
    assert {k for k, _ in pk.check_pack(recording, out)["problems"]} == {"message-order"}


@pytest.mark.parametrize("arrange,early,later", [
    (lambda ta, js, ot: [js, ot, ta], "tracked_actors", "other"),
    (lambda ta, js, ot: [js[:len(js) // 2], ta, js[len(js) // 2:], ot], "tracked_actors", "json"),
    (lambda ta, js, ot: [ta, ot, js], "json", "other"),
    (lambda ta, js, ot: [ta, js[:len(js) // 2], ot, js[len(js) // 2:]], "json", "other")],
    ids=["ta-last", "ta-inside-json", "json-last", "json-split"])
def test_the_checker_reports_a_stream_s_chunk_after_a_later_stream_s(recording, tmp_path, arrange, early, later):
    out = _arranged(recording, tmp_path / "a.mcap", arrange)
    streams = [(at, pk.STREAMS[pk._stream(next(iter(topics)))])
               for at, topics in zip(_chunk_offsets(out), _chunk_topics(out))]
    first = next(at for at, name in streams if name == early and any(
        a < at and n == later for a, n in streams))
    assert pk.check_pack(recording, out)["problems"] == [
        ["chunk-order", f"the chunk at {first} ({early}) comes after a chunk of the {later} stream"]]


ARRANGED = {"ta-last": lambda ta, js, ot: [js, ot, ta],
            "ta-middle": lambda ta, js, ot: [js, ot[:len(ot) // 2], ta, ot[len(ot) // 2:]],
            "json-last": lambda ta, js, ot: [ta, ot, js]}


@pytest.mark.parametrize("where", sorted(ARRANGED))
def test_extract_finds_each_stream_s_chunks_anywhere(recording, packed, tmp_path, where):
    moved = _arranged(recording, tmp_path / "moved.mcap", ARRANGED[where])
    for name, kw in (("f", dict(start_frame=5, end_frame=6)), ("s", dict(start_s=_s(5), end_s=_s(6))),
                     ("m", dict(terms={"outputs": "metadata"}))):
        pk.extract(packed, tmp_path / f"own_{name}", **kw)
        pk.extract(moved, tmp_path / f"moved_{name}", **kw)
        assert _tree(tmp_path / f"moved_{name}") == _tree(tmp_path / f"own_{name}")
    assert _tree(tmp_path / "own_f") == _expected_extract(recording, range(5, 7))
    assert _tree(tmp_path / "own_m") == _expected_extract(recording, range(8), skip_outputs=("rgb", "raw",
                                                                                           "raw_colorized"))


def test_an_extract_of_json_outputs_reads_no_chunk_of_the_other_stream(recording, tmp_path, monkeypatch):
    monkeypatch.setattr(pk, "CHUNK_SIZE", 300)               # several messages per chunk
    out = tmp_path / "a.mcap"
    pk.pack(recording, out)
    summary = _summary(out)
    other = [c for c in summary.chunk_indexes
             if any(pk._stream(summary.channels[i].topic) == 2 for i in c.message_index_offsets)]
    assert 2 <= len(other) < 8 * 3
    for chunk in other:                                    # every chunk of the other stream, data and length
        _flip(out, chunk.chunk_start_offset + chunk.chunk_length - 20)
        _flip(out, chunk.chunk_start_offset + 1 + 6)
    report = pk.extract(out, tmp_path / "x", {"outputs": "metadata"})
    assert _tree(tmp_path / "x") == _expected_extract(recording, range(8), ("RGB", "Depth"),
                                                      ("rgb", "raw", "raw_colorized"))
    assert report["frames"] == {"Host/Depth": 8, "Host/RGB": 8}
    with pytest.raises(pk.PackError, match="damaged"):     # and the damage is real
        pk.extract(out, tmp_path / "y", {"sensors": "RGB"})


def _first_chunk_of(path, topic):
    with open(path, "rb") as f:
        summary = make_reader(f).get_summary()
    ids = {c.id for c in summary.channels.values() if c.topic == topic}
    return min((c for c in summary.chunk_indexes if ids & set(c.message_index_offsets)),
               key=lambda c: c.chunk_start_offset)


def test_an_early_damaged_picture_chunk_does_not_stop_a_late_extract(recording, tmp_path, monkeypatch):
    out = _small_chunks(monkeypatch, recording, tmp_path)
    early = _first_chunk_of(out, "Host/RGB/rgb.png")
    assert early.message_start_time == _t(0)
    _flip(out, early.chunk_start_offset + early.chunk_length - 20)
    pk.extract(out, tmp_path / "x", start_frame=6, end_frame=7)
    assert _tree(tmp_path / "x") == _expected_extract(recording, range(6, 8), ("RGB", "Depth"))
    assert ["crc", "the data section"] in pk.check_pack(recording, out)["problems"]          # it is damaged


def test_a_damaged_trackedactors_chunk_stops_the_extract(recording, tmp_path, monkeypatch):
    out = _small_chunks(monkeypatch, recording, tmp_path)
    ta = _first_chunk_of(out, pk.TRACKED_ACTORS_TOPIC)
    _flip(out, ta.chunk_start_offset + ta.chunk_length - 20)
    with pytest.raises(pk.PackError, match=r"damaged.*files were written to .*x\.partial"):
        pk.extract(out, tmp_path / "x", start_frame=6, end_frame=7)
    assert not (tmp_path / "x").exists() and (tmp_path / "x.partial").is_dir()


def test_a_recording_without_trackedactors_packs_verifies_and_extracts(recording, tmp_path):
    shutil.rmtree(recording / "TrackedActors")
    report = pk.pack(recording, tmp_path / "a.mcap", verify=True)
    assert report["verified"] and report["unstamped"] == 8                 # FrameCosts takes its time from it
    assert pk.TRACKED_ACTORS_TOPIC not in set().union(*_chunk_topics(tmp_path / "a.mcap"))
    pk.extract(tmp_path / "a.mcap", tmp_path / "x", start_frame=2, end_frame=3)
    assert sorted(p for p in _tree(tmp_path / "x") if p.startswith("Host/RGB/rgb/")) == [
        "Host/RGB/rgb/000002.png", "Host/RGB/rgb/000003.png"]
    pk.pack(recording, tmp_path / "b.mcap")
    assert (tmp_path / "a.mcap").read_bytes() == (tmp_path / "b.mcap").read_bytes()


# ── a frame range checks its table against TrackedActors and reads only the chosen channels ──

def _damage_other_stream(monkeypatch, recording, tmp_path):
    """Pack with several messages per chunk and damage every chunk of the other stream (data and length)."""
    monkeypatch.setattr(pk, "CHUNK_SIZE", 300)
    out = tmp_path / "a.mcap"
    pk.pack(recording, out)
    summary = _summary(out)
    for c in summary.chunk_indexes:
        if any(pk._stream(summary.channels[i].topic) == 2 for i in c.message_index_offsets):
            _flip(out, c.chunk_start_offset + c.chunk_length - 20)
            _flip(out, c.chunk_start_offset + 1 + 6)
    return out


def test_a_frame_range_of_json_outputs_reads_no_chunk_of_the_other_stream(recording, tmp_path, monkeypatch):
    out = _damage_other_stream(monkeypatch, recording, tmp_path)
    report = pk.extract(out, tmp_path / "x", {"outputs": "metadata"}, start_frame=2, end_frame=5)
    assert _tree(tmp_path / "x") == _expected_extract(recording, range(2, 6), ("RGB", "Depth"),
                                                      ("rgb", "raw", "raw_colorized"))
    assert report["frames"] == {"Host/Depth": 4, "Host/RGB": 4}


def test_without_trackedactors_for_the_frames_a_frame_range_reads_every_topic(recording, tmp_path, monkeypatch):
    for n in (3, 4):                                       # TrackedActors lacks two frames of the range
        (recording / f"TrackedActors/{n:06d}.json").unlink()
        (recording / f"FrameCosts/{n:06d}.json").unlink()  # its time came from TrackedActors
    out = _damage_other_stream(monkeypatch, recording, tmp_path)
    with pytest.raises(pk.PackError, match="the file is damaged"):
        pk.extract(out, tmp_path / "x", {"outputs": "metadata"}, start_frame=2, end_frame=5)
    assert not (tmp_path / "x").exists()


def test_a_table_that_lies_about_a_trackedactors_frame_inside_its_window_is_refused(tmp_path, monkeypatch):
    _planting(monkeypatch, lambda name, d: {**d, "3": str(int(d["3"]) + 1)} if name == pk.FRAMES_NAME else d)
    _, out = _timed(tmp_path, {n: _t(n) for n in range(7)}, verify=False)
    monkeypatch.undo()
    with pytest.raises(pk.PackError, match=r"the frame table disagrees with the messages \(frame 3"):
        pk.extract(out, tmp_path / "x", {"outputs": "metadata"}, start_frame=2, end_frame=4)
    assert not (tmp_path / "x").exists()
