"""Characterization + unit tests for common.manifest."""
import json
import warnings

import pytest

from rsforge.common import manifest
from rsforge.common.frame_drops import DropLedger, STAGE_READ


def _touch(d, *names):
    for n in names:
        (d / n).write_text("x")


def test_build_frame_index_groups_by_number(tmp_path):
    _touch(tmp_path, "000001.png", "000002.png")
    assert manifest.build_frame_index(tmp_path) == {1: ["000001.png"], 2: ["000002.png"]}


def test_build_frame_index_multiple_files_per_frame(tmp_path):
    # Files[] supports >1 artifact per frame (replaces permissive collision).
    _touch(tmp_path, "000001.png", "000001.json")
    assert manifest.build_frame_index(tmp_path, ("*",))[1] == ["000001.json", "000001.png"]


def test_build_frame_index_skips_underscore_and_warns_on_suffixed(tmp_path):
    _touch(tmp_path, "000001.png", "_summary.png", "12_left.png")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index = manifest.build_frame_index(tmp_path)
    assert index == {1: ["000001.png"]}  # strict: 12_left dropped, _summary skipped
    assert any("12_left.png" in str(w.message) for w in caught)


def test_make_frame_row_minimal():
    """No capture metadata: BOTH time keys present and null — never omitted
    (a writer never leaves a field out; RS ADR-0034)."""
    row = manifest.make_frame_row(1, ["000001.png"])
    assert row == {"frame_number": 1, "capture_start_ns": None,
                   "capture_end_ns": None, "pose": None, "files": ["000001.png"]}


def test_make_frame_row_windowed_carries_the_window():
    row = manifest.make_frame_row(5, ["w.png"], capture_window=(100, 900),
                                  pose={"position": [0, 0, 0]})
    assert (row["capture_start_ns"], row["capture_end_ns"]) == (100, 900)
    assert row["pose"] == {"position": [0, 0, 0]}
    assert set(row) == {"frame_number", "capture_start_ns", "capture_end_ns",
                        "pose", "files"}          # no old key, no alias


def test_write_frame_manifest_rows_superset(tmp_path):
    rows = [manifest.make_frame_row(1, ["000001.png"],
                                    capture_window=(266666680, 266666680),
                                    pose={"position": [0, 0, 0]})]
    manifest.write_frame_manifest_rows(tmp_path, "depth", rows,
                                       intrinsics={"fx": 320.0})
    data = json.loads((tmp_path / "_frame_manifest.json").read_text())
    assert data["schema_version"] == 3
    assert data["sensor_type"] == "depth"
    assert data["frame_count"] == 1
    assert data["intrinsics"] == {"fx": 320.0}
    assert data["frames"][0]["capture_start_ns"] == 266666680
    assert data["frames"][0]["capture_end_ns"] == 266666680
    assert data["frames"][0]["files"] == ["000001.png"]
    # legacy join key still present for grid-video --sync:
    assert data["frame_map"] == {"1": "000001.png"}


def _write_meta(sensor_dir, frame, ts, pose):
    """Per-frame metadata in the RS ADR-0034 form (an instant sensor)."""
    meta = sensor_dir / "metadata"
    meta.mkdir(exist_ok=True)
    (meta / f"{frame:06d}.json").write_text(
        json.dumps({"frame": frame, "capture_start_ns": ts,
                    "capture_end_ns": ts, "extrinsics": pose}))


def test_build_frame_rows_joins_metadata(tmp_path):
    sensor_dir = tmp_path
    stream = sensor_dir / "rgb"
    stream.mkdir()
    _touch(stream, "000001.png", "000002.png")
    _write_meta(sensor_dir, 1, 316666680, {"position": [1, 2, 3]})
    # frame 2 deliberately has no metadata -> null timestamp/pose
    rows = manifest.build_frame_rows(stream, sensor_dir, dropped=DropLedger())
    assert rows[0] == {"frame_number": 1, "capture_start_ns": 316666680,
                       "capture_end_ns": 316666680,
                       "pose": {"position": [1, 2, 3]}, "files": ["000001.png"]}
    assert rows[1]["capture_start_ns"] is None and rows[1]["pose"] is None


def test_build_frame_rows_converts_an_old_form_capture(tmp_path):
    """A pre-ADR-0034 record (end-stamped ``timestamp_ns`` + ``delta_time``)
    becomes the same row a new capture of that instant writes — through the
    shim, never by the manifest reading the old keys itself."""
    stream = tmp_path / "rgb"
    stream.mkdir()
    _touch(stream, "000001.png")
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "000001.json").write_text(json.dumps(
        {"frame": 1, "timestamp_ns": 316666680, "world_time": 0.26666668,
         "delta_time": 0.05000000074505806, "extrinsics": None}))
    (row,) = manifest.build_frame_rows(stream, tmp_path, dropped=DropLedger())
    assert (row["capture_start_ns"], row["capture_end_ns"]) == \
        (266666680, 266666680)
    assert "timestamp_ns" not in row


def test_build_frame_rows_records_and_omits_an_undecodable_metadata_frame(tmp_path):
    """A metadata JSON that will not decode costs its ROW, not the whole run.

    Before 2026-08-25 this raised out of the manifest block -- after the lane had
    rendered every frame and before it wrote a manifest, a summary or a ledger:
    PNGs on disk and nothing saying the run finished. Before that it produced a
    row with a null timestamp, indistinguishable from a lane that has no
    metadata at all. Neither is right: the frame is NAMED and gets no row.
    """
    sensor_dir = tmp_path
    stream = sensor_dir / "rgb"
    stream.mkdir()
    _touch(stream, "000001.png", "000002.png", "000003.png")
    _write_meta(sensor_dir, 1, 316666680, {"position": [1, 2, 3]})
    _write_meta(sensor_dir, 2, 333333340, {"position": [4, 5, 6]})
    _write_meta(sensor_dir, 3, 350000000, {"position": [7, 8, 9]})

    victim = sensor_dir / "metadata" / "000002.json"
    raw = victim.read_bytes()
    victim.write_bytes(raw[:len(raw) // 2])  # truncated: present, undecodable

    dropped = DropLedger()
    rows = manifest.build_frame_rows(stream, sensor_dir, dropped=dropped)

    assert [r["frame_number"] for r in rows] == [1, 3], "frame 2 must have no row"
    assert rows[0]["capture_start_ns"] == 316666680
    assert rows[1]["capture_start_ns"] == 350000000
    assert dropped.drops == [(2, "read", str(victim))]


def test_build_frame_rows_does_not_count_an_already_dropped_frame_twice(tmp_path):
    """record_unique: the collection pass may have named this frame already."""
    sensor_dir = tmp_path
    stream = sensor_dir / "rgb"
    stream.mkdir()
    _touch(stream, "000001.png", "000002.png")
    _write_meta(sensor_dir, 1, 316666680, {"position": [1, 2, 3]})
    _write_meta(sensor_dir, 2, 333333340, {"position": [4, 5, 6]})
    victim = sensor_dir / "metadata" / "000002.json"
    victim.write_bytes(b"{not json")

    dropped = DropLedger()
    dropped.record(2, victim, STAGE_READ)          # the collection pass got here first
    manifest.build_frame_rows(stream, sensor_dir, dropped=dropped)

    assert dropped.count == 1, f"frame 2 counted twice: {dropped.drops}"
    assert dropped.frames == [2]


def test_build_frame_rows_requires_a_ledger(tmp_path):
    """No default: a caller with no ledger cannot silently keep the old path."""
    stream = tmp_path / "rgb"
    stream.mkdir()
    _touch(stream, "000001.png")
    with pytest.raises(TypeError):
        manifest.build_frame_rows(stream, tmp_path)


def test_new_names_exported_from_common():
    import rsforge.common as c
    for name in ("frame_number_from_stem", "build_frame_index",
                 "make_frame_row", "build_frame_rows",
                 "write_frame_manifest_rows"):
        assert hasattr(c, name), name
