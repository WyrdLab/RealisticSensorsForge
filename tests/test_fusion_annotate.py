"""Unit tests for the bbox-annotation fusion product (v1).

Covers the pure guards that a fixture cannot exercise on its own:
  * box math == the seg lane's own computation (parity, on committed raster);
  * the alignment guard actually RAISES on a mis-posed / mis-configured target
    (Mind: a guard that cannot fail is not a guard);
  * the timestamp-join, stream-resolution and filter logic;
  * target selection never guesses (a bare sensor name matching two actors raises);
  * explicit targets are a contract (guard failure => error) while --all-targets is
    discovery (guard failure => skip);
  * the seg raster is decoded once per instant, not once per target.

End-to-end characterization runs on the SimpleSceneAligned fixture — see
tests/characterization/test_fusion_annotate.py.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytest

from rsforge.fusion.boxes import decode_instance, instance_bboxes
from rsforge.common.discovery import discover_frames
from rsforge.common.instance_map import load_instance_map, read_instance_map
from rsforge.common.sensor_discovery import discover_sensors
from rsforge.fusion import (annotate, annotate_filters, annotate_listing,
                            annotate_overlay, annotate_prepare, annotate_rows,
                            annotate_streams, annotate_targets)

FIXTURE_SEG = (Path(__file__).parent / "fixtures" / "captures" / "SimpleScene" /
               "SensorSystem" / "BP_TestSensor" / "SemanticSegmentationSensor")
FIXTURE_THERMAL = (Path(__file__).parent / "fixtures" / "captures" / "SimpleSceneAligned" /
                   "SensorSystem" / "BP_TestSensor" / "ThermalSensor")


# ── box math ────────────────────────────────────────────────────────────────

def test_instance_bboxes_synthetic():
    """A known rectangle -> exact inclusive [cmin,rmin,cmax,rmax] + pixel count."""
    inst = np.zeros((20, 30), dtype=np.uint16)
    inst[5:11, 8:15] = 7           # rows 5..10, cols 8..14
    cls = np.zeros((20, 30), dtype=np.uint8)
    cls[inst == 7] = 14
    out = instance_bboxes(cls, inst)
    assert len(out) == 1
    b = out[0]
    assert b["instance_id"] == 7
    assert b["class_id"] == 14
    assert b["bbox_2d"] == [8, 5, 14, 10]
    assert b["pixels"] == 6 * 7
    assert b["bbox_fill"] == 1.0   # filled rectangle


def test_instance_bboxes_skips_background():
    inst = np.zeros((10, 10), dtype=np.uint16)   # all background (id 0)
    cls = np.zeros((10, 10), dtype=np.uint8)
    assert instance_bboxes(cls, inst) == []


def test_decode_instance_roundtrip(tmp_path):
    """R=class, G*256+B=instance, written as BGR by cv2 -> decoded back exactly."""
    h, w = 8, 8
    img = np.zeros((h, w, 3), dtype=np.uint8)   # BGR
    # instance 300 = 256*1 + 44 -> G=1, B=44 ; class 14 -> R=14
    img[2:5, 3:6] = (44, 1, 14)
    path = tmp_path / "000000.png"
    cv2.imwrite(str(path), img)
    cls, inst = decode_instance(path)
    assert set(np.unique(inst).tolist()) == {0, 300}
    assert cls[inst == 300].tolist() == [14] * 9


def test_bbox_parity_with_seg_lane():
    """The two ADAPTERS over ``common.instances`` must agree on the committed raster.

    Narrowed by ADR 0002: both callers now share one implementation of
    the box math, so this can no longer catch a bug in it — a bad extent moves both
    sides together. What it still catches is adapter drift: fusion excluding
    background and naming the key ``bbox_2d``, the seg lane including background and
    naming it ``bbox``. The math itself is pinned directly in
    ``tests/test_common_instances.py``.
    """
    from rsforge.segmentation.core.analysis import analyze_frame_instance
    from rsforge.segmentation.core.data import load_instance_map
    frame = 10   # a frame present in the fixture's raw_instance
    cls, inst = decode_instance(FIXTURE_SEG / "raw_instance" / f"{frame:06d}.png")
    mine = {b["instance_id"]: b["bbox_2d"] for b in instance_bboxes(cls, inst)}
    theirs = {x["instance_id"]: x["bbox"]
              for x in analyze_frame_instance(str(FIXTURE_SEG), frame,
                                              load_instance_map(str(FIXTURE_SEG)))["instances"]
              if x["instance_id"] > 0}
    assert mine == theirs and mine   # non-empty and identical


# ── the alignment guard (must be able to fail) ──────────────────────────────

_CAM = {"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}


def test_guard_resolution_mismatch_raises():
    other = {**_CAM, "width": 1280}
    with pytest.raises(ValueError, match="resolution mismatch"):
        annotate_streams._assert_aligned(Path("seg"), Path("tgt"), _CAM, other, [])


def test_guard_intrinsics_mismatch_raises():
    other = {**_CAM, "fx": 500.0}
    with pytest.raises(ValueError, match="intrinsics mismatch"):
        annotate_streams._assert_aligned(Path("seg"), Path("tgt"), _CAM, other, [])


def test_guard_extrinsics_mismatch_raises(monkeypatch):
    shifted = np.eye(4)
    shifted[3, 1] = 5.0    # 5 cm translation -> different viewpoint
    monkeypatch.setattr(annotate_streams, "pose_matrix",
                        lambda d, f: shifted if "seg" in str(d) else np.eye(4))
    with pytest.raises(ValueError, match="extrinsics differ"):
        annotate_streams._assert_aligned(Path("seg"), Path("tgt"), _CAM, _CAM, [(1, 1, 0)])


def test_guard_passes_when_aligned(monkeypatch):
    monkeypatch.setattr(annotate_streams, "pose_matrix", lambda d, f: np.eye(4))
    annotate_streams._assert_aligned(Path("seg"), Path("tgt"), _CAM, _CAM, [(1, 1, 0), (2, 2, 0)])


# ── timestamp pairing ───────────────────────────────────────────────────────

def test_pair_by_timestamp_nearest():
    seg = {10: 1000, 11: 2000, 12: 3000}
    tgt = {1: 1010, 2: 2005}
    pairs, skipped = annotate_streams._pair_by_timestamp(seg, tgt, tol=100)
    assert pairs == [(1, 10, 10), (2, 11, 5)]
    assert skipped == []


def test_pair_by_timestamp_skips_beyond_tolerance():
    seg = {10: 5000}
    tgt = {1: 1000}
    pairs, skipped = annotate_streams._pair_by_timestamp(seg, tgt, tol=100)
    assert pairs == []
    assert len(skipped) == 1 and skipped[0]["target_frame"] == 1


def test_pair_by_timestamp_default_tol_zero_demands_exact():
    """tol=0 keeps only exact same-instant matches; a 1 ns offset is skipped."""
    seg = {10: 1000, 11: 2000}
    tgt = {1: 1000, 2: 2001}
    pairs, skipped = annotate_streams._pair_by_timestamp(seg, tgt, tol=0)
    assert pairs == [(1, 10, 0)]
    assert len(skipped) == 1 and skipped[0]["target_frame"] == 2


# ── stream resolution: config knows NAMES, kind knows ROLES ─────────────────

def test_declared_streams_outputs_array():
    """thermal/depth/dvs/flow shape: outputs[] with subfolder + output_type."""
    cfg = {"outputs": [
        {"enabled": True, "subfolder": "raw", "output_type": "EThermal::TemperatureRawEXR"},
        {"enabled": True, "subfolder": "raw_colorized", "output_type": "EThermal::Colorized",
         "format": "EImageExportFormat::PNG"}],
        "output_subfolders": ["raw", "raw_colorized", "metadata"]}
    d = annotate_streams._declared_streams(cfg)
    assert set(d) == {"raw", "raw_colorized"}          # metadata is an index, not a stream
    assert d["raw"]["output_type"].endswith("TemperatureRawEXR")


def test_declared_streams_singular_output():
    """scenecapture shape: a single ``output`` object."""
    d = annotate_streams._declared_streams({"output": {"enabled": True, "subfolder": "rgb",
                                                       "format": "EImageExportFormat::PNG"}})
    assert set(d) == {"rgb"} and d["rgb"]["format"].endswith("PNG")


def test_declared_streams_bare_subfolders():
    """segmentation shape: bare output_subfolders, no per-stream metadata."""
    d = annotate_streams._declared_streams(
        {"output_subfolders": ["raw", "raw_colorized", "raw_instance", "metadata"]})
    assert set(d) == {"raw", "raw_colorized", "raw_instance"}
    assert d["raw"] == {"enabled": True, "output_type": "", "format": ""}


def test_declared_streams_cube_faces():
    """Fifth config shape: faces[] (subfolder + rotation_offset), stream format
    from the sensor-level output{} block. The cube's output{} has base_subfolder,
    not subfolder, so it must contribute no phantom stream."""
    cfg = {"faces": [{"name": "NegX", "subfolder": "rgb_NegX",
                      "rotation_offset": {"pitch": 0, "yaw": 0, "roll": 0}},
                     {"name": "PosZ", "subfolder": "rgb_PosZ",
                      "rotation_offset": {"pitch": 90, "yaw": 0, "roll": 0}}],
           "output": {"enabled": True, "base_subfolder": "rgb",
                      "format": "EImageExportFormat::PNG"}}
    d = annotate_streams._declared_streams(cfg)
    assert set(d) == {"rgb_NegX", "rgb_PosZ"}
    assert d["rgb_NegX"]["format"].endswith("PNG") and d["rgb_NegX"]["enabled"]


def test_stream_extensions_from_config(tmp_path):
    ext = annotate_streams._stream_extensions
    assert ext({"format": "EImageExportFormat::PNG"}, tmp_path, "x") == ("png",)
    assert ext({"output_type": "EThermal::TemperatureRawEXR"}, tmp_path, "x") == ("exr",)
    assert ext({"output_type": "EDVSOutputType::EventsCSV"}, tmp_path, "x") == ("csv",)


def test_stream_extensions_probes_disk_when_config_silent(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "000001.png").write_bytes(b"x")
    assert annotate_streams._stream_extensions({}, tmp_path, "raw") == ("png",)


def test_stream_extensions_empty_and_silent_raises(tmp_path):
    (tmp_path / "raw").mkdir()
    with pytest.raises(ValueError, match="cannot determine file type"):
        annotate_streams._stream_extensions({}, tmp_path, "raw")


def test_require_stream_undeclared_raises():
    with pytest.raises(ValueError, match="does not declare a target stream"):
        annotate_streams._require_stream({"raw": {"enabled": True}}, "bogus", Path("S"), "target")


def test_require_stream_disabled_raises():
    """A declared-but-disabled stream must fail loud, not silently find no frames."""
    with pytest.raises(ValueError, match="disabled"):
        annotate_streams._require_stream({"raw": {"enabled": False}}, "raw", Path("S"), "target")


def test_resolve_streams_thermal_reads_config():
    """Names/extensions come from sensor_config; the role split comes from `kind`."""
    assert annotate_streams._resolve_streams(FIXTURE_THERMAL, "thermal") == \
        ("raw", ("exr",), "raw_colorized", "png")


def test_resolve_streams_skips_overlay_when_not_needed():
    d, e, o, oe = annotate_streams._resolve_streams(FIXTURE_THERMAL, "thermal", need_overlay=False)
    assert (d, e, oe) == ("raw", ("exr",), None)


def test_resolve_streams_overlay_on_non_image_raises():
    with pytest.raises(ValueError, match="not a viewable image"):
        annotate_streams._resolve_streams(FIXTURE_THERMAL, "thermal", overlay_stream="raw")


def test_resolve_streams_unknown_kind_raises(tmp_path):
    with pytest.raises(ValueError, match="no default annotation streams"):
        annotate_streams._resolve_streams(tmp_path, "scenecapturecube")


# ── target selection: never guess ───────────────────────────────────────────

ALIGNED = Path(__file__).parent / "fixtures" / "captures" / "SimpleSceneAligned"


def _frame_jsons(root: Path):
    """Every per-frame annotation record under ``root``, manifests excluded.

    ``annotations/<stream>/`` carries the stream's ``_frame_manifest.json``
    alongside its ``NNNNNN.json`` frames; a `_`-prefixed name is NOT a frame
    (Lane Doctrine §8.0), and a reader that treats one as a record chokes on it.
    """
    return [p for p in sorted(root.rglob("annotations/*/*.json"))
            if not p.name.startswith("_")]

MULTICAM = Path(__file__).parent / "fixtures" / "captures" / "MultiCamera"


def test_resolve_name_ambiguous_across_actors_raises():
    """MultiCamera puts SceneCaptureSensor on BOTH actors; a bare name must not pick one."""
    inst = discover_sensors(MULTICAM)
    with pytest.raises(ValueError, match="ambiguous across actors"):
        annotate_targets._resolve_name(inst, "SceneCaptureSensor", MULTICAM)


def test_resolve_name_actor_qualified_works():
    inst = discover_sensors(MULTICAM)
    got = annotate_targets._resolve_name(inst, "BP_TestSensor_YAxis/SceneCaptureSensor", MULTICAM)
    assert got.actor == "BP_TestSensor_YAxis"


def test_select_targets_default_is_the_single_rgb_camera():
    seg = annotate_targets._find_segmentation_dir(ALIGNED)
    targets, explicit = annotate_targets.select_targets(ALIGNED, seg)
    assert [t.path.name for t in targets] == ["SceneCaptureSensor"]
    assert explicit is True          # a contract of one: its failure must be loud


def test_select_targets_all_includes_the_source_segmentation_sensor():
    """Inverted 2026-08-19 (plan task 7). v1 spec §8 excluded the seg camera on
    the grounds that "boxes on its own colorized image are what the seg lane
    already draws" — true for IMAGES, never reasoned about for LABEL FILES,
    which are the point of the ML export.

    The full name list is asserted (not just the added member) so this reddens
    if selection drifts in EITHER direction — a target silently gained is as
    much a defect as one silently lost.
    """
    seg = annotate_targets._find_segmentation_dir(ALIGNED)
    targets, explicit = annotate_targets.select_targets(ALIGNED, seg, all_targets=True)
    names = sorted(t.path.name for t in targets)
    assert names == ["SceneCaptureSensor", "SemanticSegmentationSensor",
                     "ThermalSensor"]
    assert explicit is False         # discovery: guard failures are skipped


def test_select_targets_all_and_named_are_mutually_exclusive():
    seg = annotate_targets._find_segmentation_dir(ALIGNED)
    with pytest.raises(ValueError, match="mutually exclusive"):
        annotate_targets.select_targets(ALIGNED, seg, ["ThermalSensor"], all_targets=True)


# ── failure semantics: explicit is a contract, --all-targets is discovery ────

def _force_guard_failure(monkeypatch):
    def boom(*a, **k):
        raise ValueError("extrinsics differ (synthetic)")
    monkeypatch.setattr(annotate_prepare, "_assert_aligned", boom)


def test_named_target_failing_the_guard_is_an_error(tmp_path, monkeypatch):
    _force_guard_failure(monkeypatch)
    rec = annotate.run_annotate(ALIGNED, tmp_path, target_sensors=["ThermalSensor"],
                                write_image=False)
    assert [t["status"] for t in rec["targets"]] == ["error"]
    assert rec["totals"]["targets_error"] == 1


def test_all_targets_failing_the_guard_is_skipped(tmp_path, monkeypatch):
    _force_guard_failure(monkeypatch)
    rec = annotate.run_annotate(ALIGNED, tmp_path, all_targets=True, write_image=False)
    assert {t["status"] for t in rec["targets"]} == {"skipped"}
    assert rec["totals"]["targets_error"] == 0


# ── efficiency invariant: the seg raster is decoded once per instant ─────────

def test_seg_raster_decoded_once_per_instant_not_once_per_target(tmp_path, monkeypatch):
    """Boxes are identical across aligned targets, so the raster must not be re-decoded."""
    calls = []
    orig = annotate_streams.decode_instance
    monkeypatch.setattr(annotate_streams, "decode_instance",
                        lambda p: (calls.append(p), orig(p))[1])
    annotate.run_annotate(ALIGNED, tmp_path, all_targets=True, write_image=False)
    # 2 targets x 3 frames = 6 naive decodes; the 3 seg instants must be decoded once each
    assert len(calls) == 3, calls


def test_frame_metadata_opened_once_per_frame_per_sensor(tmp_path, monkeypatch):
    """Each frame's metadata JSON is OPENED once, however many fields are read.

    Why counting rather than comparing output: a re-read changes no output byte,
    so every correctness test here stays green while the run pays the opens
    (same reason test_single_decode_per_frame.py exists). Measured 2026-08-18
    before the fold: 18 opens for 3 frames x 1 pair -- 6 per frame per (seg,
    target) pair against a floor of 2 -- because the guard reads metadata in
    four phases (join, prepare, guard, annotate) and two of the six sites reach
    it only through camera.py's pose_fn lambdas. On the 9p mount an open
    measured 5.5 ms, so that was ~9.8 s of the ~18 s fixed cost on a 447-frame
    capture.

    Counted at the OPEN, not at load_frame_metadata: with the cache installed
    the wrapper is still called the same 18 times and only the opens fall, so
    counting calls would show no change at all. Counting works because
    fuse-annotate's metadata reads all happen in the parent -- the overlay
    render workers were measured taking zero (3 renders, 3 child pids, 0 reads
    outside the parent), which is what makes a parent-process cache sound.
    """
    import builtins
    import os

    opened = []
    real_open = builtins.open

    def counting_open(path, *a, **kw):
        p = str(path)
        # Match the metadata SUBFOLDER as a path segment, read-mode opens only.
        # A bare substring test would also match this test's own tmp_path
        # (pytest seeds it from the test NAME, which contains "metadata"), so
        # any output .json written via builtins.open would pollute the count.
        mode = a[0] if a else kw.get("mode", "r")
        if (os.sep + "metadata" + os.sep in p and p.endswith(".json")
                and mode.startswith("r")):
            opened.append(p)
        return real_open(path, *a, **kw)

    monkeypatch.setattr(builtins, "open", counting_open)
    annotate.run_annotate(ALIGNED, tmp_path, write_image=False)
    monkeypatch.undo()

    # The floor: one open per distinct (sensor_dir, frame). 3 frames x 2 sensor
    # dirs (seg source + rgb target) = 6, and no file may be opened twice.
    assert len(opened) == len(set(opened)), (
        f"a metadata file was opened more than once: "
        f"{[p for p in set(opened) if opened.count(p) > 1]}")
    assert len(opened) == 6, (
        f"expected 6 metadata opens (3 frames x 2 sensor dirs), got "
        f"{len(opened)} -- the per-run metadata cache is not covering every "
        f"read site")


def test_metadata_cache_is_off_once_the_run_returns(tmp_path):
    """The cache is opt-in and scoped: nothing outside a run may see it active.

    Pins the context manager's try/finally contract. A cache left installed
    would make every LATER caller in the process -- another lane, another test
    -- serve stale metadata from a previous run, which is a correctness bug, not
    a performance one.
    """
    from rsforge.common import config as common_config

    assert common_config._METADATA_CACHE is None, "cache active before the run"
    annotate.run_annotate(ALIGNED, tmp_path, write_image=False)
    assert common_config._METADATA_CACHE is None, (
        "the metadata cache is still installed after run_annotate returned")


def test_absent_metadata_is_None_and_that_None_is_cached(tmp_path, monkeypatch):
    """ABSENT stays a legitimate None -- and it is the one None worth memoising.

    A frame with no metadata file is not a fault (discovery skips it; the
    fail-loud accessors raise off the None), so caching it is free and correct.
    Counted at ``os.path.exists`` rather than at ``open``, because for an absent
    file ``open`` is never reached at all -- the existence probe IS the syscall
    the cache has to eliminate.
    """
    import os as _os

    from rsforge.common import config as common_config

    (tmp_path / "metadata").mkdir()
    path = tmp_path / "metadata" / "000007.json"
    probed = []
    real_exists = _os.path.exists

    def counting_exists(p):
        if str(p) == str(path):
            probed.append(str(p))
        return real_exists(p)

    monkeypatch.setattr(_os.path, "exists", counting_exists)
    with common_config.metadata_cache():
        assert common_config.load_frame_metadata(tmp_path, 7) is None
        assert common_config.load_frame_metadata(tmp_path, 7) is None
    assert len(probed) == 1, (
        f"the absent-frame None was not cached: {len(probed)} existence probes "
        f"for the same path")


def _write_metadata(tmp_path, frame: int, text: Optional[str] = None) -> Path:
    """``<tmp_path>/metadata/NNNNNN.json``, valid unless ``text`` overrides it."""
    md = tmp_path / "metadata"
    md.mkdir(exist_ok=True)
    f = md / f"{frame:06d}.json"
    f.write_text(_METADATA_JSON if text is None else text)
    return f


_METADATA_JSON = json.dumps({"capture_start_ns": 123456789,
                             "capture_end_ns": 123456789,
                             "extrinsics": {"transform_matrix_4x4": [0.0] * 16}})


def _flip_bit_7(text: str) -> bytes:
    """The 2026-08-10 corruption shape: ONE bit flipped inside the file.

    Returns bytes, not str: an ASCII byte with bit 7 set is not valid UTF-8, so
    the damage is only expressible on the byte side -- which is exactly why the
    file reads back as a decode fault rather than as JSON.
    """
    raw = bytearray(text.encode())
    raw[5] ^= 0x80                               # inside the first key's name
    return bytes(raw)


@pytest.mark.parametrize("frame,payload", [
    (3, _METADATA_JSON[:len(_METADATA_JSON) // 2]),   # truncated: half a write
    (4, _flip_bit_7(_METADATA_JSON)),                 # one flipped bit
])
def test_undecodable_metadata_raises_rather_than_reading_as_absent(tmp_path, frame,
                                                                   payload):
    """PRESENT but undecodable is a FAULT, not a frame without metadata.

    ABSENT != WRONG (frame_drops.FrameDecodeError's whole reason): returning
    None here made a half-written JSON indistinguishable from a frame that never
    had one, and the fail-loud accessors then blamed the frame instead of the
    file. The error carries ``.path`` so a handler names the file it must fix.

    Both corruption shapes, because they raise DIFFERENT exceptions from the
    same ``json.load``: a truncated file raises ``JSONDecodeError``, while a
    single flipped bit -- the 2026-08-10 page-cache shape this whole path exists
    for -- produces a byte that is not valid UTF-8 and raises
    ``UnicodeDecodeError`` from the text-mode read, before the parser is even
    reached. A loader that catches only the first lets the real one escape.
    """
    from rsforge.common.config import load_frame_metadata
    from rsforge.common.frame_drops import FrameDecodeError

    md = tmp_path / "metadata"
    md.mkdir(exist_ok=True)
    f = md / f"{frame:06d}.json"
    f.write_bytes(payload.encode() if isinstance(payload, str) else payload)

    with pytest.raises(FrameDecodeError) as exc:
        load_frame_metadata(tmp_path, frame)
    assert exc.value.path == str(f)
    assert str(f) in str(exc.value)


def test_a_decode_failure_is_not_memoised_for_the_run(tmp_path):
    """The cache must never hold a decode failure -- only the retry may decide.

    A poisoned page is a property of this read, not of the file: memoising the
    failure would make one bad read condemn the frame for the whole run, and the
    retry that exists to recover it would never run again.
    """
    from rsforge.common.config import load_frame_metadata, metadata_cache
    from rsforge.common.frame_drops import FrameDecodeError

    f = _write_metadata(tmp_path, 3, _METADATA_JSON[:len(_METADATA_JSON) // 2])
    with metadata_cache():
        with pytest.raises(FrameDecodeError):
            load_frame_metadata(tmp_path, 3)
        f.write_text(_METADATA_JSON)             # the page is readable again
        assert load_frame_metadata(tmp_path, 3)["capture_start_ns"] == 123456789


def test_a_metadata_read_that_fails_once_recovers_on_the_retry(tmp_path, monkeypatch,
                                                               capsys):
    """One failed read is retried after a page-cache evict, reported, then cached.

    The 2026-08-10 failure was a poisoned page over a byte-perfect
    file, so the first read failing is not evidence about the file. The recovery
    is announced -- a host that needs a retry is faulty even when the output is
    complete -- and the recovered value IS cached: it is a good parse.
    """
    from rsforge.common import config as common_config

    _write_metadata(tmp_path, 3)
    real_load = common_config._load_json
    calls = []

    def fail_once(path):
        calls.append(path)
        return None if len(calls) == 1 else real_load(path)

    monkeypatch.setattr(common_config, "_load_json", fail_once)
    with common_config.metadata_cache():
        assert common_config.load_frame_metadata(tmp_path, 3)["capture_start_ns"] == 123456789
        assert len(calls) == 2, f"the retry did not run: {len(calls)} attempt(s)"
        printed = capsys.readouterr().out
        assert "RECOVERED" in printed, printed

        monkeypatch.setattr(common_config, "_load_json", lambda p: pytest.fail(
            "the recovered metadata was re-read -- a good parse must be cached"))
        assert common_config.load_frame_metadata(tmp_path, 3)["capture_start_ns"] == 123456789


# ── filtering ───────────────────────────────────────────────────────────────

def _ann(**kw):
    base = {"instance_id": 1, "class_id": 14, "class_name": "Car",
            "actor_name": "CubeA", "pixels": 500}
    base.update(kw)
    return base


def test_keep_defaults_all():
    assert annotate_filters._keep(_ann(), exclude_actors=set(), exclude_classes=set(),
                                  classes=set(), min_pixels=0)


def test_keep_excludes_actor():
    assert not annotate_filters._keep(_ann(actor_name="Plane"), exclude_actors={"Plane"},
                                     exclude_classes=set(), classes=set(), min_pixels=0)


def test_keep_excludes_class_by_name_or_id():
    assert not annotate_filters._keep(_ann(), exclude_actors=set(), exclude_classes={"Car"},
                                     classes=set(), min_pixels=0)
    assert not annotate_filters._keep(_ann(), exclude_actors=set(), exclude_classes={"14"},
                                     classes=set(), min_pixels=0)


def test_keep_min_pixels_and_allowlist():
    assert not annotate_filters._keep(_ann(pixels=5), exclude_actors=set(),
                                     exclude_classes=set(), classes=set(), min_pixels=10)
    assert annotate_filters._keep(_ann(), exclude_actors=set(), exclude_classes=set(),
                                 classes={"Car"}, min_pixels=0)
    assert not annotate_filters._keep(_ann(class_name="Tree", class_id=9),
                                     exclude_actors=set(), exclude_classes=set(),
                                     classes={"Car"}, min_pixels=0)


# ── schema-1 derived fields (plan 2026-08-19) ───────────────────────────────
#
# SimpleSceneOBB is the only committed fixture carrying TrackedActors, so it is
# the only one whose RASTER rows can carry a projection at all — on the other
# fixtures m_cam is None and every projected field is legitimately null. A guard
# run on those would be green for the wrong reason, so each of these asserts a
# non-empty sample first.

OBB_FIX = Path(__file__).parent / "fixtures" / "captures" / "SimpleSceneOBB"


def _annotate_rows(out: Path, box_source: str) -> tuple[dict, dict]:
    """``({(stream, frame, instance_id): row}, {(stream, frame): record})``."""
    annotate.run_annotate(OBB_FIX, out, all_targets=True, write_image=False,
                          box_source=box_source, quiet=True)
    rows, records = {}, {}
    # `_`-prefixed names are NOT frames (Lane Doctrine): annotations/<stream>/
    # now also carries the stream's `_frame_manifest.json`.
    for p in sorted(_frame_jsons(out)):
        rec = json.loads(p.read_text())
        stream = f"{p.parents[2].name}/{p.parent.name}"
        records[(stream, rec["frame"])] = rec
        for a in rec["annotations"]:
            rows[(stream, rec["frame"], a["instance_id"])] = a
    return rows, records


def test_in_frame_fraction_is_one_minus_truncated_on_every_row(tmp_path):
    """The ONLY supported route to the fraction (plan §2.1) — pinned on both paths."""
    seen = {"raster": 0, "metadata": 0}
    for box_source in ("raster", "metadata"):
        rows, _ = _annotate_rows(tmp_path / box_source, box_source)
        for key, a in rows.items():
            if a["truncated"] is None:
                assert a["in_frame_fraction"] is None, key
                continue
            seen[a["bbox_2d_source"]] += 1
            assert a["in_frame_fraction"] + a["truncated"] == 1.0, (key, a)
    assert seen["raster"] > 0 and seen["metadata"] > 0, seen


def test_truncated_is_identical_on_the_raster_and_metadata_paths(tmp_path):
    """Task 2: the same box through the same camera, whichever path built the row.

    Forced ``box_source`` runs the ONE target (SceneCaptureSensor rgb) down both
    paths, so this is a same-camera comparison, not a coincidence of two cameras
    that happen to agree. Equality, not similarity — one projection, two callers.
    """
    raster, _ = _annotate_rows(tmp_path / "raster", "raster")
    meta, _ = _annotate_rows(tmp_path / "metadata", "metadata")
    shared = [k for k in raster if k in meta and k[0] == "SceneCaptureSensor/rgb"]
    assert len(shared) >= 3, shared
    compared = 0
    for k in shared:
        assert raster[k]["bbox_2d_source"] == "raster"
        assert meta[k]["bbox_2d_source"] == "metadata"
        assert raster[k]["truncated"] == meta[k]["truncated"], k
        assert raster[k]["bbox_2d_unclipped"] == meta[k]["bbox_2d_unclipped"], k
        compared += 1 if raster[k]["truncated"] is not None else 0
    assert compared >= 3, f"only {compared} rows carried a projection"


def test_distance_cm_is_euclidean_range_not_planar_depth(tmp_path):
    """Wrinkle §2.2: NOT the depth lane's planar optical-z. Pinned, not assumed.

    The VALUE is pinned directly against an independently-computed
    ``||centre - camera_origin||``, because an inequality against planar-z alone
    cannot fail: any quantity monotonically >= the planar component passes it,
    including a range measured from the WORLD origin instead of the camera's.
    The inequality stays because it is what pins wrinkle 2.2 — it is just not
    sufficient on its own.
    """
    from rsforge.common.geometry import ue_camera_to_optical, world_to_camera_local

    rows, records = _annotate_rows(tmp_path / "raster", "raster")
    differs = 0
    for (stream, frame, iid), a in rows.items():
        if a["distance_cm"] is None:
            continue
        rec = records[(stream, frame)]
        m_cam = np.array(rec["camera"]["extrinsics_4x4"], dtype=float).reshape(4, 4)
        centre = np.asarray(a["box_3d"]["center"], dtype=float)
        # UE row-vector convention: the camera's world translation is the last
        # ROW of the 4x4, not the last column.
        origin = m_cam[3, :3]
        assert a["distance_cm"] == round(float(np.linalg.norm(centre - origin)), 4), \
            (stream, frame, iid, a["distance_cm"])
        planar_z = float(ue_camera_to_optical(
            world_to_camera_local(centre.reshape(1, 3), m_cam))[0, 2])
        # Euclidean range is never SHORTER than the planar component...
        assert a["distance_cm"] >= round(planar_z, 4) - 1e-9, (stream, frame, iid)
        # ...and off the optical axis it is strictly longer.
        if abs(a["distance_cm"] - planar_z) > 1e-3:
            differs += 1
    assert differs >= 3, f"only {differs} rows distinguished range from planar-z"


def test_image_fraction_is_null_on_every_metadata_row(tmp_path):
    """Only the raster path counts pixels; a metadata row has none to divide."""
    meta, _ = _annotate_rows(tmp_path / "metadata", "metadata")
    assert meta, "no metadata rows produced"
    for k, a in meta.items():
        assert a["bbox_2d_source"] == "metadata"
        assert a["pixels"] is None and a["image_fraction"] is None, (k, a)
    raster, records = _annotate_rows(tmp_path / "raster", "raster")
    filled = 0
    for (stream, frame, iid), a in raster.items():
        if a["image_fraction"] is None:
            continue
        # The row's OWN camera (plan task 4), taken from the record that carries
        # it — a literal here would pass a lane that hardcoded the same numbers.
        w, h = records[(stream, frame)]["image_size"]
        assert a["image_fraction"] == round(a["pixels"] / (w * h), 6), \
            (stream, frame, iid, w, h, a["pixels"], a["image_fraction"])
        filled += 1
    assert filled >= 3, "no raster row carried an image_fraction"


def test_image_fraction_divides_by_the_camera_it_is_given():
    """Direct pin on the divisor — the end-to-end guard alone CANNOT see this.

    Every raster-path target on every committed fixture is 640x480, so a lane
    that hardcoded 640*480 inside ``_image_fraction`` would produce byte-identical
    output there and the end-to-end guard would stay green. Two different
    resolutions on the same pixel count is the only thing that separates
    "divides by the camera" from "divides by a constant that happens to match".

    Known residual: a sabotage at the CALL SITE that passes a literal
    ``{"width": 640, "height": 480}`` is invisible to both guards, because no
    committed fixture has a raster-path camera of any other size. Closing that
    needs a second-resolution raster fixture, not another assertion.
    """
    # One pixel count, three cameras -> three different fractions. (2422 px is
    # CubeA4's real count on the owner capture; it avoids an exact .5 tie, which
    # round() would break to even rather than up.)
    assert annotate_rows._image_fraction(2422, {"width": 640, "height": 480}) == 0.007884
    assert annotate_rows._image_fraction(2422, {"width": 512, "height": 512}) == 0.009239
    assert annotate_rows._image_fraction(2422, {"width": 1920, "height": 1080}) == 0.001168
    assert annotate_rows._image_fraction(None, {"width": 640, "height": 480}) is None


def test_every_row_carries_exactly_the_canonical_key_set(tmp_path):
    """``_ROW_KEYS`` is PROJECTED on the raster path but hand-written in
    ``_metadata_rows``, so only the raster path is structurally protected.

    Delete a key from ``_metadata_rows`` and it goes ABSENT — not null — on every
    metadata and combined row, breaking the header's own rule ("what a path
    cannot know is null, never absent") with no runtime complaint. The six
    fusion goldens would catch it, but they are red pending re-baseline, so
    without this there is currently no key-set guard at all.

    Key ORDER is asserted too: the records are written un-sorted, so the order
    is part of the published file shape.
    """
    expected = list(annotate_rows._ROW_KEYS)
    seen = {"raster": 0, "metadata": 0}
    combined = 0
    for box_source in ("raster", "metadata"):
        rows, _ = _annotate_rows(tmp_path / box_source, box_source)
        assert rows, f"no rows produced for box_source={box_source}"
        for key, a in rows.items():
            keys = list(a)
            if keys and keys[-1] == "face":     # combined-canvas rows carry +face
                combined += 1
                keys = keys[:-1]
            assert keys == expected, (key, set(expected) ^ set(keys))
            seen[a["bbox_2d_source"]] += 1
    assert seen["raster"] > 0 and seen["metadata"] > 0, seen


# ── filter validation: a named filter is a CONTRACT (plan task 8) ───────────
#
# Before this check existed, `--classes Karr --exclude-actors NoSuchActor` on the
# owner capture produced 0 boxes at EXIT 0 — an empty dataset that reads as a
# successful run. Every name is validated against the capture's OWN files.

def _class_list(capture: Path) -> list:
    return annotate_filters.capture_class_list(annotate_targets._find_segmentation_dir(capture))


def test_unknown_class_name_raises_and_names_the_offender(tmp_path):
    with pytest.raises(ValueError) as e:
        annotate.run_annotate(ALIGNED, tmp_path, classes=["Karr"], write_image=False)
    msg = str(e.value)
    assert "Karr" in msg and "--classes" in msg
    # the message must LIST the valid names, not merely reject
    for name in ("Car", "Road"):
        assert name in msg, msg


def test_unknown_exclude_names_raise_the_dangerous_direction(tmp_path):
    """A typo'd exclusion silently fails to EXCLUDE — the run looks fine and the
    unwanted rows are still in the dataset. Guarded explicitly, both flags."""
    with pytest.raises(ValueError, match="NoSuchActor"):
        annotate.run_annotate(ALIGNED, tmp_path, exclude_actors=["NoSuchActor"],
                              write_image=False)
    with pytest.raises(ValueError, match="Karr"):
        annotate.run_annotate(ALIGNED, tmp_path, exclude_classes=["Karr"],
                              write_image=False)


def test_a_palette_class_with_zero_instances_is_not_an_error(tmp_path):
    """THE discriminator: "typo" vs "legitimately absent" must not collapse.

    ``Truck`` is in the capture's palette with no instances present — a real
    query with an empty answer. A check that validated against the classes that
    happen to HAVE instances would reject it, which is the failure mode this
    test exists to catch (and which no amount of testing typos would reveal).
    """
    present = {i.get("class_name") for i in load_instance_map(
        annotate_targets._find_segmentation_dir(ALIGNED)).values()}
    palette = {c["class_name"] for c in _class_list(ALIGNED)}
    absent = sorted(palette - present - {""})
    assert absent, "fixture palette has no unused class — this guard is vacuous"
    probe = "Truck" if "Truck" in absent else absent[0]
    rec = annotate.run_annotate(ALIGNED, tmp_path, classes=[probe], write_image=False)
    assert rec["totals"]["annotations"] == 0
    assert rec["totals"]["targets_ok"] >= 1      # ran to completion, did not raise


def test_class_ids_validate_and_select_the_same_as_names(tmp_path):
    """``_keep`` matches id OR name, so validation must accept both spellings."""
    car = next(c for c in _class_list(ALIGNED) if c["class_name"] == "Car")
    by_name = annotate.run_annotate(ALIGNED, tmp_path / "n", classes=["Car"],
                                    write_image=False)
    by_id = annotate.run_annotate(ALIGNED, tmp_path / "i", classes=[str(car["class_id"])],
                                  write_image=False)
    assert by_name["totals"]["annotations"] == by_id["totals"]["annotations"] > 0


def test_index_publishes_the_captures_own_class_list(tmp_path):
    """Task 9: an export directory must be self-describing.

    Compared against the capture's sensor_config.json read here, NOT against a
    literal — a constant in the test would still pass if the lane published a
    constant, and the palette renumbers between captures.
    """
    index = annotate.run_annotate(ALIGNED, tmp_path, write_image=False)
    expected = json.loads(
        (annotate_targets._find_segmentation_dir(ALIGNED) / "sensor_config.json").read_text()
    )["semantic_config"]["class_list"]
    assert index["class_list"] == expected
    assert json.loads((tmp_path / "_index.json").read_text())["class_list"] == expected


def test_list_targets_offers_everything_all_targets_would_run():
    """R2-F2: the picker API and the runner must not disagree.

    v1 spec §8 calls --list-targets "the selection API a future interactive
    picker would render". Task 7 removed the seg-sensor exclusion from
    ``_annotatable`` only, so for one round --list-targets showed 11 streams
    without the seg camera while --all-targets ran 12 with it, and a picker built
    on the listing could never have offered it. Nothing failed — this direction
    was unguarded.

    Subset, not equality: --list-targets also shows sensors of kinds fusion
    cannot annotate (IMU, LiDAR) marked ``unsupported``. Every --all-targets
    candidate being offerable is the invariant.
    """
    seg = annotate_targets._find_segmentation_dir(ALIGNED)
    annotatable = {annotate_targets._qualified(i)
                   for i in annotate_targets._annotatable(discover_sensors(ALIGNED), seg)}
    listed = {r["target"] for r in annotate_listing.list_targets(ALIGNED)}
    assert annotatable, "fixture yielded no annotatable targets"
    assert annotatable <= listed, annotatable - listed
    assert "BP_TestSensor/SemanticSegmentationSensor" in annotatable & listed


def test_a_valid_exclude_actor_is_accepted_and_actually_excludes(tmp_path):
    """R2-F3: every filter guard tested only REJECTION. Validating actor names
    against the CLASS list passed all of them while making the plan's own
    ``--exclude-actors Plane`` exit 1."""
    before = annotate.run_annotate(ALIGNED, tmp_path / "all", write_image=False)
    after = annotate.run_annotate(ALIGNED, tmp_path / "no_plane",
                                  exclude_actors=["Plane"], write_image=False)
    assert after["totals"]["annotations"] < before["totals"]["annotations"]
    rows = [a for p in _frame_jsons(tmp_path / "no_plane")
            for a in json.loads(p.read_text())["annotations"]]
    assert rows, "excluded everything — cannot tell acceptance from a no-op"
    assert not [r for r in rows if r["actor_name"] == "Plane"]


def test_a_valid_exclude_class_is_accepted_and_actually_excludes(tmp_path):
    before = annotate.run_annotate(ALIGNED, tmp_path / "all", write_image=False)
    after = annotate.run_annotate(ALIGNED, tmp_path / "no_car",
                                  exclude_classes=["Car"], write_image=False)
    assert after["totals"]["annotations"] < before["totals"]["annotations"]
    rows = [a for p in _frame_jsons(tmp_path / "no_car")
            for a in json.loads(p.read_text())["annotations"]]
    assert rows, "excluded everything — cannot tell acceptance from a no-op"
    assert not [r for r in rows if r["class_name"] == "Car"]


def test_filter_matching_is_spelling_exact_not_case_insensitive(tmp_path):
    """R2-F3: a case-insensitive membership test passed all 49 guards, and made
    ``--classes car`` exit 0 with 0 boxes — the exact silent-empty-dataset
    defect task 8 exists to kill. ``_keep`` compares exactly, so accepting a
    differently-cased name would validate a filter that then matches nothing."""
    with pytest.raises(ValueError, match="car"):
        annotate.run_annotate(ALIGNED, tmp_path / "a", classes=["car"],
                              write_image=False)
    with pytest.raises(ValueError, match="PLANE"):
        annotate.run_annotate(ALIGNED, tmp_path / "b", exclude_actors=["PLANE"],
                              write_image=False)


def test_the_unmapped_raster_label_is_an_accepted_exclude_actor(tmp_path):
    """R2-F8: raster ids absent from instance_map are labelled ``(unknown)``.
    Those rows are real and filterable, so the name must validate even though it
    appears in no capture file."""
    rec = annotate.run_annotate(ALIGNED, tmp_path,
                                exclude_actors=[annotate_filters.UNKNOWN_ACTOR],
                                write_image=False)
    assert rec["totals"]["targets_ok"] >= 1


def test_class_list_is_read_per_capture_not_a_hardcoded_carla_palette():
    """R2-F4: every SimpleScene* fixture AND the owner capture share the same
    29-class CARLA palette, so a hardcoded table would be byte-identical on all
    of them. SeriesMultiComponent carries a TWENTY-class palette — one capture
    with a different answer is what separates reading from hardcoding."""
    series = Path(__file__).parent / "fixtures" / "captures" / "SeriesMultiComponent"
    other = annotate_filters.capture_class_list(annotate_targets._find_segmentation_dir(series))
    aligned = annotate_filters.capture_class_list(annotate_targets._find_segmentation_dir(ALIGNED))
    assert len(aligned) == 29, len(aligned)
    assert len(other) == 20, len(other)


def test_malformed_palette_entry_raises_valueerror_not_keyerror(tmp_path):
    """R2-F9: the CLI catches ValueError only; a bare KeyError from indexing a
    malformed entry would reach the user as a traceback."""
    import json as _json
    seg = tmp_path / "SemanticSegmentationSensor"
    seg.mkdir()
    (seg / "sensor_config.json").write_text(_json.dumps(
        {"semantic_config": {"class_list": [{"class_id": 1, "class_name": "Road"},
                                            {"class_id": 2}]}}))
    with pytest.raises(ValueError, match="malformed class_list entry #1"):
        annotate_filters.capture_class_list(seg)


def test_unvalidatable_filter_dimension_is_reported_not_silent(tmp_path, monkeypatch,
                                                               capsys):
    """R2-F7's REPORT half. Discovery SKIPS and REPORTS — a capture whose
    sensor_config declares no class_list silently reverts to pre-validation
    behaviour for `--classes`, which is exactly the silent-empty-dataset shape
    task 8 exists to kill. The note is the only thing standing between the two.
    """
    monkeypatch.setattr(annotate, "capture_class_list", lambda _seg: [])
    annotate.run_annotate(ALIGNED, tmp_path, classes=["Karr"], write_image=False)
    out = capsys.readouterr().out
    assert "class filters NOT validated" in out, out
    assert "semantic_config.class_list" in out, out


def test_filter_validation_notes_obey_quiet(tmp_path, monkeypatch, capsys):
    """--quiet must stay pipe-safe: run-all pipes this command's stdout."""
    monkeypatch.setattr(annotate, "capture_class_list", lambda _seg: [])
    annotate.run_annotate(ALIGNED, tmp_path, classes=["Karr"], write_image=False,
                          quiet=True)
    assert "NOT validated" not in capsys.readouterr().out


def test_missing_actor_list_is_reported_for_exclude_actors(tmp_path, monkeypatch,
                                                           capsys):
    """The other dimension: no instance_map actor list => --exclude-actors
    unvalidated, and said so."""
    import dataclasses
    real = annotate.read_instance_map
    monkeypatch.setattr(annotate, "read_instance_map",
                        lambda seg_dir: dataclasses.replace(real(seg_dir), actors={}))
    annotate.run_annotate(ALIGNED, tmp_path, exclude_actors=["NoSuchActor"],
                          write_image=False)
    out = capsys.readouterr().out
    assert "actor filters NOT validated" in out, out
    assert "instance_map.json" in out, out
    # the SAME note must cover the allow-list, which shares that universe
    annotate.run_annotate(ALIGNED, tmp_path / "b", actors=["NoSuchActor"],
                          write_image=False)
    assert "actor filters NOT validated" in capsys.readouterr().out


# ── the default-selection notice (owner-reported 2026-08-20) ─────────────────
# The bare command annotates ONE camera of however many a capture offers and said
# so nowhere: three cameras in, one annotated, the other two read as broken. They
# were not. A printed notice, never a prompt — a prompt on a lane CLI's default
# path hangs the in-process harness and run-all's stdout pipe.

def test_default_selection_names_the_candidates_it_did_not_select(tmp_path, capsys):
    """Default path: say what was skipped, and how to get it."""
    annotate.run_annotate(ALIGNED, tmp_path, write_image=False, limit=1)
    out = capsys.readouterr().out
    assert "Not selected:" in out, out
    assert "--all-targets" in out, out
    # names the ACTUAL unselected candidate, not a count alone
    assert "ThermalSensor" in out.split("Not selected:")[1].split("\n")[0], out


def test_the_notice_is_absent_when_targets_were_asked_for(tmp_path, capsys):
    """Naming a target, or asking for all, is not a case that needs telling."""
    annotate.run_annotate(ALIGNED, tmp_path / "all", all_targets=True,
                          write_image=False, limit=1)
    assert "Not selected:" not in capsys.readouterr().out
    annotate.run_annotate(ALIGNED, tmp_path / "named", target_sensors=["ThermalSensor"],
                          write_image=False, limit=1)
    assert "Not selected:" not in capsys.readouterr().out


def test_the_notice_respects_quiet(tmp_path, capsys):
    """--quiet suppresses it: run-all pipes stdout and must stay parseable."""
    annotate.run_annotate(ALIGNED, tmp_path, write_image=False, limit=1, quiet=True)
    assert "Not selected:" not in capsys.readouterr().out


# ── --list-classes, and the capped fail-loud listing (owner capture 2026-08-20) ──
# `--exclude-actors <typo>` printed all 808 actor names: a 15,823-char error that
# was invisible on the 8-actor capture the check was written against.

def test_capped_listing_elides_past_the_cap_and_says_where_to_look():
    short = [f"n{i}" for i in range(annotate_filters._LISTING_CAP)]
    assert annotate_filters._capped_listing(short) == ", ".join(short)   # boundary: == cap
    long = short + ["n_extra"]
    out = annotate_filters._capped_listing(long)
    assert "n_extra" not in out
    assert "and 1 more" in out and "--list-classes" in out


def test_a_big_actor_list_does_not_dump_every_name(tmp_path):
    """The 808-name regression, in miniature."""
    actors = {i: {"actor_name": f"Actor_{i:04d}"} for i in range(200)}
    with pytest.raises(ValueError) as e:
        annotate_filters._validate_filters([], actors, classes=[], exclude_classes=[],
                                           exclude_actors=["Typo"])
    msg = str(e.value)
    assert "200 actors" in msg, msg
    assert "Actor_0199" not in msg, "every name was dumped"
    assert len(msg) < 1200, f"error message is {len(msg)} chars"


def test_list_filterable_reports_palette_and_registered_counts():
    """Both cheap tiers; a palette class with no instances is still listed."""
    info = annotate_listing.list_filterable(ALIGNED)
    assert info["palette_size"] == len(info["classes"]) >= 1
    assert info["instance_count"] > 0 and info["actor_count"] > 0
    named = {c["class_name"]: c for c in info["classes"]}
    assert any(c["instances"] > 0 for c in named.values()), "no class had instances"
    # the tier distinction is the point: unused palette entries survive the listing
    assert any(c["instances"] == 0 for c in named.values()), \
        "fixture has no unused palette class — the tier gap is untested"


# ── --actors allow-list (owner 2026-08-20) ──────────────────────────────────
# Class lives on the COMPONENT, actor on the object owning it. On series0, 618 of
# 808 actors span >1 class (Vehicle_run1 = ForkLift + ForkLiftForks + Pallet), so
# --classes can never isolate one object and --actors is not its mirror.

def _row(actor="A", cid=1, cname="Car", pixels=10):
    return {"actor_name": actor, "class_id": cid, "class_name": cname,
            "pixels": pixels, "bbox_2d": [0, 0, 10, 10]}


def _kept(**kw):
    base = dict(exclude_actors=set(), exclude_classes=set(), classes=set(),
                actors=set(), min_pixels=0)
    base.update(kw)
    return lambda r: annotate_filters._keep(r, **base)


def test_actors_allow_list_keeps_only_the_named_actors():
    k = _kept(actors={"A"})
    assert k(_row(actor="A")) and not k(_row(actor="B"))


def test_actors_and_classes_are_ANDed_not_ORed():
    """The composition the owner needs to isolate one part of one object."""
    k = _kept(actors={"A"}, classes={"Car"})
    assert k(_row(actor="A", cname="Car"))
    assert not k(_row(actor="A", cname="Tree")), "same actor, wrong class — OR bug"
    assert not k(_row(actor="B", cname="Car")), "same class, wrong actor — OR bug"


def test_an_exclusion_beats_the_actor_allow_list():
    """Excludes are tested first and return immediately."""
    assert not _kept(actors={"A"}, exclude_actors={"A"})(_row(actor="A"))


def test_empty_actor_allow_list_keeps_everything():
    """An unset allow-list must not become 'match nothing'."""
    assert _kept(actors=set())(_row(actor="anything"))


def test_unknown_actor_name_in_the_allow_list_raises():
    actors = {1: {"actor_name": "Real"}}
    with pytest.raises(ValueError, match="--actors"):
        annotate_filters._validate_filters([], actors, classes=[], exclude_classes=[],
                                           exclude_actors=[], actors_filter=["Typo"])
    # a real name is accepted
    annotate_filters._validate_filters([], actors, classes=[], exclude_classes=[],
                                       exclude_actors=[], actors_filter=["Real"])


# ── selector ergonomics: token classification, expansion, --dry-run ──────────
# Owner-approved 2026-08-20. Before this there was NO id-vs-name rule: validation
# built a flat `valid_ids | valid_names` and `_keep` tested both, which is why
# `1*` had no answer. Shape decides now, and each shape reaches ONE universe:
# `^\d+$` an id, `^\d+-\d+$` an id RANGE, anything else a NAME (glob if it holds
# * ? [ ). Ranges are id-only; globs are name-only; --actors has no id form.

SERIES = Path(__file__).parent / "fixtures" / "captures" / "SeriesMultiComponent"


def _palette(*pairs):
    return [{"class_id": i, "class_name": n} for i, n in pairs]


def test_a_class_glob_selects_the_matching_names_and_nothing_else():
    pal = _palette((1, "Cylinder_30B"), (2, "Cylinder_30G"), (3, "Tree"))
    f = annotate_filters._validate_filters(pal, {}, classes=["Cylinder_*"],
                                           exclude_classes=[], exclude_actors=[])
    assert f.classes == {"1", "2", "Cylinder_30B", "Cylinder_30G"}
    assert "Tree" not in f.classes and "3" not in f.classes


def test_an_id_range_is_inclusive_at_both_ends_and_tolerates_gaps():
    """A range is a QUERY, not a contract: 1-7 on a palette missing 3 and 5
    selects the five that exist. That asymmetry against a literal is deliberate
    and load-bearing — see _resolve_class_tokens."""
    pal = _palette((1, "A"), (2, "B"), (4, "D"), (6, "F"), (7, "G"), (8, "H"))
    f = annotate_filters._validate_filters(pal, {}, classes=["1-7"], exclude_classes=[],
                                           exclude_actors=[])
    assert f.classes == {"1", "A", "2", "B", "4", "D", "6", "F", "7", "G"}
    assert "H" not in f.classes and "8" not in f.classes          # 8 is outside


def test_a_class_glob_that_matches_nothing_raises_and_names_the_pattern():
    pal = _palette((1, "Tree"))
    with pytest.raises(ValueError, match=r"Nope\*"):
        annotate_filters._validate_filters(pal, {}, classes=["Nope*"], exclude_classes=[],
                                           exclude_actors=[])


def test_an_id_range_that_matches_nothing_raises():
    pal = _palette((1, "Tree"))
    with pytest.raises(ValueError, match="30-40"):
        annotate_filters._validate_filters(pal, {}, classes=["30-40"], exclude_classes=[],
                                           exclude_actors=[])


def test_an_actor_glob_that_matches_nothing_raises_and_names_the_pattern():
    actors = {1: {"actor_name": "Real"}}
    with pytest.raises(ValueError, match=r"Nope\*"):
        annotate_filters._validate_filters([], actors, classes=[], exclude_classes=[],
                                           exclude_actors=[], actors_filter=["Nope*"])


def test_a_literal_typo_still_raises_patterns_did_not_soften_the_contract():
    """The pre-existing contract: a LITERAL that does not exist is a usage error,
    however lenient a pattern is allowed to be."""
    pal = _palette((1, "Tree"))
    with pytest.raises(ValueError, match="Tre"):
        annotate_filters._validate_filters(pal, {}, classes=["Tre"], exclude_classes=[],
                                           exclude_actors=[])


def test_a_palette_class_with_zero_instances_still_does_not_raise():
    """THE DISCRIMINATOR. A rewrite that validated against "classes that have
    instances" instead of the PALETTE passed every typo test above and only this
    case caught it. `Truck` is one of the CARLA palette's classes with no
    instances in the fixture: a real, empty query, not a typo."""
    info = annotate_listing.list_filterable(ALIGNED)
    empty = [c["class_name"] for c in info["classes"] if c["instances"] == 0]
    assert empty, "fixture has no unused palette class — the guard is vacuous"
    seg = annotate_targets._find_segmentation_dir(ALIGNED)
    pal = annotate_filters.capture_class_list(seg)
    f = annotate_filters._validate_filters(pal, {}, classes=[empty[0]],
                                           exclude_classes=[], exclude_actors=[])
    assert empty[0] in f.classes


def test_a_range_does_not_apply_to_names_and_a_glob_does_not_apply_to_ids():
    """The two halves of the one-universe-per-shape rule.

    A range reaches ids only, so `--actors 1-7` (no id axis at all) is a literal
    NAME and misses; a glob reaches names only, so `1*` cannot pick up class id 1
    or ids 10-19 — the exact ambiguity the shape rule exists to kill."""
    actors = {1: {"actor_name": "Real"}}
    with pytest.raises(ValueError) as e:
        annotate_filters._validate_filters([], actors, classes=[], exclude_classes=[],
                                           exclude_actors=[], actors_filter=["1-7"])
    # THE FAILURE MODE IS THE PIN, not the raise: correct and wrong both raise a
    # ValueError containing "1-7", so this half could not fail until it asserted
    # that `1-7` was rejected as a missing NAME rather than as a range.
    msg = str(e.value)
    assert "1-7" in msg and "no such actor" in msg, msg
    assert "range" not in msg.lower(), f"actor token read as a range: {msg}"
    pal = _palette((1, "One"), (10, "Ten"), (11, "Eleven"))
    with pytest.raises(ValueError, match=r"1\*"):          # matches NO name
        annotate_filters._validate_filters(pal, {}, classes=["1*"], exclude_classes=[],
                                           exclude_actors=[])
    # ...while the same tokens as their own shapes do work
    f = annotate_filters._validate_filters(pal, {}, classes=["1", "10-11"],
                                           exclude_classes=[], exclude_actors=[])
    assert f.classes == {"1", "One", "10", "Ten", "11", "Eleven"}


def test_a_purely_numeric_class_name_in_the_palette_raises():
    """Then `--classes 10` cannot be told from class id 10 and no rule can pick.
    Neither available palette has one (0 of 20, 0 of 29 — verified 2026-08-20),
    so this costs nothing today and cannot silently misfire later."""
    pal = _palette((1, "Tree"), (2, "10"))
    with pytest.raises(ValueError, match="numeric class tokens"):
        annotate_filters._validate_filters(pal, {}, classes=["Tree"], exclude_classes=[],
                                           exclude_actors=[])
    # ...and it is scoped to captures that actually have one
    annotate_filters._validate_filters(_palette((1, "Tree")), {}, classes=["Tree"],
                                       exclude_classes=[], exclude_actors=[])


def test_comma_splitting_makes_one_token_behave_as_several():
    pal = _palette((1, "A"), (2, "B"), (7, "G"), (10, "J"), (11, "K"))
    one = annotate_filters._validate_filters(pal, {}, classes=["1-7,10"],
                                             exclude_classes=[], exclude_actors=[])
    two = annotate_filters._validate_filters(pal, {}, classes=["1-7", "10"],
                                             exclude_classes=[], exclude_actors=[])
    assert one.classes == two.classes == {"1", "A", "2", "B", "7", "G", "10", "J"}
    assert one.record["classes"] == ["1-7", "10"]      # raw tokens, comma-split
    assert two.record["classes"] == ["1-7", "10"]
    assert "K" not in one.classes and "11" not in one.classes


def test_an_expansion_is_printed_so_over_selection_cannot_be_silent(tmp_path,
                                                                    capsys):
    """`--actors 'Cylinder_00*'` quietly selecting 56 actors is the silent
    over-selection this tool fails loud about everywhere else. A printed NOTICE,
    never a prompt — a prompt on a lane CLI's default path hangs the in-process
    harness and run-all's stdout pipe."""
    annotate.run_annotate(ALIGNED, tmp_path, exclude_actors=["Cube*"],
                          write_image=False, limit=1)
    out = capsys.readouterr().out
    assert "--exclude-actors Cube* ->" in out, out
    assert "CubeA2" in out, out


def test_the_expansion_notice_respects_quiet(tmp_path, capsys):
    annotate.run_annotate(ALIGNED, tmp_path, exclude_actors=["Cube*"],
                          write_image=False, limit=1, quiet=True)
    assert "->" not in capsys.readouterr().out


def test_the_resolved_sets_and_the_raw_patterns_are_both_recorded(tmp_path):
    """An output directory must say what was ASKED FOR and what it MEANT: the
    pattern alone is unreadable later, the names alone hide that one was used."""
    rec = annotate.run_annotate(ALIGNED, tmp_path, exclude_actors=["Cube*"],
                                write_image=False, limit=1)
    f = rec["filters"]
    assert f["exclude_actors"] == ["Cube*"]            # RAW, meaning unchanged
    assert "CubeA2" in f["exclude_actors_resolved"]
    assert "Cube*" not in f["exclude_actors_resolved"]


def test_keep_never_sees_a_pattern(tmp_path):
    """`_keep` stays a plain membership test; expansion happens at validation."""
    rec = annotate.run_annotate(ALIGNED, tmp_path, exclude_actors=["Cube*"],
                                write_image=False, limit=1)
    rows = [a for p in _frame_jsons(tmp_path)
            for a in json.loads(p.read_text())["annotations"]]
    assert rows, "excluded everything — cannot tell acceptance from a no-op"
    assert not [r for r in rows if r["actor_name"].startswith("Cube")]
    assert rec["filters"]["exclude_actors_resolved"], "nothing was resolved"


# ── --dry-run ────────────────────────────────────────────────────────────────

def test_dry_run_writes_no_files_and_exits_zero(tmp_path, capsys):
    """Resolves, reports, writes NOTHING. The output directory must not appear."""
    from rsforge.fusion import cli_annotate
    out = tmp_path / "should_not_exist"
    argv = ["fuse-annotate", str(ALIGNED), "-o", str(out), "--dry-run",
            "--classes", "Car"]
    import sys as _sys
    old = _sys.argv
    _sys.argv = argv
    try:
        cli_annotate.main()          # returns; SystemExit would be a failure
    finally:
        _sys.argv = old
    assert not out.exists(), sorted(p.name for p in tmp_path.rglob("*"))
    assert not list(tmp_path.rglob("*")), "dry run wrote something"
    text = capsys.readouterr().out
    assert "Nothing was written." in text, text
    # registered != rendered: a dry run that implied box counts would be worse
    # than no dry run (1389 of 1427 series0 instances appear in no raster).
    assert "REGISTERED COUNTS" in text and "Rendering was NOT checked" in text


def test_dry_run_reports_ids_names_and_registered_counts():
    info = annotate_listing.dry_run_filters(ALIGNED, classes=["Car"])
    assert [c["class_name"] for c in info["classes"]] == ["Car"]
    c = info["classes"][0]
    assert c["class_id"] == 14 and c["instances"] > 0
    assert info["instances_selected"] == c["instances"]


def test_dry_run_keeps_a_zero_instance_palette_class_in_the_report():
    """The Truck case, again: `--classes Truck` is a real empty query and the
    report must SAY it selected a class with no registered instances rather than
    silently showing nothing."""
    info = annotate_listing.list_filterable(ALIGNED)
    empty = [c["class_name"] for c in info["classes"] if c["instances"] == 0][0]
    got = annotate_listing.dry_run_filters(ALIGNED, classes=[empty])
    assert [c["class_name"] for c in got["classes"]] == [empty]
    assert got["classes"][0]["instances"] == 0
    assert got["instances_selected"] == 0


def test_dry_run_agrees_with_the_run_it_previews(tmp_path):
    """The one defect this feature cannot have. Both go through `_keep`."""
    got = annotate_listing.dry_run_filters(ALIGNED, exclude_actors=["Cube*"])
    rec = annotate.run_annotate(ALIGNED, tmp_path, exclude_actors=["Cube*"],
                                write_image=False)
    rows = [a for p in _frame_jsons(tmp_path)
            for a in json.loads(p.read_text())["annotations"]]
    assert rows, "excluded everything — cannot tell agreement from a no-op"
    assert {r["actor_name"] for r in rows} <= set(got["actors"])
    assert (rec["filters"]["exclude_actors_resolved"]
            == got["filters"]["exclude_actors_resolved"])


def test_the_token_rules_hold_on_the_other_palette_too():
    """One capture is not evidence: SeriesMultiComponent carries the TWENTY-class
    palette (Truck=9, Car=10), the CARLA fixture a 29-class one (Truck=15,
    Car=14). A rule that works on one and not the other is the recurring defect
    shape here, and ids are per-capture (never carry them across)."""
    for cap, size in ((ALIGNED, 29), (SERIES, 20)):
        pal = annotate_filters.capture_class_list(annotate_targets._find_segmentation_dir(cap))
        assert len(pal) == size
        f = annotate_filters._validate_filters(pal, {}, classes=["1-7"],
                                               exclude_classes=[], exclude_actors=[])
        ids = {c["class_id"] for c in pal if 1 <= int(c["class_id"]) <= 7}
        assert f.classes >= {str(i) for i in ids} and len(ids) >= 1
        # ...and the name axis is genuinely different between the two
        got = annotate_listing.dry_run_filters(cap, classes=["Car"])
        assert [c["class_id"] for c in got["classes"]] == [
            next(c["class_id"] for c in pal if c["class_name"] == "Car")]


def test_a_range_token_is_read_as_ids_even_when_a_class_is_NAMED_that():
    """Ranges are ID-ONLY: there is no name range, so a class literally named
    "1-7" is NOT what `--classes 1-7` selects. The direct pin against the
    incidental id|name union this replaced."""
    pal = _palette((1, "A"), (2, "B"), (9, "1-7"))
    f = annotate_filters._validate_filters(pal, {}, classes=["1-7"], exclude_classes=[],
                                           exclude_actors=[])
    assert f.classes == {"1", "A", "2", "B"}
    assert "9" not in f.classes and "1-7" not in f.classes


def test_a_numeric_or_range_looking_actor_name_is_just_a_name():
    """`--actors` has no id form at all — an annotation row carries actor_name
    and no actor id — so every token here is a NAME, literally."""
    actors = {1: {"actor_name": "1-7"}, 2: {"actor_name": "42"}}
    f = annotate_filters._validate_filters([], actors, classes=[], exclude_classes=[],
                                           exclude_actors=[], actors_filter=["1-7", "42"])
    assert f.actors == {"1-7", "42"}


# ── fix round (fresh-context review, 2026-08-20) ────────────────────────────
# Three of these defects passed the full 549-test suite. The shape they share:
# a second computation standing beside the real one, checked instead of it.

def test_the_resolved_class_set_carries_both_the_id_and_the_name():
    """F1. `_keep` tests the stringified class_id OR the class_name, and the two
    are NOT interchangeable: on the raster path class_id is decoded from the
    raster while class_name comes from instance_map and is "" for an unmapped
    instance. So the set must carry both halves — and until this test, deleting
    EITHER `resolved.add` line left the whole suite green, because every positive
    assertion looked at the record (a parallel computation) and every assertion
    on the set itself was negative."""
    pal = _palette((10, "Car"), (11, "Tree"))
    for tok in ("10", "Car"):
        f = annotate_filters._validate_filters(pal, {}, classes=[tok], exclude_classes=[],
                                               exclude_actors=[])
        assert "10" in f.classes, f"id half missing for token {tok!r}"
        assert "Car" in f.classes, f"name half missing for token {tok!r}"
        assert f.classes == {"10", "Car"}
    # ...and the same on the exclude axis, which has its own assignment
    f = annotate_filters._validate_filters(pal, {}, classes=[], exclude_classes=["Car"],
                                           exclude_actors=[])
    assert f.exclude_classes == {"10", "Car"}


def test_both_halves_of_the_resolved_set_actually_filter_rows():
    """The set is not decoration: a row matched by ONLY its id, and a row matched
    by ONLY its name, must each be kept."""
    pal = _palette((10, "Car"))
    f = annotate_filters._validate_filters(pal, {}, classes=["Car"], exclude_classes=[],
                                           exclude_actors=[])
    k = _kept(classes=f.classes)
    assert k(_row(cid=10, cname="")), "id-only row dropped (unmapped instance)"
    assert k(_row(cid=None, cname="Car")), "name-only row dropped"


def test_the_published_record_is_a_mirror_of_the_set_not_a_second_computation():
    """F1b/F2. `*_resolved` must be `sorted(<the set _keep receives>)`, taken FROM
    that set. A record computed alongside cannot witness the set — that is
    exactly how F1 hid."""
    pal = _palette((1, "A"), (2, "B"), (9, "Z"))
    f = annotate_filters._validate_filters(pal, {}, classes=["1-2"],
                                           exclude_classes=["Z"], exclude_actors=[],
                                           actors_filter=[])
    assert f.record["classes_resolved"] == sorted(f.classes)
    assert f.record["exclude_classes_resolved"] == sorted(f.exclude_classes)
    assert f.record["actors_resolved"] == sorted(f.actors)
    assert f.record["exclude_actors_resolved"] == sorted(f.exclude_actors)


def test_the_raw_token_keys_kept_their_original_meaning():
    """F2. `filters.classes` meant "the tokens the caller passed" before patterns
    existed and means it still: `--classes 14` writes `["14"]`, NOT `["Car"]`.
    An additive feature must not change an existing key's meaning, and the first
    cut of this one did — silently, on every capture with a class_list."""
    pal = _palette((14, "Car"))
    f = annotate_filters._validate_filters(pal, {}, classes=["14"], exclude_classes=[],
                                           exclude_actors=[])
    assert f.record["classes"] == ["14"]
    assert f.record["classes_resolved"] == ["14", "Car"]
    assert "classes_requested" not in f.record, "the duplicate key survived"


def test_the_raw_token_keys_mean_the_same_thing_when_validation_is_skipped():
    """The inconsistency F2 also fixed: with no class_list the code kept raw
    tokens, so one field meant two different things depending on the capture.
    Both keys are now defined on both paths — and `*_resolved` still mirrors what
    `_keep` gets, which here IS the raw tokens. No special case, no null."""
    f = annotate_filters._validate_filters([], {}, classes=["Car", "9"],
                                           exclude_classes=[], exclude_actors=[])
    assert f.record["classes"] == ["Car", "9"]
    assert f.record["classes_resolved"] == sorted(f.classes) == ["9", "Car"]


def test_every_bad_token_is_reported_not_just_the_first(tmp_path):
    """F3. `--classes Tre Nope` reported only `Tre`, so three typos cost three
    run/fix cycles. Literals, globs and ranges share ONE report."""
    seg = annotate_targets._find_segmentation_dir(ALIGNED)
    pal = annotate_filters.capture_class_list(seg)
    with pytest.raises(ValueError) as e:
        annotate_filters._validate_filters(pal, {}, classes=["Tre", "Nope*", "300-400"],
                                           exclude_classes=[], exclude_actors=[])
    msg = str(e.value)
    for tok in ("Tre", "Nope*", "300-400"):
        assert repr(tok) in msg, f"{tok!r} missing from: {msg}"
    assert "3 tokens matched nothing" in msg, msg


def test_both_flags_report_misses_in_the_same_shape():
    """F3's second half: the two flags printed two different formats for the same
    failure (one a repr, one a single token wrapped in a list)."""
    actors = {i: {"actor_name": n} for i, n in enumerate(("Plane", "Cube"))}
    with pytest.raises(ValueError) as e:
        annotate_filters._validate_filters([], actors, classes=[], exclude_classes=[],
                                           exclude_actors=["Plane", "Zeppelin", "Blimp*"])
    msg = str(e.value)
    assert "--exclude-actors: 2 tokens matched nothing in this capture:" in msg, msg
    assert "'Zeppelin'" in msg and "'Blimp*'" in msg, msg
    assert "'Plane'" not in msg, f"a VALID token was reported as a miss: {msg}"


def test_an_empty_class_name_in_the_palette_is_rejected():
    """F4. `_ID_RE` is ^\\d+$ and does not match "", so the numeric guard let an
    empty name through — into the resolved set, where `_keep`'s
    `(class_name or "")` makes EVERY row with a missing class_name match. A
    filter that silently WIDENS."""
    for bad in ("", "   ", None):
        pal = [{"class_id": 1, "class_name": "Tree"},
               {"class_id": 2, "class_name": bad}]
        with pytest.raises(ValueError, match="empty class_name"):
            annotate_filters._validate_filters(pal, {}, classes=["Tree"],
                                               exclude_classes=[], exclude_actors=[])


def test_a_row_without_a_class_id_does_not_match_the_class_named_None():
    """F5. Both known palettes carry a class literally NAMED "None" at id 0, so
    `--classes 0` resolves to {"0", "None"} — and `str(None)` is "None". An
    id-less row would have been kept by the collision."""
    pal = _palette((0, "None"), (1, "Tree"))
    f = annotate_filters._validate_filters(pal, {}, classes=["0"], exclude_classes=[],
                                           exclude_actors=[])
    assert f.classes == {"0", "None"}
    assert not _kept(classes=f.classes)(_row(cid=None, cname="Tree"))
    assert _kept(classes=f.classes)(_row(cid=0, cname="None"))


def test_a_numeric_class_name_does_not_break_a_run_that_uses_no_class_filter():
    """F9. The numeric-name guard is scoped to captures that actually use a class
    token: with none, `_keep` short-circuits before consulting the class sets, so
    there is no ambiguity to resolve and failing the run would be a blast radius
    nobody asked for. Removing the scope left the suite green."""
    pal = _palette((1, "Tree"), (2, "10"))
    f = annotate_filters._validate_filters(pal, {}, classes=[], exclude_classes=[],
                                           exclude_actors=[])
    assert f.classes == set() and f.record["classes"] == []
    # ...and an ACTOR filter on the same capture is unaffected
    annotate_filters._validate_filters(pal, {1: {"actor_name": "Real"}}, classes=[],
                                       exclude_classes=[], exclude_actors=["Real"])


def test_dry_run_prints_every_selected_actor_uncapped(capsys):
    """F7. An elided list told a user already running --dry-run to "see
    --dry-run". Showing the full expansion is what this report is FOR.

    Driven past `_LISTING_CAP` on purpose: the first version of this guard used a
    4-actor selection on the CARLA fixture, so re-capping the list changed
    nothing and the sabotage stayed green — a guard that cannot fail on its
    target. The largest fixture has exactly 30 actors, which is the cap itself,
    so the count comes from the producer's own dict with a longer roster
    substituted rather than from a hand-written one that could drift from it.
    """
    from rsforge.fusion import cli_annotate
    info = annotate_listing.dry_run_filters(SERIES, actors=["Cylinder*"])
    assert info["filters"]["actors"] == ["Cylinder*"]
    names = [f"Actor_{i:03d}" for i in range(annotate_filters._LISTING_CAP + 10)]
    info["actors"] = names
    info["notes"] = ["--actors Cylinder_00* -> 56 actors: Cylinder_0000, "
                     "Cylinder_0001 … and 26 more (see --dry-run)"]
    cli_annotate._print_dry_run(info)
    text = capsys.readouterr().out
    body = text.split("Actors selected:")[1]
    assert "more (see" not in body, body
    for n in (names[0], names[annotate_filters._LISTING_CAP], names[-1]):
        assert n in body, f"{n} elided from the dry-run report"
    # ...and the expansion NOTE must not send a --dry-run user to --dry-run
    note = text.split("\n")[1]
    assert "(see --dry-run)" not in note, note
    assert "listed in full below" in note, note


def test_dry_run_end_to_end_prints_the_real_expansion(tmp_path, capsys):
    """The same path through the CLI, on a real capture."""
    from rsforge.fusion import cli_annotate
    import sys as _sys
    old = _sys.argv
    _sys.argv = ["fuse-annotate", str(ALIGNED), "-o", str(tmp_path / "x"),
                 "--dry-run", "--actors", "Cube*"]
    try:
        cli_annotate.main()
    finally:
        _sys.argv = old
    body = capsys.readouterr().out.split("Actors selected:")[1]
    for name in ("CubeA", "CubeA2", "CubeA3", "CubeA4"):
        assert name in body, body


# ── the drawn label (round C, owner-designed 2026-08-21) ────────────────────
# The default is a PLAIN FIELD LIST — `actor_name` then `class_name` — applied
# literally, by the same code path an explicit `--label` takes. It replaced a
# conditional rule that qualified the actor name to `actor/component` only for
# actors owning more than one registered component; that rule, its
# `_multi_component_actors` derivation, its per-job frozenset and its seg-lane
# cross-check are all DELETED, because with a literal default nothing consulted
# them any more and scaffolding nobody reads is worse than no scaffolding.
#
# THESE GUARDS EXIST BECAUSE THE GOLDENS CANNOT DO IT. Overlay PNG bytes are not
# fingerprinted (`_fingerprint` = index + summaries + annotations + file tree),
# so every one of these behaviours would ship unverified if it were tested
# through a rendered image. `overlay_label` is pure so that it can be tested at
# all.

def _lrow(actor="Vehicle_run1", comp="ForkLift", cid=7, cname="ForkLift", iid=3):
    return {"actor_name": actor, "component_name": comp, "class_id": cid,
            "class_name": cname, "instance_id": iid}


def test_the_default_label_is_literally_actor_name_slash_class_name():
    """No conditional behaviour survives: ONE actor-name/class-name string, on a
    single-component actor and on a multi-component one alike.

    Both cases are asserted because the deleted rule differed between exactly
    these two — it drew the bare actor name for the first and `actor/component`
    for the second. A guard that checked only one of them would stay green with
    the old conditional half-restored."""
    solo = _lrow(actor="SM_TreeWind", comp="StaticMeshComponent0",
                 cid=11, cname="Tree", iid=12)
    part = _lrow()                       # Vehicle_run1, one of three components
    assert annotate_overlay.overlay_label(solo) == "SM_TreeWind/Tree"
    assert annotate_overlay.overlay_label(part) == "Vehicle_run1/ForkLift"
    # ...and the default is EXACTLY what the explicit spelling of it produces —
    # same code path, no default-only branch left to diverge.
    for row in (solo, part):
        assert annotate_overlay.overlay_label(row) == annotate_overlay.overlay_label(
            row, ("actor_name", "class_name"))
    assert annotate_overlay._DEFAULT_LABEL_FIELDS == ("actor_name", "class_name")


def test_no_two_components_of_one_actor_share_a_class_name():
    """WHY THE LITERAL DEFAULT IS SAFE — and it is a CAPTURE property, not a
    structural one, which is exactly why it is guarded rather than assumed.

    `actor_name/class_name` tells an actor's sibling components apart only while
    no two of them carry the same class. Measured on capture A (2026-08-21): of
    618 multi-component actors, ZERO have a class collision. Nothing in the
    capture format PROMISES that — an actor with two `Block_Wood` components is
    perfectly legal — and if one arrives the overlay silently draws duplicate
    labels again, the bug the whole label effort exists to fix. So a capture
    that breaks it reddens here.

    Run on SeriesMultiComponent: 12 of its 30 actors are multi-component, so the
    check has something to bite on (on the CARLA fixture every actor is
    single-component and this would be vacuous)."""
    seg = annotate_targets._find_segmentation_dir(SERIES)
    by_actor: dict = {}
    for e in read_instance_map(seg).instances.values():
        by_actor.setdefault(e["actor_id"], []).append(e.get("class_name"))
    multi = {a: cs for a, cs in by_actor.items() if len(cs) > 1}
    assert multi, "fixture has no multi-component actor — the guard is vacuous"
    for actor_id, classes in multi.items():
        assert len(set(classes)) == len(classes), (
            f"actor {actor_id} has two components sharing a class {classes} — "
            "the default label draws them identically")


def test_an_explicit_label_is_literal_on_every_row():
    """`--label actor_name,component_name` draws the component on EVERY row,
    single-mesh actors included — you asked for those fields."""
    got = annotate_overlay.overlay_label(_lrow(), fields=("actor_name", "component_name"))
    assert got == "Vehicle_run1/ForkLift", got
    solo = annotate_overlay.overlay_label(
        _lrow(actor="SM_TreeWind", comp="StaticMeshComponent0"),
        fields=("actor_name", "component_name"))
    assert solo == "SM_TreeWind/StaticMeshComponent0", solo


def test_label_field_order_follows_the_order_the_user_typed():
    r = _lrow()
    assert annotate_overlay.overlay_label(r, ("class_name", "instance_id")) == "ForkLift/3"
    assert annotate_overlay.overlay_label(r, ("instance_id", "class_name")) == "3/ForkLift"


def test_an_unknown_label_field_raises_and_names_it():
    with pytest.raises(ValueError, match="actor"):
        annotate_overlay._validate_label_fields(["actorname"])
    with pytest.raises(ValueError) as e:
        annotate_overlay._validate_label_fields(["actor_name", "colour"])
    msg = str(e.value)
    assert "colour" in msg and "component_name" in msg, msg
    # ...and the valid ones are accepted, comma-split like the filter flags
    assert annotate_overlay._validate_label_fields(["actor_name,class_id"]) \
        == ("actor_name", "class_id")


def test_an_empty_label_field_is_skipped_not_drawn_as_None():
    r = _lrow(comp=None, cname="")
    got = annotate_overlay.overlay_label(r, ("actor_name", "component_name", "class_name"))
    assert got == "Vehicle_run1", got
    assert "None" not in got
    # the DEFAULT list skips an empty field too — it is the same code path
    assert annotate_overlay.overlay_label(r) == "Vehicle_run1"


def test_a_label_whose_every_field_is_empty_falls_back_to_the_instance_id():
    r = _lrow(actor=None, comp=None, cname="", cid=None, iid=42)
    assert annotate_overlay.overlay_label(r, ("actor_name", "component_name")) == "inst_42"
    # ...and the DEFAULT path keeps the same fallback it always had
    assert annotate_overlay.overlay_label(r) == "inst_42"


def test_component_name_is_published_and_populated_on_both_paths(tmp_path):
    """`component_name` stays on the row and stays selectable via `--label`,
    even though the default no longer draws it: it is published DATA, and the
    label default is a drawing choice that must not silently amputate a field.

    `_ROW_KEYS` membership is pinned by
    test_every_row_carries_exactly_the_canonical_key_set, but a builder that
    hardwired `None` would pass that. So assert it is POPULATED, on both
    box_source paths."""
    assert "component_name" in annotate_rows._ROW_KEYS
    assert "component_name" in annotate_overlay._LABEL_FIELDS
    for box_source in ("raster", "metadata"):
        rows, _ = _annotate_rows(tmp_path / box_source, box_source)
        flat = [a for v in rows.values() for a in ([v] if isinstance(v, dict) else v)]
        assert flat, f"no rows for {box_source}"
        named = [a for a in flat if a.get("component_name")]
        assert named, f"component_name null on every {box_source} row"


def test_a_raster_id_missing_from_instance_map_has_a_null_component_name(tmp_path):
    """A raster id instance_map does not carry still gets a row (actor
    ``(unknown)``), and its ``component_name`` is null, never ``""``: the class
    id came from the raster, the component name can only come from the map
    (_ROW_KEYS' rule: what a path cannot know is null)."""
    capture = tmp_path / "capture"
    shutil.copytree(ALIGNED, capture)
    imap_path = next(capture.rglob("instance_map.json"))
    imap = json.loads(imap_path.read_text())
    # instance 6 (SphereHot) is drawn in all 3 frames of the default target
    gone = next(i for i in imap["instances"] if i["instance_id"] == 6)
    imap["instances"].remove(gone)
    imap_path.write_text(json.dumps(imap))
    annotate.run_annotate(capture, tmp_path / "out", box_source="raster",
                          write_image=False, quiet=True)
    rows = [a for p in _frame_jsons(tmp_path / "out")
            for a in json.loads(p.read_text())["annotations"]
            if a["instance_id"] == gone["instance_id"]]
    assert rows, f"instance {gone['instance_id']} drew no raster row at all"
    for a in rows:
        assert a["actor_name"] == annotate_filters.UNKNOWN_ACTOR
        assert "component_name" in a and a["component_name"] is None


def _queued_overlay_jobs(capture, **kw):
    """Run an annotation and capture the overlay jobs instead of rendering them."""
    import tempfile
    jobs = []
    real = annotate_overlay.run_parallel
    # The stub must honour run_parallel's contract, not just its arity: since
    # 2026-08-25 _OverlayQueue.flush reads one {"written", "failed"} dict PER JOB back
    # to attribute a decode failure, so a stub returning a scalar would fail for
    # a reason that has nothing to do with what these tests pin.
    annotate_overlay.run_parallel = lambda fn, items, **k: (
        jobs.extend(items),
        [{"written": len(i["outputs"]), "failed": None} for i in items])[1]
    try:
        with tempfile.TemporaryDirectory() as td:
            annotate.run_annotate(capture, td, limit=1, quiet=True, **kw)
    finally:
        annotate_overlay.run_parallel = real
    return jobs


def test_the_overlay_job_carries_the_label_fields_and_nothing_else():
    """THE SEAM: `_render_overlay` runs in another process, so the field list has
    to travel on the job.

    The second assertion is the DELETION guard. With the literal default nothing
    consults a sibling set, so the per-job frozenset that used to ride here must
    be gone — not merely unused. A key still being packed would be dead payload
    pickled once per work item, and no behavioural test would ever notice."""
    jobs = _queued_overlay_jobs(SERIES,
                                target_sensors=["SemanticSegmentationSensor"],
                                label=["class_name", "instance_id"])
    assert jobs, "no overlay jobs queued"
    j = jobs[0]
    assert j["label_fields"] == ("class_name", "instance_id"), j["label_fields"]
    assert "multi_component_actors" not in j, \
        f"the deleted sibling set is still on the job: {sorted(j)}"
    assert not hasattr(annotate, "_multi_component_actors"), \
        "_multi_component_actors was left behind"


def test_the_default_label_distinguishes_siblings_end_to_end():
    """The reported bug, on a real capture and through the real code path: two
    components of ONE actor drew the identical string, and now do not — because
    they carry different classes (the property the guard above pins)."""
    jobs = _queued_overlay_jobs(SERIES,
                                target_sensors=["SemanticSegmentationSensor"])
    rows = jobs[0]["rows"]
    labels = [annotate_overlay.overlay_label(r, jobs[0]["label_fields"]) for r in rows]
    seg = annotate_targets._find_segmentation_dir(SERIES)
    comps = {}
    for e in read_instance_map(seg).instances.values():
        comps[e.get("actor_name")] = len(
            (e.get("actor") or {}).get("instance_ids") or [])
    drawn_multi = [(r, l) for r, l in zip(rows, labels)
                   if comps.get(r["actor_name"], 1) > 1]
    assert drawn_multi, \
        "no multi-component actor in frame — the sibling check is vacuous"
    for name in {r["actor_name"] for r, _ in drawn_multi}:
        sibs = [l for r, l in drawn_multi if r["actor_name"] == name]
        assert len(sibs) == len(set(sibs)), sibs
    # every label carries the class, single-component actors included — no
    # conditional survives on the real path either
    singles = [(r, l) for r, l in zip(rows, labels)
               if comps.get(r["actor_name"], 1) <= 1]
    assert singles, "no single-component actor in frame — the check is vacuous"
    for r, l in singles:
        assert l == f"{r['actor_name']}/{r['class_name']}", (r["actor_name"], l)
    assert len(set(labels)) == len(labels), f"duplicate labels remain: {labels}"
    # SCOPE: per-frame uniqueness holds on THIS fixture because no two distinct
    # actors here share both a name and a class; it is a fixture property, not a
    # promise the label makes.


# ── round-B fix round (fresh-context review, 2026-08-20) ────────────────────

def test_dry_run_validates_the_label_fields_too():
    """A preview that exits 0 on a usage error the real run rejects is worse
    than no preview — catching it before the run is paid for is the point."""
    with pytest.raises(ValueError, match="colour"):
        annotate_listing.dry_run_filters(ALIGNED, label=["colour"])
    # ...and a valid list is accepted and reported back
    info = annotate_listing.dry_run_filters(ALIGNED, label=["class_name,instance_id"])
    assert info["label"] == ["class_name", "instance_id"]


def test_a_bare_label_flag_is_a_usage_error_not_a_silent_default(tmp_path):
    """`nargs="*"` made a bare `--label` mean "use the default"; it reads
    "draw nothing"."""
    from rsforge.fusion import cli_annotate
    import sys as _sys
    old = _sys.argv
    # `-o tmp_path` even though this must never reach a run: while SABOTAGED
    # back to nargs="*" this test DID reach one, and with no -o the CLI's
    # default is <session_dir>/analysis_output/ — it wrote 8 files INTO THE
    # FIXTURE CAPTURE. A test whose failure mode mutates a committed fixture is
    # a hazard regardless of whether it passes today.
    _sys.argv = ["fuse-annotate", str(ALIGNED), "-o", str(tmp_path), "--label"]
    try:
        with pytest.raises(SystemExit) as e:
            cli_annotate.main()
        assert e.value.code == 2, e.value.code      # argparse usage error
    finally:
        _sys.argv = old


def test_the_index_records_what_produced_the_overlays(tmp_path):
    """An exported overlay set could not say which label fields drew it, nor
    whether the mask tint was on. Both are recorded; both are the same shape."""
    rec = annotate.run_annotate(ALIGNED, tmp_path, limit=1, quiet=True,
                                label=["class_name", "instance_id"],
                                mask_tint=True)
    assert rec["label"] == ["class_name", "instance_id"]
    assert rec["mask_tint"] is True
    import json as _json
    on_disk = _json.loads((tmp_path / "_index.json").read_text())
    assert on_disk["label"] == ["class_name", "instance_id"]
    assert on_disk["mask_tint"] is True
    # the default records an EMPTY list, not a fabricated field list
    plain = annotate.run_annotate(ALIGNED, tmp_path / "b", limit=1, quiet=True)
    assert plain["label"] == [] and plain["mask_tint"] is False


# ── --instances and --components (owner-designed 2026-08-21) ────────────────
#
# Two more allow-list axes on the SAME row, reusing the two token machineries
# that already exist rather than inventing a third: `--instances` takes the
# CLASS side (ids + inclusive ranges, no globs — an id is not a name) and
# `--components` takes the ACTOR side (names + globs, no ids). Between them and
# `--actors`/`--classes` every column of a row that names something is now
# filterable, and `--instances` is the only one that addresses ONE object.
#
# Run against SeriesMultiComponent throughout: its 24 rendered rows include two
# actors with two components each, two components of ONE actor with different
# classes, and seven distinct component names — a fixture that can actually
# express the differences these guards assert. The CARLA fixture cannot (every
# actor single-component, one component name).

def _series_rows(**kw) -> list:
    """The rows one annotated frame of SERIES keeps under `kw`."""
    jobs = _queued_overlay_jobs(SERIES,
                                target_sensors=["SemanticSegmentationSensor"],
                                **kw)
    assert jobs, "no overlay jobs queued"
    return jobs[0]["rows"]


def _ids(rows) -> set:
    return {int(r["instance_id"]) for r in rows}


def test_the_series_fixture_can_express_these_filters():
    """Guard the guards. Every assertion below discriminates only because this
    frame holds several component names, a multi-component actor whose parts
    differ in class, and ids spread across the map's gaps. Pin those, or a
    trimmed fixture turns the whole section vacuous without a single failure."""
    rows = _series_rows()
    assert _ids(rows) >= {5, 10, 11, 540, 541, 542, 543, 1424, 1426, 1427}
    assert len({r["component_name"] for r in rows}) >= 4
    pair = [r for r in rows if r["actor_name"] == "Cylinder_0045"]
    assert len(pair) == 2 and len({r["class_name"] for r in pair}) == 2


def test_instances_selects_by_id():
    """The point of the flag: ONE object, not its actor and not its class."""
    rows = _series_rows(instances=["540", "1424"])
    assert _ids(rows) == {540, 1424}
    # ...and the sibling sharing 540's actor is NOT swept in, which is what
    # separates --instances from --actors
    assert 541 not in _ids(rows)


def test_an_instance_range_is_inclusive_and_tolerates_gaps():
    """Same strict/lenient asymmetry as the class side: a range is a QUERY, so
    ids 6-9 (absent from this map entirely) are skipped, not an error."""
    assert _ids(_series_rows(instances=["540-542"])) == {540, 541, 542}
    assert _ids(_series_rows(instances=["5-11"])) == {5, 10, 11}
    # a comma-joined token behaves as several, like every other list flag
    assert _ids(_series_rows(instances=["540,1424"])) == {540, 1424}


def test_an_unknown_instance_id_raises_and_names_it():
    with pytest.raises(ValueError) as e:
        _series_rows(instances=["999999"])
    msg = str(e.value)
    assert "999999" in msg and "instance id" in msg, msg


def test_an_instance_range_matching_nothing_raises():
    """A range no capture matches is a typo wearing a wildcard — the owner's
    rule for the class side, applied here for the same reason."""
    with pytest.raises(ValueError, match="6-9"):
        _series_rows(instances=["6-9"])


def test_an_instances_token_that_is_not_an_id_is_a_USAGE_error():
    """NO globs and no names: `--instances Blocks` and `--instances 1*` are
    both usage errors, not silent empty selections.

    And it is framed as a usage error, not as a capture question. The shared
    `_miss_report` wrapper opens "matched nothing in this capture", which would
    send the reader looking for an instance NAMED `Blocks`; no capture could
    answer that, because the flag does not take names. This project keeps the
    two failure kinds apart, so the message must too."""
    for tok in ("Blocks", "1*"):
        with pytest.raises(ValueError) as e:
            _series_rows(instances=[tok])
        msg = str(e.value)
        assert "are not instance ids" in msg and tok in msg, (tok, msg)
        assert "matched nothing in this capture" not in msg, msg
    # every bad token in one message, not just the first — same as the others
    with pytest.raises(ValueError) as e:
        _series_rows(instances=["Blocks", "1*"])
    msg = str(e.value)
    assert "2 token(s)" in msg and "Blocks" in msg and "1*" in msg, msg


# ── the no-instance_map branch (ABSENT != WRONG) ────────────────────────────
#
# A capture with no `instance_map.json` cannot be validated against, so both new
# dimensions skip-and-report rather than rejecting every token — the same rule
# the class and actor dimensions already follow. Reachable: the raster path
# degrades to UNKNOWN_ACTOR labels with REAL instance ids decoded from the
# raster, so `--instances` still means something there.
#
# These exist because the branch had NO test while both its siblings did, and
# the full suite passed with its body replaced.

def _unvalidated(**kw):
    """Resolve filters against a capture with no palette and no instance map."""
    return annotate_filters._validate_filters([], {}, classes=[], exclude_classes=[],
                                              exclude_actors=[], instances_map={}, **kw)


def test_instance_tokens_are_cast_to_INT_when_there_is_no_map():
    """THE REGRESSION THIS GUARDS. `instance_id` is an int on every row and in
    the map; a string token can never equal one, so passing the raw tokens
    through would make `--instances 5` keep ZERO rows at exit 0 — the
    silent-empty-dataset defect the validation exists to kill, wearing the
    costume of the branch that skips validation."""
    f = _unvalidated(instances_filter=["5", "12"])
    assert f.instances == {5, 12}, f.instances
    assert all(isinstance(i, int) for i in f.instances), f.instances
    # and the published mirror is the set, so it is ints on disk too
    assert f.record["instances_resolved"] == [5, 12]
    assert f.record["instances"] == ["5", "12"]        # raw tokens, as typed
    # ...and it actually keeps a row, which a string set could not
    axes = dict(exclude_actors=set(), exclude_classes=set(), classes=set(),
                actors=set(), min_pixels=0)
    assert annotate_filters._keep({"instance_id": 5, "actor_name": "X"},
                                  instances=f.instances, **axes) is True


def test_the_skipped_instance_validation_is_reported_not_silent():
    f = _unvalidated(instances_filter=["5"])
    assert f.notes, "a skipped dimension must SAY so"
    assert "instance_map.json" in f.notes[0], f.notes


def test_an_unexpandable_instance_range_says_it_will_match_nothing():
    """There is no universe to expand a range against, so `1-7` selects nothing
    — which must be announced, not discovered from an empty output directory."""
    f = _unvalidated(instances_filter=["1-7", "5"])
    note = f.notes[0]
    assert "1-7" in note and "cannot be expanded" in note, note
    assert "match nothing" in note, note
    assert f.instances == {5}, f.instances       # the plain id still works


def test_components_with_no_map_says_it_matches_NOTHING_even_for_a_literal():
    """Stronger than the range case, and the reason it gets its own sentence:
    without the map every row's `component_name` is null (it can ONLY come from
    the map), so a LITERAL `--components Blocks` selects nothing either. A note
    that warned only about patterns would let the literal read as working."""
    f = _unvalidated(components=["Blocks"])
    note = f.notes[0]
    assert "--components" in note and "NOTHING" in note, note
    assert "component_name is null" in note, note
    # the tokens still pass through unchanged, like the actor dimension
    assert f.components == {"Blocks"}
    # ...and the guarantee the note states is real: a null-component row cannot
    # match, which is what makes the warning true rather than merely cautious
    axes = dict(exclude_actors=set(), exclude_classes=set(), classes=set(),
                actors=set(), min_pixels=0)
    assert annotate_filters._keep({"instance_id": 5, "component_name": None},
                                  components=f.components, **axes) is False


def test_a_non_id_instance_token_still_raises_with_no_map_to_check():
    """A usage error does not depend on the capture: the shape rule holds
    whether or not there is a map, and both paths raise the SAME message."""
    with pytest.raises(ValueError) as e:
        _unvalidated(instances_filter=["Blocks"])
    msg = str(e.value)
    assert "are not instance ids" in msg and "Blocks" in msg, msg
    assert "matched nothing in this capture" not in msg, msg


def test_components_selects_by_name():
    rows = _series_rows(components=["Blocks"])
    assert {r["component_name"] for r in rows} == {"Blocks"}
    assert _ids(rows) == {540, 542}
    # a component name is a ROLE and repeats across actors — that is the axis
    assert len({r["actor_name"] for r in rows}) == 2


def test_a_component_glob_selects_the_matching_names_and_nothing_else():
    rows = _series_rows(components=["S*"])
    names = {r["component_name"] for r in rows}
    assert names and all(n.startswith("S") for n in names), names
    assert "Blocks" not in names and "Cylinder" not in names


def test_an_unknown_component_name_raises_and_names_it():
    with pytest.raises(ValueError) as e:
        _series_rows(components=["NoSuchComponent"])
    msg = str(e.value)
    assert "NoSuchComponent" in msg and "component" in msg, msg
    with pytest.raises(ValueError, match="Nope"):
        _series_rows(components=["Nope*"])


def test_a_null_component_name_row_is_not_selected_by_components():
    """A raster id `instance_map` does not carry has `component_name: null` —
    the class id came from the raster, the component name can only come from the
    map. It has no name to match, so an allow-list cannot select it; the
    tempting spelling that SKIPS the check for a null row would quietly keep
    every unmapped instance under every --components query."""
    unmapped = {"instance_id": 77, "actor_name": annotate_filters.UNKNOWN_ACTOR,
                "component_name": None, "class_id": 1, "class_name": ""}
    axes = dict(exclude_actors=set(), exclude_classes=set(), classes=set(),
                actors=set(), min_pixels=0)
    assert annotate_filters._keep(unmapped, components={"Blocks"}, **axes) is False
    # ...and it is kept when no component filter is asked for, so the assertion
    # above is about the FILTER and not about the row being dropped anyway
    assert annotate_filters._keep(unmapped, **axes) is True


def test_the_new_flags_AND_with_classes_and_actors():
    """Independent axes, AND across flags — no new logic, the existing chain."""
    # actor + component: one part of two specific objects
    assert _ids(_series_rows(actors=["Cylinder_0045", "Cylinder_0046"],
                             components=["Blocks"])) == {540, 542}
    # ...and adding a class those Blocks components do not carry empties it
    assert _series_rows(actors=["Cylinder_0045"], components=["Blocks"],
                        classes=["Cylinder_30B"]) == []
    # instance + component: the intersection, not the union
    assert _ids(_series_rows(instances=["540", "541"],
                             components=["Cylinder"])) == {541}
    # instance + class
    assert _ids(_series_rows(instances=["540-543"],
                             classes=["Block_Wood"])) == {540, 542}


def test_an_exclusion_still_beats_the_new_allow_lists():
    """An excluded row stays dropped however the new allow-lists are set.

    WHAT THIS DOES NOT PIN, stated because the first draft's docstring claimed
    it: the ORDER of the checks inside `_keep`. Every branch there either
    returns False or falls through — nothing returns True early — so moving the
    two new checks to the very top, ahead of every exclude, changes no result
    and leaves this green (measured: 132/132 passed with both moved). Ordering
    is a property of `_keep`'s STRUCTURE, not an observable of its output, and a
    test cannot pin it. What IS observable, and is what this asserts, is that
    naming a row in an allow-list cannot rescue it from an exclusion."""
    assert _series_rows(instances=["540"],
                        exclude_actors=["Cylinder_0045"]) == []
    assert _series_rows(components=["Blocks"],
                        exclude_classes=["Block_Wood"]) == []


def test_the_expansion_of_a_new_flags_pattern_is_printed(tmp_path, capsys):
    """Over-selection cannot be silent on these two either."""
    annotate.run_annotate(SERIES, tmp_path,
                          target_sensors=["SemanticSegmentationSensor"],
                          instances=["540-543"], write_image=False, limit=1)
    out = capsys.readouterr().out
    assert "--instances 540-543 -> 4 instances" in out, out
    annotate.run_annotate(SERIES, tmp_path / "b",
                          target_sensors=["SemanticSegmentationSensor"],
                          components=["S*"], write_image=False, limit=1)
    out = capsys.readouterr().out
    assert "--components S* ->" in out and "components:" in out, out


def test_the_raw_tokens_and_the_resolved_sets_are_both_recorded(tmp_path):
    """Same contract as the existing four: the raw token says what was ASKED,
    the `*_resolved` sibling is the published MIRROR of what `_keep` tested —
    taken from that very set, never re-derived beside it."""
    rec = annotate.run_annotate(SERIES, tmp_path,
                                target_sensors=["SemanticSegmentationSensor"],
                                instances=["540-543"], components=["Blocks"],
                                write_image=False, limit=1)
    f = rec["filters"]
    assert f["instances"] == ["540-543"]
    assert f["instances_resolved"] == [540, 541, 542, 543]
    assert f["components"] == ["Blocks"]
    assert f["components_resolved"] == ["Blocks"]
    on_disk = json.loads((tmp_path / "_index.json").read_text())
    assert on_disk["filters"]["instances_resolved"] == [540, 541, 542, 543]
    summary = json.loads(next(tmp_path.rglob("_summary.json")).read_text())
    assert summary["filters"]["components_resolved"] == ["Blocks"]


def test_dry_run_validates_and_reports_both_new_flags():
    """A preview that exits 0 on what the run rejects is worse than no preview."""
    info = annotate_listing.dry_run_filters(SERIES, instances=["540-543"],
                                            components=["Blocks"])
    assert info["filters"]["instances"] == ["540-543"]
    assert info["filters"]["components_resolved"] == ["Blocks"]
    # REGISTERED counts: the map holds 540..543, two of them Blocks
    assert info["instances_selected"] == 2
    assert info["actors_with_selected_instances"] == 2
    for bad in (dict(instances=["999999"]), dict(instances=["Blocks"]),
                dict(components=["NoSuchComponent"])):
        with pytest.raises(ValueError):
            annotate_listing.dry_run_filters(SERIES, **bad)


def test_dry_run_prints_both_new_flags(tmp_path, capsys):
    """Through the CLI, because the report is CLI-side and a filter absent from
    it is a filter the reader cannot see was applied."""
    from rsforge.fusion import cli_annotate
    import sys as _sys
    old = _sys.argv
    _sys.argv = ["fuse-annotate", str(SERIES), "-o", str(tmp_path), "--dry-run",
                 "--instances", "540-543", "--components", "Blocks"]
    try:
        cli_annotate.main()
    finally:
        _sys.argv = old
    out = capsys.readouterr().out
    assert "--instances" in out and "540-543" in out, out
    assert "--components" in out and "Blocks" in out, out
    assert not list(tmp_path.rglob("*")), "a --dry-run wrote files"


# ── pairing: tie-breaking and scale (added 2026-08-21 with the bisect rewrite) ──
#
# `_pair_by_timestamp` was O(N_tgt * N_seg) -- a full scan of every seg frame for
# every target frame -- and cost a measured 13.5 projected minutes on a
# 100k-frame capture, all of it before the first progress line. The bisect
# rewrite is only safe if it breaks ties the way `min()` did: FIRST key
# achieving the minimum, over a dict built in ascending frame order, i.e. the
# LOWEST FRAME NUMBER among those tied on |delta|.
#
# These tests exist because the CHARACTERIZATION GOLDEN CANNOT SEE THIS.
# Verified 2026-08-21 by sabotage: flipping the tie-break to prefer the highest
# frame left every byte of a full 447-frame annotate run identical (the capture
# has no tied timestamps), while the randomized oracle below caught it on 1,886
# cases. A green golden is not evidence on this axis.

def _pair_reference(seg_ts, tgt_ts, tol):
    """The pre-bisect implementation, kept verbatim as the oracle."""
    pairs, skipped = [], []
    for tf in sorted(tgt_ts):
        tt = tgt_ts[tf]
        sf = min(seg_ts, key=lambda s: abs(seg_ts[s] - tt))
        dt = abs(seg_ts[sf] - tt)
        if dt > tol:
            skipped.append({"target_frame": tf,
                            "reason": f"nearest seg dt {dt} ns > tolerance {tol} ns"})
            continue
        pairs.append((tf, sf, dt))
    return pairs, skipped


def test_pair_by_timestamp_tie_on_equal_timestamps_takes_lowest_frame():
    """Two seg frames carrying the SAME timestamp: the lower frame number wins."""
    seg = {7: 1000, 3: 1000, 11: 5000}
    tgt = {1: 1000}
    pairs, _ = annotate_streams._pair_by_timestamp(seg, tgt, tol=0)
    assert pairs == [(1, 3, 0)]


def test_pair_by_timestamp_tie_equidistant_either_side_takes_lowest_frame():
    """Equidistant seg frames either side of the target: lower frame wins."""
    seg = {9: 900, 4: 1100}
    tgt = {1: 1000}
    pairs, _ = annotate_streams._pair_by_timestamp(seg, tgt, tol=1000)
    assert pairs == [(1, 4, 100)]


def test_pair_by_timestamp_matches_reference_on_tie_dense_inputs():
    """Randomized equivalence against the pre-bisect implementation.

    The timestamp domain is deliberately tiny so exact ties and equidistant
    ties are common -- the capture produces neither, which is why no golden
    and no fixture-based test covers this.
    """
    import random
    rnd = random.Random(20260821)
    for _ in range(2000):
        dom = rnd.choice([3, 5, 40])
        seg = {f: rnd.randrange(dom) * 10
               for f in sorted(rnd.sample(range(100), rnd.randint(1, 12)))}
        tgt = {f: rnd.randrange(dom) * 10 + rnd.choice([0, 5, -5])
               for f in sorted(rnd.sample(range(100), rnd.randint(1, 12)))}
        tol = rnd.choice([0, 5, 100])
        assert annotate_streams._pair_by_timestamp(seg, tgt, tol) == _pair_reference(seg, tgt, tol)


def test_pair_by_timestamp_is_not_quadratic():
    """Guards the fix itself: 8x the frames must not cost ~64x the time.

    A scan-based implementation is ~64x here; the bisect one is ~8-10x. The
    threshold is deliberately loose (25x) so this fails on a REGRESSION TO
    QUADRATIC, not on ordinary timing noise.
    """
    import time

    def timed(n):
        seg = {i: i * 1000 for i in range(n)}
        tgt = {i: i * 1000 for i in range(n)}
        t0 = time.perf_counter()
        annotate_streams._pair_by_timestamp(seg, tgt, 0)
        return time.perf_counter() - t0

    timed(200)                                   # warm
    small, large = timed(500), timed(4000)       # 8x the frames
    assert large < small * 25, (
        f"pairing scaled {large / small:.1f}x for 8x the frames -- "
        "that is the O(N*M) scan returning")


# ── discovery: the capture's own output must not be walked (2026-08-21) ─────
#
# fuse-annotate's default -o is <capture>/analysis_output/fusion/annotate, so
# the tree it scans for sensors CONTAINS everything it and every lane before it
# wrote. Discovery already refuses to descend into a sensor dir, but nothing
# pruned analysis_output unless the caller passed `exclude` -- and fusion never
# did, while run_all_analysis always had. Measured on the 447-frame series0
# capture: analysis_output is 37,674 of 42,615 tree entries (88%), and the three
# walks a default run made cost 4.567s unpruned vs 0.623s pruned. On a
# 100k-frame capture a bare `find` over that directory did not finish in five
# minutes.

def test_capture_sensors_does_not_walk_analysis_output(tmp_path, monkeypatch):
    """A sensor planted under analysis_output/ must NOT be discovered, and the
    walk must never enter that directory."""
    from rsforge.common import sensor_discovery

    cap = tmp_path / "SensorSystem"
    real = cap / "BP_Actor" / "SceneCaptureSensor"
    real.mkdir(parents=True)
    (real / "sensor_config.json").write_text(
        json.dumps({"sensor_type": "ESensorType::RGBCamera"}))
    (real / "rgb").mkdir()

    # a previous run's output, containing something that LOOKS like a sensor
    stale = cap / "analysis_output" / "fusion" / "annotate" / "BP_Actor" / "SceneCaptureSensor"
    stale.mkdir(parents=True)
    (stale / "sensor_config.json").write_text(
        json.dumps({"sensor_type": "ESensorType::RGBCamera"}))
    (stale / "rgb").mkdir()

    walked = []
    real_walk = sensor_discovery.os.walk

    def spy(top, *a, **k):
        for row in real_walk(top, *a, **k):
            walked.append(str(row[0]))
            yield row

    monkeypatch.setattr(sensor_discovery.os, "walk", spy)

    found = annotate_targets._capture_sensors(cap)
    assert [i.path for i in found] == [real], \
        "discovery must find the capture's sensor and not the one under analysis_output"
    assert not any("analysis_output" in w for w in walked), \
        "the walk entered analysis_output — the exclude is not being applied"


def test_run_annotate_walks_the_capture_exactly_once(tmp_path, monkeypatch):
    """Three consumers need the sensor list; each used to walk for itself.

    Runs on a REAL fixture and with ``quiet=False`` deliberately. An earlier
    version of this test used an empty tmp_path and quiet=True and was BLIND:
    the run died at _find_segmentation_dir before the second and third walks,
    and the third (the default-path candidates notice) only executes when
    ``not quiet and not all_targets and not target_sensors``. Re-deriving the
    walk in run_annotate passed that version and fails this one.
    """
    calls = []
    real = annotate_targets.discover_sensors

    def counting(path, **kw):
        calls.append(str(path))
        return real(path, **kw)

    monkeypatch.setattr(annotate_targets, "discover_sensors", counting)
    annotate.run_annotate(ALIGNED, tmp_path / "out", write_image=False, quiet=False)
    assert calls, "discovery never ran — this guard would pass vacuously"
    assert len(calls) == 1, (
        f"run_annotate walked the capture {len(calls)} times; "
        "the discovery result must be threaded to all three consumers, "
        "not re-derived by each")


# ── overlay queue: bounded, and the boundary changes no byte (2026-08-21) ───
#
# The queue held every frame's job for the whole run and drained only at the
# end: measured 88.41 KB/frame, ~6.0 GB on the owner's 68,038-frame capture --
# and run_parallel then pickled all of them for the pool, the same payload
# again. It is now flushed every _OVERLAY_CHUNK frames.

def test_overlay_queue_never_exceeds_the_chunk_bound(tmp_path, monkeypatch):
    """The queue length is the memory bound; pin it directly."""
    seen_max = []
    real_flush_target = annotate_overlay.run_parallel

    def spy(func, items, **kw):
        seen_max.append(len(items))
        return real_flush_target(func, items, **kw)

    monkeypatch.setattr(annotate_overlay, "run_parallel", spy)
    # The bound must be one the FIXTURE CAN EXCEED, or the guard is blind: every
    # committed capture has 3-6 frames, so an earlier version of this test used
    # a bound of 5, and an unbounded queue (3 jobs in one batch) sailed through
    # it. Verified 2026-08-21 by sabotage — it passed, then failed at 2.
    monkeypatch.setattr(annotate_overlay, "_OVERLAY_CHUNK", 2)
    annotate.run_annotate(ALIGNED, tmp_path / "out", quiet=True)
    assert seen_max, "no overlay batch was rendered — this guard would be vacuous"
    assert sum(seen_max) > 2, (
        f"the fixture produced only {sum(seen_max)} overlay job(s) against a "
        "bound of 2 — it cannot express the unbounded case, so this guard "
        "proves nothing")
    assert max(seen_max) <= 2, (
        f"a batch of {max(seen_max)} jobs reached the pool with the bound at 2 "
        "— the overlay queue is unbounded again")


def test_overlay_chunk_size_changes_no_output_byte(tmp_path, monkeypatch):
    """Which chunk a frame lands in must not alter a single output byte."""
    import hashlib

    def run(where, chunk):
        monkeypatch.setattr(annotate_overlay, "_OVERLAY_CHUNK", chunk)
        annotate.run_annotate(ALIGNED, where, quiet=True)
        return {str(f.relative_to(where)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(where.rglob("*")) if f.is_file()}

    big = run(tmp_path / "big", 10_000)     # one flush, the old behaviour
    small = run(tmp_path / "small", 3)      # many flushes
    assert big, "no output produced — this guard would be vacuous"
    assert big == small, "chunking changed the output"


# ── raster decode runs in a process pool (2026-08-21) ──────────────────────
#
# Decode + box extraction is 44% of the per-source-frame cost (2.14 ms decode +
# 7.82 ms extraction of 22.5 ms) and the annotation pass ran single-threaded at
# 1.09x CPU-to-wall. It is the only part of the loop that needs nothing but the
# file path, so it parallelises with no shared state -- in particular without
# `tracking`, which is ~1 GB on the owner's capture.
#
# EVERY COMMITTED FIXTURE IS BELOW _DECODE_MIN_FRAMES, so the ordinary suite
# only ever runs the serial path. These tests lower the threshold on purpose;
# without them the parallel branch would ship untested.

# SCOPE, so a reader does not over-trust these: the two serial-vs-parallel
# tests below compare the pool path against the loop path, and BOTH call
# raster_boxes_worker. A bug INSIDE that worker moves both arms equally and is
# invisible here -- verified 2026-08-21 by sabotage (dropping a box from the
# worker's return passed all three of these). What catches that is
# tests/characterization/test_fusion_annotate.py, whose pins are committed
# expected output and therefore an independent computation; the same sabotage
# reddens 4 of them. These tests guard the PARALLELISATION (ordering, and that
# the pool changes nothing), not the decode itself.
def test_parallel_decode_matches_serial_byte_for_byte(tmp_path, monkeypatch):
    import hashlib

    def run(where, min_frames, workers):
        monkeypatch.setattr(annotate_streams, "_DECODE_MIN_FRAMES", min_frames)
        annotate.run_annotate(ALIGNED, where, write_image=False, quiet=True,
                              workers=workers)
        return {str(f.relative_to(where)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(where.rglob("*")) if f.is_file()}

    serial = run(tmp_path / "serial", 10_000, None)   # above frame count -> serial
    par = run(tmp_path / "par", 1, 4)                 # below -> process pool
    assert serial, "no output produced — this guard would be vacuous"
    assert serial == par, "the parallel decode path changed the output"


def test_decoded_rasters_yields_in_ascending_frame_order(monkeypatch):
    """Order is the contract: the caller emits as it consumes."""
    seg = annotate_targets._find_segmentation_dir(ALIGNED)
    frames = discover_frames(seg, "raw_instance", ("png",))
    assert len(frames) > 1, "fixture has too few frames to detect a reordering"
    monkeypatch.setattr(annotate_streams, "_DECODE_MIN_FRAMES", 1)
    got = [sf for sf, _b in annotate_streams._decoded_rasters(seg, frames, 4, True)]
    assert got == sorted(frames)


def test_decoded_rasters_serial_and_parallel_agree(monkeypatch):
    seg = annotate_targets._find_segmentation_dir(ALIGNED)
    frames = discover_frames(seg, "raw_instance", ("png",))
    monkeypatch.setattr(annotate_streams, "_DECODE_MIN_FRAMES", 10_000)
    serial = [(sf, b) for sf, b in annotate_streams._decoded_rasters(seg, frames, None, True)]
    monkeypatch.setattr(annotate_streams, "_DECODE_MIN_FRAMES", 1)
    par = [(sf, b) for sf, b in annotate_streams._decoded_rasters(seg, frames, 4, True)]
    assert serial and any(b for _sf, b in serial), \
        "the fixture decoded no boxes — this guard would be vacuous"
    assert serial == par


# ── frame manifests (Lane Doctrine §5.3) ───────────────────────────────────
#
# Owner-relayed from the results viewer 2026-08-24: without a capture time
# per overlay frame the overlays cannot sit on the viewer's shared timeline,
# and nothing tied an overlay PNG to its `annotations/*.json` as one frame's
# pair. Every analysis lane already writes `_frame_manifest.json` per stream
# dir; fuse-annotate now does too, for BOTH kinds of stream it produces.

def _stream_dirs(base: Path) -> list:
    """One sensor output dir's stream dirs: ``annotations/<stream>/`` + overlays."""
    ann = [d for d in sorted((base / "annotations").iterdir()) if d.is_dir()]
    overlays = [d for d in sorted(base.iterdir())
                if d.is_dir() and d.name != "annotations"]
    return ann + overlays


def test_frame_manifest_written_per_stream(tmp_path):
    """EVERY stream dir a run writes carries one — counted, not sampled."""
    annotate.run_annotate(ALIGNED, tmp_path, all_targets=True, quiet=True)
    dirs = [d for s in sorted(tmp_path.rglob("_summary.json"))
            for d in _stream_dirs(s.parent)]
    assert dirs, "no stream dirs at all — this guard would be vacuous"
    assert any(d.parent.name == "annotations" for d in dirs), "no annotations dir"
    assert any(d.name.endswith("_2d") for d in dirs), \
        "no overlay dir was written — the overlay half of this guard is blind"
    without = [d.relative_to(tmp_path).as_posix() for d in dirs
               if not (d / "_frame_manifest.json").is_file()]
    assert not without, \
        f"{len(without)} of {len(dirs)} stream dir(s) unmanifested: {without}"


def test_frame_manifest_rows_match_the_frames_and_the_capture(tmp_path):
    """Rows are pinned against the CAPTURE, not against the writer.

    The timestamp and pose are re-read here from the target sensor's OWN
    ``metadata/NNNNNN.json`` in the fixture — an independent computation, so a
    manifest built from the wrong frame's state reddens (a manifest checked
    against the code that wrote it stays green forever).
    """
    annotate.run_annotate(ALIGNED, tmp_path, all_targets=True, quiet=True)
    seen = {".json": 0, ".png": 0}
    for summary in sorted(tmp_path.rglob("_summary.json")):
        target_dir = Path(json.loads(summary.read_text())["target_dir"])
        for d in _stream_dirs(summary.parent):
            ext = ".json" if d.parent.name == "annotations" else ".png"
            man = json.loads((d / "_frame_manifest.json").read_text())
            files = sorted(f for f in d.glob(f"*{ext}")
                           if not f.name.startswith("_"))
            assert files, f"{d} holds no frames — nothing to cross-check"
            assert man["schema_version"] == 3, d
            assert man["sensor_type"] == f"annotate_{d.name}", d
            assert man["frame_count"] == len(files), d
            rows = man["frames"]
            assert {r["frame_number"] for r in rows} == {int(f.stem) for f in files}, d
            for r in rows:
                n = r["frame_number"]
                assert r["files"] == [f"{n:06d}{ext}"], (d, r)
                meta = json.loads(
                    (target_dir / "metadata" / f"{n:06d}.json").read_text())
                # independent of the shim: the old-form fixture's own fields,
                # by the old writer's rule (end-stamped, truncated step)
                start = meta["timestamp_ns"] - int(meta["delta_time"] * 1e9)
                assert (r["capture_start_ns"], r["capture_end_ns"]) == \
                    (start, start), (d, n)
                assert r["pose"] == meta["extrinsics"], (d, n)
            seen[ext] += 1
    assert seen[".json"] and seen[".png"], f"one stream kind never checked: {seen}"


def test_overlay_manifest_omits_a_frame_whose_overlay_source_is_missing(tmp_path):
    """The discriminating case for the DERIVED overlay frame set.

    The overlay rows are `counts` minus `missing` — the frames whose overlay
    SOURCE image was absent, which the annotations stream still carries. On the
    committed fixture `overlay_missing` is 0 for every stream, so a run that
    dropped the subtraction entirely stayed green: this test manufactures the
    one frame that separates the two streams. Thermal is the target that can
    express it — its data stream (`raw`) and overlay stream (`raw_colorized`)
    are different directories, so deleting one overlay source removes the
    overlay WITHOUT removing the annotation.
    """
    capture = tmp_path / "capture"
    shutil.copytree(ALIGNED, capture)
    thermal = capture / "SensorSystem" / "BP_TestSensor" / "ThermalSensor"
    gone = 2
    src = thermal / "raw_colorized" / f"{gone:06d}.png"
    assert src.is_file(), f"fixture moved: no overlay source at {src}"
    src.unlink()

    out = tmp_path / "out"
    rec = annotate.run_annotate(capture, out, target_sensors=["ThermalSensor"],
                                quiet=True)
    assert rec["targets"][0]["overlay_missing"] == 1, \
        "the deleted source was not counted missing — the setup did not bite"

    base = out / "BP_TestSensor" / "ThermalSensor"
    ann = json.loads((base / "annotations" / "raw"
                      / "_frame_manifest.json").read_text())
    ovl_dir = base / "raw_colorized_2d"
    ovl = json.loads((ovl_dir / "_frame_manifest.json").read_text())
    ann_frames = {r["frame_number"] for r in ann["frames"]}
    ovl_frames = {r["frame_number"] for r in ovl["frames"]}

    assert gone in ann_frames, "the annotation for the frame still exists"
    assert ovl_frames, "no overlay rows at all — this guard would be vacuous"
    assert ovl_frames == ann_frames - {gone}, (ann_frames, ovl_frames)
    assert ovl["frame_count"] == len(ovl_frames)
    # No row may name a PNG that was never rendered.
    for r in ovl["frames"]:
        for name in r["files"]:
            assert (ovl_dir / name).is_file(), f"{name} is named but absent"


def test_frame_manifest_written_for_every_draw_variant(tmp_path):
    """--draw fans one source image out to three overlay dirs; ALL are streams."""
    modes = ("2d", "3d", "2d3d")
    annotate.run_annotate(ALIGNED, tmp_path, all_targets=True, quiet=True,
                          draw=modes)
    for summary in sorted(tmp_path.rglob("_summary.json")):
        base = summary.parent
        overlays = [d for d in _stream_dirs(base) if d.parent.name != "annotations"]
        assert {d.name.rsplit("_", 1)[-1] for d in overlays} == set(modes), \
            f"{base.name}: expected one dir per --draw mode, got {overlays}"
        without = [d.name for d in overlays
                   if not (d / "_frame_manifest.json").is_file()]
        assert not without, f"{base.name}: --draw variant(s) unmanifested: {without}"
        frame_sets = {}
        for d in overlays:
            man = json.loads((d / "_frame_manifest.json").read_text())
            assert man["sensor_type"] == f"annotate_{d.name}", d
            frame_sets[d.name] = {r["frame_number"] for r in man["frames"]}
        assert all(frame_sets.values()), f"{base.name}: an empty variant"
        assert len(set(map(frozenset, frame_sets.values()))) == 1, frame_sets


def test_frame_manifest_absent_when_stream_absent(tmp_path):
    """--no-image writes no overlay dir, so it must write no overlay manifest —
    a manifest is only ever written into a dir that EXISTS."""
    annotate.run_annotate(ALIGNED, tmp_path, all_targets=True, quiet=True,
                          write_image=False)
    assert not list(tmp_path.rglob("*.png")), "--no-image wrote an overlay"
    mans = sorted(tmp_path.rglob("_frame_manifest.json"))
    assert mans, "the annotations manifest must still be written"
    stray = [m.relative_to(tmp_path).as_posix() for m in mans
             if m.parent.parent.name != "annotations"]
    assert not stray, f"manifest(s) outside annotations/ with no images: {stray}"
