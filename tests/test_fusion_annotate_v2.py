"""v2 guards for fuse-annotate: routing, the metadata path, schema provenance.

Runs on the SimpleSceneOBB fixture (frames {1,150,300}): seg + planar rgb
(aligned) + the cube's rgb_NegX face (a genuine misaligned target with a
published camera model) + session-level TrackedActors.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsforge.fusion import annotate, annotate_listing

OBB = Path(__file__).parent / "fixtures" / "captures" / "SimpleSceneOBB"
CUBE = "BP_TestSensor/SceneCaptureCubeSensor"


def _ann(out: Path, sensor: str, stream: str, frame: int) -> dict:
    p = out / "BP_TestSensor" / sensor / "annotations" / stream / f"{frame:06d}.json"
    assert p.is_file(), p
    return json.loads(p.read_text())


def _row(rec: dict, actor: str) -> dict:
    return next(a for a in rec["annotations"] if a["actor_name"] == actor)


# ── the metadata path on a misaligned target (the v1-refused case) ──────────

def test_metadata_path_on_cube_face(tmp_path):
    idx = annotate.run_annotate(OBB, tmp_path, target_sensors=[CUBE],
                                target_stream="rgb_NegX", write_image=False)
    (t,) = idx["targets"]
    assert (t["status"], t["box_source"], t["alignment"]) == \
        ("ok", "metadata", "misaligned")
    rec = _ann(tmp_path, "SceneCaptureCubeSensor", "rgb_NegX", 150)
    assert rec["tracked_frame"] == 150            # capture_end_ns join lands on-tick
    assert rec["image_size"] == [512, 512]        # face_intrinsics, not seg's
    assert rec["camera"]["intrinsics"] == {"fx": 256.0, "fy": 256.0,
                                           "cx": 256.0, "cy": 256.0}
    row = _row(rec, "CubeA")
    assert row["bbox_2d_source"] == "metadata" and row["box_3d_source"] == "metadata"
    assert row["pixels"] is None and row["occluded"] is None
    # per-frame scale + full orientation, end to end (frame 150: scale 0.6049)
    assert abs(row["box_3d"]["extent"][0] - 30.245) < 0.05
    assert abs(row["box_3d"]["rotation_pyr"][0] + 31.611) < 0.01   # pitch survives


def test_metadata_path_capture_end_is_the_join_key(tmp_path, captures):
    """INVERTED by RS ADR-0034. This test used to assert that the record's
    sensor stamp could NEVER equal the TrackedActors stamp (sensor end vs
    TrackedActors start) and joined on a float world time instead.
    Now every sensor and TrackedActors carry the frame's render instant as
    ``capture_end_ns`` in integer ns, so the record's ``capture_end_ns`` must
    EQUAL the joined TrackedActors frame's — exactly. The expected value is
    read RAW from the capture's own TrackedActors file (the old writer's
    ``timestamp_ns``, or the new form's ``capture_end_ns``), never through
    Forge's reader. The old time keys must be gone from the record."""
    obb = captures / "SimpleSceneOBB"
    annotate.run_annotate(obb, tmp_path, target_sensors=[CUBE],
                          target_stream="rgb_NegX", write_image=False)
    rec = _ann(tmp_path, "SceneCaptureCubeSensor", "rgb_NegX", 150)
    ta = json.loads((obb / "SensorSystem" / "TrackedActors" / "000150.json")
                    .read_text())
    expected = ta["capture_end_ns"] if "capture_end_ns" in ta \
        else ta["timestamp_ns"]
    assert expected == 3641666856               # the fixture's own number
    assert rec["tracked_frame"] == 150
    assert rec["capture_end_ns"] == expected
    assert rec["capture_start_ns"] == rec["capture_end_ns"]   # an instant camera
    assert not {"world_time", "timestamp_ns"} & set(rec)


# ── the aligned path keeps the raster ceiling and gains box_3d ───────────────

def test_auto_aligned_keeps_raster_and_fills_box3d(tmp_path):
    idx = annotate.run_annotate(OBB, tmp_path, write_image=False)  # default: rgb cam
    (t,) = idx["targets"]
    assert (t["box_source"], t["alignment"]) == ("raster", "identical")
    rec = _ann(tmp_path, "SceneCaptureSensor", "rgb", 300)
    row = _row(rec, "CubeA")
    assert row["bbox_2d_source"] == "raster"      # modal box: the accuracy ceiling
    assert row["box_3d_source"] == "metadata"
    assert abs(row["box_3d"]["extent"][0] - 25.17) < 0.05   # frame 300: scale 0.5034
    assert row["pixels"] is not None              # raster rows keep pixel stats


# ── routing failures are loud ────────────────────────────────────────────────

def test_box_source_raster_fails_loud_on_misaligned(tmp_path):
    idx = annotate.run_annotate(OBB, tmp_path, target_sensors=[CUBE],
                                target_stream="rgb_NegX", box_source="raster",
                                write_image=False)
    (t,) = idx["targets"]
    assert t["status"] == "error" and "raster" in t["reason"]


def test_min_pixels_rejected_on_metadata_path(tmp_path):
    """spec §8/§9: --min-pixels counts MASK pixels, which a metadata row does
    not have. A silent no-op filter would give a different label set per sensor
    with no signal — error, and point at --min-bbox-area."""
    with pytest.raises(ValueError, match="min-bbox-area"):
        annotate.run_annotate(OBB, tmp_path, target_sensors=[CUBE],
                              target_stream="rgb_NegX", min_pixels=5,
                              write_image=False)


def test_bad_box_source_raises(tmp_path):
    with pytest.raises(ValueError, match="box_source"):
        annotate.run_annotate(OBB, tmp_path, box_source="bogus", write_image=False)


# ── layout: annotations keyed by data stream; summaries keyed by stream ─────

def test_all_targets_expands_cube_and_keys_by_stream(tmp_path):
    idx = annotate.run_annotate(OBB, tmp_path, all_targets=True, write_image=False)
    by = {(t["target"], t.get("target_stream")): t["status"] for t in idx["targets"]}
    assert by[("BP_TestSensor/SceneCaptureSensor", "rgb")] == "ok"
    assert by[(CUBE, "rgb_NegX")] == "ok"
    # all six faces carry fixture frames since the cross/strip plan (Task 2)
    face_statuses = {s: st for (tgt, s), st in by.items() if tgt == CUBE}
    assert set(face_statuses) == {"rgb_PosX", "rgb_NegX", "rgb_PosY",
                                  "rgb_NegY", "rgb_PosZ", "rgb_NegZ"}
    assert set(face_statuses.values()) == {"ok"}
    assert (tmp_path / "BP_TestSensor" / "SceneCaptureSensor" / "annotations"
            / "rgb" / "000150.json").is_file()
    s = json.loads((tmp_path / "BP_TestSensor" / "SceneCaptureCubeSensor"
                    / "_summary.json").read_text())
    assert sorted(s["streams"]) == ["rgb_NegX", "rgb_NegY", "rgb_NegZ",
                                    "rgb_PosX", "rgb_PosY", "rgb_PosZ"]
    st = s["streams"]["rgb_NegX"]
    assert st["box_source"] == "metadata"
    assert "rows_culled_offscreen" in st and "rows_culled_behind" in st


def test_min_bbox_area_filters_both_paths(tmp_path):
    annotate.run_annotate(OBB, tmp_path, target_sensors=[CUBE],
                          target_stream="rgb_NegX", min_bbox_area=10**8,
                          write_image=False)
    rec = _ann(tmp_path, "SceneCaptureCubeSensor", "rgb_NegX", 150)
    assert rec["annotations"] == []               # an impossible floor drops all


# ── CLI wiring + target listing ──────────────────────────────────────────────

def test_cli_box_source_and_min_bbox_area(tmp_path, monkeypatch):
    from rsforge.fusion import cli_annotate
    seen = {}
    monkeypatch.setattr(cli_annotate, "run_annotate",
                        lambda *a, **k: seen.update(k) or
                        {"source_sensor": "s", "selection": "default-rgb",
                         "targets": [], "totals": {"targets_ok": 0,
                                                   "targets_error": 0,
                                                   "targets_skipped": 0,
                                                   "annotations": 0,
                                                   "frames_dropped": 0}})
    monkeypatch.setattr("sys.argv",
                        ["fuse-annotate", str(OBB), "-o", str(tmp_path),
                         "--box-source", "metadata", "--min-bbox-area", "25"])
    cli_annotate.main()
    assert seen["box_source"] == "metadata" and seen["min_bbox_area"] == 25


def test_list_targets_reports_cube_faces():
    rows = annotate_listing.list_targets(OBB)
    by = {(r["target"], r.get("data_stream")): r for r in rows}
    face = by[("BP_TestSensor/SceneCaptureCubeSensor", "rgb_NegX")]
    assert face["kind"] == "scenecapturecube"
    assert face["status"] == "misaligned (metadata path)"
    assert by[("BP_TestSensor/SceneCaptureSensor", "rgb")]["status"] \
        == "aligned (sampled)"


def test_overlay_renders_wireframe_on_metadata_path(tmp_path):
    """The overlay stays a RENDERER over the JSON (v1 data-first principle):
    corners_2d drives a wireframe; rows without corners_2d draw box-only.

    Asks for `3d` explicitly — the wireframe is what this test is about, and
    since 2026-08-21 the default draws 2D boxes only."""
    annotate.run_annotate(OBB, tmp_path, target_sensors=[CUBE],
                          target_stream="rgb_NegX", draw=("3d",), limit=1)
    png = (tmp_path / "BP_TestSensor" / "SceneCaptureCubeSensor"
           / "rgb_NegX_3d" / "000001.png")
    assert png.is_file(), "overlay PNG missing at the suffixed face path"
    import cv2
    img = cv2.imread(str(png))
    assert img is not None and img.shape[:2] == (512, 512)


def test_every_draw_mode_writes_its_own_suffixed_folder(tmp_path):
    """EVERY rendering names itself — `<overlay_stream>_<mode>`, taking the
    capture's own suffix convention for "same grid, different rendering"
    (raw -> raw_colorized).

    Until 2026-08-21 `both` kept the BARE mirrored folder while `2d`/`3d` were
    suffixed: two of three renderings said what they were and the third was
    indistinguishable by name from a folder of source frames. The bare folder
    is now never produced, which is the second assertion — the one that would
    stay green if only the naming of the third mode had changed."""
    annotate.run_annotate(OBB, tmp_path, target_sensors=[CUBE],
                          target_stream="rgb_NegX",
                          draw=("2d", "3d", "2d3d"), limit=1)
    base = tmp_path / "BP_TestSensor" / "SceneCaptureCubeSensor"
    got = {p.name for p in base.iterdir() if p.is_dir()}
    assert got == {"annotations", "rgb_NegX_2d", "rgb_NegX_3d", "rgb_NegX_2d3d"}, got
    assert not (base / "rgb_NegX").exists(), "a bare overlay folder was written"
    import cv2
    imgs = [cv2.imread(str(base / f"rgb_NegX_{m}" / "000001.png"))
            for m in ("2d", "3d", "2d3d")]
    assert all(i is not None for i in imgs), "a mode wrote no image"
    a, b, c = imgs
    # three GENUINELY different renderings, not one image written three times
    assert a.shape == b.shape == c.shape
    assert (a != b).any() and (a != c).any() and (b != c).any()


def test_the_default_draw_is_2d_and_writes_exactly_one_folder(tmp_path):
    """The default changed with the layout: a bare run draws 2D boxes only.
    Measured on capture A frame 3 (33 boxes), `2d3d` visibly changes 7.8% of
    the frame on top of what `2d` draws — 9.8% across the left third, where the
    amodal tree wireframes pile up — while the 2D-only image stays legible
    (instrument: pixels differing at all between the two rendered PNGs); `2d3d` remains one flag away and is the only view that shows
    whether the 2D box and the projected 3D box agree."""
    rec = annotate.run_annotate(OBB, tmp_path, target_sensors=[CUBE],
                                target_stream="rgb_NegX", limit=1)
    assert rec["draw"] == ["2d"]
    base = tmp_path / "BP_TestSensor" / "SceneCaptureCubeSensor"
    overlays = {p.name for p in base.iterdir() if p.is_dir()} - {"annotations"}
    assert overlays == {"rgb_NegX_2d"}, overlays
    # 2D only: the same frame drawn with 3d geometry is a different image, so
    # "the default happens to draw everything" cannot pass this
    annotate.run_annotate(OBB, tmp_path / "b", target_sensors=[CUBE],
                          target_stream="rgb_NegX", draw=("2d3d",), limit=1)
    import cv2
    d = cv2.imread(str(base / "rgb_NegX_2d" / "000001.png"))
    both = cv2.imread(str(tmp_path / "b" / "BP_TestSensor"
                          / "SceneCaptureCubeSensor" / "rgb_NegX_2d3d"
                          / "000001.png"))
    assert (d != both).any(), "the default drew the 3D wireframes too"


def test_draw_rejects_unknown(tmp_path):
    with pytest.raises(ValueError, match="unknown draw"):
        annotate.run_annotate(OBB, tmp_path, draw=("wireframe",), write_image=False)


def test_a_repeated_draw_mode_is_rendered_once(tmp_path, capsys):
    """``--draw 2d 2d3d 2d`` means two renderings, in first-seen order: the
    index records them once each and each source frame is drawn twice, not
    three times (the repeat would redraw the same folder's files)."""
    rec = annotate.run_annotate(OBB, tmp_path, target_sensors=[CUBE],
                                target_stream="rgb_NegX", limit=1,
                                draw=("2d", "2d3d", "2d"))
    assert rec["draw"] == ["2d", "2d3d"]
    assert ("Rendered 2 overlay image(s) from 1 source frame(s)."
            in capsys.readouterr().out)


def test_cli_draw_passthrough(tmp_path, monkeypatch):
    from rsforge.fusion import cli_annotate
    seen = {}
    monkeypatch.setattr(cli_annotate, "run_annotate",
                        lambda *a, **k: seen.update(k) or
                        {"source_sensor": "s", "selection": "default-rgb",
                         "targets": [], "totals": {"targets_ok": 0,
                                                   "targets_error": 0,
                                                   "targets_skipped": 0,
                                                   "annotations": 0,
                                                   "frames_dropped": 0}})
    monkeypatch.setattr("sys.argv",
                        ["fuse-annotate", str(OBB), "-o", str(tmp_path),
                         "--draw", "2d", "2d3d"])
    cli_annotate.main()
    assert seen["draw"] == ["2d", "2d3d"]
    # ...and the retired mode is rejected by argparse, not silently accepted
    monkeypatch.setattr("sys.argv",
                        ["fuse-annotate", str(OBB), "-o", str(tmp_path),
                         "--draw", "both"])
    with pytest.raises(SystemExit) as e:
        cli_annotate.main()
    assert e.value.code == 2, e.value.code


# ── combined cube views (cross/strip) — ADR 0003 d.7 ────────────────────────

def _fake_lane_output(tmp_path, layout, frames=(1, 150, 300)):
    """Fabricate the cube lane's output listing. With write_image=False the
    combined image's CONTENT is never read — only the frame listing matters."""
    import cv2
    import numpy as np
    d = tmp_path / "lane" / "frames" / layout
    d.mkdir(parents=True)
    for fr in frames:
        cv2.imwrite(str(d / f"{fr:06d}.png"), np.zeros((3, 4, 3), np.uint8))
    return tmp_path / "lane"


def test_cross_requires_lane_output(tmp_path):
    with pytest.raises(ValueError, match="lane-output"):
        annotate.run_annotate(OBB, tmp_path, target_sensors=[CUBE],
                              target_stream="cross", write_image=False)


def test_cross_rejects_raster_box_source(tmp_path):
    lane = _fake_lane_output(tmp_path, "cross")
    idx = annotate.run_annotate(OBB, tmp_path / "o", target_sensors=[CUBE],
                                target_stream="cross", lane_output=str(lane),
                                box_source="raster", write_image=False)
    (t,) = idx["targets"]
    assert t["status"] == "error" and "raster" in t["reason"]


def test_cross_rows_are_face_rows_translated(tmp_path):
    """THE combined-view pin: cross rows for a face equal that face's own
    target rows translated by the frozen tile origin; box_3d (world) is
    bit-identical. Anchored on the already-golden rgb_NegX path."""
    lane = _fake_lane_output(tmp_path, "cross")
    annotate.run_annotate(OBB, tmp_path / "cross", target_sensors=[CUBE],
                          target_stream="cross", lane_output=str(lane),
                          write_image=False)
    annotate.run_annotate(OBB, tmp_path / "negx", target_sensors=[CUBE],
                          target_stream="rgb_NegX", write_image=False)
    cross = _ann(tmp_path / "cross", "SceneCaptureCubeSensor", "cross", 150)
    negx = _ann(tmp_path / "negx", "SceneCaptureCubeSensor", "rgb_NegX", 150)
    assert cross["camera"] is None
    assert cross["layout"]["name"] == "cross"
    assert cross["layout"]["face_size"] == 512
    assert cross["layout"]["tiles"]["NegX"] == [1536, 512]     # (3s, s)
    assert cross["image_size"] == [2048, 1536]
    assert cross["tracked_frame"] == 150
    mine = [a for a in cross["annotations"] if a["face"] == "NegX"]
    ref = {a["actor_name"]: a for a in negx["annotations"]}
    assert mine and len(mine) == len(ref)
    for a in mine:
        r = ref[a["actor_name"]]
        assert a["bbox_2d"] == [r["bbox_2d"][0] + 1536, r["bbox_2d"][1] + 512,
                                r["bbox_2d"][2] + 1536, r["bbox_2d"][3] + 512]
        assert a["box_3d"] == r["box_3d"]          # world OBB: target-invariant
        assert a["bbox_2d_source"] == "metadata"


def test_strip_smoke(tmp_path):
    lane = _fake_lane_output(tmp_path, "strip")
    annotate.run_annotate(OBB, tmp_path / "o", target_sensors=[CUBE],
                          target_stream="strip", lane_output=str(lane),
                          write_image=False)
    rec = _ann(tmp_path / "o", "SceneCaptureCubeSensor", "strip", 150)
    assert rec["layout"]["name"] == "strip"
    assert rec["image_size"] == [3072, 512]
    assert rec["layout"]["tiles"]["PosX"] == [0, 0]
    assert rec["annotations"], "no rows on any of six faces at frame 150?"


def test_combined_overlay_clips_wireframes_to_tile(tmp_path):
    """Overlay-only polish pin: with tile_clips, a wireframe whose corners
    extend past its face tile is cut AT the tile rect; without it the same row
    draws across the seam (the single-face convention, unchanged). The record's
    corners_2d stays unclipped either way — this guards pixels, not data."""
    import cv2
    import numpy as np

    from rsforge.fusion.annotate_overlay import _render_overlay

    s = 32
    rgb = np.zeros((s, 2 * s, 3), np.uint8)          # two tiles side by side
    row = {"instance_id": 3, "actor_name": "A", "face": "L",
           "bbox_2d": [4, 4, 28, 28],
           "corners_2d": [[-10.0, 16.0], [58.0, 16.0]] * 4}
    _render_overlay(rgb, [row], tmp_path / "clip.png",
                    tile_clips={"L": (0, 0, s, s)})
    _render_overlay(rgb, [row], tmp_path / "free.png")
    clipped = cv2.imread(str(tmp_path / "clip.png"))
    free = cv2.imread(str(tmp_path / "free.png"))
    # probe the line's band right of the seam, clear of imshow's half-pixel
    # white border at the canvas edges (figure background, not geometry)
    right_of_seam = (slice(8, 24), slice(s + 2, 2 * s - 2))
    assert free[right_of_seam].any(), "unclipped wireframe must cross the seam"
    assert not clipped[right_of_seam].any(), "clipped wireframe crossed the seam"


# ── the per-part box must actually be WIRED, not merely available ───────────

def _synthetic_cam():
    import numpy as np  # noqa: F811 — local, this file does not import numpy at module scope
    """A camera looking down +X from the origin — enough to exercise projection
    without needing an RGB target in the fixture."""
    return ({"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 240.0,
             "width": 640, "height": 480}, np.eye(4))


def test_projection_uses_the_COMPONENT_box_not_the_actors():
    """Guards the WIRING, which the obb unit tests cannot.

    Reverting `_project_actor_box` to the actor-level box left the entire suite
    green when it was tried as a sabotage: fusion.obb's per-part math was pinned,
    but nothing asserted annotate CALLS it. This is that assertion — on a
    multi-component actor whose component boxes genuinely differ from the
    actor's, the emitted box_3d must be the component's.
    """
    from rsforge.common.instance_map import read_instance_map
    from rsforge.fusion.annotate_rows import _project_actor_box

    seg = (Path(__file__).parent / "fixtures" / "captures" / "SeriesMultiComponent"
           / "SensorSystem" / "BP_EventSensor" / "SemanticSegmentationSensor")
    m = read_instance_map(seg)
    actor = next(a for a in m.actors.values() if len(a["instance_ids"]) > 1)
    parts = m.instances_of(actor["actor_id"])
    actor_extent = actor["bounding_box_local"]["extent"]

    import numpy as np
    cam, m_cam = _synthetic_cam()
    emitted = []
    for p in parts:
        _proj, box_3d = _project_actor_box(
            p, actor["actor_name"], None, None, cam, m_cam)
        assert box_3d is not None, p["component_name"]
        emitted.append((p["component_name"], box_3d["extent"]))

    # every part differs from the ACTOR's extent, and from its siblings
    for name, ext in emitted:
        assert not np.allclose(ext, actor_extent, atol=1e-6), (
            f"{name} was given the ACTOR's extent — the per-part path is bypassed")
    assert len({tuple(e) for _n, e in emitted}) == len(emitted), emitted


def test_component_relative_pose_prefers_the_stream_over_the_reference():
    """The delta-compressed per-frame pose must win over instance_map's
    reference pose; the reference is only the anchor for a component that has
    not been emitted yet."""
    from rsforge.common.instance_map import read_instance_map
    from rsforge.fusion.actors import load_session_tracking
    from rsforge.fusion.annotate_rows import _component_geometry

    fix = Path(__file__).parent / "fixtures" / "captures" / "SeriesMultiComponent"
    seg = fix / "SensorSystem" / "BP_EventSensor" / "SemanticSegmentationSensor"
    m = read_instance_map(seg)
    tr = load_session_tracking(fix, seg)

    v = next(a for a in m.actors.values() if a["actor_name"] == "Vehicle_run1")
    moving = next(p for p in m.instances_of(v["actor_id"])
                  if p["component_name"] == "SM_Fork")

    _own, ref = _component_geometry(moving, None, None)
    _own, streamed = _component_geometry(moving, tr, 300)
    assert ref == moving["relative_transform"], "no tracking -> reference pose"
    assert streamed is not None
    assert streamed != ref, "the forks ANIMATE — frame 300 must not be the reference"


def test_component_local_box_prefers_the_stream_over_the_registration_snapshot():
    """The reason to read the box from the stream at all.

    instance_map's component box is written ONCE at registration, so an animated
    mesh outgrows it (measured on series0: 375 rows whose raster box escapes its
    projected 3D box, every one a rigged mesh). The streamed copy is per-frame by
    construction.

    The 2026-08-05 capture still writes the same static value into both, so no
    real data exercises this. The stream here therefore carries a box that DOES
    vary — otherwise the path would be present and untested, which is the failure
    this session already hit twice.
    """
    import numpy as np
    from rsforge.fusion.actors import SessionTracking
    from rsforge.fusion.annotate_rows import _component_geometry

    small = {"center": [0, 0, 0], "extent": [1, 1, 1]}
    grown = {"center": [0, 0, 5], "extent": [1, 1, 9]}      # the animated pose
    rel = {"location": [0, 0, 0], "rotation_pyr": [0, 0, 0], "scale": [1, 1, 1]}

    def frame(box, end_ns):
        return {"actors": {"A": {"components": [
            {"instance_id": 7, "relative_transform": rel,
             "bounding_box_local": box}]}}, "capture_end_ns": end_ns}

    tr = SessionTracking({0: frame(small, 0), 5: frame(grown, 5)})
    entry = {"instance_id": 7, "bounding_box_local": small,
             "relative_transform": rel}

    at0, _ = _component_geometry(entry, tr, 0)
    at5, _ = _component_geometry(entry, tr, 5)
    at9, _ = _component_geometry(entry, tr, 9)      # carried forward from 5
    assert at0 == small
    assert at5 == grown, "the per-frame box must win over the registration snapshot"
    assert at9 == grown, "and carry forward like every other streamed record"


def test_component_box_falls_back_when_the_stream_omits_it():
    """Pose and box fall back independently: a pre-2026-08-05 stream carries the
    relative_transform but no bounding_box_local, and must still use the
    streamed POSE with the map's box."""
    from rsforge.fusion.actors import SessionTracking
    from rsforge.fusion.annotate_rows import _component_geometry

    map_box = {"center": [0, 0, 0], "extent": [1, 1, 1]}
    ref = {"location": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1]}
    moved = {"location": [9, 0, 0], "rotation_pyr": [0, 0, 0], "scale": [1, 1, 1]}

    tr = SessionTracking({0: {"capture_end_ns": 0, "actors": {"A": {"components": [
        {"instance_id": 7, "relative_transform": moved}]}}}})   # no box in stream
    entry = {"instance_id": 7, "bounding_box_local": map_box,
             "relative_transform": ref}

    box, rel = _component_geometry(entry, tr, 0)
    assert box == map_box, "no streamed box -> keep the map's"
    assert rel == moved, "...but still use the streamed pose"


def test_a_window_target_joins_on_its_end_not_its_start(tmp_path,
                                                       new_format_captures):
    """RS ADR-0034 gives a WINDOW sensor (DVS: previous render -> this render)
    a capture_start_ns that is the PREVIOUS tick; THE join key is its END
    (plan §1 3b). Joined on start, a DVS target would pair with the previous
    seg raster and the previous TrackedActors pose — the wrong tick the 2026-07-09 box-annotation v2
    review found, again.

    Expressed on the new-form OBB capture by turning the RGB camera into a
    window (start = end - 50 ms): frames 1/150/300 are far apart, so a start
    join finds no seg frame and no TrackedActors frame at all."""
    import shutil
    obb = tmp_path / "SimpleSceneOBB"
    shutil.copytree(new_format_captures / "SimpleSceneOBB", obb)
    meta = obb / "SensorSystem" / "BP_TestSensor" / "SceneCaptureSensor" / "metadata"
    for f in meta.glob("*.json"):
        rec = json.loads(f.read_text())
        rec["capture_start_ns"] = rec["capture_end_ns"] - 50_000_000
        f.write_text(json.dumps(rec))

    out = tmp_path / "out"
    idx = annotate.run_annotate(obb, out, write_image=False)
    (t,) = idx["targets"]
    assert (t["status"], t["alignment"]) == ("ok", "identical"), t
    rec = _ann(out, "SceneCaptureSensor", "rgb", 150)
    assert rec["tracked_frame"] == 150
    assert rec["capture_end_ns"] - rec["capture_start_ns"] == 50_000_000
