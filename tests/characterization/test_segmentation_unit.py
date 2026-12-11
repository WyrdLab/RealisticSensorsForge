"""Unit/regression tests for the segmentation lane (no golden fixture)."""
from pathlib import Path

import pytest

from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
INST = FIX / "SimpleScene/SensorSystem/BP_TestSensor/SemanticSegmentationSensor"


def test_pipeline_no_nameerror_with_zero_sample_frames(tmp_path):
    # seg#5: --sample-frames 0 yields an empty render list; the manifest block
    # must not reference undefined cls_dir/ins_dir names (latent NameError).
    from rsforge.segmentation import cli as seg_cli

    harness.run_lane(seg_cli.main,
                     ["segmentation-analysis", str(INST), "-o", str(tmp_path),
                      "--start-frame", "10", "--end-frame", "12",
                      "--sample-frames", "0", "--light"])
    # If we got here without NameError, the bug is fixed. Sanity: summary written.
    assert (tmp_path / "_summary.json").exists()


def test_timestamp_lookup_preserves_zero():
    # seg#6: a literal 0.0 timestamp must be honored, not treated as missing.
    from rsforge.segmentation.core.data import extract_timestamp

    assert extract_timestamp({"timestamp": 0.0}) == 0.0
    assert extract_timestamp({"timestamp_s": 0.0}) == 0.0
    assert extract_timestamp({"time": 0.0}) == 0.0
    # First present key wins, including 0.0.
    assert extract_timestamp({"timestamp": 0.0, "time": 5.0}) == 0.0
    # Falls through present keys in order.
    assert extract_timestamp({"timestamp_s": 1.5}) == 1.5
    assert extract_timestamp({"time": 2.5}) == 2.5
    # Absent → None.
    assert extract_timestamp({}) is None
    assert extract_timestamp({"other": 9}) is None


# --- collectors retain a NARROWED per-frame record --------------------------
#
# Both collectors hold one entry per frame until the sequence is complete, so
# every field on that entry is multiplied by the frame count. analyze_frame_
# instance emits nine keys per visible instance; merge_frame_results reads two.
# Measured on a synthetic capture: 0.781 KB per (frame x instance) for the full
# rows versus 0.078 for the narrowed ones — 14.9 GB against 1.5 GB for 100k
# frames at 200 visible instances.
#
# compact_frame_result therefore runs before the record is retained. This is a
# BEHAVIOUR-PRESERVING change: the merge must not be able to tell the two
# apart. Pinning it needs a fixture that COULD differ — a class that appears
# part-way through, a class that disappears, an instance that comes and goes,
# a background row, and a frame with no semantic block at all.

def _full_result(frame, classes, instances, timestamp=None, image_size=(64, 48)):
    """A per-frame record shaped exactly like analyze_frame_* output."""
    r = {"frame": frame}
    if timestamp is not None:
        r["timestamp"] = timestamp
    if classes is not None:
        r["semantic"] = {
            "frame": frame, "total_pixels": 3072,
            "classes": [{"class_id": cid, "class_name": f"C{cid}",
                         "pixels": px, "percent": round(px / 30.72, 2)}
                        for cid, px in classes],
        }
    if instances is not None:
        r["instance"] = {
            "frame": frame, "image_size": list(image_size),
            "total_pixels": 3072,
            "instance_count": len([i for i in instances if i[0] > 0]),
            "instances": [{"instance_id": iid, "class_id": iid % 3,
                           "class_name": f"C{iid % 3}",
                           "actor_name": f"BP_Actor_{iid}_C_0",
                           "pixels": px, "percent": round(px / 30.72, 2),
                           "bbox": [iid, iid + 1, iid + 20, iid + 21],
                           "bbox_fill": 0.75}
                          for iid, px in instances],
        }
    return r


def _divergent_fixture():
    return [
        # frame 0: classes 1,2 ; instances 0 (background), 1, 2
        _full_result(0, [(1, 900), (2, 300)], [(0, 1872), (1, 700), (2, 500)],
                     timestamp=0.0),
        # frame 1: class 3 APPEARS mid-sequence; instance 2 vanishes
        _full_result(1, [(1, 800), (2, 250), (3, 100)],
                     [(0, 1922), (1, 750), (3, 400)], timestamp=0.033),
        # frame 2: no semantic block at all (the empty-dict path)
        _full_result(2, None, [(0, 2072), (1, 1000)], timestamp=0.066),
        # frame 3: class 2 DISAPPEARS; instance 2 returns
        _full_result(3, [(1, 700), (3, 200)],
                     [(0, 1872), (1, 600), (2, 600)], timestamp=0.1),
        # frame 4: no instance block at all
        _full_result(4, [(1, 650), (3, 150)], None, timestamp=0.133),
    ]


def test_merge_is_identical_on_compact_and_full_results():
    from rsforge.segmentation.core.analysis import (
        compact_frame_result, merge_frame_results,
    )

    full = _divergent_fixture()
    frames = [r["frame"] for r in full]
    class_names = {1: "C1", 2: "C2", 3: "C3"}
    instance_map = {1: {"class_id": 1}, 2: {"class_id": 2}, 3: {"class_id": 3}}

    from_full = merge_frame_results(full, frames, class_names, instance_map,
                                    True, True)
    compact = [compact_frame_result(r) for r in full]
    from_compact = merge_frame_results(compact, frames, class_names,
                                       instance_map, True, True)

    assert from_compact == from_full

    # Guard the guard: the fixture must actually exercise the cases that could
    # break, or an identity assertion would pass on anything.
    assert 3 in from_full["class_pixel_counts"], "no mid-sequence class"
    assert from_full["class_pixel_counts"][3][0] == 0, "class 3 must start absent"
    assert from_full["class_pixel_counts"][2][-1] == 0, "class 2 must end absent"
    assert from_full["instance_visibility"][2] == [0, 3], "instance 2 must gap"
    assert any("semantic" not in r for r in full), "no semantic-less frame"
    assert any("instance" not in r for r in full), "no instance-less frame"


def test_compact_frame_result_drops_the_unused_instance_fields():
    # Direct pin on WHAT is dropped, so a future field added to the analyzer
    # output is a deliberate decision rather than a silent regression.
    from rsforge.segmentation.core.analysis import compact_frame_result

    full = _full_result(7, [(1, 900)], [(0, 100), (5, 800)], timestamp=1.5)
    compact = compact_frame_result(full)

    assert compact["frame"] == 7
    assert compact["timestamp"] == 1.5
    assert compact["semantic"]["classes"] == [{"class_id": 1, "pixels": 900}]
    assert compact["instance"]["image_size"] == [64, 48]
    assert compact["instance"]["instances"] == [
        {"instance_id": 0, "pixels": 100},
        {"instance_id": 5, "pixels": 800},
    ]
    # The expensive per-instance fields are gone.
    row = compact["instance"]["instances"][1]
    for dropped in ("bbox", "bbox_fill", "actor_name", "class_name",
                    "percent", "class_id"):
        assert dropped not in row


def test_compact_frame_result_preserves_the_error_path():
    from rsforge.segmentation.core.analysis import compact_frame_result

    compact = compact_frame_result({"frame": 3, "error": "boom"})
    assert compact == {"frame": 3, "error": "boom"}


def test_render_frame_item_turns_a_render_exception_into_a_recorded_failure(
        monkeypatch):
    """The frames stage's guard -- the SAME entry point the parallel worker and
    pipeline's sequential loop both call, so neither can drift from the other.
    Before 2026-08-25 the worker caught Exception and the sequential loop caught
    nothing, and which one a run got depended on the core count."""
    pytest.importorskip("matplotlib")
    from rsforge.common.frame_drops import DropLedger, STAGE_RENDER
    from rsforge.segmentation import parallel as seg_parallel
    from rsforge.segmentation.core.colors import ThemeConfig
    from rsforge.segmentation.renderers import frames as frames_mod

    def boom(*a, **kw):
        raise RuntimeError("savefig blew up")

    monkeypatch.setattr(frames_mod, "render_frame_class_overlay", boom)

    result = seg_parallel.render_frame_item(
        str(INST), 7, "/out/frames/class/000007.png", None, None,
        {}, {}, {}, {}, "raw", "raw_instance", ThemeConfig(dark_mode=True, dpi=50))
    assert result["frame"] == 7
    assert result["success"] is False

    assert result["output_path"] == "/out/frames/class/000007.png"

    dropped = DropLedger()
    dropped.record_item_failures([result])
    assert dropped.drops == [(7, STAGE_RENDER, "/out/frames/class/000007.png")]


def test_render_frame_item_names_the_overlay_that_failed_not_a_sibling(
        monkeypatch):
    """Each overlay is guarded separately. Before that, one path was recorded for
    whichever sub-render failed, so a failed INSTANCE overlay was named as the
    CLASS overlay -- a file that exists."""
    pytest.importorskip("matplotlib")
    from rsforge.common.frame_drops import DropLedger, STAGE_RENDER
    from rsforge.segmentation import parallel as seg_parallel
    from rsforge.segmentation.core.colors import ThemeConfig
    from rsforge.segmentation.renderers import frames as frames_mod

    monkeypatch.setattr(frames_mod, "render_frame_class_overlay",
                        lambda *a, **kw: None)

    def boom(*a, **kw):
        raise RuntimeError("instance overlay blew up")

    monkeypatch.setattr(frames_mod, "render_frame_instance_overlay", boom)

    result = seg_parallel.render_frame_item(
        str(INST), 7, "/out/frames/class/000007.png",
        "/out/frames/instance/000007.png", None,
        {}, {}, {}, {}, "raw", "raw_instance", ThemeConfig(dark_mode=True, dpi=50))

    dropped = DropLedger()
    dropped.record_item_failures([result])
    assert dropped.drops == [
        (7, STAGE_RENDER, "/out/frames/instance/000007.png")]


def test_render_instance_item_turns_a_render_exception_into_a_recorded_failure(
        monkeypatch):
    """Same guard, per-instance stage: the failure is per (instance, frame) and
    the drop is per FRAME."""
    pytest.importorskip("cv2")
    from rsforge.common.frame_drops import DropLedger, STAGE_RENDER
    from rsforge.segmentation import parallel as seg_parallel
    from rsforge.segmentation.renderers import instances as inst_mod

    def boom(*a, **kw):
        raise RuntimeError("imwrite refused the mask")

    monkeypatch.setattr(inst_mod, "render_instance_mask", boom)

    results = [seg_parallel.render_instance_item(
        str(INST), iid, 11, f"/out/instances/mask/{iid:06d}/000011.png", None,
        {}, "raw", "raw_instance") for iid in (1, 2)]
    assert [r["success"] for r in results] == [False, False]
    assert [r["iid"] for r in results] == [1, 2]

    dropped = DropLedger()
    dropped.record_item_failures(results)
    assert dropped.drops == [
        (11, STAGE_RENDER, "/out/instances/mask/000001/000011.png")]


def test_render_instance_item_names_the_crop_when_the_crop_is_what_failed(
        monkeypatch):
    """Mask and crop are guarded separately, for the same reason the three frame
    overlays are."""
    pytest.importorskip("cv2")
    from rsforge.common.frame_drops import DropLedger, STAGE_RENDER
    from rsforge.segmentation import parallel as seg_parallel
    from rsforge.segmentation.renderers import instances as inst_mod

    monkeypatch.setattr(inst_mod, "render_instance_mask", lambda *a, **kw: None)

    def boom(*a, **kw):
        raise RuntimeError("crop blew up")

    monkeypatch.setattr(inst_mod, "render_instance_crop", boom)

    result = seg_parallel.render_instance_item(
        str(INST), 1, 11, "/out/instances/mask/000001/000011.png",
        "/out/instances/crop/000001/000011.png", {}, "raw", "raw_instance")

    dropped = DropLedger()
    dropped.record_item_failures([result])
    assert dropped.drops == [
        (11, STAGE_RENDER, "/out/instances/crop/000001/000011.png")]


def _palette_capture(tmp_path, n_frames=2):
    """A minimal sensor tree with n_frames semantic + colorized pairs."""
    sensor = tmp_path / "SemanticSegmentationSensor"
    frames = []
    for stream in ("raw", "raw_colorized"):
        (sensor / stream).mkdir(parents=True)
        srcs = sorted((INST / stream).glob("*.png"))[:n_frames]
        assert len(srcs) == n_frames, "fixture has too few frames"
        for i, src in enumerate(srcs):
            dest = sensor / stream / f"{i:06d}.png"
            dest.write_bytes(src.read_bytes())
            if stream == "raw":
                frames.append(dest)
    return sensor, frames


def test_a_corrupt_palette_sample_skips_to_the_next_pair_and_says_so(
        tmp_path, capsys):
    """An undecodable SAMPLE is a reason to try the next pair, named -- not a
    reason to kill the run.

    The palette is derived from a sample and any frame will do, but frame 000000
    is also an ordinary frame: it is recorded as a read drop during collection,
    and a raise here would then abort the lane before ``_summary.json``, turning
    one named drop into a run with no summary at all. Before 2026-08-25 the
    fall-through was ``return {}`` -> generated colours, saying nothing.
    """
    cv2 = pytest.importorskip("cv2")
    from rsforge.segmentation.core.colors import colors_from_color_images
    from tests.test_lane_drop_reporting import break_idat_crc

    sensor, frames = _palette_capture(tmp_path)
    victim = frames[0]
    assert cv2.imread(str(victim), cv2.IMREAD_UNCHANGED) is not None, \
        "the sample must decode before we break it"
    break_idat_crc(victim)
    assert cv2.imread(str(victim), cv2.IMREAD_UNCHANGED) is None, \
        "sabotage did not defeat the decoder"

    palette = colors_from_color_images(str(sensor), "raw_colorized", "raw",
                                       [0, 1])
    printed = capsys.readouterr().out
    assert f"palette sample skipped: {victim}" in printed, \
        "the skipped sample was not named"
    # The second pair decoded, so a palette WAS derived -- silence plus generated
    # colours is the outcome this replaces.
    assert palette, "no palette derived from the surviving pair"


def test_a_palette_with_no_decodable_sample_raises_named(tmp_path):
    """The fatal half. Every sample corrupt means the palette cannot be derived
    at all, and generating colours silently is the 2026-08-10 shape one level
    up: every overlay, mask and crop drawn in a palette that is not the
    capture's, with nothing in any output saying so."""
    cv2 = pytest.importorskip("cv2")
    from rsforge.common.frame_drops import FrameDecodeError
    from rsforge.segmentation.core.colors import colors_from_color_images
    from tests.test_lane_drop_reporting import break_idat_crc

    sensor, frames = _palette_capture(tmp_path)
    for victim in frames:
        break_idat_crc(victim)
        assert cv2.imread(str(victim), cv2.IMREAD_UNCHANGED) is None

    with pytest.raises(FrameDecodeError) as exc:
        colors_from_color_images(str(sensor), "raw_colorized", "raw", [0, 1])
    assert exc.value.path == str(frames[-1])
