"""Fusion must NAME the frames it drops, and finish the run (plan 2026-08-25 §1).

The 2026-08-10 sweep wrapped every *lane*'s private imread in
``read_with_retry``; the SHARED loaders in ``common/capture_reader.py`` and
``common/instances.py`` were not in it, so ``fuse-annotate`` -- which reads
capture frames only through those -- had no drop handling at all. Reproduced
2026-08-25 on a fixture copy: one corrupt RGB frame aborted the run with
``error: could not read PNG`` and no ``_summary.json``/``_index.json``/manifests
at all, and one corrupt segmentation raster additionally lost **every queued
overlay in the chunk**, not just the failed frame's.

These three runs are end-to-end on a copy of the aligned fixture, with the
corruption made at test time (a broken PNG committed into the fixture tree would
be a trap for every other test that walks it). ``-w 2`` so the overlay process
pool is the code under test, not the sequential fallback.
"""
import json
import shutil
from pathlib import Path

import pytest

from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES
from rsforge.fusion import annotate_streams, cli_annotate
from tests.characterization import harness
from tests.test_lane_drop_reporting import break_idat_crc

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
ALIGNED = FIX / "SimpleSceneAligned"

RGB_FRAME_2 = ("SensorSystem/BP_TestSensor/SceneCaptureSensor/rgb/000002.png")
SEG_FRAME_2 = ("SensorSystem/BP_TestSensor/"
               "SemanticSegmentationSensor/raw_instance/000002.png")

TARGET = "BP_TestSensor/SceneCaptureSensor"


def _corrupt_copy(tmp_path, victim_rel):
    """A private copy of the fixture with exactly one PNG's IDAT CRC broken."""
    capture = tmp_path / "capture"
    shutil.copytree(ALIGNED, capture)
    victim = capture / victim_rel
    break_idat_crc(victim)
    return capture, victim


def _run(capture, out, workers="2"):
    """``fuse-annotate`` in-process; returns the exit code (0 when it did not exit).

    ``-w 2`` by default so the overlay PROCESS POOL is what runs -- a serial-only
    guard would miss every failure that has to cross a process boundary. A test
    that monkeypatches the read path must pass ``workers="1"`` instead: a patch
    applied here does not exist in a forked worker.
    """
    try:
        harness.run_lane(
            cli_annotate.main,
            ["fuse-annotate", str(capture), "-o", str(out), "-w", workers, "-q"])
    except SystemExit as exc:                      # harness re-raises non-zero
        return exc.code
    return 0


def _annotation_frames(out):
    return sorted(int(p.stem) for p in out.rglob("annotations/*/*.json")
                  if not p.name.startswith("_"))


def _overlay_frames(out):
    return sorted(int(p.stem) for p in out.rglob("*_2d/*.png"))


def _stream_stats(out, stream="rgb"):
    s = json.loads((out / "BP_TestSensor" / "SceneCaptureSensor"
                    / "_summary.json").read_text())
    return s["streams"][stream]


def _assert_manifests_describe_disk(out):
    """Every manifest row must name a file that EXISTS.

    The rows are DERIVED (counts minus missing minus dropped), never listed from
    the directory, so a drop that is not subtracted publishes a frame that was
    never written -- the exact lie the drop accounting exists to prevent.
    """
    manifests = sorted(out.rglob("_frame_manifest.json"))
    assert manifests, "no _frame_manifest.json written at all"
    for man in manifests:
        rows = json.loads(man.read_text())["frames"]
        for row in rows:
            for name in row["files"]:
                assert (man.parent / name).is_file(), (
                    f"{man} names {name}, which is not on disk")


def test_corrupt_overlay_source_is_a_render_drop_and_the_run_completes(tmp_path):
    """A frame whose RGB will not decode loses its OVERLAY, not its annotation.

    The annotation JSON is written before the overlay is queued and does not
    depend on the RGB pixels at all, so it stays -- and the summary says the
    overlay is missing rather than the directory quietly holding one PNG fewer.
    """
    capture, victim = _corrupt_copy(tmp_path, RGB_FRAME_2)
    out = tmp_path / "out"

    assert _run(capture, out) == EXIT_DROPPED_FRAMES

    assert _annotation_frames(out) == [1, 2, 3]
    assert _overlay_frames(out) == [1, 3]

    st = _stream_stats(out)
    assert st["frames_dropped"] == 1
    assert st["dropped_frames"] == [
        {"frame": 2, "stage": "render", "path": str(victim)}]

    _assert_manifests_describe_disk(out)
    index = json.loads((out / "_index.json").read_text())
    assert index["totals"]["frames_dropped"] == 1


def test_the_overlay_frame_count_leaves_out_the_frame_that_failed(tmp_path, capsys):
    """The printed totals count frames that GOT an overlay: 2 of 3 here, the
    same frames the overlay folder and the manifest hold."""
    capture, _ = _corrupt_copy(tmp_path, RGB_FRAME_2)
    with pytest.raises(SystemExit):
        harness.run_lane(cli_annotate.main,
                         ["fuse-annotate", str(capture), "-o",
                          str(tmp_path / "out"), "-w", "2"])
    printed = capsys.readouterr().out
    assert "  overlays: 2 frame(s), 2 image(s)\n" in printed, printed
    assert "Rendered 2 overlay image(s) from 2 source frame(s)." in printed, printed


def test_corrupt_raster_is_a_read_drop_and_the_chunk_keeps_flushing(tmp_path):
    """A source frame that will not decode loses the rows of every target paired
    to it -- and NOTHING else. Before the fix the raise escaped the annotation
    loop with the overlay queue still full, so frames 1 and 3 lost their overlays
    to a failure in frame 2."""
    capture, victim = _corrupt_copy(tmp_path, SEG_FRAME_2)
    out = tmp_path / "out"

    assert _run(capture, out) == EXIT_DROPPED_FRAMES

    assert _annotation_frames(out) == [1, 3]
    assert _overlay_frames(out) == [1, 3]

    st = _stream_stats(out)
    assert st["frames_dropped"] == 1          # one target paired to frame 2
    assert st["dropped_frames"] == [
        {"frame": 2, "stage": "read", "path": str(victim)}]
    # frames_processed is "frames that produced a record" (TECHNICAL.md), so a
    # dropped frame is NOT processed. It was the pair count fixed at prepare
    # time, which counted the drop as processed and disagreed with the
    # per_frame_counts sitting beside it in the same file.
    assert st["frames_processed"] == 2
    assert sorted(int(k) for k in st["per_frame_counts"]) == [1, 3]

    _assert_manifests_describe_disk(out)
    index = json.loads((out / "_index.json").read_text())
    assert index["totals"]["frames_dropped"] == 1


def test_corrupt_raster_on_the_pool_branch_reports_the_same(tmp_path, monkeypatch):
    """The same run with `_decoded_rasters`' PROCESS POOL as the code under test.

    Every committed fixture has 3-6 frames and the pool only opens at
    `_DECODE_MIN_FRAMES`, so without this the parallel branch -- where the
    failure arrives through `fut.result()` rather than from the call -- is never
    exercised by the suite.
    """
    monkeypatch.setattr(annotate_streams, "_DECODE_MIN_FRAMES", 1)
    capture, victim = _corrupt_copy(tmp_path, SEG_FRAME_2)
    out = tmp_path / "out"

    assert _run(capture, out) == EXIT_DROPPED_FRAMES

    assert _annotation_frames(out) == [1, 3]
    assert _overlay_frames(out) == [1, 3]

    st = _stream_stats(out)
    assert st["frames_dropped"] == 1
    assert st["dropped_frames"] == [
        {"frame": 2, "stage": "read", "path": str(victim)}]

    _assert_manifests_describe_disk(out)
    assert (out / "_index.json").is_file()


def test_a_recovered_read_is_reported_and_still_exits_zero(tmp_path, monkeypatch,
                                                           capsys):
    """A read that fails once and then succeeds loses NOTHING, so the run exits 0
    -- and says so anyway.

    This is the failure the retry was written for (a poisoned page cache over a
    byte-perfect file, 2026-08-10). Reporting it is the point: a host that needs
    a retry is faulty even when the output is complete, and the previous shape --
    raise on the first None -- could not tell this case from real corruption.
    ``-w 1`` keeps both read paths in this process so the monkeypatch reaches
    them; nothing gates the RECOVERED line on ``--quiet``.
    """
    import cv2

    capture = tmp_path / "capture"
    shutil.copytree(ALIGNED, capture)
    victim = capture / RGB_FRAME_2
    real_imread = cv2.imread
    failed_once = []

    def flaky(path, *a, **k):
        if str(path) == str(victim) and not failed_once:
            failed_once.append(path)
            return None
        return real_imread(path, *a, **k)

    # cv2 itself, not ``capture_reader.cv2``: read_image imports cv2 at call
    # time (so rsforge.common stays importable without OpenCV) and looks
    # ``cv2.imread`` up on every call.
    monkeypatch.setattr(cv2, "imread", flaky)
    out = tmp_path / "out"
    assert _run(capture, out, workers="1") == 0
    assert failed_once, "the flaky read never fired -- this guard proves nothing"

    printed = capsys.readouterr().out
    assert "RECOVERED" in printed, printed
    assert str(victim) in printed, printed

    assert _annotation_frames(out) == [1, 2, 3]
    assert _overlay_frames(out) == [1, 2, 3]
    for summary in out.rglob("_summary.json"):
        for stream in json.loads(summary.read_text())["streams"].values():
            assert stream["frames_dropped"] == 0
            assert "dropped_frames" not in stream
    index = json.loads((out / "_index.json").read_text())
    assert index["totals"]["frames_dropped"] == 0


def test_a_truncated_metadata_json_aborts_loud_before_any_index(tmp_path, capsys):
    """A metadata file that will not decode stops the run, named, with no index.

    The sibling hole to the raster/RGB ones above (plan 2026-08-25 §2): the same
    fixed input contract, a different file type. It aborts rather than dropping
    the frame because fusion reads metadata in the JOIN phase, before it knows
    which target frames exist at all -- there is no frame to attribute a drop to
    yet, and a join built from a partial timestamp set would silently mis-pair
    every later frame. Loud and early beats a plausible wrong answer; the file
    is named so the operator can act on it.
    """
    capture = tmp_path / "capture"
    shutil.copytree(ALIGNED, capture)
    victim = (capture / "SensorSystem" / "BP_TestSensor" / "SceneCaptureSensor"
              / "metadata" / "000002.json")
    full = victim.read_text()
    victim.write_text(full[:len(full) // 2])

    out = tmp_path / "out"
    assert _run(capture, out) == EXIT_DROPPED_FRAMES

    printed = capsys.readouterr()
    assert "decode error:" in printed.err, printed.err
    assert str(victim) in printed.err, printed.err
    assert not (out / "_index.json").exists(), (
        "an index was written for a run that never finished its join")
