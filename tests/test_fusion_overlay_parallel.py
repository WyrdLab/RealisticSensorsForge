"""Fusion's overlay render fans out; the annotation pass does not. Prove both.

WHY THE SEAM IS HERE. Fusion's per-frame state cannot cross a process boundary:
``pose_fn`` is a lambda closure (``fusion/camera.py:35,56``) and ``tracking``/
``imap`` are large enough that ``run_parallel``, which pickles each work item
independently, would serialize them once per frame. The overlay render has none
of that — a pure function of an image path, plain annotation dicts, and scalars —
and it is where the time is: measured 93.6 ms/image serial, 7.03x at 8 workers.

So these tests pin two things. That worker count changes no output byte (a render
stage is exactly where a parallel bug hides in plain sight), and that the job
payload stays free of the two things that would silently break it — an
unpicklable closure, or a per-frame numpy array that would hold one HxW image per
queued frame in memory (34 GB over a 27,913-frame capture).
"""
import hashlib
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

from rsforge.fusion import annotate_overlay
from rsforge.fusion.annotate import run_annotate
from rsforge.fusion.annotate_overlay import overlay_worker

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
ALIGNED = FIX / "SimpleSceneAligned"

pytestmark = pytest.mark.skipif(not ALIGNED.is_dir(),
                                reason="SimpleSceneAligned fixture absent")

WORKER_COUNTS = [1, 2, 4, 8]
OPTION_SETS = {
    "plain": {},
    "mask_tint": {"mask_tint": True},          # re-decodes the seg raster per job
    "two_draw_variants": {"draw": ["2d", "2d3d"]},  # >1 overlay per source image
}


def _hashes(out: Path, suffix: str) -> dict:
    return {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob(f"*{suffix}"))}


@pytest.mark.parametrize("label", list(OPTION_SETS))
def test_worker_count_changes_no_output_byte(label, tmp_path):
    """The load-bearing test. matplotlib's PNG writer is byte-deterministic
    (verified: two serial runs hash identically), so any difference here is the
    parallel path's fault, not the renderer's."""
    reference = None
    for w in WORKER_COUNTS:
        out = tmp_path / f"out_w{w}"
        shutil.rmtree(out, ignore_errors=True)
        run_annotate(str(ALIGNED), out, all_targets=True, quiet=True,
                     workers=w, **OPTION_SETS[label])
        got = (_hashes(out, ".png"), _hashes(out, ".json"))
        assert got[0], f"{label}: no overlay images written at workers={w}"
        if reference is None:
            reference = got
        else:
            assert got[0] == reference[0], f"{label}: overlay PNGs differ at workers={w}"
            assert got[1] == reference[1], f"{label}: annotation JSON differs at workers={w}"


def test_two_draw_variants_really_write_two_images_per_frame(tmp_path):
    """Guard the guard: `two_draw_variants` above must exercise the multi-output
    path, or it is just a slower copy of `plain`."""
    one = tmp_path / "one"
    two = tmp_path / "two"
    run_annotate(str(ALIGNED), one, all_targets=True, quiet=True, workers=1)
    run_annotate(str(ALIGNED), two, all_targets=True, quiet=True, workers=1,
                 draw=["2d", "2d3d"])
    assert len(_hashes(two, ".png")) == 2 * len(_hashes(one, ".png"))


def test_mask_tint_actually_tints(tmp_path):
    """Without this, the mask_tint byte-identity case above is vacuous.

    That case compares parallel against serial; if the worker ignored
    ``mask_tint`` entirely both sides would agree and it would still pass —
    measured, by deleting the worker's mask_tint branch and watching all eight
    tests stay green. This pins that the flag changes the image at all, and it is
    what makes the raster re-decode path load-bearing.
    """
    plain = tmp_path / "plain"
    tinted = tmp_path / "tinted"
    run_annotate(str(ALIGNED), plain, all_targets=True, quiet=True, workers=1)
    run_annotate(str(ALIGNED), tinted, all_targets=True, quiet=True, workers=1,
                 mask_tint=True)
    a, b = _hashes(plain, ".png"), _hashes(tinted, ".png")
    assert set(a) == set(b), "mask_tint must not change which files are written"
    assert a != b, "mask_tint produced byte-identical images — it did nothing"


def test_no_image_queues_nothing_and_writes_no_overlay(tmp_path):
    run_annotate(str(ALIGNED), tmp_path, all_targets=True, quiet=True,
                 workers=4, write_image=False)
    assert not _hashes(tmp_path, ".png")
    assert _hashes(tmp_path, ".json"), "annotations must still be written"


# ── progress over the annotation pass ───────────────────────────────────────
#
# Owner-reported 2026-08-05: every fusion tool printed only its final summary, so
# a run was indistinguishable from a hang. The overlay stage (d0e1598) reports
# separately; this covers the annotation pass that was actually silent.

def test_the_annotation_pass_reports_progress_from_the_first_unit(tmp_path, capsys):
    run_annotate(str(ALIGNED), tmp_path, all_targets=True, workers=1)
    out = capsys.readouterr().out
    assert "annotating: 1/" in out, "silent until the percentage cadence — trap #1"
    assert "annotating: 6/6" in out, "final count must land"


def test_progress_counts_target_frames_not_source_frames(tmp_path, capsys):
    """The discriminating assertion, and the reason the counter lives in emit().

    The raster path's own loop is over SEGMENTATION source frames, fanning out to
    every target that joined to each. On this fixture that is 3 source frames and
    2 targets. A counter placed on the visible loop would report `3`, and a
    reader waiting on 6 units of work would watch it stop at half and conclude it
    had hung — the exact complaint this exists to fix.
    """
    run_annotate(str(ALIGNED), tmp_path, all_targets=True, workers=1)
    out = capsys.readouterr().out
    n_source_frames = len(list((ALIGNED.rglob("SemanticSegmentationSensor/raw_instance/*.png"))))
    assert n_source_frames == 3, "fixture changed; the discrimination below is void"
    assert "annotating: 6/6" in out
    assert "annotating: 3/3" not in out, "counted source frames, not target-frames"


def test_the_progress_line_is_closed_before_the_final_overlay_flush(tmp_path, capsys):
    """The annotation progress line is \\r-rewritten, so it must end before the
    end-of-run flush prints, and the flush's own lines run straight into the
    run's total with no stray blank line between them."""
    run_annotate(str(ALIGNED), tmp_path, all_targets=True, workers=1)
    out = capsys.readouterr().out
    assert "annotating: 6/6\n\nRendering overlays (1 worker," in out, out
    assert ("  overlays: 6 frame(s), 6 image(s)\n"
            "Rendered 6 overlay image(s) from 6 source frame(s).") in out, out


def test_a_mid_run_overlay_flush_starts_on_its_own_line(tmp_path, capsys,
                                                       monkeypatch):
    """A chunk that fills mid-run flushes INSIDE the annotation loop, with the
    progress line still open: its header must start a new line, not land on
    the end of ``annotating: 1/6``."""
    monkeypatch.setattr(annotate_overlay, "_OVERLAY_CHUNK", 1)
    run_annotate(str(ALIGNED), tmp_path, all_targets=True, workers=1)
    out = capsys.readouterr().out
    assert "annotating: 1/6\nRendering overlays (1 worker," in out, out


def test_quiet_silences_both_stages(tmp_path, capsys):
    run_annotate(str(ALIGNED), tmp_path, all_targets=True, workers=2, quiet=True)
    out = capsys.readouterr().out
    assert "annotating:" not in out
    assert "overlays:" not in out
    assert "Rendering" not in out


def test_progress_survives_no_image_when_only_the_annotation_pass_runs(tmp_path, capsys):
    """--no-image skips the overlay stage entirely; the annotation pass is then
    the whole run and is exactly the case that must not go quiet."""
    run_annotate(str(ALIGNED), tmp_path, all_targets=True, write_image=False)
    out = capsys.readouterr().out
    assert "annotating: 1/" in out and "annotating: 6/6" in out
    assert "overlays:" not in out


# ── the job payload contract ────────────────────────────────────────────────

def _one_real_job(tmp_path) -> dict:
    """Rebuild the exact job shape run_annotate queues, from real fixture data."""
    out = tmp_path / "src_run"
    run_annotate(str(ALIGNED), out, all_targets=True, quiet=True, workers=1)
    # `rgb_2d/`, not `rgb/`: since 2026-08-21 every overlay folder carries its
    # --draw mode as a suffix and no bare mirrored folder is written.
    src = next(out.rglob("SceneCaptureSensor/rgb_2d/*.png"))
    ann = next(out.rglob("annotations/*/000001.json"))
    return {
        "src": str(src),
        "outputs": [(str(tmp_path / "o" / "000001.png"), True, True)],
        "rows": json.loads(ann.read_text())["annotations"],
        "seg_raster": None,
        "mask_tint": False,
        "tile_clips": None,
    }


def test_the_job_payload_is_picklable(tmp_path):
    """A closure or a Path-with-state sneaking into the job breaks every worker
    with a pickling error only under -w>1 — green in every serial test."""
    job = _one_real_job(tmp_path)
    assert pickle.loads(pickle.dumps(job)) == job


def test_the_job_payload_carries_no_array(tmp_path):
    """Memory, not correctness. The pre-2026-08-13 inline code held one decoded
    HxW instance_ids array per source frame, which is fine when it is consumed
    immediately and fatal when every frame's job is queued first. The raster path
    carries the seg PNG's PATH instead, decoded in the worker only under
    --mask-tint."""
    job = _one_real_job(tmp_path)

    def walk(v, where="job"):
        assert not isinstance(v, np.ndarray), f"numpy array queued at {where}"
        if isinstance(v, dict):
            for k, sub in v.items():
                walk(sub, f"{where}[{k!r}]")
        elif isinstance(v, (list, tuple)):
            for i, sub in enumerate(v):
                walk(sub, f"{where}[{i}]")

    walk(job)
    assert isinstance(job["seg_raster"], (str, type(None)))


def test_overlay_worker_writes_every_requested_variant(tmp_path):
    job = _one_real_job(tmp_path)
    job["outputs"] = [(str(tmp_path / "a.png"), True, False),
                      (str(tmp_path / "b.png"), False, True),
                      (str(tmp_path / "c.png"), True, True)]
    assert overlay_worker(job) == {"written": 3, "failed": None}
    for name in ("a.png", "b.png", "c.png"):
        assert (tmp_path / name).is_file(), f"{name} not written"
    # 2d-only and 3d-only must not be the same image, or draw_2d/draw_3d are
    # being ignored and every variant is silently identical.
    assert (tmp_path / "a.png").read_bytes() != (tmp_path / "b.png").read_bytes()
