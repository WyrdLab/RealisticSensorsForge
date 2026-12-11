"""``fuse-annotate --start-frame`` slices a run, and the index admits it.

Plan 2026-08-25 §8 (D9). ``--limit`` truncated the frame list in THREE copies of
one rule (raster, metadata, combined); ``--start-frame`` is the other half of a
slice, and both now go through ONE helper — so a rule applied on one prepare
path and forgotten on another cannot pass.

A slice writes frame-keyed files into the same tree without collision, but
``_summary.json``, ``_index.json`` and every ``_frame_manifest.json`` describe
**only the slice**: two slices never merge. That is why the index records
``partial``/``frame_range`` and why ``--check`` refuses to call such a tree
complete — a consumer that took a slice for the whole capture would be wrong in
the one way that command exists to prevent. A true resume (enumerate everything,
skip what exists, closing files whole-run) is I071 and is NOT this.

Frame numbers here are TARGET frame numbers — the numbers the output files are
keyed by — which is why the metadata case slices {1,150,300} at 2 and keeps two
frames, not one.
"""
import json
from pathlib import Path

import pytest

from rsforge.fusion import cli_annotate
from rsforge.scenecapturecube import cli as cube_cli
from tests.characterization import harness

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
ALIGNED = FIX / "SimpleSceneAligned"          # frames 1,2,3 — the raster path
OBB = FIX / "SimpleSceneOBB"                  # frames 1,150,300 — TrackedActors
CUBE_DIR = OBB / "SensorSystem" / "BP_TestSensor" / "SceneCaptureCubeSensor"
CUBE = "BP_TestSensor/SceneCaptureCubeSensor"
RGB = "SceneCaptureSensor"


def _run(capture, out, *extra):
    """``fuse-annotate`` in-process; returns the exit code (0 when it did not exit).

    ``-w 1``: the overlay pool is not what these tests are about, and a forked
    worker would only slow a 2-frame slice down.
    """
    try:
        harness.run_lane(
            cli_annotate.main,
            ["fuse-annotate", str(capture), "-o", str(out), "-w", "1", "-q",
             *extra])
    except SystemExit as exc:                      # harness re-raises non-zero
        return exc.code
    return 0


def _check(out, capsys):
    """``--check`` in-process; returns (exit code, stdout lines)."""
    code = 0
    try:
        harness.run_lane(cli_annotate.main, ["fuse-annotate", "--check", str(out)])
    except SystemExit as exc:
        code = exc.code
    return code, capsys.readouterr().out.splitlines()


def _index(out):
    return json.loads((out / "_index.json").read_text())


def _annotation_frames(out):
    return sorted(int(p.stem) for p in out.rglob("annotations/*/*.json")
                  if not p.name.startswith("_"))


def _overlay_frames(out):
    return sorted(int(p.stem) for p in out.rglob("*_2d/*.png"))


def _manifest_frames(out):
    """{stream dir -> the frame numbers that dir's manifest rows carry}."""
    return {p.parent.relative_to(out).as_posix():
            [r["frame_number"] for r in json.loads(p.read_text())["frames"]]
            for p in sorted(out.rglob("_frame_manifest.json"))}


# One case per PREPARE path, because the rule used to be copied per path and a
# copy is exactly what drifts. (capture, extra argv, all frames, the >=2 slice)
PATHS = [
    pytest.param(ALIGNED, (), [1, 2, 3], [2, 3], id="raster"),
    pytest.param(OBB, ("--box-source", "metadata"), [1, 150, 300], [150, 300],
                 id="metadata"),
]


@pytest.mark.parametrize("capture,extra,all_frames,sliced", PATHS)
def test_start_frame_slices_every_prepare_path(capture, extra, all_frames,
                                               sliced, tmp_path, capsys):
    out = tmp_path / "out"
    assert _run(capture, out, "--start-frame", "2", *extra) == 0

    index = _index(out)
    ok = [t for t in index["targets"] if t["status"] == "ok"]
    assert ok, index["targets"]
    for t in ok:
        assert t["frames_processed"] == len(sliced), t
        # PRE-slice, unchanged: `frames_available` is what COULD have been
        # processed, and a slice does not change that number.
        assert t["frames_available"] == len(all_frames), t

    assert _annotation_frames(out) == sliced
    assert _overlay_frames(out) == sliced
    for stream, frames in _manifest_frames(out).items():
        assert frames == sliced, stream

    assert index["partial"] is True
    assert index["frame_range"] == [sliced[0], sliced[-1]]

    code, lines = _check(out, capsys)
    assert code == 1
    assert any(f"partial: covers {sliced[0]}–{sliced[-1]}" in ln
               for ln in lines), lines


def test_start_frame_and_limit_compose(tmp_path):
    """One rule, applied in one order: drop below the start, THEN take N."""
    out = tmp_path / "out"
    assert _run(ALIGNED, out, "--start-frame", "2", "--limit", "1",
                "--no-image") == 0
    assert _annotation_frames(out) == [2]
    index = _index(out)
    assert index["partial"] is True
    assert index["frame_range"] == [2, 2]


def test_limit_alone_still_narrows_and_says_so(tmp_path):
    """``--limit`` predates this commit; what is new is that it now ADMITS it."""
    out = tmp_path / "out"
    assert _run(ALIGNED, out, "--limit", "2", "--no-image") == 0
    assert _annotation_frames(out) == [1, 2]
    index = _index(out)
    assert index["partial"] is True
    assert index["frame_range"] == [1, 2]


def test_a_whole_run_is_not_partial(tmp_path, capsys):
    """The writer ALWAYS writes both keys — including on the run that used
    neither flag, where the honest value is ``false`` over the whole range."""
    out = tmp_path / "out"
    assert _run(ALIGNED, out, "--no-image") == 0
    index = _index(out)
    assert index["partial"] is False
    assert index["frame_range"] == [1, 3]

    code, lines = _check(out, capsys)
    assert code == 0, lines
    assert lines[-1] == "complete", lines


def test_a_start_frame_past_the_capture_fails_a_named_target(tmp_path):
    """The HOUSE shape for "the frame set came out empty", not a new one.

    ``_prepare_target`` already raises when the join leaves nothing (``no target
    frame joins TrackedActors on capture_start_ns``) and the router turns that into
    error-or-skip by explicitness (a NAMED target is a contract). A slice that
    leaves nothing is the same fact one step later, so it takes the same exit.

    It is still a SLICE: the target had 3 frames available and the flags took
    them all away, so the index says ``partial`` — an emptied target is the most
    narrowed a frame set can get, not the absence of narrowing.
    """
    out = tmp_path / "out"
    assert _run(ALIGNED, out, "--target-sensor", RGB, "--start-frame", "99",
                "--no-image") == 1
    index = _index(out)
    rec = index["targets"][0]
    assert rec["status"] == "error", rec
    assert "--start-frame 99" in rec["reason"], rec
    assert index["partial"] is True
    assert index["frame_range"] is None       # nothing produced a record


def test_a_slice_that_empties_every_target_is_not_a_complete_tree(tmp_path,
                                                                  capsys):
    """The hole the named-target case hides: under DISCOVERY the same slice is a
    SKIP, which is routine and exits 0 — so without the run-level flag the tree
    would be empty, ``partial: false``, and ``--check`` would print ``complete``
    over nothing at all. That is precisely the "looks populated" lie ``--check``
    exists to end, in its smallest costume.
    """
    out = tmp_path / "out"
    assert _run(ALIGNED, out, "--all-targets", "--start-frame", "99",
                "--no-image") == 0            # a skipped target is not an error
    index = _index(out)
    assert not [t for t in index["targets"] if t["status"] == "ok"]
    assert index["partial"] is True
    assert index["frame_range"] is None

    code, lines = _check(out, capsys)
    assert code == 1
    assert any("partial: covers nothing" in ln for ln in lines), lines
    assert lines[-1] == "INCOMPLETE", lines


# Both flags COUNT frames, from 1. Before this commit `--start-frame 0` and
# `--start-frame -5` were silent no-ops, and `--limit -1` dropped the LAST frame
# (plain Python slicing) while reporting the run partial — a meaning nobody would
# guess from the word "limit". A usage error raises BEFORE any per-target work.
BAD_SLICE_ARGV = [
    pytest.param(["--start-frame", "0"], "--start-frame", id="start-zero"),
    pytest.param(["--start-frame=-5"], "--start-frame", id="start-negative"),
    pytest.param(["--limit", "0"], "--limit", id="limit-zero"),
    pytest.param(["--limit=-1"], "--limit", id="limit-negative"),
]


@pytest.mark.parametrize("argv,flag", BAD_SLICE_ARGV)
def test_a_slice_flag_below_one_is_a_usage_error(argv, flag, tmp_path, capsys):
    out = tmp_path / "out"
    assert _run(ALIGNED, out, *argv, "--no-image") == 2
    err = capsys.readouterr().err
    assert f"{flag} must be >= 1" in err, err
    assert not out.exists(), "a usage error must not have started a run"


def test_start_frame_reaches_the_combined_view(tmp_path):
    """The third copy of the rule lived in ``_prepare_combined``, whose pixels
    are LANE output — so the cube lane runs first, as in the cross golden."""
    lane_out = tmp_path / "lane"
    harness.run_lane(cube_cli.main,
                     ["scenecapturecube-analysis", str(CUBE_DIR),
                      "-o", str(lane_out), "--light"])
    out = tmp_path / "annot"
    assert _run(OBB, out, "--target-sensor", CUBE, "--target-stream", "cross",
                "--lane-output", str(lane_out), "--start-frame", "2") == 0

    assert _annotation_frames(out) == [150, 300]
    assert _overlay_frames(out) == [150, 300]
    for stream, frames in _manifest_frames(out).items():
        assert frames == [150, 300], stream
    index = _index(out)
    assert index["partial"] is True
    assert index["frame_range"] == [150, 300]
