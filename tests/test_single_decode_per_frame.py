"""One decode per frame — the invariant the 2026-08-13 fold exists to create.

ADR 0004. scenecapture and scenecapturecube used to run a stats pass and a
render pass over the same files, decoding every frame TWICE. Both were folded
into a single pass. depth and thermal were NOT, because their second pass
colorizes against a min/max over every frame, which cannot be known until every
frame has been read.

Why this file exists rather than trusting the byte tests: a regression here is
INVISIBLE to output comparison. Deleting the `break` from cube's width probe
leaves every output byte identical — the faces are uniform, so the width is the
same — while re-reading the whole capture and undoing the fold entirely. That was
measured, not imagined: the sabotage passed all 12 correctness tests. Only
counting reads can see it.

Counting works because ``run_parallel`` runs in-process at ``workers=1``, so a
patched loader is visible; at higher worker counts the loads happen in child
processes and cannot be counted this way.
"""
from pathlib import Path

import pytest

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
RGB = FIX / "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureSensor"
CUBE = FIX / "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureCubeSensor"


@pytest.mark.skipif(not RGB.is_dir(), reason="rgb fixture absent")
def test_scenecapture_decodes_each_frame_exactly_once(tmp_path, monkeypatch):
    """N frames, one block at workers=1, so no read-ahead: exactly N decodes.

    Before the fold this was 2N — a stats pass and a diff pass over the same
    files.
    """
    from rsforge.scenecapture import core as sc_core
    from rsforge.scenecapture import pipeline as sc_pipeline

    n_frames = len(list((RGB / "rgb").glob("*.png")))
    assert n_frames >= 3, "fixture too small to be meaningful"

    # Counted at core.load_frame, which is where the decode actually happens:
    # both the worker and the console path reach it through core.read_frame_item
    # (the shared per-item guard), so one patch sees every read either takes.
    calls = []
    real = sc_core.load_frame
    monkeypatch.setattr(sc_core, "load_frame",
                        lambda p: (calls.append(str(p)), real(p))[1])

    sc_pipeline.run_pipeline(RGB, tmp_path, light=True, workers=1, quiet=True)

    assert len(calls) == n_frames, (
        f"{len(calls)} decodes for {n_frames} frames — the stats and diff passes "
        f"are reading the file separately again")
    assert len(set(calls)) == n_frames, "a frame was decoded more than once"


@pytest.mark.skipif(not RGB.is_dir(), reason="rgb fixture absent")
def test_scenecapture_read_ahead_costs_exactly_one_extra_decode(tmp_path, monkeypatch):
    """The blocked shape's only overhead, measured on the worker directly.

    Driving this through ``run_pipeline`` at ``workers>1`` would count nothing —
    the loads happen in child processes — so the worker is called in-process with
    a known block and predecessor. K blocks cost N + (K-1) decodes, never 2N.
    """
    from rsforge.scenecapture import core as sc_core
    from rsforge.scenecapture import pipeline as sc_pipeline

    frames = sorted((RGB / "rgb").glob("*.png"))
    assert len(frames) >= 3, "fixture too small"
    calls = []
    real = sc_core.load_frame
    monkeypatch.setattr(sc_core, "load_frame",
                        lambda p: (calls.append(str(p)), real(p))[1])

    diff_dir = tmp_path / "diff"
    diff_dir.mkdir()
    block = [(str(p), int(p.stem)) for p in frames[1:]]
    predecessor = (int(frames[0].stem), str(frames[0]))

    sc_pipeline.diff_block_worker((block, predecessor, str(diff_dir)))

    assert len(calls) == len(block) + 1, (
        f"{len(calls)} decodes for a {len(block)}-frame block + 1 read-ahead")
    assert calls[0] == str(frames[0]), "the read-ahead must be read first"
    assert len(set(calls)) == len(calls), "a frame was decoded twice inside one block"


@pytest.mark.skipif(not CUBE.is_dir(), reason="cube fixture absent")
def test_cube_decodes_each_frame_once_plus_one_probe(tmp_path, monkeypatch):
    """N cubemap loads for the pass, plus ONE for the equirect-width probe.

    The probe is the price of `eq_width` defaulting to 4x the face size, which is
    only known once a frame has been read. It must stop at the first frame that
    loads — dropping that `break` re-reads the whole capture while changing no
    output byte, which is precisely the regression this test exists for.
    """
    from rsforge.scenecapturecube import core as cube_core
    from rsforge.scenecapturecube import pipeline as cube_pipeline

    face_dir = next(d for d in CUBE.iterdir() if d.is_dir() and d.name.startswith("rgb_"))
    n_frames = len(list(face_dir.glob("*.png")))
    assert n_frames >= 3, "fixture too small to be meaningful"

    calls = []
    real = cube_core.load_cubemap_frame
    monkeypatch.setattr(cube_core, "load_cubemap_frame",
                        lambda d, f: (calls.append(f), real(d, f))[1])

    cube_pipeline.run_pipeline(CUBE, tmp_path, light=True, workers=1, quiet=True)

    assert len(calls) == n_frames + 1, (
        f"{len(calls)} cubemap loads for {n_frames} frames; expected N+1 "
        f"(one probe). More than that means the probe is not stopping early or "
        f"the stats and render passes have split apart again")
    assert calls[0] == calls[1], "the probe should read the first frame, then the pass re-reads it"


@pytest.mark.skipif(not CUBE.is_dir(), reason="cube fixture absent")
def test_cube_skips_the_probe_when_the_width_is_given(tmp_path, monkeypatch):
    """An explicit --equirect-width removes the probe's reason to exist, so the
    lane should hit exactly N loads — the true one-read-per-frame floor."""
    from rsforge.scenecapturecube import core as cube_core
    from rsforge.scenecapturecube import pipeline as cube_pipeline

    face_dir = next(d for d in CUBE.iterdir() if d.is_dir() and d.name.startswith("rgb_"))
    n_frames = len(list(face_dir.glob("*.png")))

    calls = []
    real = cube_core.load_cubemap_frame
    monkeypatch.setattr(cube_core, "load_cubemap_frame",
                        lambda d, f: (calls.append(f), real(d, f))[1])

    cube_pipeline.run_pipeline(CUBE, tmp_path, light=True, workers=1, quiet=True,
                               equirect_width=256)

    assert len(calls) == n_frames, (
        f"{len(calls)} loads for {n_frames} frames with an explicit width — the "
        f"probe should not have run at all")


# ── the lanes that deliberately still read twice ────────────────────────────

@pytest.mark.skipif(not (FIX / "SimpleScene/SensorSystem/BP_TestSensor/DepthSensor").is_dir(),
                    reason="depth fixture absent")
def test_depth_still_reads_twice_and_that_is_deliberate(tmp_path, monkeypatch):
    """Not an aspiration — a record of why depth was excluded from the fold.

    depth's render pass colorizes against `min_d`/`max_d` reduced over EVERY
    frame's stats, so frame 1 cannot be rendered until frame N has been read.
    If this test ever fails because depth reads once, either the reduction was
    removed (and ADR 0004 needs revisiting) or the colorization silently stopped
    using the global range.
    """
    from rsforge.depth import core as depth_core
    from rsforge.depth import pipeline as depth_pipeline

    sensor = FIX / "SimpleScene/SensorSystem/BP_TestSensor/DepthSensor"
    n_frames = len(list((sensor / "raw").glob("*.exr")))
    calls = []
    real = depth_core.load_frame
    monkeypatch.setattr(depth_core, "load_frame",
                        lambda p: (calls.append(str(p)), real(p))[1])

    depth_pipeline.run_pipeline(sensor, tmp_path, light=True, workers=1, quiet=True)
    assert len(calls) == 2 * n_frames, (
        f"depth made {len(calls)} decodes for {n_frames} frames; the two-pass "
        f"shape is deliberate (ADR 0004) — if this changed, check whether the "
        f"global depth range is still being applied")
