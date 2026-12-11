"""A corrupt frame must be NAMED and must fail the lane — the 2026-08-10 incident.

These reproduce the real failure rather than a mocked one: a fixture capture is
copied, one PNG's IDAT CRC is broken exactly as a flipped bit does, and the lane
is run over it. Before this was fixed, every assertion here failed silently in
the other direction — the lane exited 0, wrote a summary with no mention of the
frame, and left a shorter output stream indistinguishable from a complete one.

The corruption is made at test time and never committed: a deliberately broken
PNG in the fixture tree would be a trap for every other test that walks it.
"""
import json
import shutil
import struct
import zlib
from pathlib import Path

import pytest

from tests.characterization import harness

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
RGB_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureSensor"
SEG_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/SemanticSegmentationSensor"


def break_idat_crc(path: Path) -> None:
    """Corrupt only the first IDAT chunk's CRC field, leaving the payload intact.

    This is the exact shape of the observed fault: the compressed data is fine,
    the checksum no longer matches it, and libpng refuses the whole image with
    ``IDAT: CRC error`` -- cv2 then returns None. Flipping a payload byte would
    trip zlib first and raise a different error.
    """
    raw = bytearray(path.read_bytes())
    i = raw.index(b"IDAT")
    length = struct.unpack(">I", bytes(raw[i - 4:i]))[0]
    crc_offset = i + 4 + length
    raw[crc_offset] ^= 0xFF
    path.write_bytes(bytes(raw))


def copy_capture(src: Path, dest_root: Path) -> Path:
    dest = dest_root / src.name
    shutil.copytree(src, dest)
    return dest


def test_break_idat_crc_actually_defeats_the_decoder(tmp_path):
    """The saboteur must work, or every test below passes for the wrong reason."""
    cv2 = pytest.importorskip("cv2")
    src = sorted((RGB_SENSOR / "rgb").glob("*.png"))[0]
    target = tmp_path / src.name
    shutil.copy(src, target)

    assert cv2.imread(str(target)) is not None, "fixture must decode before we break it"
    break_idat_crc(target)
    assert cv2.imread(str(target)) is None, "sabotage did not defeat the decoder"


@pytest.mark.skipif(not RGB_SENSOR.is_dir(), reason="rgb fixture capture absent")
def test_scenecapture_names_the_dropped_frame_and_exits_nonzero(tmp_path, capsys):
    from rsforge.scenecapture import cli as sc_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(RGB_SENSOR, tmp_path / "capture")
    victim = sorted((capture / "rgb").glob("*.png"))[0]
    victim_frame = int(victim.stem)
    break_idat_crc(victim)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(sc_cli.main,
                         ["scenecapture-analysis", str(capture),
                          "-o", str(out_dir), "--light"])
    assert exc.value.code == EXIT_DROPPED_FRAMES

    printed = capsys.readouterr().out
    assert "DROPPED" in printed
    assert f"{victim_frame:06d}" in printed
    assert str(victim) in printed

    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["frames_dropped"] == 1
    assert summary["dropped_frames"] == [
        {"frame": victim_frame, "stage": "read", "path": str(victim)}
    ]
    # The count of what was analyzed and the count of what was dropped must add
    # up to what was asked for; a lane may not quietly redefine its own input.
    n_input = len(list((capture / "rgb").glob("*.png")))
    assert summary["frames_analyzed"] + summary["frames_dropped"] == n_input


@pytest.mark.skipif(not RGB_SENSOR.is_dir(), reason="rgb fixture capture absent")
def test_a_clean_capture_still_exits_zero_and_records_zero_drops(tmp_path):
    """The guard must not fire on healthy input, or it is just noise."""
    from rsforge.scenecapture import cli as sc_cli

    out_dir = tmp_path / "out"
    harness.run_lane(sc_cli.main,
                     ["scenecapture-analysis", str(RGB_SENSOR),
                      "-o", str(out_dir), "--light"])
    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["frames_dropped"] == 0
    assert "dropped_frames" not in summary


@pytest.mark.skipif(not SEG_SENSOR.is_dir(), reason="segmentation fixture absent")
def test_segmentation_reports_an_undecodable_frame_rather_than_merging_it_empty(
        tmp_path, capsys):
    """Segmentation's failure mode is different: no None, just an empty result."""
    from rsforge.segmentation import cli as seg_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(SEG_SENSOR, tmp_path / "capture")
    victim = sorted((capture / "raw").glob("*.png"))[0]
    victim_frame = int(victim.stem)
    break_idat_crc(victim)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(seg_cli.main,
                         ["segmentation-analysis", str(capture),
                          "-o", str(out_dir), "--light"])
    assert exc.value.code == EXIT_DROPPED_FRAMES

    assert "DROPPED" in capsys.readouterr().out
    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["frames_dropped"] >= 1
    assert victim_frame in [d["frame"] for d in summary["dropped_frames"]]


# ── segmentation's render stages (commit 3) ────────────────────────────────
#
# Until 2026-08-25 both segmentation render stages DISCARDED their parallel
# result lists, and their sequential loops had no guard at all: a frame whose
# overlay failed to render left no PNG, no ledger entry and a zero exit. These
# drive the SEQUENTIAL path (--workers 1) because that is the half that had
# nothing at all, and the shared guard is what makes the other half identical.

@pytest.mark.skipif(not SEG_SENSOR.is_dir(), reason="segmentation fixture absent")
def test_segmentation_records_a_frame_overlay_render_failure(
        tmp_path, capsys, monkeypatch):
    """A read that worked and a render that did not: STAGE_RENDER, named, exit 1.

    --workers 1: a monkeypatched renderer cannot cross a process boundary, so
    the parallel half of this stage is pinned by the unit test on
    ``render_frame_item`` -- which is the entry point the worker calls too.
    """
    pytest.importorskip("matplotlib")
    from rsforge.segmentation import cli as seg_cli
    from rsforge.segmentation.renderers import frames as frames_mod
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(SEG_SENSOR, tmp_path / "capture")
    all_frames = sorted(int(p_.stem) for p_ in (capture / "raw_instance").glob("*.png"))
    victim_frame = all_frames[-1]
    real = frames_mod.render_frame_instance_overlay

    def flaky(sensor_dir, frame, output_path, *a, **kw):
        if frame == victim_frame:
            raise RuntimeError("instance overlay render failed")
        return real(sensor_dir, frame, output_path, *a, **kw)

    monkeypatch.setattr(frames_mod, "render_frame_instance_overlay", flaky)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(seg_cli.main,
                         ["segmentation-analysis", str(capture), "-o", str(out_dir),
                          "--light", "--workers", "1"])
    assert exc.value.code == EXIT_DROPPED_FRAMES

    printed = capsys.readouterr().out
    assert "DROPPED" in printed
    assert f"{victim_frame:06d}" in printed

    # A render drop's frame WAS analysed and is counted; only its file is gone.
    # The read-stage sentence must not be printed for it.
    assert "still counted in the statistics" in printed, printed
    assert "accumulators" not in printed, printed

    summary = json.loads((out_dir / "_summary.json").read_text())
    mine = [d for d in summary["dropped_frames"] if d["frame"] == victim_frame]
    assert len(mine) == 1, mine
    assert mine[0]["stage"] == "render", mine
    # The path names the artifact that is MISSING -- the overlay made to fail,
    # not a sibling output that rendered fine.
    assert Path(mine[0]["path"]).name == f"{victim_frame:06d}.png", mine[0]["path"]
    assert Path(mine[0]["path"]).parent.name == "instance", mine[0]["path"]
    assert not Path(mine[0]["path"]).exists(), \
        f"recorded a path that EXISTS: {mine[0]['path']}"

    # The other frames still rendered, and the run still finished.
    assert not (out_dir / "frames" / "instance" / f"{victim_frame:06d}.png").exists()
    for f in all_frames[:-1]:
        assert (out_dir / "frames" / "instance" / f"{f:06d}.png").exists()
    assert sorted(out_dir.rglob("_frame_manifest.json")), "no manifest written"


@pytest.mark.skipif(not SEG_SENSOR.is_dir(), reason="segmentation fixture absent")
def test_segmentation_records_a_per_instance_render_failure(
        tmp_path, capsys, monkeypatch):
    """The per-instance stage fails per (instance, frame) and drops per FRAME."""
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("matplotlib")
    from rsforge.segmentation import cli as seg_cli
    from rsforge.segmentation.renderers import instances as inst_mod
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(SEG_SENSOR, tmp_path / "capture")
    all_frames = sorted(int(p_.stem) for p_ in (capture / "raw_instance").glob("*.png"))
    victim_frame = all_frames[-1]
    real_imwrite = inst_mod.cv2.imwrite

    def flaky(path, img, *a, **kw):
        if "instances" in str(path) and f"{victim_frame:06d}.png" in str(path):
            raise RuntimeError("imwrite refused the mask")
        return real_imwrite(path, img, *a, **kw)

    monkeypatch.setattr(inst_mod.cv2, "imwrite", flaky)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(seg_cli.main,
                         ["segmentation-analysis", str(capture), "-o", str(out_dir),
                          "--light", "--workers", "1", "--instance-outputs"])
    assert exc.value.code == EXIT_DROPPED_FRAMES

    printed = capsys.readouterr().out
    assert "still counted in the statistics" in printed, printed
    assert "accumulators" not in printed, printed

    summary = json.loads((out_dir / "_summary.json").read_text())
    mine = [d for d in summary["dropped_frames"] if d["frame"] == victim_frame]
    assert len(mine) == 1, mine        # one drop, however many instances failed
    assert mine[0]["stage"] == "render", mine
    assert Path(mine[0]["path"]).name == f"{victim_frame:06d}.png", mine[0]["path"]
    assert "mask" in Path(mine[0]["path"]).parts, mine[0]["path"]
    assert not Path(mine[0]["path"]).exists(), \
        f"recorded a path that EXISTS: {mine[0]['path']}"
    assert sorted(out_dir.rglob("_frame_manifest.json")), "no manifest written"


@pytest.mark.skipif(not SEG_SENSOR.is_dir(), reason="segmentation fixture absent")
@pytest.mark.parametrize("workers", ["1", "2"])
def test_segmentation_names_an_undecodable_instance_raster_once(
        tmp_path, capsys, workers):
    """A corrupt raw_instance frame fails BOTH collection and every render that
    reads it. It is named ONCE, at read -- where the fault is -- on either path.

    --instance-outputs only to keep this run the shape it had before the stage
    went opt-in (2026-08-25). It is NOT what makes "named once" meaningful: a
    failed frame contributes nothing to the accumulators (core/analysis.py),
    so it never reaches instance_pixel_counts and the per-instance stage never
    reads it. The second reader is the frames/instance overlay, which runs
    either way.
    """
    pytest.importorskip("matplotlib")
    from rsforge.segmentation import cli as seg_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(SEG_SENSOR, tmp_path / "capture")
    victim = sorted((capture / "raw_instance").glob("*.png"))[-1]
    victim_frame = int(victim.stem)
    break_idat_crc(victim)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(seg_cli.main,
                         ["segmentation-analysis", str(capture), "-o", str(out_dir),
                          "--light", "--workers", workers, "--instance-outputs"])
    assert exc.value.code == EXIT_DROPPED_FRAMES

    summary = json.loads((out_dir / "_summary.json").read_text())
    mine = [d for d in summary["dropped_frames"] if d["frame"] == victim_frame]
    assert len(mine) == 1, f"counted {len(mine)} times: {mine}"
    assert mine[0]["stage"] == "read", mine
    assert str(victim) in mine[0]["path"], mine[0]["path"]

    # The overlay that reads the corrupt raster was never written; the run
    # still finished and said so.
    assert not (out_dir / "frames" / "instance" / f"{victim_frame:06d}.png").exists()
    assert (out_dir / "_summary.json").exists()


@pytest.mark.skipif(not RGB_SENSOR.is_dir(), reason="rgb fixture capture absent")
def test_absent_frame_file_is_not_reported_as_a_drop(tmp_path):
    """ABSENT != WRONG: discovery never saw it, so it was never dropped.

    Deleting a frame shortens the discovered set; the lane processes what exists
    and reports zero drops. Only a file that is PRESENT and will not decode is a
    drop. Conflating the two would make every partial capture look corrupt.
    """
    from rsforge.scenecapture import cli as sc_cli

    capture = copy_capture(RGB_SENSOR, tmp_path / "capture")
    frames = sorted((capture / "rgb").glob("*.png"))
    if len(frames) < 3:
        pytest.skip("needs >2 frames to delete one and still run")
    frames[-1].unlink()

    out_dir = tmp_path / "out"
    harness.run_lane(sc_cli.main,
                     ["scenecapture-analysis", str(capture),
                      "-o", str(out_dir), "--light"])
    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["frames_dropped"] == 0
    assert summary["frames_analyzed"] == len(frames) - 1


# ── the other five lanes ────────────────────────────────────────────────────
#
# The wiring above is only proven for the two lanes it drives. These pin the
# rest: without them, five lanes carry a guard nothing has ever made fire, which
# is the same thing as no guard.

DEPTH_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/DepthSensor"
THERMAL_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/ThermalSensor"
CUBE_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureCubeSensor"
FLOW_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/OpticalFlowSensor"


def truncate_exr(path: Path) -> None:
    """Halve an EXR so OpenEXR cannot query its scanlines.

    EXR carries no per-chunk CRC to break, so the equivalent sabotage is a short
    file — which is also what a real interrupted write produces.
    """
    raw = path.read_bytes()
    path.write_bytes(raw[:len(raw) // 2])


def test_truncate_exr_actually_defeats_the_decoder(tmp_path):
    """The saboteur must work, or the EXR lanes below pass for the wrong reason."""
    pytest.importorskip("OpenEXR")
    if not DEPTH_SENSOR.is_dir():
        pytest.skip("depth fixture absent")
    from rsforge.depth.core import load_frame

    src = sorted((DEPTH_SENSOR / "raw").glob("*.exr"))[0]
    target = tmp_path / src.name
    shutil.copy(src, target)

    assert load_frame(target) is not None, "fixture must decode before we break it"
    truncate_exr(target)
    assert load_frame(target) is None, "sabotage did not defeat the decoder"


@pytest.mark.parametrize("lane,sensor,stream,ext,sabotage", [
    ("depth", DEPTH_SENSOR, "raw", "exr", truncate_exr),
    ("thermal", THERMAL_SENSOR, "raw", "exr", truncate_exr),
    ("flow", FLOW_SENSOR, "raw", "exr", truncate_exr),
    ("cube", CUBE_SENSOR, "rgb_PosX", "png", break_idat_crc),
])
def test_every_wired_lane_names_its_dropped_frame_and_exits_nonzero(
        lane, sensor, stream, ext, sabotage, tmp_path, capsys):
    if not (sensor / stream).is_dir():
        pytest.skip(f"{lane} fixture absent")
    if ext == "exr":
        pytest.importorskip("OpenEXR")
    pytest.importorskip("matplotlib")

    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    mains = {
        "depth": ("rsforge.depth.cli", "depth-analysis"),
        "thermal": ("rsforge.thermal.cli", "thermal-analysis"),
        "flow": ("rsforge.flow.cli", "flow-analysis"),
        "cube": ("rsforge.scenecapturecube.cli", "scenecapturecube-analysis"),
    }
    module_name, prog = mains[lane]
    module = __import__(module_name, fromlist=["main"])

    capture = copy_capture(sensor, tmp_path / "capture")
    victims = sorted((capture / stream).glob(f"*.{ext}"))
    if len(victims) < 2:
        pytest.skip(f"{lane} fixture has too few frames")
    victim = victims[0]
    victim_frame = int(victim.stem)
    sabotage(victim)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(module.main, [prog, str(capture), "-o", str(out_dir)])
    assert exc.value.code == EXIT_DROPPED_FRAMES, f"{lane} did not fail on a dropped frame"

    printed = capsys.readouterr().out
    assert "DROPPED" in printed, f"{lane} dropped a frame without saying so"
    assert f"{victim_frame:06d}" in printed, f"{lane} did not name the frame"

    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["frames_dropped"] >= 1
    assert victim_frame in [d["frame"] for d in summary["dropped_frames"]]


@pytest.mark.parametrize("workers", ["1", "2"])
@pytest.mark.skipif(not CUBE_SENSOR.is_dir(), reason="cube fixture absent")
def test_cube_drop_names_the_face_that_would_not_decode(workers, tmp_path, capsys):
    """A cube frame is six files; the drop must name WHICH one failed.

    Until 2026-08-25 the lane recorded the drop against the sensor DIRECTORY, so
    a run said "frame 000000" and left the operator to hunt six subfolders for
    the bad file. The victim here is deliberately NOT the first face in
    ``FACE_NAMES``: naming the face the loop starts at would pass on PosX alone.

    Both worker counts, because the guard must be the same one in the worker and
    in the sequential path -- which is exactly what used to depend on core count.
    """
    pytest.importorskip("matplotlib")
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES
    from rsforge.scenecapturecube import cli as cube_cli

    capture = copy_capture(CUBE_SENSOR, tmp_path / "capture")
    victims = sorted((capture / "rgb_NegZ").glob("*.png"))
    if len(victims) < 2:
        pytest.skip("cube fixture has too few frames")
    victim = victims[0]
    victim_frame = int(victim.stem)
    break_idat_crc(victim)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(cube_cli.main,
                         ["scenecapturecube-analysis", str(capture),
                          "-o", str(out_dir), "-w", workers])
    assert exc.value.code == EXIT_DROPPED_FRAMES

    printed = capsys.readouterr().out
    assert str(victim) in printed, "the console named no face"

    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["dropped_frames"] == [
        {"frame": victim_frame, "stage": "read", "path": str(victim)}
    ]


@pytest.mark.parametrize("lane,sensor,module_name,prog,stream", [
    ("scenecapture", RGB_SENSOR, "rsforge.scenecapture.cli",
     "scenecapture-analysis", "rgb"),
    ("cube", CUBE_SENSOR, "rsforge.scenecapturecube.cli",
     "scenecapturecube-analysis", "rgb_NegZ"),
])
def test_the_camera_lanes_console_path_names_its_dropped_frame(
        lane, sensor, module_name, prog, stream, tmp_path, capsys):
    """Console mode (no ``-o``) is a SECOND collect loop, and it drops too.

    Every other test here drives the pipeline. The console path is the lane's
    other sequential collector, and until 2026-08-25 it carried its own hand-
    written ``if raw is None`` -- a second spelling of the per-item rule, which
    is two behaviours waiting to drift. It now runs the same guard, and this is
    what makes that guard fail if it is removed.
    """
    if not (sensor / stream).is_dir():
        pytest.skip(f"{lane} fixture absent")
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    module = __import__(module_name, fromlist=["main"])
    capture = copy_capture(sensor, tmp_path / "capture")
    victims = sorted((capture / stream).glob("*.png"))
    if len(victims) < 2:
        pytest.skip(f"{lane} fixture has too few frames")
    victim = victims[0]
    break_idat_crc(victim)

    with pytest.raises(SystemExit) as exc:
        harness.run_lane(module.main, [prog, str(capture)])
    assert exc.value.code == EXIT_DROPPED_FRAMES, f"{lane} console mode exited 0"

    printed = capsys.readouterr().out
    assert "DROPPED" in printed, f"{lane} console mode dropped a frame silently"
    assert str(victim) in printed, f"{lane} console mode did not name the file"


DVS_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/DVSSensor"


@pytest.mark.skipif(not (DVS_SENSOR / "raw").is_dir(), reason="dvs fixture absent")
def test_dvs_viz_names_its_failed_frame_and_exits_nonzero(tmp_path, capsys):
    """dvs printed "Processed 2/3" and exited 0 — a count with no name and no teeth.

    All three halves are pinned here: the frame is NAMED on the console, the lane
    exits non-zero, and ``_summary.json`` carries the same count in
    ``frames_dropped`` (added 2026-08-18 — dvs's summary is a typed dataclass, so
    it was the one lane the 2026-08-10 drop-accounting pass missed). ``--summary``
    is on the invocation because that field only exists on a summary that is
    written; without the flag the lane writes none.
    """
    from rsforge.dvs.cli import commands as dvs_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(DVS_SENSOR, tmp_path / "capture")
    victim = sorted((capture / "raw").glob("*.csv"))[0]
    victim_frame = int(victim.stem)
    victim.write_text("garbage-not-an-event-stream\n")

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(dvs_cli.main,
                         ["dvs-analysis", "viz", str(capture / "raw"),
                          "-o", str(out_dir), "--individual", "--summary", "-q"])
    assert exc.value.code == EXIT_DROPPED_FRAMES

    printed = capsys.readouterr().out
    assert "DROPPED" in printed
    assert f"{victim_frame:06d}" in printed

    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["frames_dropped"] == 1, (
        f"the sabotaged frame is named on the console but _summary.json says "
        f"{summary['frames_dropped']} dropped")
    # Parity with the rgb/seg assertion above: §4.2 wants the NAMED list too,
    # not just a count, whenever the count is non-zero.
    assert victim_frame in [d["frame"] for d in summary["dropped_frames"]]


@pytest.mark.skipif(not (DVS_SENSOR / "raw").is_dir(), reason="dvs fixture absent")
def test_dvs_summary_command_names_its_failed_frame_and_exits_nonzero(
        tmp_path, capsys):
    """The `summary` command writes a _summary.json too, so it owes §4.2 as well.

    ``viz --summary`` and ``summary`` are two entry points onto the same
    BatchSummary; only the first was wired for drops. This one printed a single
    ``Warning: Failed to load`` line, left the frame out of every aggregate, and
    exited 0 — the same silent-short-output shape as the 2026-08-10 incident,
    one command over.
    """
    from rsforge.dvs.cli import commands as dvs_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(DVS_SENSOR, tmp_path / "capture")
    raw = capture / "raw"
    victim = sorted(raw.glob("*.csv"))[0]
    victim_frame = int(victim.stem)
    n_files = len(list(raw.glob("*.csv")))
    victim.write_text("garbage-not-an-event-stream\n")

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(dvs_cli.main,
                         ["dvs-analysis", "summary", str(raw),
                          "-o", str(out_dir)])
    assert exc.value.code == EXIT_DROPPED_FRAMES, \
        "dvs summary swallowed a frame it could not load"

    printed = capsys.readouterr().out
    assert "DROPPED" in printed
    assert f"{victim_frame:06d}" in printed

    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["frames_dropped"] == 1
    assert victim_frame in [d["frame"] for d in summary["dropped_frames"]]
    # The dropped frame is in the ledger and NOT in per_frame — the two must
    # partition the input, never overlap (a frame counted in both would make
    # this sum exceed the file count).
    assert (summary["recording_info"]["num_frames"]
            + summary["frames_dropped"]) == n_files


@pytest.mark.skipif(not (FIX / "SimpleScene").is_dir(), reason="fixture absent")
def test_splat_channels_names_the_undecodable_frame_rather_than_tracebacking(
        tmp_path, capsys):
    """The OTHER consumer of the shared loaders (plan 2026-08-25 §1, sweep).

    ``splat-channels`` reads capture frames only through
    ``common/capture_reader``, so the 2026-08-25 read path hands it
    ``FrameDecodeError`` -- a type its ``except ValueError`` did not catch. The
    fault must reach the user as a NAMED file and a non-zero exit, not as a
    traceback. Splat keeps no per-frame ledger (a channel is an aggregate over
    frames), so unlike fusion it fails the whole run; what is guarded here is
    that it does so legibly.
    """
    from rsforge.splat import channels_cli, seed_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(FIX / "SimpleScene", tmp_path / "capture")
    seed_out = tmp_path / "seed"
    harness.run_lane(seed_cli.main,
                     ["splat-seed", str(capture), "-o", str(seed_out),
                      "--voxel-cm", "20", "--stride", "4"])

    victim = sorted((capture / "SensorSystem" / "BP_TestSensor"
                     / "SceneCaptureSensor" / "rgb").glob("*.png"))[0]
    break_idat_crc(victim)

    with pytest.raises(SystemExit) as exc:
        harness.run_lane(channels_cli.main,
                         ["splat-channels", str(capture), "--ply",
                          str(seed_out / "seed.ply"), "-o", str(tmp_path / "ch"),
                          "--channels", "rgb"])
    assert exc.value.code == EXIT_DROPPED_FRAMES
    err = capsys.readouterr().err
    assert "decode error:" in err, err
    assert str(victim) in err, err


# ── a metadata JSON that will not decode ────────────────────────────────────
#
# Sibling of the corrupt-image cases above, one file type over. Every lane
# builds its `_frame_manifest.json` rows from per-frame metadata AFTER rendering
# and BEFORE `_summary.json`. Once an undecodable metadata file started raising
# (2026-08-25, `load_frame_metadata`), that raise landed exactly there: a
# finished render lost its manifests, its summary and its drop ledger -- PNGs on
# disk and nothing saying the run completed. Before that it silently produced a
# row with a null timestamp, which reads as "this lane has no metadata".
# These pin the third answer: the frame is NAMED, gets no row, and its rendered
# output stays on disk.

def truncate_metadata(path: Path) -> None:
    """Halve the JSON: present on disk, undecodable, retry cannot help."""
    raw = path.read_bytes()
    path.write_bytes(raw[:len(raw) // 2])


def test_truncate_metadata_actually_defeats_the_loader(tmp_path):
    """The saboteur must work, or every lane below passes for the wrong reason."""
    from rsforge.common.config import load_frame_metadata
    from rsforge.common.frame_drops import FrameDecodeError

    src = sorted((RGB_SENSOR / "metadata").glob("*.json"))[-1]
    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir()
    target = meta_dir / src.name
    shutil.copy(src, target)
    frame = int(target.stem)

    assert load_frame_metadata(tmp_path, frame) is not None
    truncate_metadata(target)
    with pytest.raises(FrameDecodeError):
        load_frame_metadata(tmp_path, frame)


@pytest.mark.parametrize("lane,sensor,module_name,prog,extra,needs_exr", [
    ("scenecapture", RGB_SENSOR, "rsforge.scenecapture.cli",
     "scenecapture-analysis", ["--light"], False),
    # BOTH worker counts for segmentation and flow: --workers 1 takes the
    # SEQUENTIAL collect, --workers 2 the parallel one, and until 2026-08-25
    # only the parallel half survived a metadata file that would not decode
    # (the sequential collectors read metadata outside their guard, or had no
    # guard at all). One shared guard per lane is what makes the two identical,
    # so both are pinned.
    pytest.param("segmentation", SEG_SENSOR, "rsforge.segmentation.cli",
                 "segmentation-analysis", ["--light", "--workers", "1"], False,
                 id="segmentation-w1"),
    pytest.param("segmentation", SEG_SENSOR, "rsforge.segmentation.cli",
                 "segmentation-analysis", ["--light", "--workers", "2"], False,
                 id="segmentation-w2"),
    ("depth", DEPTH_SENSOR, "rsforge.depth.cli", "depth-analysis", [], True),
    ("thermal", THERMAL_SENSOR, "rsforge.thermal.cli",
     "thermal-analysis", [], True),
    pytest.param("flow", FLOW_SENSOR, "rsforge.flow.cli", "flow-analysis",
                 ["--workers", "1"], True, id="flow-w1"),
    pytest.param("flow", FLOW_SENSOR, "rsforge.flow.cli", "flow-analysis",
                 ["--workers", "2"], True, id="flow-w2"),
    ("cube", CUBE_SENSOR, "rsforge.scenecapturecube.cli",
     "scenecapturecube-analysis", [], False),
])
def test_every_wired_lane_survives_an_undecodable_metadata_file(
        lane, sensor, module_name, prog, extra, needs_exr, tmp_path, capsys):
    if not sensor.is_dir():
        pytest.skip(f"{lane} fixture absent")
    if needs_exr:
        pytest.importorskip("OpenEXR")
    pytest.importorskip("matplotlib")

    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    module = __import__(module_name, fromlist=["main"])
    capture = copy_capture(sensor, tmp_path / "capture")

    # The LAST metadata frame: every lane's start_frame differs (depth 1,
    # thermal 2, segmentation 10, cube 0) and scenecapture's manifested stream
    # is temporal_diff, which has no output for the first frame.
    victim = sorted((capture / "metadata").glob("*.json"))[-1]
    victim_frame = int(victim.stem)
    truncate_metadata(victim)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(module.main,
                         [prog, str(capture), "-o", str(out_dir)] + extra)
    assert exc.value.code == EXIT_DROPPED_FRAMES, \
        f"{lane} did not exit on a dropped frame"

    printed = capsys.readouterr().out
    assert "DROPPED" in printed, f"{lane} dropped a frame without saying so"
    assert f"{victim_frame:06d}" in printed, f"{lane} did not name the frame"

    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["frames_dropped"] >= 1
    mine = [d for d in summary["dropped_frames"] if d["frame"] == victim_frame]
    # Named ONCE. A lane that also reads metadata during collection (segmentation)
    # reaches this frame twice; record_unique is what keeps it one drop.
    assert len(mine) == 1, f"{lane} counted the frame {len(mine)} times: {mine}"
    assert mine[0]["stage"] == "read"
    assert str(victim) in mine[0]["path"], mine[0]["path"]

    # The manifests are WRITTEN (the run finished) and carry no row for the frame.
    manifests = sorted(out_dir.rglob("_frame_manifest.json"))
    assert manifests, f"{lane} wrote no manifest at all"
    for m in manifests:
        data = json.loads(m.read_text())
        assert victim_frame not in [r["frame_number"] for r in data["frames"]], \
            f"{m} kept a row for {victim_frame}"
        assert str(victim_frame) not in data["frame_map"], f"{m} frame_map"

    # ...and the frame's own rendered output is on disk. That is the point: the
    # render finished, only its metadata was unreadable.
    assert list(out_dir.rglob(f"{victim_frame:06d}.png")), \
        f"{lane} lost the rendered output for {victim_frame}"


LIDAR_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/LiDARSensor"


@pytest.mark.skipif(not (LIDAR_SENSOR / "raw").is_dir(), reason="lidar fixture absent")
def test_lidar_manifest_records_and_omits_an_undecodable_metadata_frame(tmp_path):
    """lidar builds its own sweep-expanding rows, so it needs the same rule.

    Driven at the builder rather than through the CLI: this pins the manifest
    JOIN's own read in isolation -- one row omitted, one drop recorded, the
    rendered report still on disk -- with no pipeline around it to attribute the
    drop to. The collection-phase read ABOVE it (``_build_lidar_frame_map`` ->
    ``group_frames_by_sweep``) was unguarded when this test was written and is
    now guarded by the same rule (commit 3b); the end-to-end consequence of that
    is pinned by
    ``test_lidar_run_completes_around_a_persistently_corrupt_metadata_file``.
    """
    from rsforge.lidar.analyze import _write_lidar_manifest
    from rsforge.common.frame_drops import DropLedger

    capture = copy_capture(LIDAR_SENSOR, tmp_path / "capture")
    frames = sorted(int(p.stem) for p in (capture / "metadata").glob("*.json"))
    victim = capture / "metadata" / f"{frames[-1]:06d}.json"
    truncate_metadata(victim)

    items_subdir = tmp_path / "out" / "frames"
    items_subdir.mkdir(parents=True)
    for fn in frames:
        (items_subdir / f"{fn:06d}.png").write_bytes(b"\x89PNG\r\n")

    dropped = DropLedger()
    _write_lidar_manifest(str(capture), str(items_subdir), "frame", "raw",
                          frames, source_frames=[], dropped=dropped)

    data = json.loads((items_subdir / "_frame_manifest.json").read_text())
    assert [r["frame_number"] for r in data["frames"]] == frames[:-1]
    assert str(frames[-1]) not in data["frame_map"]
    assert dropped.drops == [(frames[-1], "read", str(victim))]
    # ...and the rendered report for that frame is still on disk.
    assert (items_subdir / f"{frames[-1]:06d}.png").is_file()


@pytest.mark.skipif(not (LIDAR_SENSOR / "raw").is_dir(), reason="lidar fixture absent")
def test_lidar_reports_the_manifest_drop_and_exits_nonzero(tmp_path, capsys):
    """The lane end of it: a drop recorded in the manifest pass is a lane failure.

    ``load_frame_metadata`` is patched in ``lidar.analyze`` only -- both
    ``load_frame`` and ``group_frames_by_sweep`` hold their own reference in
    ``lidar.core.data``, so this reproduces exactly the TRANSIENT shape (every
    earlier read fine, the manifest join's read poisoned) and nothing else. The
    persistent shape, which reaches the collection phase first, is pinned by
    ``test_lidar_run_completes_around_a_persistently_corrupt_metadata_file``.

    The exit is now the CLI's, after ``run_pipeline`` has run every step and
    written ``pipeline_config.json``; asserted here so the transient path cannot
    quietly regain a private exit of its own.
    """
    pytest.importorskip("matplotlib")

    # The manifest join reads through common.manifest.frame_time_and_pose
    # since 2026-09-25 (the per-frame rule shared with build_frame_rows), so
    # THAT module's binding is the one to poison.
    from rsforge.common import manifest as manifest_mod
    from rsforge.lidar import cli as lidar_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES, FrameDecodeError

    capture = copy_capture(LIDAR_SENSOR, tmp_path / "capture")
    frames = sorted(int(p.stem) for p in (capture / "metadata").glob("*.json"))
    victim_frame = frames[-1]
    victim = capture / "metadata" / f"{victim_frame:06d}.json"

    real = manifest_mod.load_frame_metadata

    def poisoned(sensor_dir, frame, metadata_subfolder="metadata"):
        if int(frame) == victim_frame:
            raise FrameDecodeError(f"{victim} will not decode", victim)
        return real(sensor_dir, frame, metadata_subfolder)

    manifest_mod.load_frame_metadata = poisoned
    out_dir = tmp_path / "out"
    try:
        # The same invocation the lidar golden pins, so the manifest this asserts
        # on is the one the lane actually ships (analyze-on-raw draws no per-item
        # report at all, so it manifests nothing).
        with pytest.raises(SystemExit) as exc:
            harness.run_lane(lidar_cli.main,
                             ["lidar-analysis", "run", str(capture),
                              "-o", str(out_dir), "--world", "--per-sweep",
                              "--report", "--quiet"])
    finally:
        manifest_mod.load_frame_metadata = real

    assert exc.value.code == EXIT_DROPPED_FRAMES
    printed = capsys.readouterr().out
    assert "DROPPED" in printed
    assert f"{victim_frame:06d}" in printed

    manifests = sorted(out_dir.rglob("_frame_manifest.json"))
    assert manifests, "lidar wrote no manifest at all"
    for m in manifests:
        data = json.loads(m.read_text())
        assert victim_frame not in [r["frame_number"] for r in data["frames"]]
        assert str(victim_frame) not in data["frame_map"]
        # The sweep→source expansion survives: the other source frames are here.
        assert [r["frame_number"] for r in data["frames"]] == frames[:-1]
    # The sweep image the dropped frame contributed to is still on disk...
    assert list((out_dir / "sweeps").glob("*.png"))
    # ...and the pipeline still finished writing itself down.
    assert (out_dir / "pipeline_config.json").is_file()


# ── commit 3b: lidar's collection phase, and the exit that skipped export ────
#
# The three shapes commit 2b named as STILL OPEN. Each is pinned end-to-end
# through the CLI rather than at a helper, because the defects were in the
# ARRANGEMENT (which function reads what, and where the exit fires), and a pin
# on a helper stays green when the arrangement moves.

def _lidar_run_argv(capture, out_dir):
    """The pinned `lidar run` invocation, plus an export step.

    ``--export ply`` is what makes shape B visible: the export step and
    ``pipeline_config.json`` come AFTER analyze, so an exit inside ``run_analyze``
    silently skipped both.
    """
    return ["lidar-analysis", "run", str(capture), "-o", str(out_dir),
            "--world", "--per-sweep", "--report", "--export", "ply", "--quiet"]


def _npz_point_count(path):
    import numpy as np
    with np.load(path) as f:
        return len(f["x"])


@pytest.mark.skipif(not (LIDAR_SENSOR / "raw").is_dir(), reason="lidar fixture absent")
def test_lidar_run_completes_around_a_persistently_corrupt_metadata_file(tmp_path, capsys):
    """A frame whose metadata will not decode costs that frame, and nothing else.

    Before commit 3b this run did not reach any of these assertions: the process
    step's ``group_frames_by_sweep`` read every source frame's metadata with no
    guard at all, so the lane tracebacked out of step 1.

    What the frame costs: its points are absent from its sweep's merged .npz (a
    point cloud placed with an unknown world transform is fabricated geometry)
    and it has no manifest row. What it does NOT cost: the other sweep, the
    rendered PNGs, the export, or ``pipeline_config.json``.
    """
    pytest.importorskip("matplotlib")
    from rsforge.lidar import cli as lidar_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    # The control: the same run on an intact copy, for the point counts to
    # differ FROM. Without it "smaller" has no reference and the assertion
    # cannot fail in the direction the bug points.
    healthy = copy_capture(LIDAR_SENSOR, tmp_path / "healthy")
    healthy_out = tmp_path / "healthy_out"
    harness.run_lane(lidar_cli.main, _lidar_run_argv(healthy, healthy_out))
    capsys.readouterr()

    capture = copy_capture(LIDAR_SENSOR, tmp_path / "capture")
    # Frame 3 is in sweep 1 (sweep 0 = frames 0,1), so sweep 0 must stay whole.
    victim_frame = 3
    victim = capture / "metadata" / f"{victim_frame:06d}.json"
    truncate_metadata(victim)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(lidar_cli.main, _lidar_run_argv(capture, out_dir))
    assert exc.value.code == EXIT_DROPPED_FRAMES

    # The dropped frame's points are not in the sweep it belonged to...
    assert (_npz_point_count(out_dir / "processed" / "sweep_000001.npz")
            < _npz_point_count(healthy_out / "processed" / "sweep_000001.npz"))
    # ...and the sweep it did not belong to is byte-for-byte as many points.
    assert (_npz_point_count(out_dir / "processed" / "sweep_000000.npz")
            == _npz_point_count(healthy_out / "processed" / "sweep_000000.npz"))

    # The render finished.
    assert sorted(p.name for p in (out_dir / "sweeps").glob("*.png")) == \
        sorted(p.name for p in (healthy_out / "sweeps").glob("*.png"))

    # The manifest was written and carries no row for the frame.
    manifest = out_dir / "sweeps" / "_frame_manifest.json"
    assert manifest.is_file(), "no manifest: the lane died before describing its output"
    data = json.loads(manifest.read_text())
    assert victim_frame not in [r["frame_number"] for r in data["frames"]]
    assert str(victim_frame) not in data["frame_map"]

    # Shape B: the steps AFTER analyze still ran.
    assert sorted(p.name for p in (out_dir / "export").glob("*.ply")) == \
        sorted(p.name for p in (healthy_out / "export").glob("*.ply")), \
        "export was skipped -- the exit still fires inside run_analyze"
    assert (out_dir / "pipeline_config.json").is_file(), \
        "pipeline_config.json was skipped -- the exit still fires inside run_analyze"

    printed = capsys.readouterr().out
    # Shape C: the denominator is SOURCE frames (4), not sweeps (2).
    assert "DROPPED 1 of 4 frames" in printed, printed
    # Named ONCE, at stage read: the process step and the analyze step both meet
    # this frame; record_unique is what keeps it one drop.
    assert f"    frame {victim_frame:06d}  read   {victim}" in printed, printed
    assert printed.count(str(victim)) == 1, printed


@pytest.mark.skipif(not (LIDAR_SENSOR / "raw").is_dir(), reason="lidar fixture absent")
def test_lidar_analyze_writes_its_manifest_before_the_cli_exits(tmp_path, capsys):
    """Shape B for a standalone sub-command: the step finishes, the CLI exits.

    The metadata is broken AFTER a clean ``process``, so the only step that meets
    the corrupt file is ``analyze`` -- which isolates its own exit path from the
    pipeline's. Its sweep manifest re-reads every SOURCE frame's metadata through
    ``group_frames_by_sweep``; before commit 3b that read was unguarded and above
    the try, so the sweep PNGs it had just drawn got no manifest describing them
    (the D4 shape) and the exit never happened at all.
    """
    pytest.importorskip("matplotlib")
    from rsforge.lidar import cli as lidar_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(LIDAR_SENSOR, tmp_path / "capture")
    out_dir = tmp_path / "out"
    harness.run_lane(lidar_cli.main,
                     ["lidar-analysis", "process", str(capture),
                      "-o", str(out_dir), "--world", "--per-sweep"])
    capsys.readouterr()

    victim_frame = 3
    victim = capture / "metadata" / f"{victim_frame:06d}.json"
    truncate_metadata(victim)

    with pytest.raises(SystemExit) as exc:
        harness.run_lane(lidar_cli.main,
                         ["lidar-analysis", "analyze", str(capture),
                          "-o", str(out_dir), "--report", "--quiet"])
    assert exc.value.code == EXIT_DROPPED_FRAMES

    manifest = out_dir / "sweeps" / "_frame_manifest.json"
    assert manifest.is_file(), "the manifest is written BEFORE the exit, or not at all"
    data = json.loads(manifest.read_text())
    assert [r["frame_number"] for r in data["frames"]] == [0, 1, 2]

    printed = capsys.readouterr().out
    assert "DROPPED 1 of 4 frames" in printed, printed
    assert f"    frame {victim_frame:06d}  read   {victim}" in printed, printed


@pytest.mark.skipif(not (LIDAR_SENSOR / "raw").is_dir(), reason="lidar fixture absent")
def test_group_frames_by_sweep_excludes_and_records_an_unreadable_frame(tmp_path):
    """A frame whose sweep_id cannot be read cannot be PLACED in a sweep.

    Bucketing it into sweep 0 -- what the unguarded version did, because
    ``if meta:`` is false for a raise it never caught -- merges its points into
    a sweep it does not belong to.
    """
    from rsforge.lidar.core.data import group_frames_by_sweep, discover_csv_frames
    from rsforge.common.frame_drops import DropLedger

    capture = copy_capture(LIDAR_SENSOR, tmp_path / "capture")
    victim = capture / "metadata" / "000003.json"
    truncate_metadata(victim)

    dropped = DropLedger()
    sweeps = group_frames_by_sweep(str(capture), discover_csv_frames(str(capture)),
                                   dropped=dropped)

    placed = sorted(fn for frames in sweeps.values() for fn, _ in frames)
    assert placed == [0, 1, 2], f"frame 3 was placed anyway: {sweeps}"
    assert dropped.drops == [(3, "read", str(victim))]


@pytest.mark.skipif(not (LIDAR_SENSOR / "raw").is_dir(), reason="lidar fixture absent")
def test_group_frames_by_sweep_keeps_metadata_less_frames_in_sweep_zero(tmp_path):
    """ABSENT != WRONG: no metadata file is still sweep 0, exactly as before."""
    from rsforge.lidar.core.data import group_frames_by_sweep, discover_csv_frames
    from rsforge.common.frame_drops import DropLedger

    capture = copy_capture(LIDAR_SENSOR, tmp_path / "capture")
    (capture / "metadata" / "000003.json").unlink()

    dropped = DropLedger()
    sweeps = group_frames_by_sweep(str(capture), discover_csv_frames(str(capture)),
                                   dropped=dropped)

    assert 3 in [fn for fn, _ in sweeps[0]]
    assert dropped.drops == []


def test_group_frames_by_sweep_requires_a_ledger():
    """No default: a caller with no ledger has to make one. There is no silent path."""
    from rsforge.lidar.core.data import group_frames_by_sweep

    with pytest.raises(TypeError):
        group_frames_by_sweep("/nonexistent", [])


@pytest.mark.skipif(not (LIDAR_SENSOR / "raw").is_dir(), reason="lidar fixture absent")
def test_process_sweep_excludes_a_frame_it_cannot_place(tmp_path):
    """The sweep merge's OWN guard, pinned directly because nothing else reaches it.

    ``group_frames_by_sweep`` runs first and already excludes a persistently
    corrupt frame, so the end-to-end test cannot redden this branch -- what
    reaches here is the TRANSIENT shape this module exists for (the 2026-08-10 incident): the
    grouping's read succeeded, the world-transform's read did not. Driving
    ``_process_sweep`` directly is the only way to show the guard can fail.

    The assertion is on the .npz ON DISK, not on the returned count: it is the
    merged file that a downstream consumer reads, and a frame kept with an
    unknown transform would be fabricated geometry sitting in it.
    """
    import numpy as np
    from rsforge.lidar.process import _process_sweep

    capture = copy_capture(LIDAR_SENSOR, tmp_path / "capture")
    # Frames 2 and 3 are sweep 1 in the fixture.
    sweep_frames = [(fn, str(capture / "raw" / f"{fn:06d}.csv")) for fn in (2, 3)]
    out_path = tmp_path / "sweep.npz"

    whole = _process_sweep(str(capture), sweep_frames, str(out_path), True, None)
    assert whole["failures"] == [] and whole["n_frames"] == 2

    victim = capture / "metadata" / "000003.json"
    truncate_metadata(victim)
    short = _process_sweep(str(capture), sweep_frames, str(out_path), True, None)

    assert short["n_frames"] == 1
    assert short["n_points"] < whole["n_points"]
    with np.load(out_path) as f:
        assert len(f["x"]) == short["n_points"], "the file still holds the dropped frame"
    assert [f["frame"] for f in short["failures"]] == [3]
    assert short["failures"][0]["error_path"] == str(victim)


# ── commit 3b, review round: range scoping and CSV decode failures ──────────

def overwrite_with_garbage(path: Path) -> None:
    """Present on disk, and not a CSV at all. Random bytes, not a truncation."""
    path.write_bytes(bytes(range(256)) * 12)


def make_header_only(path: Path) -> None:
    """A CSV with its header row and no data. The truncated-capture shape."""
    path.write_text(path.read_text().splitlines()[0] + "\n")


def test_the_csv_saboteurs_actually_defeat_the_loader(tmp_path):
    """Both saboteurs must work, or the two tests below pass for the wrong reason."""
    from rsforge.lidar.core.data import load_csv
    from rsforge.common.frame_drops import FrameDecodeError

    src = sorted((LIDAR_SENSOR / "raw").glob("*.csv"))[0]
    for saboteur in (overwrite_with_garbage, make_header_only):
        target = tmp_path / f"{saboteur.__name__}.csv"
        shutil.copy(src, target)
        assert len(load_csv(target)["x"]) > 0, "fixture must load before we break it"
        saboteur(target)
        with pytest.raises(FrameDecodeError) as exc:
            load_csv(target)
        assert str(target) in exc.value.path


@pytest.mark.skipif(not (LIDAR_SENSOR / "raw").is_dir(), reason="lidar fixture absent")
@pytest.mark.parametrize("flags,victim_frame,expected_sweep", [
    (["--max-frames", "2"], 3, "sweep_000000.npz"),
    (["--start-frame", "2"], 0, "sweep_000001.npz"),
])
def test_lidar_run_never_drops_a_frame_outside_the_requested_range(
        tmp_path, capsys, flags, victim_frame, expected_sweep):
    """A run scoped away from a corrupt frame is COMPLETE, and must say so.

    The manifest join used to re-discover all of ``raw/`` for itself and the
    report denominator counted the whole capture, so ``--max-frames 2`` over a
    capture whose 4th frame is corrupt produced every output it was asked for
    and then exited 1 saying ``DROPPED 1 of 4 frames``. A false alarm is worse
    than no alarm: it trains the reader to ignore the real ones.
    """
    pytest.importorskip("matplotlib")
    from rsforge.lidar import cli as lidar_cli

    capture = copy_capture(LIDAR_SENSOR, tmp_path / "capture")
    truncate_metadata(capture / "metadata" / f"{victim_frame:06d}.json")

    out_dir = tmp_path / "out"
    # No pytest.raises: harness.run_lane re-raises any non-zero exit, so this
    # line failing IS the assertion that the run exited 0.
    harness.run_lane(lidar_cli.main,
                     ["lidar-analysis", "run", str(capture), "-o", str(out_dir),
                      "--world", "--per-sweep", "--report", "--quiet"] + flags)

    printed = capsys.readouterr().out
    assert "DROPPED" not in printed, printed
    assert (out_dir / "processed" / expected_sweep).is_file()
    assert (out_dir / "pipeline_config.json").is_file()


@pytest.mark.skipif(not (LIDAR_SENSOR / "raw").is_dir(), reason="lidar fixture absent")
@pytest.mark.parametrize("saboteur", [overwrite_with_garbage, make_header_only])
def test_lidar_records_an_undecodable_csv_at_read_naming_the_csv(
        tmp_path, capsys, saboteur):
    """A source CSV that will not decode is a READ drop naming the CSV.

    Two shapes, one rule. Unparseable bytes used to escape ``load_csv`` as a
    bare pandas error, get caught by the worker's guard with no ``error_path``,
    and land at stage RENDER naming the sweep ``.npz`` -- a file that IS on
    disk. A header-only CSV was worse: it parsed, yielded a legal zero-point
    frame, and the lane exited 0. That is the 2026-08-10 shape exactly.
    """
    pytest.importorskip("matplotlib")
    from rsforge.lidar import cli as lidar_cli
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(LIDAR_SENSOR, tmp_path / "capture")
    victim_frame = 3
    victim = capture / "raw" / f"{victim_frame:06d}.csv"
    saboteur(victim)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(lidar_cli.main,
                         ["lidar-analysis", "run", str(capture), "-o", str(out_dir),
                          "--world", "--per-sweep", "--report", "--quiet"])
    assert exc.value.code == EXIT_DROPPED_FRAMES

    printed = capsys.readouterr().out
    assert f"    frame {victim_frame:06d}  read   {victim}" in printed, printed
    assert "DROPPED 1 of 4 frames" in printed, printed

    # The frame's SWEEP is still written, from the frame that did decode.
    import numpy as np
    with np.load(out_dir / "processed" / "sweep_000001.npz") as f:
        assert len(f["x"]) > 0
    # ...and the frame that contributed nothing to it has no row pointing there.
    data = json.loads((out_dir / "sweeps" / "_frame_manifest.json").read_text())
    assert victim_frame not in [r["frame_number"] for r in data["frames"]]
    assert str(victim_frame) not in data["frame_map"]
