"""The temporal-diff pass is parallel over contiguous blocks — prove the seam.

Pass 2 of the scenecapture lane was single-threaded until 2026-08-13 on the
reading that "a diff needs its predecessor" forbids parallelism. It forbids only
the per-frame work shape; a contiguous BLOCK needs exactly one frame from outside
itself, read once inside the worker. See ``pipeline.py``'s pass-2 comment.

Why these tests and not the goldens: ``tests/characterization/test_rgb.py`` pins
the file TREE (``rgb_ss``/``rgb_mcx``/``rgb_mcy``). A block-boundary bug that
diffs a frame against the WRONG predecessor writes the same filenames with the
wrong pixels and ships GREEN through every golden. The bytes are the guard, and
the fixture captures are three frames long — too short to put a boundary
anywhere interesting — so these build a longer capture at test time.
"""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from tests.characterization import harness
from tests.test_lane_drop_reporting import break_idat_crc

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
RGB_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureSensor"

N_FRAMES = 13
#: Worker counts to cross-check. 1 is the reference (one block, no seam at all);
#: N_FRAMES makes every single frame its own block, so every frame but the first
#: is a boundary — the harshest arrangement the splitter can produce.
WORKER_COUNTS = [1, 2, 3, 4, 5, 7, N_FRAMES]


def build_capture(dest: Path, n_frames: int = N_FRAMES) -> Path:
    """A synthetic scenecapture capture whose frames share no content.

    Independent per-frame noise is deliberate: with a gradient or a moving shape,
    ``absdiff(i, i-1)`` and ``absdiff(i, i-2)`` can look similar enough that a
    wrong-predecessor bug survives a byte comparison by luck. With independent
    noise, any predecessor but the right one changes every pixel.
    """
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    rgb = dest / "rgb"
    rgb.mkdir(parents=True)
    for i in range(1, n_frames + 1):
        rng = np.random.default_rng(i)
        img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        assert cv2.imwrite(str(rgb / f"{i:06d}.png"), img)
    config = RGB_SENSOR / "sensor_config.json"
    if config.is_file():
        shutil.copy(config, dest / "sensor_config.json")
    return dest


def diff_hashes(out_dir: Path) -> dict:
    d = out_dir / "frames" / "temporal_diff"
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.glob("*.png"))}


def run_lane(capture: Path, out_dir: Path, workers: int):
    from rsforge.scenecapture import cli as sc_cli
    harness.run_lane(sc_cli.main,
                     ["scenecapture-analysis", str(capture), "-o", str(out_dir),
                      "--light", "-q", "-w", str(workers)])


# ── the splitter ────────────────────────────────────────────────────────────

def test_split_blocks_are_contiguous_and_lose_nothing():
    from rsforge.scenecapture.pipeline import split_blocks

    items = list(range(13))
    for n in range(1, 20):
        blocks = split_blocks(items, n)
        assert [x for b in blocks for x in b] == items, f"n={n} reordered or lost items"
        assert all(blocks), f"n={n} produced an empty block"
        assert len(blocks) == min(n, len(items)), f"n={n} wrong block count"
        sizes = [len(b) for b in blocks]
        assert max(sizes) - min(sizes) <= 1, f"n={n} split unevenly: {sizes}"


def test_split_blocks_handles_a_single_item_and_an_empty_list():
    from rsforge.scenecapture.pipeline import split_blocks

    assert split_blocks([7], 8) == [[7]]
    assert split_blocks([], 4) == []


# ── the bytes ───────────────────────────────────────────────────────────────

@pytest.mark.skipif(not RGB_SENSOR.is_dir(), reason="rgb fixture capture absent")
def test_diff_pngs_are_byte_identical_at_every_worker_count(tmp_path):
    """The load-bearing test: worker count must not touch a single output byte.

    A wrong predecessor at a block boundary is invisible to the goldens and to
    ``frames_dropped``; it shows up here and nowhere else.
    """
    capture = build_capture(tmp_path / "capture")

    reference = None
    for w in WORKER_COUNTS:
        out_dir = tmp_path / f"out_w{w}"
        run_lane(capture, out_dir, w)
        hashes = diff_hashes(out_dir)
        assert len(hashes) == N_FRAMES - 1, (
            f"workers={w}: expected {N_FRAMES - 1} diff frames, got {len(hashes)}")
        assert f"{1:06d}.png" not in hashes, "the first frame has no predecessor"
        if reference is None:
            reference = hashes
        else:
            assert hashes == reference, f"workers={w} produced different diff bytes"


@pytest.mark.skipif(not RGB_SENSOR.is_dir(), reason="rgb fixture capture absent")
def test_the_real_fixture_is_byte_identical_across_worker_counts(tmp_path):
    """Same guard on the committed fixture, so the real capture shape is covered."""
    reference = None
    for w in (1, 2, 3):
        out_dir = tmp_path / f"out_w{w}"
        run_lane(RGB_SENSOR, out_dir, w)
        hashes = diff_hashes(out_dir)
        assert hashes, "fixture produced no temporal_diff frames"
        if reference is None:
            reference = hashes
        else:
            assert hashes == reference, f"workers={w} produced different diff bytes"


# ── the seam under sabotage ─────────────────────────────────────────────────

@pytest.mark.skipif(not RGB_SENSOR.is_dir(), reason="rgb fixture capture absent")
def test_a_frame_broken_exactly_at_a_block_boundary_is_named_ONCE(tmp_path):
    """Sabotage where the parallel shape actually differs from the serial one.

    The boundary frame is read TWICE — once by the block that owns it, once as
    the next block's read-ahead — so the failure is reported twice and must be
    recorded once. A ledger that took both would report one bad frame as two
    drops, and ``frames_analyzed + frames_dropped`` would stop adding up.
    """
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES
    from rsforge.scenecapture.pipeline import split_blocks

    workers = 4
    capture = build_capture(tmp_path / "capture")
    frame_numbers = list(range(1, N_FRAMES + 1))
    blocks = split_blocks(frame_numbers, workers)
    assert len(blocks) > 1, "need at least one boundary to test one"
    victim_frame = blocks[0][-1]          # last frame of block 0 == block 1's read-ahead
    first_of_next = blocks[1][0]
    victim = capture / "rgb" / f"{victim_frame:06d}.png"
    break_idat_crc(victim)

    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        run_lane(capture, out_dir, workers)
    assert exc.value.code == EXIT_DROPPED_FRAMES

    summary = json.loads((out_dir / "_summary.json").read_text())
    assert summary["frames_dropped"] == 1, (
        f"boundary frame {victim_frame} counted "
        f"{summary['frames_dropped']} times, not once")
    assert summary["dropped_frames"] == [
        {"frame": victim_frame, "stage": "read", "path": str(victim)}]
    assert summary["frames_analyzed"] + summary["frames_dropped"] == N_FRAMES

    # A diff needs its predecessor, so the broken frame costs TWO diffs — its own
    # and the first frame of the next block, across the seam. Serial did the same.
    names = set(diff_hashes(out_dir))
    assert f"{victim_frame:06d}.png" not in names
    assert f"{first_of_next:06d}.png" not in names
    assert len(names) == N_FRAMES - 1 - 2


@pytest.mark.skipif(not RGB_SENSOR.is_dir(), reason="rgb fixture capture absent")
def test_a_broken_boundary_frame_costs_the_same_diffs_at_every_worker_count(tmp_path):
    """Whatever the drop costs, it must cost it identically however work is split."""
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    victim_frame = 6
    reference = None
    for w in WORKER_COUNTS:
        capture = build_capture(tmp_path / f"capture_w{w}")
        break_idat_crc(capture / "rgb" / f"{victim_frame:06d}.png")
        out_dir = tmp_path / f"out_w{w}"
        with pytest.raises(SystemExit) as exc:
            run_lane(capture, out_dir, w)
        assert exc.value.code == EXIT_DROPPED_FRAMES

        summary = json.loads((out_dir / "_summary.json").read_text())
        assert summary["frames_dropped"] == 1, f"workers={w} miscounted the drop"
        names = sorted(diff_hashes(out_dir))
        if reference is None:
            reference = names
        else:
            assert names == reference, f"workers={w} lost a different set of diffs"
    assert f"{victim_frame:06d}.png" not in reference
    assert f"{victim_frame + 1:06d}.png" not in reference
