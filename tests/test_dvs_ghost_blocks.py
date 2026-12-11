"""The ghost-trail pass is parallel over contiguous blocks — prove the warm-up.

The surface decays across frames, which read as "therefore sequential" until
2026-08-13. It is not: the stamp is a max, not a sum, so the surface has a closed
form and a BOUNDED look-back reproduces it exactly. See the module docstring of
``rsforge.dvs.visualizers.ghost_trail``.

Why bytes and not the golden: ``tests/characterization/test_dvs.py`` pins the file
TREE. A warm-up one frame too short writes the same filenames with
subtly wrong pixels and ships GREEN — the identical blind spot was MEASURED on
``test_rgb.py`` during 2d8c844, which passed 3/3 under a deliberate
wrong-predecessor sabotage. The committed dvs fixture is three frames long, far
too short to put a block boundary anywhere interesting, so these build a longer
capture at test time.
"""
import hashlib
import types
from pathlib import Path

import numpy as np
import pytest

from rsforge.dvs.visualizers.ghost_trail import (
    ghost_warmup_frames, plan_ghost_blocks, render_ghost_trail)

W, H = 64, 48
N_FRAMES = 60
#: decay 0.5 keeps the window short (W=8) so a 60-frame capture can still afford
#: several blocks; the CLI default 0.85 needs 33 and would collapse to serial here.
FAST_DECAY = 0.5
WORKER_COUNTS = [1, 2, 3, 4, 6]


def build_capture(dest: Path, n_frames: int = N_FRAMES, density: float = 0.02):
    """Synthetic DVS CSVs. Sparse independent events, like a real event stream."""
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    entries = []
    for i in range(1, n_frames + 1):
        n = max(1, int(density * W * H))
        x = rng.integers(0, W, n)
        y = rng.integers(0, H, n)
        t = np.sort(rng.integers(0, 10 ** 9, n))
        p = rng.integers(0, 2, n)
        path = dest / f"{i:06d}.csv"
        np.savetxt(path, np.c_[x, y, t, p], fmt="%d", delimiter=",",
                   header="x,y,t,p", comments="")
        entries.append(types.SimpleNamespace(path=str(path), frame_number=i))
    return entries


def ghost_hashes(out_dir: Path) -> dict:
    d = out_dir / "ghost_trail"
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.glob("*.png"))}


# ── the window ──────────────────────────────────────────────────────────────

def test_warmup_bound_matches_the_measured_tight_values():
    """These are the adversarial measurements the plan is built on."""
    assert ghost_warmup_frames(0.85, (0, 200, 210), (0, 0, 0)) == 33
    assert ghost_warmup_frames(0.92, (0, 200, 210), (0, 0, 0)) == 65
    assert ghost_warmup_frames(0.98, (0, 200, 210), (0, 0, 0)) == 265
    assert ghost_warmup_frames(0.85, (255, 255, 255), (0, 0, 0)) == 35


def test_no_finite_window_when_a_channel_runs_below_the_background():
    """fg < bg makes truncation flip bg to bg-1 for any residual at all."""
    assert ghost_warmup_frames(0.85, (0, 200, 210), (30, 30, 30)) is None
    assert ghost_warmup_frames(0.85, (10, 10, 10), (200, 200, 200)) is None


def test_no_finite_window_when_the_trail_never_decays():
    assert ghost_warmup_frames(1.0, (0, 200, 210), (0, 0, 0)) is None
    assert ghost_warmup_frames(1.5, (0, 200, 210), (0, 0, 0)) is None


def test_a_capture_too_short_to_afford_the_warmup_stays_serial():
    """Blocking is not free here, unlike scenecapture's one-frame look-back."""
    assert plan_ghost_blocks(n_frames=3, workers=8, warmup=33) == 1
    assert plan_ghost_blocks(n_frames=150, workers=4, warmup=33) == 4
    assert plan_ghost_blocks(n_frames=60, workers=4, warmup=8) == 4
    assert plan_ghost_blocks(n_frames=10, workers=8, warmup=None) == 1
    assert plan_ghost_blocks(n_frames=10, workers=1, warmup=8) == 1


# ── the bytes ───────────────────────────────────────────────────────────────

def test_ghost_pngs_are_byte_identical_at_every_worker_count(tmp_path):
    """The load-bearing test: worker count must not touch a single output byte."""
    entries = build_capture(tmp_path / "raw")

    reference = None
    for w in WORKER_COUNTS:
        out_dir = tmp_path / f"out_w{w}"
        dropped = render_ghost_trail(entries, W, H, out_dir, decay=FAST_DECAY,
                                     workers=w, quiet=True)
        assert not dropped, f"workers={w} reported drops on clean input"
        hashes = ghost_hashes(out_dir)
        assert len(hashes) == N_FRAMES, f"workers={w} wrote {len(hashes)} frames"
        if reference is None:
            reference = hashes
        else:
            assert hashes == reference, f"workers={w} produced different pixels"


def test_the_blocked_path_is_actually_taken(tmp_path):
    """Guard the guard: if planning collapsed to serial, the test above is vacuous."""
    warmup = ghost_warmup_frames(FAST_DECAY, (0, 200, 210), (0, 0, 0))
    assert plan_ghost_blocks(N_FRAMES, 4, warmup) > 1, (
        "byte test would be comparing serial against serial")


def test_byte_identical_at_the_cli_default_decay_over_a_long_capture(tmp_path):
    """decay=0.85 needs W=33, so this needs a capture long enough to block."""
    entries = build_capture(tmp_path / "raw", n_frames=200)
    assert plan_ghost_blocks(200, 4, 33) > 1
    ref = None
    for w in (1, 4):
        out_dir = tmp_path / f"out_w{w}"
        render_ghost_trail(entries, W, H, out_dir, decay=0.85, workers=w,
                           quiet=True)
        hashes = ghost_hashes(out_dir)
        if ref is None:
            ref = hashes
        else:
            assert hashes == ref, "blocked path diverged at the CLI default decay"


def test_an_unbounded_window_falls_back_to_serial_and_stays_correct(tmp_path):
    """fg < bg has no exact window; the lane must run serial, not approximate."""
    entries = build_capture(tmp_path / "raw")
    bg = (30, 30, 30)
    assert ghost_warmup_frames(FAST_DECAY, (0, 200, 210), bg) is None

    ref = None
    for w in (1, 4):
        out_dir = tmp_path / f"out_w{w}"
        render_ghost_trail(entries, W, H, out_dir, decay=FAST_DECAY,
                           background=bg, workers=w, quiet=True)
        hashes = ghost_hashes(out_dir)
        if ref is None:
            ref = hashes
        else:
            assert hashes == ref, "fg<bg must fall back to serial, not block"


def test_the_warmup_cliff_is_where_it_is_claimed(tmp_path):
    """The byte guard must BITE — pin both sides of the real minimum.

    ``ghost_warmup_frames`` returns a bound that is safe by exactly one frame
    (see its docstring). Shortening the replay by 1 must still be byte-identical;
    by 2 must not. Without this, a byte test that stays green under a shortened
    warm-up is indistinguishable from a byte test that cannot fail at all.
    """
    from rsforge.dvs.visualizers.ghost_trail import ghost_block_worker

    entries = build_capture(tmp_path / "raw")
    warmup = ghost_warmup_frames(FAST_DECAY, (0, 200, 210), (0, 0, 0))
    serial_dir = tmp_path / "serial"
    render_ghost_trail(entries, W, H, serial_dir, decay=FAST_DECAY, workers=1,
                       quiet=True)
    truth = ghost_hashes(serial_dir)

    start = 30                                    # a block boundary mid-capture
    block = [(e.path, e.frame_number) for e in entries[start:]]
    for shortfall, want_identical in ((0, True), (1, True), (2, False)):
        out = tmp_path / f"warm_minus{shortfall}"
        (out / "ghost_trail").mkdir(parents=True)
        warm_from = max(0, start - warmup + shortfall)
        warm = [(e.frame_number, e.path) for e in entries[warm_from:start]]
        ghost_block_worker((block, warm, W, H, str(out / "ghost_trail"),
                            FAST_DECAY, (0, 200, 210), (0, 0, 0)))
        got = ghost_hashes(out)
        same = all(got[k] == truth[k] for k in got)
        assert same is want_identical, (
            f"warm-up short by {shortfall}: identical={same}, expected "
            f"{want_identical} — the byte guard is not biting where claimed")


# ── drops ───────────────────────────────────────────────────────────────────

def test_an_undecodable_frame_is_named_instead_of_crashing_the_pass(tmp_path):
    """Before 2026-08-13 load_events raised and took the whole pass with it."""
    entries = build_capture(tmp_path / "raw")
    victim = Path(entries[10].path)
    victim.write_text("this is not an event stream\n")

    out_dir = tmp_path / "out"
    dropped = render_ghost_trail(entries, W, H, out_dir, decay=FAST_DECAY,
                                 workers=1, quiet=True)
    assert dropped.count == 1
    assert dropped.frames == [11]
    assert f"{11:06d}.png" not in ghost_hashes(out_dir)


def test_a_frame_broken_at_a_block_boundary_is_named_ONCE(tmp_path):
    """A warm-up frame is read by its own block AND the next: report once."""
    from rsforge.common.parallel import split_blocks

    entries = build_capture(tmp_path / "raw")
    workers = 4
    warmup = ghost_warmup_frames(FAST_DECAY, (0, 200, 210), (0, 0, 0))
    n_blocks = plan_ghost_blocks(N_FRAMES, workers, warmup)
    assert n_blocks > 1
    blocks = split_blocks(entries, n_blocks)
    victim_frame = blocks[0][-1].frame_number       # block 1's warm-up tail
    Path(blocks[0][-1].path).write_text("garbage\n")

    out_dir = tmp_path / "out"
    dropped = render_ghost_trail(entries, W, H, out_dir, decay=FAST_DECAY,
                                 workers=workers, quiet=True)
    assert dropped.count == 1, (
        f"boundary frame {victim_frame} counted {dropped.count} times, not once")
    assert dropped.frames == [victim_frame]


def test_drop_accounting_agrees_across_worker_counts(tmp_path):
    """However the work is split, a bad frame costs the same and counts once."""
    victim_index = 25
    ref_frames = None
    for w in WORKER_COUNTS:
        raw = tmp_path / f"raw_w{w}"
        entries = build_capture(raw)
        Path(entries[victim_index].path).write_text("garbage\n")
        dropped = render_ghost_trail(entries, W, H, tmp_path / f"out_w{w}",
                                     decay=FAST_DECAY, workers=w, quiet=True)
        assert dropped.count == 1, f"workers={w} counted {dropped.count} drops"
        if ref_frames is None:
            ref_frames = dropped.frames
        else:
            assert dropped.frames == ref_frames
