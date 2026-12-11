"""Ghost trail visualizer - multi-frame event accumulation with decay.

Not a standard per-frame BaseVisualizer: it maintains a surface that decays over
time, so frame N depends on the frames before it. That was read as "therefore
sequential" until 2026-08-13.

WHY IT IS NOT. The stamp below is written as an assignment, but ``1.0`` is the
maximum attainable value (``decay <= 1`` keeps the surface in ``[0, 1]``), so it
IS a max. The surface therefore never ACCUMULATES anything — an old contribution
is overwritten, not compounded — and it has a closed form::

    surface_i[p] = decay ** (i - last_event_frame(p))      0.0 if p never fired

which is what makes a bounded look-back exact rather than approximate. Measured
against the recurrence over 160 frames of sparse events: max absolute error
4.2e-08 at decay 0.85 (float32 round-off — the closed form IS the recurrence).

A block starting at frame ``a`` replays frames ``[a - W, a - 1]`` into its
surface, loading and stamping but NOT rendering, then renders its own frames. For
a pixel that fired inside that window the surface is bit-identical (the same
sequence of float32 multiplies from the same frame). For a pixel that last fired
before it, the block holds 0.0 where the truth holds ``v <= decay ** W``, and the
two render identically as long as ``v * (fg[c] - bg[c]) < 1`` for every channel —
see :func:`ghost_warmup_frames`, whose bound is measured TIGHT, not merely safe.

"""

import math
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional, Sequence, Union
from PIL import Image

from rsforge.common.frame_drops import DropLedger, STAGE_READ, read_with_retry
from rsforge.common.parallel import run_parallel, split_blocks
from rsforge.dvs.io import load_events
from rsforge.dvs.io.batch import FileInfo

#: Replaying a warm-up frame costs a load plus a decay-and-stamp, and skips the
#: render entirely. Measured single-threaded over 120 synthetic 640x480 frames at
#: ~35k events each: load 4.2%, decay+stamp 0.5%, _surface_to_rgb 5.7%, PNG save
#: 89.6% — so a warm-up frame is ~5% of a full one. The blocked path is priced off
#: that ratio, and the first draft of the plan got this wrong by assuming a
#: warm-up frame cost a whole frame, which overstated the overhead ~20x.
WARMUP_COST_RATIO = 0.05

#: Cap the block count so warm-up replay stays under this share of the pass.
MAX_WARMUP_FRACTION = 0.25


def ghost_warmup_frames(decay: float, color: Sequence[int],
                        background: Sequence[int]):
    """Look-back, in frames, after which a block renders identically to serial.

    ``None`` means no finite window exists and the caller must run sequentially.

    The bound carries exactly ONE frame of slack, and that is deliberate. It
    answers "at what AGE does a pixel render identically to one that never
    fired?", but a block's first RENDERED frame is one decay step past its last
    warm-up frame, so ``W - 1`` frames of replay already put every un-replayed
    pixel at age >= W. Measured: shortening the warm-up by 1 keeps every output
    byte identical, by 2 does not (``test_the_warmup_cliff_is_where_it_is_claimed``
    pins both ends). One frame out of 33 is cheap insurance against that reasoning
    being subtly wrong; the tests, not this docstring, are what would catch it.

    Two regimes have no bound. ``decay >= 1`` never forgets. And if ANY channel
    has ``fg[c] < bg[c]``, the true value approaches ``bg[c]`` from BELOW, so
    truncation to uint8 turns an arbitrarily small positive residual into
    ``bg[c] - 1``: measured at fg=(0,200,210), bg=(30,30,30), decay=0.85, the
    render still differs from a cold start at age 106, where the surface is
    3.3e-08. Not reachable from the CLI today -- ``background`` is this function's
    hardcoded default and only ``--ghost-decay``/``--ghost-color`` are exposed --
    but checked here rather than assumed, because that is one CLI flag away.

    Parameters
    ----------
    decay : float
        The per-frame decay factor.
    color : Sequence[int]
        The trail's RGB colour.
    background : Sequence[int]
        The background's RGB colour.

    Returns
    -------
    Optional[int]
        ``ceil(log(1 / span) / log(decay))`` frames, ``span`` being the largest
        ``fg[c] - bg[c]``; 0 when no channel differs (a constant image), 1 when
        ``decay <= 0``; None as above.
    """
    fg = [int(c) for c in color]
    bg = [int(c) for c in background]
    if any(f < b for f, b in zip(fg, bg)):
        return None
    span = max(f - b for f, b in zip(fg, bg))
    if span <= 0:
        return 0                      # constant image; nothing to carry forward
    if decay <= 0:
        return 1                      # trail is one frame deep
    if decay >= 1:
        return None                   # never forgets
    return math.ceil(math.log(1.0 / span) / math.log(decay))


def plan_ghost_blocks(n_frames: int, workers: Optional[int],
                      warmup: Optional[int]):
    """Decide how many contiguous blocks to split ``n_frames`` into; 1 means serial.

    ``K`` blocks replay ``K * warmup`` extra frames at ``WARMUP_COST_RATIO`` of a
    full frame each, so bounding that at ``MAX_WARMUP_FRACTION`` of the pass gives
    ``K <= MAX_WARMUP_FRACTION * n / (WARMUP_COST_RATIO * warmup)``. Unlike
    scenecapture's temporal diff -- a one-frame look-back, where blocking always
    pays -- a long trail over a short capture genuinely does not, so this can and
    does return 1.

    Parameters
    ----------
    n_frames : int
        Frames in the pass.
    workers : Optional[int]
        Worker count; None or 1 means serial.
    warmup : Optional[int]
        :func:`ghost_warmup_frames`'s result; None means serial, 0 no replay.

    Returns
    -------
    int
        The block count, at least 1 and at most ``workers`` and ``n_frames``.
    """
    if warmup is None or workers is None or workers <= 1 or n_frames <= 1:
        return 1
    if warmup <= 0:
        return max(1, min(workers, n_frames))
    affordable = int(MAX_WARMUP_FRACTION * n_frames
                     / (WARMUP_COST_RATIO * warmup))
    return max(1, min(workers, n_frames, affordable))


def _load_batch(path, width, height):
    """``load_events`` as an ABSENT-vs-WRONG loader: None means undecodable.

    ``load_events`` raises on an unrecognised format (``dvs/io/__init__.py``) and
    a codec can raise for its own reasons; before 2026-08-13 nothing here caught
    either, so one bad file aborted the whole ghost pass with a traceback —
    uncounted, unnamed, and with no non-zero exit distinguishable from a crash.
    Retried once after a page-cache evict, like every other lane's frame read.
    """
    def loader(p):
        try:
            return load_events(p, width, height)
        except Exception:
            return None
    return read_with_retry(loader, path)


def _stamp(surface, batch, decay, width, height):
    """One frame of the recurrence: decay the surface, then stamp new events."""
    surface *= decay
    if batch.num_events > 0:
        x = batch.x.astype(np.int32)
        y = batch.y.astype(np.int32)
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        surface[y[valid], x[valid]] = 1.0
    return surface


def ghost_block_worker(args: tuple):
    """Render one contiguous block of ghost-trail frames.

    The warm-up frames are loaded and stamped into a fresh surface but not
    rendered; then each block frame is stamped and saved as
    ``<out_dir>/NNNNNN.png`` (its frame number, 6 digits). A frame that will
    not load is skipped whole (no decay, no stamp) and reported.

    Parameters
    ----------
    args : tuple
        ``(block, warm_paths, width, height, out_dir_str, decay, color,
        background)``. ``block`` is ``[(path_str, frame_number), ...]``
        ascending; ``warm_paths`` are the ``(frame_number, path_str)`` pairs
        immediately before it, in order.

    Returns
    -------
    dict
        ``{"written": int, "drops": [(frame_number, path_str), ...]}``. Drops
        are returned, never recorded here: the ledger lives in the parent, and a
        worker that swallowed its own failures would rebuild the 2026-08-10 hole.
    """
    block, warm_paths, width, height, out_dir_str, decay, color, background = args
    out_dir = Path(out_dir_str)
    fg = np.array(color, dtype=np.float32)
    bg = np.array(background, dtype=np.uint8)
    surface = np.zeros((height, width), dtype=np.float32)
    drops = []

    for frame_number, path_str in warm_paths:
        batch = _load_batch(path_str, width, height)
        if batch is None:
            # Owned by an earlier block, which reports it too; the parent
            # de-duplicates. Reported anyway — a frame that decoded for its owner
            # and failed here is a transient read fault, the signature the ledger
            # exists to surface.
            drops.append((int(frame_number), str(path_str)))
            continue
        _stamp(surface, batch, decay, width, height)

    written = 0
    for path_str, frame_number in block:
        batch = _load_batch(path_str, width, height)
        if batch is None:
            # Skipped whole: no decay, no stamp, no render. The surface carries
            # forward, so a dropped frame's events are missing from every LATER
            # frame's trail as well — which is why this fails the lane rather
            # than quietly shortening the stream.
            drops.append((int(frame_number), str(path_str)))
            continue
        _stamp(surface, batch, decay, width, height)
        Image.fromarray(_surface_to_rgb(surface, fg, bg)).save(
            out_dir / f"{frame_number:06d}.png")
        written += 1

    return {"written": written, "drops": drops}


def render_ghost_trail(files: Sequence[Union[FileInfo, SimpleNamespace]],
                       width: int, height: int,
                       output_path: Union[str, Path],
                       decay: float = 0.85,
                       color: Sequence[int] = (0, 200, 210),
                       background: Sequence[int] = (0, 0, 0),
                       progress_callback: Optional[Callable[[int, int], None]] = None,
                       workers: Optional[int] = None,
                       quiet: bool = False):
    """Generate ghost-trail frames from a sequence of DVS files.

    Each frame decays the surface by ``decay`` and sets every pixel that
    fired to 1, then renders ``surface * color + (1 - surface) *
    background``, truncated to uint8, as
    ``<output_path>/ghost_trail/NNNNNN.png``. Serial, or in contiguous blocks
    with a warm-up replay when :func:`plan_ghost_blocks` says it pays (exact:
    see the module docstring). Out-of-bounds events are ignored.

    Parameters
    ----------
    files : Sequence[Union[FileInfo, SimpleNamespace]]
        The files, in frame order: anything with ``.path`` and, optionally,
        ``.frame_number`` (missing or None: the 1-based position).
    width : int
        Sensor width.
    height : int
        Sensor height.
    output_path : Union[str, Path]
        Output directory; frames go to its ``ghost_trail/``, created if absent.
    decay : float
        Per-frame decay factor, 0-1; higher is a longer trail. 0.85 is about a
        15-frame trail, 0.92 about 30. Default 0.85.
    color : Sequence[int]
        The trail's RGB colour. Default ``(0, 200, 210)``, teal.
    background : Sequence[int]
        The background's RGB colour. Default ``(0, 0, 0)``.
    progress_callback : Optional[Callable[[int, int], None]]
        ``fn(completed, total)``, about every 5%; serial path only (the blocked
        path reports via ``run_parallel``). Default None.
    workers : Optional[int]
        Worker count; None or 1 is serial. Default None.
    quiet : bool
        Suppress the blocked path's progress line. Default False.

    Returns
    -------
    DropLedger
        The frames that would not load, once each. Empty is the normal case;
        the caller must fold it into its own ledger so a dropped frame is
        named and fails the lane.
    """
    out_dir = Path(output_path) / "ghost_trail"
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for i, f in enumerate(files):
        frame_number = getattr(f, 'frame_number', None)
        if frame_number is None:
            frame_number = i + 1
        entries.append((str(f.path), int(frame_number)))

    n = len(entries)
    dropped = DropLedger()
    if n == 0:
        return dropped

    warmup = ghost_warmup_frames(decay, color, background)
    n_blocks = plan_ghost_blocks(n, workers, warmup)

    if n_blocks <= 1:
        _render_serial(entries, width, height, out_dir, decay, color,
                       background, progress_callback, dropped)
        return dropped

    blocks = split_blocks(entries, n_blocks)
    work, offset = [], 0
    for block in blocks:
        warm_start = max(0, offset - warmup)
        warm_paths = [(fn, path) for path, fn in entries[warm_start:offset]]
        work.append((block, warm_paths, width, height, str(out_dir),
                     decay, tuple(color), tuple(background)))
        offset += len(block)

    results = run_parallel(ghost_block_worker, work, workers=n_blocks,
                           label="ghost_trail", quiet=quiet)

    for result in results:
        for frame_number, path_str in result["drops"]:
            # Once per frame: a warm-up frame is read by its own block AND by the
            # next one, so a single bad file is reported twice.
            dropped.record_unique(frame_number, path_str, STAGE_READ)
    return dropped


def _render_serial(entries, width, height, out_dir, decay, color, background,
                   progress_callback, dropped):
    surface = np.zeros((height, width), dtype=np.float32)
    fg = np.array(color, dtype=np.float32)
    bg = np.array(background, dtype=np.uint8)
    n = len(entries)

    for i, (path_str, frame_number) in enumerate(entries):
        batch = _load_batch(path_str, width, height)
        if batch is None:
            dropped.record(frame_number, path_str, STAGE_READ)
            continue
        _stamp(surface, batch, decay, width, height)
        Image.fromarray(_surface_to_rgb(surface, fg, bg)).save(
            out_dir / f"{frame_number:06d}.png")

        if progress_callback and ((i + 1) % max(1, n // 20) == 0 or i == n - 1):
            progress_callback(i + 1, n)


def _surface_to_rgb(surface, fg, bg):
    """Convert float surface [0-1] to RGB image."""
    h, w = surface.shape
    rgb = np.empty((h, w, 3), dtype=np.uint8)

    for c in range(3):
        rgb[:, :, c] = (surface * fg[c] + (1.0 - surface) * bg[c]).astype(np.uint8)

    return rgb
