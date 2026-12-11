"""Pipeline orchestration for scenecapture analysis."""
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import cv2

from rsforge.common.parallel import resolve_workers, run_parallel, split_blocks
from rsforge.common.manifest import (
    build_frame_rows, write_frame_manifest_rows)
from rsforge.common.discovery import discover_frames, filter_frame_range
from rsforge.common.frame_drops import DropLedger, STAGE_READ
from .core import compute_frame_stats, read_frame_item

try:
    import matplotlib  # noqa: F401 (availability probe; renderers imports it)
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def diff_block_worker(args: tuple) -> dict:
    """Compute stats AND write temporal-diff PNGs for one contiguous block of frames.

    A pool worker. Each diff PNG is ``|frame - previous frame|`` per BGR
    channel, amplified 4x and clipped to 255, named by the later frame; a
    frame whose predecessor failed to decode, or differs in shape, gets none.

    Reading ``predecessor`` is what removes the seam: the block boundary is
    handled inside the worker, in parallel, so there is no serial cleanup pass
    afterwards. It costs one extra decode per block -- eleven extra reads over a
    27,913-frame capture at twelve workers -- and buys the whole pass.

    ONE DECODE PER FRAME. Until 2026-08-13 the lane ran a separate parallel stats
    pass first, so every frame was read from disk TWICE and the pipeline cost 2N
    decodes. Both jobs need the same decoded array and nothing between them
    needs a reduction over all frames -- unlike depth and thermal, whose second
    pass colorizes against a global min/max that cannot be known until every
    frame has been statted, which is why those two keep their two-pass shape.
    See ADR 0004. The predecessor is decoded but NOT statted: it belongs to the
    previous block, which owns its statistics.

    Failures are RETURNED rather than recorded here: the ledger lives in the
    parent, and a worker that swallowed its own failures would reproduce the
    exact 2026-08-10 hole this lane was fixed for. Only the FAILURES travel back
    -- a successful item carries its decoded array, which has no business
    crossing a process boundary.

    Parameters
    ----------
    args : tuple
        ``(block, predecessor, diff_dir_str)``: ``block`` is a list of
        ``(frame_path_str, frame_number)`` in ascending frame order;
        ``predecessor`` is the ``(frame_number, frame_path_str)`` immediately
        before the block, or None for the first block; ``diff_dir_str`` is
        the existing directory the diff PNGs go to.

    Returns
    -------
    dict
        ``{"stats": [FrameStats, ...], "written": int, "failures": [...]}``,
        the failures in :func:`~rsforge.common.frame_drops.guarded_item`'s
        shape (a failed predecessor included).
    """
    block, predecessor, diff_dir_str = args
    diff_dir = Path(diff_dir_str)
    failures: list[dict] = []
    stats: list = []

    prev_img = None
    if predecessor is not None:
        prev_fn, prev_fp = predecessor
        item = read_frame_item(prev_fp, prev_fn)
        if item.get("success", True):
            prev_img = item["image"]
        else:
            # The predecessor belongs to the PREVIOUS block, which reports it
            # too; the parent de-duplicates. Reported from here anyway, because
            # a frame that decoded for its owner and failed here is a transient
            # read fault -- the very signature the ledger exists to surface --
            # and it costs this block its first diff either way.
            failures.append(item)

    written = 0
    for frame_path_str, frame_number in block:
        item = read_frame_item(frame_path_str, frame_number)
        if not item.get("success", True):
            failures.append(item)
            prev_img = None
            continue
        curr_img = item["image"]
        stats.append(compute_frame_stats(curr_img, frame_number))
        if prev_img is not None and prev_img.shape == curr_img.shape:
            diff = cv2.absdiff(curr_img, prev_img)
            # Amplify for visibility (4x)
            diff_vis = np.clip(diff.astype(np.uint16) * 4, 0, 255).astype(np.uint8)
            cv2.imwrite(str(diff_dir / f"{frame_number:06d}.png"), diff_vis)
            written += 1
        prev_img = curr_img

    return {"stats": stats, "written": written, "failures": failures}


def run_pipeline(sensor_dir: Path, out_dir: Path,
                 start_frame: int = None, end_frame: int = None,
                 dpi: int = 150, light: bool = False,
                 workers: Optional[int] = None, quiet: bool = False):
    """Process all frames: stats -> temporal diff -> sequence plots -> summary.

    Writes, under ``out_dir``: ``frames/temporal_diff/`` (diff PNGs and their
    frame manifest), ``frame_statistics.csv``, ``sequence/`` plots and
    ``_summary.png`` (unless ``light``), and ``_summary.json``. Reports drops
    on stdout.

    Parameters
    ----------
    sensor_dir : Path
        The scenecapture sensor directory (it holds ``rgb/``).
    out_dir : Path
        The output directory; created if missing.
    start_frame : int
        First frame number kept (inclusive). Default None, no lower bound.
    end_frame : int
        Last frame number kept (inclusive). Default None, no upper bound.
    dpi : int
        Plot resolution. Default 150.
    light : bool
        Skip the matplotlib plots. Default False.
    workers : Optional[int]
        Worker count, through ``resolve_workers``. Default None, auto.
    quiet : bool
        Suppress progress and the completion summary (never the drop report).
        Default False.

    Returns
    -------
    DropLedger or None
        The run's drop ledger. None when nothing ran: matplotlib missing
        without ``light``, no ``rgb/``, or no frames in range.
    """
    if not HAS_MATPLOTLIB and not light:
        print("matplotlib required for pipeline mode. "
              "Install: pip install matplotlib")
        print("  (or use --light for rendered frames + stats only)")
        return

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_dir = sensor_dir / "rgb"
    if not rgb_dir.is_dir():
        print("No source data found. Expected rgb/ with image files.")
        return
    source_dir = rgb_dir

    frame_nums = filter_frame_range(
        discover_frames(sensor_dir, "rgb", ("png",)), start_frame, end_frame)
    if not frame_nums:
        print("No frames to process.")
        return
    frames = [(rgb_dir / f"{n:06d}.png", n) for n in frame_nums]
    n_frames = len(frames)

    n_workers = resolve_workers(n_frames, workers)
    t0 = time.perf_counter()

    def log(msg: str):
        if not quiet:
            print(msg)

    # -- One pass: stats + temporal difference, over contiguous blocks -----
    #
    # A diff needs the frame before it, which read as "must be sequential" until
    # 2026-08-13. That only forbids a PER-FRAME work shape: give a worker one
    # frame and it must decode that frame and its predecessor. Give it a
    # contiguous BLOCK and the predecessor is read ONCE per block -- with
    # prev_img a local variable in the worker exactly as it was a local variable
    # in this function. No shared state, no seam pass; the read-ahead in
    # diff_block_worker IS the seam handling, running in parallel with the rest.
    #
    # The stats used to be a SEPARATE parallel pass over the same files, so every
    # frame was decoded twice and the pipeline cost 2N decodes; it is now
    # N + (K-1) for K blocks. Both jobs want the same decoded array and nothing
    # between them needs a reduction over all frames. depth and thermal cannot do
    # this -- their second pass colorizes against a global min/max unknowable
    # until every frame is statted -- which is why they keep two passes (ADR 0004).
    diff_dir = out_dir / "frames" / "temporal_diff"
    diff_dir.mkdir(parents=True, exist_ok=True)

    log(f"Processing {n_frames} frames ({n_workers} workers)...")
    blocks = split_blocks([(str(fp), fn) for fp, fn in frames], n_workers)
    diff_work = []
    offset = 0
    for block in blocks:
        predecessor = None
        if offset > 0:
            prev_fp, prev_fn = frames[offset - 1]
            predecessor = (prev_fn, str(prev_fp))
        diff_work.append((block, predecessor, str(diff_dir)))
        offset += len(block)

    diff_results = run_parallel(diff_block_worker, diff_work,
                                workers=n_workers, label="frames", quiet=quiet)

    dropped = DropLedger()
    diff_count = 0
    all_stats = []
    for result in diff_results:
        diff_count += result["written"]
        all_stats.extend(result["stats"])
        # A block boundary reports one bad file twice -- the frame's own block
        # and the next block's read-ahead both see it -- so the ledger takes it
        # once. record_item_failures owns that rule (it records with
        # record_unique). Results arrive in submission order (= block order =
        # frame order), so the ledger reads the same as the sequential pass did.
        dropped.record_item_failures(result["failures"], STAGE_READ)
    all_stats.sort(key=lambda s: s.frame_number)

    if not all_stats:
        print("No frames processed successfully.")
        dropped.report(n_frames)
        return dropped

    log(f"  Wrote {diff_count} temporal difference frames")

    # -- Frame manifests ---------------------------------------------------
    write_frame_manifest_rows(
        diff_dir, "temporal_diff",
        build_frame_rows(diff_dir, sensor_dir, ("png",), dropped=dropped))

    # -- Per-frame statistics CSV ------------------------------------------
    csv_path = out_dir / "frame_statistics.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("frame,mean_brightness,std_brightness,sharpness,"
                "mean_r,mean_g,mean_b,std_r,std_g,std_b\n")
        for s in all_stats:
            f.write(f"{s.frame_number},{s.mean_brightness:.2f},"
                    f"{s.std_brightness:.2f},{s.sharpness:.2f},"
                    f"{s.mean_r:.2f},{s.mean_g:.2f},{s.mean_b:.2f},"
                    f"{s.std_r:.2f},{s.std_g:.2f},{s.std_b:.2f}\n")

    # -- Sequence plots ----------------------------------------------------
    if not light and HAS_MATPLOTLIB:
        from .renderers import render_sequence_plots, render_summary_composite
        sequence_dir = out_dir / "sequence"
        sequence_dir.mkdir(parents=True, exist_ok=True)
        render_sequence_plots(all_stats, sequence_dir, dpi)
        render_summary_composite(all_stats, out_dir / "_summary.png", dpi)

    # -- _summary.json -----------------------------------------------------
    elapsed = time.perf_counter() - t0
    brights = [s.mean_brightness for s in all_stats]
    sharps = [s.sharpness for s in all_stats]
    summary = {
        "source_dir": str(source_dir),
        "frames_analyzed": len(all_stats),
        "workers": n_workers,
        "elapsed_seconds": round(elapsed, 2),
        "brightness": {
            "min": round(min(brights), 2),
            "max": round(max(brights), 2),
            "mean": round(float(np.mean(brights)), 2),
            "std": round(float(np.std(brights)), 2),
        },
        "sharpness": {
            "min": round(min(sharps), 2),
            "max": round(max(sharps), 2),
            "mean": round(float(np.mean(sharps)), 2),
        },
        **dropped.as_summary(),
    }
    with open(out_dir / "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not quiet:
        from .console import print_pipeline_summary
        print_pipeline_summary(len(all_stats), elapsed, str(out_dir))

    dropped.report(
        n_frames,
        consequence="Absent from frame_statistics.csv and the frame manifests; "
                    "temporal_diff also loses the frame AFTER each dropped one "
                    "(a diff needs its predecessor).")
    return dropped
