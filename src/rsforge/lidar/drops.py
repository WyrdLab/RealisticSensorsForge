"""How the lidar lane accounts for the frames it could not process.

Three things the lane's four entry points would otherwise each spell for
themselves, and a copied rule only drifts:

* the DENOMINATOR of the drop report. lidar's units are not its inputs: with
  ``--per-sweep`` a 4-frame capture produces 2 sweeps, and until 2026-08-25 the
  report was handed the SWEEP count while the drops it listed were SOURCE
  frames -- "DROPPED 1 of 2" on a capture with four of them. The ledger counts
  source frames, so the denominator is the source frame count, always.
* the CONSEQUENCE line, which is the same for every lidar sub-command.
* the split of a guarded worker result into the STAGE it failed at.

The ``sys.exit`` deliberately does NOT live here. It belongs at the two entry
points that own a whole invocation -- ``cli.main`` for a standalone
sub-command, ``run.run_pipeline`` for the pipeline -- because
``EXIT_DROPPED_FRAMES`` means "ran to completion but dropped frames"
(``frame_drops.py:39``), and a step that exits on its own behalf skips the
steps after it. That is exactly what ``run_analyze`` used to do, and it cost
``lidar run`` its export and its ``pipeline_config.json`` on any drop.
"""
from __future__ import annotations

import argparse

from rsforge.common.frame_drops import DropLedger, STAGE_READ, STAGE_RENDER
from rsforge.lidar.core.data import scoped_csv_frames

#: What a lidar drop means downstream. lidar writes no ``_summary.json``, so the
#: console report and the exit code are the only places a drop surfaces.
LIDAR_DROP_CONSEQUENCE = (
    "Absent from the frame manifest, so no downstream join can place them on "
    "the shared timeline.")


def report_lidar_drops(args: argparse.Namespace, dropped: DropLedger) -> bool:
    """Print the invocation's ONE drop report. True when the caller must exit non-zero.

    Silent and False when nothing dropped, which is the normal case.

    Takes ``args`` rather than a path because the denominator is the count of
    source frames this run was RESPONSIBLE for -- ``--start-frame`` /
    ``--end-frame`` / ``--max-frames`` scope it, exactly as they scope the work.
    A run told to process two frames must be able to report "2", and must never
    be able to report a frame it was told to skip.

    Parameters
    ----------
    args : argparse.Namespace
        The invocation's arguments; ``path`` and the range flags are read.
    dropped : DropLedger
        The invocation's ledger.

    Returns
    -------
    bool
        True when anything was dropped (the report was then printed).
    """
    if not dropped:
        return False
    dropped.report(len(scoped_csv_frames(args.path, args)),
                   consequence=LIDAR_DROP_CONSEQUENCE)
    return True


def record_frame_failures(dropped: DropLedger, results: list[dict]) -> int:
    """Record :func:`~rsforge.common.frame_drops.guarded_item` failures by stage.

    ``DropLedger.record_item_failures`` takes ONE stage per call, and lidar's
    workers do both halves of a frame's job inside one item: they READ its CSV,
    its metadata and its cubemap faces, then WRITE its ``.npz``. ``error_path``
    is the discriminator: when it is set the failure is recorded as a read drop
    naming that file, otherwise as a render drop naming the output that is now
    missing. It is set for a decode (``FrameDecodeError`` carries the source
    file), but also for any ``OSError`` that names a file, so a failed ``.npz``
    write is recorded as a READ drop naming the output (the FIXME below).

    Results carrying no failure are ignored, so the whole result list can be
    handed over as-is.

    Parameters
    ----------
    dropped : DropLedger
        The ledger to record into.
    results : list[dict]
        Worker results; those without ``success: False`` are skipped.

    Returns
    -------
    int
        The number of drops added; a frame already in the ledger adds none.
    """
    failures = [r for r in results if not r.get("success", True)]
    # FIXME: error_path is also set from any OSError's .filename
    # (common.frame_drops._error_path), so a write-side failure lands here as a
    # read drop: an .npz write into a missing folder was recorded as
    # (0, 'read', '/nonexistent_dir/000000.npz').
    added = dropped.record_item_failures(
        [f for f in failures if f.get("error_path")], STAGE_READ)
    added += dropped.record_item_failures(
        [f for f in failures if not f.get("error_path")], STAGE_RENDER)
    return added
