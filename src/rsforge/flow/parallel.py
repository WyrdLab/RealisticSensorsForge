"""Parallel processing for flow analysis.

Each stage has ONE guarded entry point (``core.analyze_frame_item`` for
collection, ``render_frame_item`` here for rendering) that the worker AND the
sequential path in ``cli`` both call, so the two cannot drift on what they catch
or on what a failure looks like.
"""
from rsforge.common.frame_drops import guarded_item
from rsforge.common.parallel import run_parallel


# ── Data collection ─────────────────────────────────────────────────────────

def _analyze_frame_worker(args: tuple) -> dict:
    """Worker: analyze a single flow frame."""
    from rsforge.flow.core import analyze_frame_item
    return analyze_frame_item(*args)


def collect_sequence_parallel(sensor_dir: str, frames: list[int],
                              flow_dir: str, fmt: str | None,
                              workers: int = 1) -> dict:
    """Collect every frame's statistics in a worker pool.

    The parallel twin of :func:`~rsforge.flow.core.collect_sequence_data`:
    the same per-item guard and the same assembly.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    frames : list[int]
        The frames to analyze.
    flow_dir : str
        The flow subfolder.
    fmt : str | None
        The detected flow format.
    workers : int
        The worker count. Default 1.

    Returns
    -------
    dict
        The sequence result of
        :func:`~rsforge.flow.core.assemble_sequence_result`.

    Raises
    ------
    WorkerPoolDied
        If a worker process dies.
    """  # noqa: DOC502 -- propagates from run_parallel
    work = [(sensor_dir, f, flow_dir, fmt) for f in frames]
    raw = run_parallel(_analyze_frame_worker, work, workers=workers,
                       label="collect", quiet=True)

    # Sort by frame; errors are CARRIED OUT, not dropped -- a frame that failed
    # to load is a fact the caller has to report and exit on.
    raw.sort(key=lambda r: r.get("frame", 0))

    # Merge via the shared assembler (single source of truth, see flow#2).
    from rsforge.flow.core import assemble_sequence_result, split_frame_results
    frame_stats, frame_errors = split_frame_results(raw)
    return assemble_sequence_result(frames, frame_stats, fmt, flow_dir,
                                    sensor_dir, frame_errors)


# ── Per-frame rendering ────────────────────────────────────────────────────

def _render_colorized(sensor_dir: str, frame: int, flow_dir: str,
                      fmt: str | None, output_path: str) -> dict:
    """Render the colorized frame; shared by both paths."""
    from rsforge.flow.renderers import render_frame_colorized
    render_frame_colorized(sensor_dir, frame, flow_dir, fmt, output_path)
    return {"success": True}


def render_frame_item(sensor_dir: str, frame: int, flow_dir: str,
                      fmt: str | None, output_path: str) -> dict:
    """One frame's colorized render under the per-item guard (ADR 0007).

    The identity carries the output path so a failure that is not a decode names
    the PNG that is now missing rather than only its message.

    Parameters
    ----------
    sensor_dir : str
        The flow sensor folder.
    frame : int
        The frame number.
    flow_dir : str
        The flow subfolder.
    fmt : str | None
        The detected flow format.
    output_path : str
        The PNG to write.

    Returns
    -------
    dict
        ``frame``, ``output_path`` and ``success`` True; or a failure dict
        (``success`` False, ``error``, ``error_path``, the same keys) from
        :func:`~rsforge.common.frame_drops.guarded_item`. A flow that does
        not load (the reader returns None) writes nothing and still
        succeeds. The collect stage has recorded that frame only if its own
        read also failed; a flow that loaded at collect and not here leaves
        a missing PNG that nothing records (see the FIXME in the body).
    """
    # FIXME: a flow that loads in the collect stage and returns None here
    # (the file changed or a read failed between the two reads) still gives
    # success True, so the missing PNG is no drop (reproduced 2026-10-27:
    # collect OK, then a bad-magic .flo at render -> success True, no PNG).
    # render_frame_colorized should raise when the flow does not load, and
    # the read-first ledger order already names a collect-stage failure once.
    return guarded_item(_render_colorized, sensor_dir, frame, flow_dir, fmt,
                        output_path,
                        identity={"frame": frame,
                                  "output_path": str(output_path)})


def _render_colorized_worker(args: tuple) -> dict:
    """Worker: render colorized flow for one frame."""
    return render_frame_item(*args)


def render_frames_parallel(work_items: list[tuple], workers: int,
                           quiet: bool = False) -> list[dict]:
    """Render colorized frames in a worker pool.

    Parameters
    ----------
    work_items : list[tuple]
        ``(sensor_dir, frame, flow_dir, fmt, output_path)`` per frame.
    workers : int
        The worker count.
    quiet : bool
        Suppress progress output. Default False.

    Returns
    -------
    list[dict]
        :func:`render_frame_item`'s result per item, in submission order.

    Raises
    ------
    WorkerPoolDied
        If a worker process dies.
    """  # noqa: DOC502 -- propagates from run_parallel
    return run_parallel(_render_colorized_worker, work_items, workers=workers,
                        label="frames", quiet=quiet)
