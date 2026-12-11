"""The QA overlay: what is drawn, the render, its worker and its bounded queue.

What is drawn means the geometry modes and the labels; the bounded queue feeds
the worker pool.

Part of ``fuse-annotate`` (:mod:`rsforge.fusion.annotate` is the orchestrator).
"""
from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from rsforge.common.capture_reader import load_rgb_png
from rsforge.common.frame_drops import FrameDecodeError, STAGE_RENDER
from rsforge.common.parallel import resolve_workers, run_parallel
from rsforge.fusion.annotate_filters import _split_filter_tokens
from rsforge.fusion.boxes import decode_instance
from rsforge.fusion.obb import EDGES


def _instance_color(iid: int) -> tuple[float, float, float]:
    """Deterministic, well-spread colour per instance id (golden-ratio hue)."""
    h = (iid * 0.618033988749895) % 1.0
    return colorsys.hsv_to_rgb(h, 0.65, 1.0)


#: ``--draw`` mode -> ``(draw_2d, draw_3d)``. The mode NAMES the folder, so a
#: mode is one token with no separator (``2d3d``, not ``2d,3d``).
_DRAW_GEOMETRY = {"2d": (True, False), "3d": (False, True), "2d3d": (True, True)}
_DRAW_CHOICES = tuple(_DRAW_GEOMETRY)


def _overlay_dirs(o_sub: str, draw) -> list[tuple[str, bool, bool]]:
    """``(folder, draw_2d, draw_3d)`` per requested rendering. ALL SUFFIXED.

    Every rendering names itself: ``<overlay_stream>_2d`` / ``_3d`` / ``_2d3d``,
    taking the capture's OWN suffix convention for "same grid, different
    rendering" (``raw`` -> ``raw_colorized``). There is no bare mirrored folder
    any more — until 2026-08-21 the combined view kept one while the two
    single-geometry views were suffixed, so two of three renderings said what
    they were and the third did not, and a folder of overlays could not be told
    from a folder of source frames by its name. A variant's path is the same
    regardless of what else was requested in the run.
    """
    return [(f"{o_sub}_{d}", *_DRAW_GEOMETRY[d]) for d in draw]


def _clip_segment(p0, p1, rect):
    """Clip segment p0→p1 to rect (x0, y0, x1, y1) (Liang-Barsky).

    Returns the part inside, or None when it lies entirely outside.
    """
    (px, py), (qx, qy) = p0, p1
    x0, y0, x1, y1 = rect
    dx, dy = qx - px, qy - py
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, px - x0), (dx, x1 - px), (-dy, py - y0), (dy, y1 - py)):
        if p == 0:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    return (px + t0 * dx, py + t0 * dy), (px + t1 * dx, py + t1 * dy)


#: Row fields ``--label`` may draw. Every one is published on the row, which is
#: the point: the drawn label is computable from the exported annotation file,
#: not from a lookup only this process can do.
_LABEL_FIELDS = ("actor_name", "component_name", "class_name", "class_id",
                 "instance_id")

#: What the default draws (owner's call, 2026-08-21). A PLAIN FIELD LIST, read
#: by exactly the same literal code path as an explicit ``--label`` — there is
#: no conditional default any more, and no machinery behind one.
#:
#: It replaced a rule that qualified ``actor_name`` to ``actor/component`` only
#: for actors owning more than one registered component. WHY THIS IS SAFE, and
#: it is a CAPTURE property rather than a structural one: on capture A, of the
#: 618 multi-component actors, ZERO have two components sharing a class, so
#: ``actor/class`` still tells every sibling apart. A capture that breaks that
#: would silently draw duplicate labels, so it is guarded on the
#: SeriesMultiComponent fixture by
#: ``test_no_two_components_of_one_actor_share_a_class_name`` rather than left
#: to hold by luck. ``component_name`` remains selectable via ``--label``.
_DEFAULT_LABEL_FIELDS = ("actor_name", "class_name")


def overlay_label(row: dict, fields: Sequence[str] = ()) -> str:
    """Return the text drawn beside one box. PURE — row in, string out.

    Extracted rather than inlined at the draw site because **overlay PNG bytes
    are not golden-pinned**: ``_fingerprint`` covers the index, the summaries,
    the annotation JSON and the file TREE, so a label change reddens nothing and
    would ship unverified. This function is what the guards test.

    ONE rule, no modes: the fields are joined with ``/`` in the order given, and
    an empty ``fields`` means ``_DEFAULT_LABEL_FIELDS``. The default is
    therefore literal too — ``--label actor_name,class_name`` and no flag at all
    produce the identical string, on every row, single- and multi-component
    actors alike.

    An empty or missing field is SKIPPED rather than drawn as ``"None"``; if
    every selected field is empty the label falls back to ``inst_<instance_id>``,
    as it always did for a row with no actor name.

    Parameters
    ----------
    row : dict
        An annotation row.
    fields : Sequence[str]
        The row keys to join; () means ``_DEFAULT_LABEL_FIELDS``. Default ().

    Returns
    -------
    str
        The label.
    """
    parts = [str(row.get(f)) for f in (fields or _DEFAULT_LABEL_FIELDS)
             if row.get(f) is not None and str(row.get(f)) != ""]
    return "/".join(parts) if parts else f"inst_{row.get('instance_id')}"


def _validate_label_fields(label: Sequence[str]) -> tuple:
    """Comma-split and check the ``--label`` fields.

    A usage error raises BEFORE any per-target work, and an unknown name lists
    the valid ones — same shape as the filter flags, and the same comma
    splitting.
    """
    fields = tuple(_split_filter_tokens(label))
    bad = [f for f in fields if f not in _LABEL_FIELDS]
    if bad:
        raise ValueError(
            f"--label: unknown field(s) {bad}. Choose from: "
            f"{', '.join(_LABEL_FIELDS)}")
    return fields


def _render_overlay(rgb: np.ndarray, anns: list[dict], out_path: Path,
                    instance_ids: Optional[np.ndarray] = None,
                    mask_tint: bool = False, dpi: int = 100,
                    draw_2d: bool = True, draw_3d: bool = True,
                    tile_clips: Optional[dict] = None,
                    label_fields: Sequence[str] = ()) -> None:
    """RGB frame + per-instance 2D box and/or 3D wireframe + actor label.

    ``draw_2d``/``draw_3d`` select the geometry; a row whose selected geometry
    is absent contributes nothing — not even its label — so a 3d-only image of
    rows without ``corners_2d`` stays clean rather than sprouting bare labels.

    ``tile_clips`` (combined views): face → pixel rect; a row's WIREFRAME is
    clipped to its own face tile. bbox_2d is already tile-clipped data, and
    the record's corners_2d stays unclipped by convention — this clip is
    overlay-only.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = rgb.shape[:2]
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.imshow(rgb)

    if mask_tint and instance_ids is not None:
        tint = np.zeros((h, w, 4), dtype=float)
        for a in anns:
            c = _instance_color(a["instance_id"])
            tint[instance_ids == a["instance_id"]] = (c[0], c[1], c[2], 0.35)
        ax.imshow(tint)

    for a in anns:
        c = _instance_color(a["instance_id"])
        drew, lx, ly = False, None, None
        if draw_2d and a.get("bbox_2d"):
            x0, y0, x1, y1 = a["bbox_2d"]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                       linewidth=1.5, edgecolor=c, facecolor="none"))
            drew, lx, ly = True, x0, y0
        if draw_3d and a.get("corners_2d"):
            c2 = a["corners_2d"]
            clip = (tile_clips or {}).get(a.get("face"))
            drew_3d = False
            for i, j in EDGES:
                seg = ((c2[i][0], c2[i][1]), (c2[j][0], c2[j][1]))
                if clip is not None:
                    seg = _clip_segment(seg[0], seg[1], clip)
                    if seg is None:
                        continue
                ax.plot([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]],
                        color=c, linewidth=0.8, alpha=0.9)
                drew_3d = True
            if drew_3d and not drew:
                lx = min(p[0] for p in c2)
                ly = min(p[1] for p in c2)
                if clip is not None:
                    lx = min(max(lx, clip[0]), clip[2])
                    ly = min(max(ly, clip[1]), clip[3])
            drew = drew or drew_3d
        if not drew:
            continue
        label = overlay_label(a, label_fields)
        ax.text(lx, max(ly - 2, 0), label, fontsize=6, color=c,
                va="bottom", ha="left", clip_on=True,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.6))

    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def overlay_worker(job: dict) -> dict:
    """Draw every overlay variant for ONE source image.

    Returns ``{"written": n, "failed": path | None}``. A source image that will
    not decode is REPORTED, not raised: raising here kills the whole chunk (see
    ``_OverlayQueue.flush``), and the frame's own annotation JSON is already on disk
    and correct -- the overlay is the only thing lost. The job carries ``pi`` and
    ``tf`` so the parent can attribute the failure to a (target, frame) pair
    without re-deriving it from the output path.

    THE SEAM, and why it is here rather than around the annotation loop. Fusion's
    per-frame state cannot cross a process boundary: ``pose_fn`` is a lambda
    closure (``fusion/camera.py``), and ``tracking``/``imap`` are large enough
    that :func:`run_parallel`, which pickles each work item independently, would
    serialize them once per frame. The overlay render has none of that — it is a
    pure function of an image path, a list of plain annotation dicts, and some
    scalars — and it is where the time actually goes: ``_render_overlay`` builds a
    matplotlib figure and calls ``savefig``, measured at ~42 ms per image against
    an annotation-row computation that does not register in the profile.

    So the annotation pass stays sequential with all its state intact, and only
    this stage fans out. The rgb is loaded ONCE per source image here, preserving
    the load-once property the inline version had across overlay variants.

    ``seg_raster`` is carried instead of a decoded ``instance_ids`` array so that
    queueing every frame's work does not hold one HxW array per frame in memory
    (34 GB over a 27,913-frame capture). It is decoded here, and only when
    ``mask_tint`` is on — which costs one extra decode per target that shares a
    source frame, the price of flat memory, and is opt-in via ``--mask-tint``.

    Parameters
    ----------
    job : dict
        One queued job: ``pi``, ``tf``, ``src`` (the image drawn on),
        ``outputs`` (``(png_path, draw_2d, draw_3d)`` per rendering),
        ``rows``, ``seg_raster`` (or None), ``mask_tint``, ``tile_clips``
        and ``label_fields``.

    Returns
    -------
    dict
        ``{"written": n, "failed": path or None}``.
    """
    # ONE try around both decodes: either one failing means this frame produces
    # no overlay at all, so its absence from every variant directory is exact and
    # a partially-drawn set is impossible.
    try:
        rgb = load_rgb_png(Path(job["src"]))
        instance_ids = None
        if job["mask_tint"] and job.get("seg_raster"):
            _, instance_ids = decode_instance(Path(job["seg_raster"]))
    except FrameDecodeError as err:
        return {"written": 0, "failed": err.path}
    written = 0
    for out_path, draw_2d, draw_3d in job["outputs"]:
        _render_overlay(rgb, job["rows"], Path(out_path),
                        instance_ids=instance_ids,
                        mask_tint=job["mask_tint"],
                        draw_2d=draw_2d, draw_3d=draw_3d,
                        tile_clips=job.get("tile_clips"),
                        label_fields=job.get("label_fields") or ())
        written += 1
    return {"written": written, "failed": None}


#: Overlay JOBS held in the queue before it is drained -- one job per
#: (target, frame) whose source image exists (``_OverlayQueue.queue``), so under
#: ``--all-targets`` a chunk is ~667 frames and a 69k-frame run is ~104 pools,
#: not 34. A pool-death index is CHUNK-LOCAL (one run_parallel per chunk), and
#: 2000 mod 3 = 2 rotates the residue at every chunk boundary, so an index maps
#: to a target only through the job's own ``["pi"]`` -- never by arithmetic;
#: three deaths read chunk-locally as "the same target" were three different
#: jobs.
#:
#: Each queued job carries that frame's annotation rows -- measured 88.41 KB per
#: frame -- so an unbounded queue cost ~6.0 GB on a 68,038-frame capture, plus
#: as much again when run_parallel pickled every job for the pool. 2000 jobs
#: bounds it at roughly 180 MB while keeping the process pool large enough to
#: amortise its own startup.
_OVERLAY_CHUNK = 2000


class _OverlayQueue:
    """The overlay render queue, BOUNDED, drained through the worker pool.

    Overlay rendering is QUEUED, not run inline: see overlay_worker for why the
    seam is here and not around the annotation loop. Order is preserved (the
    queue is walked in submission order), so serial and parallel runs write the
    same images from the same rows.

    BOUNDED. The queue used to hold every frame's job for the whole run and was
    only drained at the end: measured 88.41 KB per frame, i.e. ~6.0 GB on the
    owner's 68,038-frame capture, and run_parallel then pickled all of them up
    front for the pool -- the same payload a second time. Flushing on a fixed
    frame count caps both at _OVERLAY_CHUNK.

    Order is NOT weakened. Jobs still render in submission order within a chunk
    (run_parallel's own guarantee) and chunks flush in order, and no two jobs
    ever write the same path -- each output is keyed by (target, frame) -- so
    which chunk a frame lands in cannot change a single output byte.

    ``dropped`` is the run's per-target ``DropLedger`` list, indexed by the
    ``pi`` each job carries; a job whose source will not decode is recorded
    there as a STAGE_RENDER drop. ``frames``/``images`` are the running totals
    the caller prints.

    Parameters
    ----------
    draw : Sequence[str]
        The ``--draw`` modes; each job writes one image per mode.
    mask_tint : bool
        Tint instance masks (each job then decodes its seg raster).
    label_fields : Sequence[str]
        The ``--label`` fields.
    workers : Optional[int]
        Requested render workers; resolved on the first flush.
    quiet : bool
        Suppress the render progress lines.
    dropped : list
        The run's per-target ``DropLedger`` list.
    """

    def __init__(self, *, draw: Sequence[str], mask_tint: bool,
                 label_fields: Sequence[str], workers: Optional[int],
                 quiet: bool, dropped: list):
        self._jobs: list[dict] = []
        self._draw = draw
        self._mask_tint = mask_tint
        self._label_fields = label_fields
        self._requested_workers = workers
        self._quiet = quiet
        self._dropped = dropped
        self.workers = None
        self.frames = 0
        self.images = 0

    def flush(self, force: bool = False) -> None:
        if not self._jobs or (not force and len(self._jobs) < _OVERLAY_CHUNK):
            return
        if self.workers is None:
            self.workers = resolve_workers(len(self._jobs), self._requested_workers)
            if not self._quiet:
                w = self.workers
                print(f"\nRendering overlays ({w} worker{'s' if w != 1 else ''}, "
                      f"streaming {_OVERLAY_CHUNK} overlay job(s) at a time)...")
        # CONSTRAINT: the frame-manifest step (annotate._write_frame_manifests)
        # derives each overlay dir's rows as counts − missing − dropped rather
        # than listing the directory, so every job that wrote nothing must be
        # ACCOUNTED FOR here. A job that could not
        # decode its source REPORTS that (overlay_worker returns {"written",
        # "failed"}, it does not raise) and becomes a STAGE_RENDER drop, which the
        # subtraction then removes from the rows — the chunk, and the run, carry
        # on. A raise still ABORTS: WorkerPoolDied is the one failure the parent
        # cannot attribute to a frame (the results it salvages have gaps whose
        # inputs are named but whose outputs are unknown), so catching it here
        # would make the rows describe a directory nobody inspected. Salvaging
        # THAT means rebuilding them from ONE os.scandir per overlay dir (names
        # only) — see the CONSTRAINT note there.
        results = run_parallel(overlay_worker, self._jobs,
                               workers=self.workers, label="overlays",
                               quiet=True)
        # Positional, per run_parallel's submission-order guarantee: results[i]
        # belongs to self._jobs[i], which is what lets a failure be attributed.
        n_img = 0
        n_failed = 0
        for job, res in zip(self._jobs, results):
            n_img += res["written"]
            if res["failed"]:
                n_failed += 1
                self._dropped[job["pi"]].record(job["tf"], res["failed"],
                                                STAGE_RENDER)
        self.frames += len(self._jobs) - n_failed
        self.images += n_img
        self._jobs.clear()
        if not self._quiet:
            print(f"  overlays: {self.frames} frame(s), "
                  f"{self.images} image(s)")

    def queue(self, pi, src, base_dir, overlay_sub, tf, rows, *,
              seg_raster=None, tile_clips=None) -> None:
        self._jobs.append({
            # Attribution, carried rather than re-derived: the worker runs in
            # another process and the parent needs to know WHICH (target, frame)
            # a reported failure belongs to.
            "pi": pi,
            "tf": tf,
            "src": str(src),
            "outputs": [(str(base_dir / sub / f"{tf:06d}.png"), d2, d3)
                        for sub, d2, d3 in _overlay_dirs(overlay_sub, self._draw)],
            # Referenced, not copied. Every caller builds `rows` fresh per frame
            # and nothing touches it after queueing (`_frame_record` only stores
            # it for an immediate json.dumps), so a defensive copy would double
            # the queue's peak memory to guard a mutation that does not exist —
            # and removing it changed no test, which is how it was checked.
            # CONSTRAINT for future edits: do not mutate rows after queueing.
            "rows": rows,
            "seg_raster": str(seg_raster) if seg_raster is not None else None,
            "mask_tint": self._mask_tint,
            "tile_clips": tile_clips,
            "label_fields": self._label_fields,
        })
        self.flush()
