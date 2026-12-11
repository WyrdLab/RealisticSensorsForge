"""Pipeline orchestration for scenecapturecube analysis."""
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from rsforge.common.parallel import resolve_workers, run_parallel
from rsforge.common.manifest import (
    build_frame_rows, write_frame_manifest_rows)
from rsforge.common.discovery import filter_frame_range
from rsforge.common.cube_faces import load_cube_faces
from rsforge.common.frame_drops import DropLedger, STAGE_READ
from .core import (
    discover_face_dirs, list_frames_from_face,
    stats_worker, stats_render_worker, RenderJob, FACE_NAMES,
)

try:
    import matplotlib  # noqa: F401 (availability probe; renderers imports it)
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def run_pipeline(sensor_dir: Path, out_dir: Path,
                 start_frame: int = None, end_frame: int = None,
                 equirect_width: int = None,
                 dpi: int = 150, light: bool = False,
                 workers: Optional[int] = None, quiet: bool = False):
    """Run the cube image pipeline: stats -> equirect/cross/strip -> plots.

    Only frames that all six faces have are processed. Writes
    ``frames/equirectangular/``, ``frames/cross/`` and ``frames/strip/``
    (one PNG per frame each) and their frame manifests -- not the panorama,
    after a NOTE, when ``sensor_config.json`` is absent or will not parse --
    ``frame_statistics.csv``, the sequence plots and ``_summary.png``
    (unless ``light``), and ``_summary.json``; then prints the summary and
    the drop report.

    Parameters
    ----------
    sensor_dir : Path
        The cube sensor folder.
    out_dir : Path
        Where the outputs go; created if absent.
    start_frame : int
        First frame number to include. Default None, the first.
    end_frame : int
        Last frame number to include. Default None, the last.
    equirect_width : int
        Panorama width, px. Default None: 4 x the face size of the first
        frame that loads.
    dpi : int
        Plot resolution. Default 150.
    light : bool
        Skip the matplotlib plots. Default False.
    workers : Optional[int]
        Worker count. Default None, auto.
    quiet : bool
        Suppress progress output. Default False.

    Returns
    -------
    DropLedger or None
        The frames dropped (empty when none); None, after a message, when
        matplotlib is missing without ``light``, a face folder is missing, or
        no complete frame is in range.

    Raises
    ------
    ValueError
        If ``sensor_config.json`` is there but does not give every face's
        ``rotation_offset`` (``common.cube_faces.load_cube_faces``), or a
        frame's faces are not six squares of one size.
    """  # noqa: DOC502 -- raised by load_cube_faces and, in a worker, validate_face_geometry
    if not HAS_MATPLOTLIB and not light:
        print("matplotlib required for pipeline mode. "
              "Install: pip install matplotlib")
        print("  (or use --light for rendered frames + stats only)")
        return

    # The panorama samples each face by its stored rotation, never its name
    # (RS ADR-0046). A config that is there but does not give the rotations
    # stops the run before any work (load_cube_faces raises). NO readable
    # config -- RS writes it only with bExportConfigMetadata on -- skips the
    # panorama alone, and says so: stats, cross and strip need no rotations.
    cube_faces = load_cube_faces(sensor_dir)
    face_dirs = discover_face_dirs(sensor_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = [f for f in FACE_NAMES if f not in face_dirs]
    if missing:
        print(f"Missing face directories: {', '.join(missing)}")
        print(f"Found: {list(face_dirs.keys())}")
        return

    # Cross-face intersection: a frame is processed only if ALL six faces have
    # it (intentional VP, Lane Doctrine §3 — a cubemap is physically incomplete
    # without all six faces; the single-subfolder common helper cannot express
    # this). Per-face listing uses the canonical purely-numeric stem rule.
    face_frames = {}
    for name in FACE_NAMES:
        face_frames[name] = set(list_frames_from_face(face_dirs[name]))
    common_frames = sorted(set.intersection(*face_frames.values()))
    common_frames = filter_frame_range(common_frames, start_frame, end_frame)

    n_frames = len(common_frames)
    if n_frames == 0:
        print("No complete cubemap frames found.")
        return

    n_workers = resolve_workers(n_frames, workers)
    t0 = time.perf_counter()

    # Serialize face_dirs for passing to worker processes
    face_dirs_json = json.dumps({k: str(v) for k, v in face_dirs.items()})

    def log(msg: str):
        if not quiet:
            print(msg)

    log(f"Processing {n_frames} cubemap frames ({n_workers} workers)...")

    equirect_dir = out_dir / "frames" / "equirectangular"
    cross_dir = out_dir / "frames" / "cross"
    strip_dir = out_dir / "frames" / "strip"
    views = [(cross_dir, "cross_layout"), (strip_dir, "face_strip")]
    if cube_faces is None:
        # Not gated on quiet: a run that narrows its output announces it.
        print(f"NOTE: {sensor_dir} has no readable sensor_config.json, so the "
              "faces' rotations are unknown: frames/equirectangular/ is not "
              "written (stats, cross and strip are).")
    else:
        views.insert(0, (equirect_dir, "equirectangular"))
    for d, _label in views:
        d.mkdir(parents=True, exist_ok=True)

    # The equirect width defaults to 4x the face size, which comes from a frame's
    # stats — so ONE frame must be read before the pass can start. Probing in
    # order for the first that loads reproduces exactly what `all_stats[0]` meant
    # when the stats were a separate pass, at the cost of one extra cubemap read
    # instead of a whole second pass over the capture. An explicit
    # --equirect-width skips the probe entirely. (Depth and thermal cannot do
    # this: their second pass needs a min/max over EVERY frame, not the first —
    # ADR 0004.) The probe records nothing; the pass below sees the same frames
    # and records any failure there.
    eq_width = equirect_width
    if eq_width is None:
        for fn in common_frames:
            probe = stats_worker((face_dirs_json, fn))
            if probe.get("success", True):
                eq_width = probe["stats"].face_size * 4
                break

    dropped = DropLedger()
    if eq_width is None:
        # Every frame failed to load; nothing to render and no width to render at.
        print("No frames processed successfully.")
        for fn in common_frames:
            dropped.record(fn, sensor_dir, STAGE_READ)
        dropped.report(n_frames)
        return dropped

    # -- One pass: stats + equirect/cross/strip, one read per frame --------
    if cube_faces is None:
        log("Rendering frames (cross, strip; no equirect)...")
    else:
        log(f"Rendering frames (equirect {eq_width}x{eq_width // 2})...")
    work = [
        RenderJob(face_dirs_json=face_dirs_json, frame_num=fn,
                  equirect_dir=str(equirect_dir) if cube_faces is not None else None,
                  cross_dir=str(cross_dir), strip_dir=str(strip_dir),
                  equirect_width=eq_width, cube_faces=cube_faces)
        for fn in common_frames
    ]
    results = run_parallel(stats_render_worker, work,
                           workers=n_workers, label="frames", quiet=quiet)

    # A cube frame is six files, and the drop now names the FACE that failed:
    # ``load_cubemap_frame`` raises -- FrameDecodeError carrying that file's
    # path, or FileNotFoundError carrying its ``.filename`` -- and the read guard
    # hands it to the ledger. Before 2026-08-25 the drop was recorded against the
    # sensor DIRECTORY: a frame number and nothing else, which left "which of the
    # six?" to a manual hunt. One read means one outcome, so STAGE_RENDER is not
    # reachable here -- it only ever came from a frame that loaded in the stats
    # pass and failed in the render pass, which is a transient read fault between
    # two reads that no longer both happen. And it stays unreachable: the guard
    # wraps the READ only, so a non-square face (or a write that RAISES) aborts
    # the worker loudly instead of arriving here as a read drop
    # (scenecapturecube#6/#7 both kept). A failed imwrite does NOT abort: it
    # returns False, nothing checks it, and the missing PNG is recorded nowhere
    # (the FIXME at core.py _render_cubemap_views).
    dropped.record_item_failures(results, STAGE_READ)
    all_stats = sorted([r["stats"] for r in results if r.get("success", True)],
                       key=lambda s: s.frame_number)

    if not all_stats:
        print("No frames processed successfully.")
        dropped.report(n_frames)
        return dropped

    # -- Frame manifests ---------------------------------------------------
    for d, label in views:
        write_frame_manifest_rows(
            d, label,
            build_frame_rows(d, sensor_dir, ("png",), dropped=dropped))

    # -- Per-frame statistics CSV ------------------------------------------
    csv_path = out_dir / "frame_statistics.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        headers = ["frame"]
        for fname in FACE_NAMES:
            headers.append(f"brightness_{fname}")
        for fname in FACE_NAMES:
            headers.append(f"sharpness_{fname}")
        headers.append("mean_seam_diff")
        f.write(",".join(headers) + "\n")

        for s in all_stats:
            row = [str(s.frame_number)]
            for fname in FACE_NAMES:
                row.append(f"{s.face_brightness[fname]:.2f}")
            for fname in FACE_NAMES:
                row.append(f"{s.face_sharpness[fname]:.2f}")
            if s.seam_diffs:
                row.append(f"{np.mean(list(s.seam_diffs.values())):.2f}")
            else:
                row.append("0.00")
            f.write(",".join(row) + "\n")

    # -- Sequence plots ----------------------------------------------------
    if not light and HAS_MATPLOTLIB:
        from .renderers import render_sequence_plots, render_summary_composite
        sequence_dir = out_dir / "sequence"
        sequence_dir.mkdir(parents=True, exist_ok=True)
        render_sequence_plots(all_stats, sequence_dir, dpi)
        render_summary_composite(all_stats, out_dir / "_summary.png", dpi)

    # -- _summary.json -----------------------------------------------------
    elapsed = time.perf_counter() - t0
    face_bright_summary = {}
    for fname in FACE_NAMES:
        vals = [s.face_brightness[fname] for s in all_stats]
        face_bright_summary[fname] = round(float(np.mean(vals)), 2)

    seam_means = []
    for s in all_stats:
        if s.seam_diffs:
            seam_means.append(np.mean(list(s.seam_diffs.values())))

    summary = {
        "source_dir": str(sensor_dir),
        "frames_analyzed": len(all_stats),
        "face_size": all_stats[0].face_size,
        # None when no panorama was written (no readable sensor_config.json).
        "equirect_width": eq_width if cube_faces is not None else None,
        "workers": n_workers,
        "elapsed_seconds": round(elapsed, 2),
        "mean_face_brightness": face_bright_summary,
        "seam_quality": {
            "mean": round(float(np.mean(seam_means)), 2) if seam_means else 0,
            "max": round(float(np.max(seam_means)), 2) if seam_means else 0,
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
        consequence="Absent from frame_statistics.csv and from the "
                    "equirectangular/cross/strip streams and their manifests. "
                    "A cube frame needs all six faces; one bad face drops it.")
    return dropped
