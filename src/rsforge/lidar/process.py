# lidar/process.py
"""Process raw LiDAR data: colorize, world-transform, sweep-merge.

Writes .npz files to output/processed/ for downstream commands.
"""
import argparse
import json
import os
import sys
import time
import types
import numpy as np

from rsforge.lidar.core.data import (
    PROCESSED_SUBDIR, PROCESSING_MANIFEST,
    load_csv, load_frame_metadata, discover_csv_frames, group_frames_by_sweep,
    scope_frames,
)
from rsforge.lidar.core.transforms import get_world_transform, transform_points, transform_normals
from rsforge.lidar.core.colorize import (
    find_cubemap_dir, load_cubemap,
    find_face_images, load_face_images, colorize_data, HAS_PIL,
)
from rsforge.common.parallel import resolve_workers, run_parallel
from rsforge.common.frame_drops import DropLedger, guarded_item
from rsforge.lidar.drops import record_frame_failures


# ============================================================================
# Per-frame Processing
# ============================================================================

def _load_source_frame(base_path, frame_num, csv_path, world_space, cubemap):
    """Read ONE source frame and place it: CSV, optional colour, optional world.

    The single place both processing modes read a source frame, so the per-frame
    path and the sweep-merge path cannot drift in what they read or in what a
    bad read does. Raises :class:`FrameDecodeError` for a metadata file that is
    present and will not decode; the guard is in the caller.
    """
    data = load_csv(csv_path)

    # Colorize before world-transform (points in sensor-local space)
    if cubemap is not None:
        image_paths = find_face_images(cubemap.dir, frame_num, cubemap.prefix)
        if image_paths:
            face_imgs = load_face_images(image_paths)
            colorize_data(data, face_imgs, cubemap.faces)

    if world_space:
        meta = load_frame_metadata(base_path, frame_num)
        if meta:
            _to_world(data, get_world_transform(meta))

    return data


def _to_world(data, T):
    """Apply the frame's own capture-time transform in place (G3)."""
    xyz = np.column_stack([data['x'], data['y'], data['z']])
    xyz_w = transform_points(xyz, T)
    data['x'], data['y'], data['z'] = xyz_w[:, 0], xyz_w[:, 1], xyz_w[:, 2]
    if 'nx' in data:
        norms = np.column_stack([data['nx'], data['ny'], data['nz']])
        norms_w = transform_normals(norms, T)
        data['nx'], data['ny'], data['nz'] = norms_w[:, 0], norms_w[:, 1], norms_w[:, 2]


def _load_source_frame_item(base_path, frame_num, csv_path, world_space, cubemap):
    """``_load_source_frame`` in ``guarded_item``'s payload shape (a dict)."""
    return {"data": _load_source_frame(base_path, frame_num, csv_path, world_space, cubemap)}


def _process_frame_payload(base_path, csv_path, out_path, frame_num, world_space, cubemap):
    data = _load_source_frame(base_path, frame_num, csv_path, world_space, cubemap)
    np.savez_compressed(out_path, **data)
    return {"n_points": len(data['x'])}


def _process_frame(args):
    """Worker: load CSV, apply processing, write .npz (ADR 0007 per-item policy)."""
    base_path, csv_path, out_path, frame_num, world_space, cubemap = args
    return guarded_item(_process_frame_payload, base_path, csv_path, out_path,
                        frame_num, world_space, cubemap,
                        identity={"frame": frame_num, "output_path": out_path})


# ============================================================================
# Sweep Merging
# ============================================================================

def _process_sweep(base_path, sweep_frames, out_path, world_space, cubemap):
    """Process and merge all frames in a sweep into one .npz.

    Returns ``{"n_frames": kept, "n_points": n, "failures": [...]}``. A source
    frame that will not read is EXCLUDED from the merge and comes back in
    ``failures`` (``guarded_item``'s shape, carrying ``error_path``): with
    ``--world`` this read is the frame's own capture-time transform, and a point
    cloud placed with an unknown transform is fabricated geometry, not a
    slightly wrong one. The sweep is therefore one frame short, and says so.
    """
    all_arrays = {}
    failures = []
    kept = 0

    for fn, fp in sweep_frames:
        result = guarded_item(_load_source_frame_item, base_path, fn, fp,
                              world_space, cubemap,
                              identity={"frame": fn, "output_path": out_path})
        if not result.get("success", True):
            failures.append(result)
            continue
        kept += 1
        for col, arr in result["data"].items():
            all_arrays.setdefault(col, []).append(arr)

    if not all_arrays:
        return {"n_frames": 0, "n_points": 0, "failures": failures}

    merged = {col: np.concatenate(arrs) for col, arrs in all_arrays.items()}
    np.savez_compressed(out_path, **merged)
    return {"n_frames": kept, "n_points": len(merged['x']), "failures": failures}


def _process_sweep_worker(args):
    """Parallel worker for per-sweep processing (ADR 0007 per-item policy)."""
    base_path, sweep_id, sweep_frames, out_path, world_space, cubemap = args
    result = guarded_item(_process_sweep, base_path, sweep_frames, out_path,
                          world_space, cubemap,
                          identity={"sweep_id": sweep_id, "output_path": out_path})
    if not result.get("success", True):
        # The merge or the write died, so every SOURCE frame in this sweep lost
        # its output. Name them all: the ledger is denominated in source frames,
        # and a sweep id sitting in a frame column is the very confusion the
        # report denominator was fixed for.
        result = {**result, "n_frames": 0, "n_points": 0,
                  "failures": [dict(result, frame=fn) for fn, _ in sweep_frames]}
    return result


# ============================================================================
# Main Entry Point
# ============================================================================

def run_process(args: argparse.Namespace | types.SimpleNamespace, *, dropped: DropLedger):
    """Process raw CSV data and write to output/processed/.

    ``dropped`` is REQUIRED: this step reads every source frame's metadata (for
    the sweep grouping, and again for the world transform) and it is where a
    corrupt one is first met. It records and never exits on a drop -- the exit
    belongs to whoever owns the whole invocation (``cli.main`` standalone,
    ``run.run_pipeline`` in the pipeline), because a step that exits on its own
    behalf skips the steps after it. The ``sys.exit(1)`` calls below are usage
    errors, not drops: a missing directory is not an incomplete run.

    Writes ``<output>/processed/NNNNNN.npz`` per source frame, or
    ``sweep_NNNNNN.npz`` per sweep with ``--per-sweep`` (the sweep's frames'
    columns concatenated), and ``processing.json``: ``colorize``,
    ``world_space``, ``per_sweep``, ``cubemap_dir``, ``num_frames`` (source
    frames processed) and ``source``. Colour comes from the cube camera
    folder beside the LiDAR folder, or ``--cubemap-dir``; with ``--colorize``
    and no cube folder found it warns and goes on uncoloured, as it does for
    a found cube folder with no readable ``sensor_config.json``; a cube named
    by ``--cubemap-dir`` without one is a usage error. A ``sensor_config.json``
    that does not give every face's ``rotation_offset`` is a usage error
    either way: each point's face and pixel come from those rotations, never
    from the face names.

    Parameters
    ----------
    args : argparse.Namespace | types.SimpleNamespace
        The step's arguments: ``path``, ``output`` (default
        ``<path>/analysis``), ``colorize``, ``cubemap_dir``, ``world``,
        ``per_sweep``, ``workers`` and the range flags.
    dropped : DropLedger
        The invocation's ledger.
    """
    base_path = args.path
    if not os.path.isdir(base_path):
        print(f"ERROR: {base_path} not found")
        sys.exit(1)

    csv_frames = discover_csv_frames(base_path)
    if not csv_frames:
        print(f"ERROR: No CSV files found in {os.path.join(base_path, 'raw')}")
        sys.exit(1)

    # Optional frame-range filter (additive; no flags -> unchanged). The SAME
    # rule the analyze step's manifest join and the drop report's denominator
    # use, so all three agree on which source frames this run owns.
    csv_frames = scope_frames(csv_frames, args)
    if not csv_frames:
        print("ERROR: No frames in the requested range")
        sys.exit(1)

    world_space = args.world
    per_sweep = args.per_sweep
    # FIXME: with --cubemap-dir alone this is the directory string, not True, so
    # processing.json's "colorize" holds that path, and analyze's and export's
    # banners (which list steps by `v is True`) leave colorize out. With neither
    # flag it is None, so "colorize" is written as null, not false.
    do_colorize = args.colorize or args.cubemap_dir

    # Resolve cubemap. Its faces' rotations are read once, here, never per
    # frame (common.cube_faces: names are not directions, RS ADR-0046). A cube
    # with no readable sensor_config.json (RS writes it only with
    # bExportConfigMetadata on) is skipped and reported when DISCOVERED, and
    # fails loud when NAMED by --cubemap-dir; a config that is there but lacks
    # the rotations is refused either way (mind #10).
    cubemap_dir = None
    cubemap = None
    if do_colorize:
        if not HAS_PIL:
            print("ERROR: Pillow required for colorization: pip install Pillow")
            sys.exit(1)
        cubemap_dir = args.cubemap_dir or find_cubemap_dir(base_path)
        if cubemap_dir and os.path.isdir(cubemap_dir):
            try:
                cubemap = load_cubemap(cubemap_dir)
            except ValueError as e:
                print(f"ERROR: cannot colorize: {e}")
                sys.exit(1)
            if cubemap is None:
                why = (f"{cubemap_dir} has no readable sensor_config.json, so its "
                       "faces' rotations are unknown")
                if args.cubemap_dir:
                    print(f"ERROR: cannot colorize: {why}")
                    sys.exit(1)
                print(f"WARNING: --colorize: {why}; the points stay uncoloured")
                do_colorize = False
                cubemap_dir = None
        else:
            if args.cubemap_dir:
                print(f"ERROR: Cubemap directory not found: {args.cubemap_dir}")
                sys.exit(1)
            print("WARNING: --colorize specified but no cubemap directory found, skipping")
            do_colorize = False
            cubemap_dir = None

    # Output directory
    output_root = getattr(args, 'output', None) or os.path.join(base_path, 'analysis')
    out_dir = os.path.join(output_root, PROCESSED_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    # Print plan
    steps = []
    if do_colorize:
        steps.append("colorize")
    if world_space:
        steps.append("world-transform")
    if per_sweep:
        steps.append("per-sweep merge")
    if not steps:
        steps.append("copy (no transforms)")

    print(f"Processing {len(csv_frames)} frames: {', '.join(steps)}")
    if cubemap is not None:
        print(f"  Cubemap: {cubemap.dir} (prefix: {cubemap.prefix})")

    t0 = time.perf_counter()

    if per_sweep:
        # Group by sweep, merge (parallelized per-sweep). A frame whose metadata
        # will not decode is recorded here and placed in NO sweep.
        sweeps = group_frames_by_sweep(base_path, csv_frames, dropped=dropped)
        n_grouped = sum(len(f) for f in sweeps.values())
        print(f"  {len(sweeps)} sweeps across {n_grouped} frames")

        work_items = []
        for sweep_id, sweep_frames in sorted(sweeps.items()):
            out_path = os.path.join(out_dir, f'sweep_{sweep_id:06d}.npz')
            work_items.append((base_path, sweep_id, sweep_frames, out_path,
                               world_space, cubemap))

        workers = resolve_workers(len(work_items), getattr(args, 'workers', None))
        if workers > 1:
            print(f"  Workers: {workers}")

        results = run_parallel(_process_sweep_worker, work_items, workers=workers,
                               label="sweeps", quiet=False)

        # The workers cannot see this ledger, so they carry their failures back
        # (ADR 0007, and commit 3a's shape). Recorded per SOURCE frame.
        record_frame_failures(dropped,
                              [f for r in results for f in r["failures"]])

        total_points = 0
        n_processed = sum(r["n_frames"] for r in results)
        for r in sorted(results, key=lambda r: r["sweep_id"]):
            total_points += r["n_points"]
            print(f"  Sweep {r['sweep_id']}: {r['n_frames']} frames -> "
                  f"{r['n_points']:,} points")

        print(f"  Done: {len(sweeps)} sweeps, {total_points:,} points")
    else:
        # Per-frame processing (parallelized)
        work_items = []
        for fn, fp in csv_frames:
            out_path = os.path.join(out_dir, f'{fn:06d}.npz')
            work_items.append((base_path, fp, out_path, fn, world_space, cubemap))

        workers = resolve_workers(len(work_items), getattr(args, 'workers', None))
        if workers > 1:
            print(f"  Workers: {workers}")

        results = run_parallel(_process_frame, work_items, workers=workers,
                               label="processing", quiet=False)
        record_frame_failures(dropped, results)
        n_processed = sum(1 for r in results if r.get("success", True))
        total_points = sum(r.get("n_points", 0) for r in results)
        print(f"  Done: {n_processed} frames, {total_points:,} points")

    elapsed = time.perf_counter() - t0
    print(f"  Time: {elapsed:.1f}s -> {out_dir}")

    # Write manifest. num_frames counts the source frames actually PROCESSED,
    # not the ones asked for: a frame this step dropped contributed nothing to
    # the .npz files this manifest describes, exactly as a lane manifest's
    # frame_count counts rows rather than files (lane-output.md).
    manifest = {
        "colorize": do_colorize,
        "world_space": world_space,
        "per_sweep": per_sweep,
        "cubemap_dir": cubemap_dir,
        "num_frames": n_processed,
        "source": "raw",
    }
    with open(os.path.join(out_dir, PROCESSING_MANIFEST), 'w') as f:
        json.dump(manifest, f, indent=2)
