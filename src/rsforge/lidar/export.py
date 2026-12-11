# lidar/export.py
"""Export LiDAR data to PLY, PCD, LAS formats.

Reads from output/processed/ when available, otherwise raw CSV.
"""
import argparse
import os
import struct
import sys
import time
import types
import numpy as np

from rsforge.common.discovery import filter_frame_range
from rsforge.lidar.core.data import (
    OUTPUT_DIR, load_csv, load_npz,
    discover_csv_frames, discover_processed_frames,
    resolve_data_source,
)
from rsforge.common.parallel import resolve_workers, run_parallel


# ============================================================================
# Field Selection
# ============================================================================

ALL_FIELDS = ['xyz', 'normals', 'intensity', 'incidence', 'rgba', 'class', 'instance', 'channel']
DEFAULT_FIELDS = ['xyz', 'normals', 'intensity', 'rgba']

FIELD_ALIASES = {
    'rgb': 'rgba',
    'color': 'rgba',
    'normal': 'normals',
    'semantic': 'class',
    'label': 'class',
}


def parse_fields(field_str: str):
    """Parse a comma-separated field list into canonical field names.

    Names are lower-cased and aliases mapped (``rgb`` and ``color`` to
    ``rgba``, ``normal`` to ``normals``, ``semantic`` and ``label`` to
    ``class``); an unknown name is warned about and dropped. Exactly ``all``
    gives :data:`ALL_FIELDS`.

    Parameters
    ----------
    field_str : str
        E.g. ``xyz,rgb``.

    Returns
    -------
    list[str]
        The names in first-seen order, each once; :data:`DEFAULT_FIELDS` when
        none is valid.
    """
    if field_str == 'all':
        return ALL_FIELDS[:]
    parts = [f.strip().lower() for f in field_str.split(',')]
    result = []
    for p in parts:
        p = FIELD_ALIASES.get(p, p)
        if p in ALL_FIELDS and p not in result:
            result.append(p)
        elif p not in ALL_FIELDS:
            print(f"  Warning: unknown field '{p}', ignoring")
    return result if result else DEFAULT_FIELDS


# ============================================================================
# PLY Writer
# ============================================================================

def write_ply(filepath: str, data: dict[str, np.ndarray], fields: list[str],
              binary: bool = True):
    """Write a point cloud as PLY, one vertex per point.

    Writes the selected properties only: ``xyz`` and ``normals`` (float),
    ``intensity`` and ``incidence`` (as ``incidence_angle``; float), ``rgba``
    (``red``, ``green``, ``blue``, ``alpha``; uchar), ``class``
    (``class_id``; ushort), ``instance`` (``instance_id``; uint) and
    ``channel`` (``channel_id``; ushort); integers are masked to their width.
    Binary is little-endian; ASCII writes floats with 6 decimals. When
    ``data`` has ``r`` and no ``red`` it is given ``red``, ``green``,
    ``blue`` and ``alpha`` (255 without ``a``) in place.

    Parameters
    ----------
    filepath : str
        The ``.ply`` to write.
    data : dict[str, np.ndarray]
        The columns, as :func:`~rsforge.lidar.core.data.load_csv` names them;
        each selected field's columns must be there.
    fields : list[str]
        Canonical field names (:func:`parse_fields`).
    binary : bool
        Binary rather than ASCII. Default True.
    """
    N = len(data['x'])

    props = []
    if 'xyz' in fields:
        props += [('x', 'float'), ('y', 'float'), ('z', 'float')]
    if 'normals' in fields:
        props += [('nx', 'float'), ('ny', 'float'), ('nz', 'float')]
    if 'intensity' in fields:
        props += [('intensity', 'float')]
    if 'incidence' in fields:
        props += [('incidence_angle', 'float')]
    if 'rgba' in fields:
        props += [('red', 'uchar'), ('green', 'uchar'), ('blue', 'uchar'), ('alpha', 'uchar')]
    elif 'rgb' in fields:
        props += [('red', 'uchar'), ('green', 'uchar'), ('blue', 'uchar')]
    if 'class' in fields:
        props += [('class_id', 'ushort')]
    if 'instance' in fields:
        props += [('instance_id', 'uint')]
    if 'channel' in fields:
        props += [('channel_id', 'ushort')]

    fmt = 'binary_little_endian' if binary else 'ascii'
    header = f"ply\nformat {fmt} 1.0\nelement vertex {N}\n"
    for name, dtype in props:
        header += f"property {dtype} {name}\n"
    header += "end_header\n"

    # Alias color columns
    if 'r' in data and 'red' not in data:
        data['red'] = data['r']
        data['green'] = data['g']
        data['blue'] = data['b']
        data['alpha'] = data.get('a', np.full(N, 255, dtype=np.uint8))

    if binary:
        fmt_map = {'float': 'f', 'uchar': 'B', 'ushort': 'H', 'uint': 'I'}
        struct_fmt = '<' + ''.join(fmt_map[dt] for _, dt in props)

        with open(filepath, 'wb') as f:
            f.write(header.encode('ascii'))
            for i in range(N):
                values = []
                for name, dtype in props:
                    val = data[name][i]
                    if dtype == 'uchar':
                        values.append(int(val) & 0xFF)
                    elif dtype == 'ushort':
                        values.append(int(val) & 0xFFFF)
                    elif dtype == 'uint':
                        values.append(int(val) & 0xFFFFFFFF)
                    else:
                        values.append(float(val))
                f.write(struct.pack(struct_fmt, *values))
    else:
        with open(filepath, 'w') as f:
            f.write(header)
            for i in range(N):
                vals = []
                for name, dtype in props:
                    val = data[name][i]
                    vals.append(f"{float(val):.6f}" if dtype == 'float' else str(int(val)))
                f.write(' '.join(vals) + '\n')


# ============================================================================
# PCD Writer
# ============================================================================

def write_pcd(filepath: str, data: dict[str, np.ndarray], fields: list[str],
              binary: bool = True):
    """Write a point cloud as PCD v0.7 (Open3D/PCL/ROS compatible).

    Writes only ``xyz``, ``normals`` (as ``normal_x``, ``normal_y``,
    ``normal_z``), ``intensity`` and ``rgba`` (one ``rgb`` field: 0xRRGGBB's
    bits read as a float32), all 4-byte floats; ``incidence``, ``class``,
    ``instance`` and ``channel`` are not written. When ``data`` has ``r`` and
    no ``red`` it is given ``red``, ``green``, ``blue`` in place.

    Parameters
    ----------
    filepath : str
        The ``.pcd`` to write.
    data : dict[str, np.ndarray]
        The columns, as :func:`write_ply` takes them.
    fields : list[str]
        Canonical field names (:func:`parse_fields`).
    binary : bool
        Binary rather than ASCII. Default True.
    """
    N = len(data['x'])

    pcd_fields = []
    pcd_sizes = []
    pcd_types = []
    pcd_counts = []
    col_names = []

    if 'xyz' in fields:
        pcd_fields += ['x', 'y', 'z']
        pcd_sizes += [4, 4, 4]
        pcd_types += ['F', 'F', 'F']
        pcd_counts += [1, 1, 1]
        col_names += ['x', 'y', 'z']
    if 'normals' in fields:
        pcd_fields += ['normal_x', 'normal_y', 'normal_z']
        pcd_sizes += [4, 4, 4]
        pcd_types += ['F', 'F', 'F']
        pcd_counts += [1, 1, 1]
        col_names += ['nx', 'ny', 'nz']
    if 'intensity' in fields:
        pcd_fields += ['intensity']
        pcd_sizes += [4]
        pcd_types += ['F']
        pcd_counts += [1]
        col_names += ['intensity']
    if 'rgb' in fields or 'rgba' in fields:
        pcd_fields += ['rgb']
        pcd_sizes += [4]
        pcd_types += ['F']
        pcd_counts += [1]
        col_names += ['_rgb_packed']

    header = (
        f"# .PCD v0.7 - Point Cloud Data\n"
        f"VERSION 0.7\n"
        f"FIELDS {' '.join(pcd_fields)}\n"
        f"SIZE {' '.join(str(s) for s in pcd_sizes)}\n"
        f"TYPE {' '.join(pcd_types)}\n"
        f"COUNT {' '.join(str(c) for c in pcd_counts)}\n"
        f"WIDTH {N}\n"
        f"HEIGHT 1\n"
        f"VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {N}\n"
        f"DATA {'binary' if binary else 'ascii'}\n"
    )

    # Alias color columns
    if 'r' in data and 'red' not in data:
        data['red'], data['green'], data['blue'] = data['r'], data['g'], data['b']

    if binary:
        with open(filepath, 'wb') as f:
            f.write(header.encode('ascii'))
            for i in range(N):
                for cname in col_names:
                    if cname == '_rgb_packed':
                        r = int(data['red'][i])
                        g = int(data['green'][i])
                        b = int(data['blue'][i])
                        rgb_int = (r << 16) | (g << 8) | b
                        f.write(struct.pack('<f', struct.unpack('<f', struct.pack('<I', rgb_int))[0]))
                    else:
                        f.write(struct.pack('<f', float(data[cname][i])))
    else:
        with open(filepath, 'w') as f:
            f.write(header)
            for i in range(N):
                vals = []
                for cname in col_names:
                    if cname == '_rgb_packed':
                        r = int(data['red'][i])
                        g = int(data['green'][i])
                        b = int(data['blue'][i])
                        rgb_int = (r << 16) | (g << 8) | b
                        packed = struct.unpack('<f', struct.pack('<I', rgb_int))[0]
                        vals.append(f"{packed}")
                    else:
                        vals.append(f"{float(data[cname][i]):.6f}")
                f.write(' '.join(vals) + '\n')


# ============================================================================
# LAS Writer
# ============================================================================

def write_las(filepath: str, data: dict[str, np.ndarray], fields: list[str]):
    """Write a point cloud as LAS 1.2, point format 2 (needs laspy).

    Coordinates at 1 mm resolution, offset to their floored minima;
    ``intensity`` times 65535 as uint16 (so 0-1 input fills the range),
    ``rgba`` as 16-bit colour (times 257), ``class`` as the classification,
    which point format 2 holds in 5 bits: an id above 31 raises OverflowError
    (the FIXME below). Normals, incidence, instance and channel are not
    written.
    Without laspy it prints an error and writes nothing.

    Parameters
    ----------
    filepath : str
        The ``.las`` to write.
    data : dict[str, np.ndarray]
        The columns, as :func:`write_ply` takes them.
    fields : list[str]
        Canonical field names (:func:`parse_fields`).

    Returns
    -------
    None
        Nothing; the file is written to ``filepath``.
    """
    try:
        import laspy
    except ImportError:
        print("ERROR: laspy required for LAS output: pip install laspy")
        return

    x, y, z = data['x'], data['y'], data['z']
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets = [np.floor(x.min()), np.floor(y.min()), np.floor(z.min())]
    header.scales = [0.001, 0.001, 0.001]

    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z

    if 'intensity' in fields:
        las.intensity = (data['intensity'] * 65535).astype(np.uint16)
    if 'rgb' in fields or 'rgba' in fields:
        r_col = data.get('r', data.get('red'))
        g_col = data.get('g', data.get('green'))
        b_col = data.get('b', data.get('blue'))
        las.red = (r_col.astype(np.uint16) * 257)
        las.green = (g_col.astype(np.uint16) * 257)
        las.blue = (b_col.astype(np.uint16) * 257)
    if 'class' in fields:
        # FIXME: LAS 1.2 point format 2 keeps classification in 5 bits; laspy
        # raises OverflowError for an id above 31 (class 40 did), so one such
        # point fails the whole file.
        las.classification = data['class_id'].astype(np.uint8)

    las.write(filepath)


# ============================================================================
# Format Writer Dispatch
# ============================================================================

def write_output(filepath: str, data: dict[str, np.ndarray], fmt: str,
                 fields: list[str], binary: bool = True):
    """Write a point cloud in one of the export formats.

    Parameters
    ----------
    filepath : str
        The file to write.
    data : dict[str, np.ndarray]
        The columns, as :func:`write_ply` takes them.
    fmt : str
        ``ply``, ``pcd`` or ``las``; any other value writes nothing (the
        FIXME below).
    fields : list[str]
        Canonical field names (:func:`parse_fields`).
    binary : bool
        Binary rather than ASCII; LAS ignores it. Default True.
    """
    # FIXME: an unknown fmt writes nothing and returns normally. The CLI's
    # --format choices stop one, but `lidar run` takes export.format from its
    # config file unchecked, and run_export then reports the files as written.
    if fmt == 'ply':
        write_ply(filepath, data, fields, binary)
    elif fmt == 'pcd':
        write_pcd(filepath, data, fields, binary)
    elif fmt == 'las':
        write_las(filepath, data, fields)


# ============================================================================
# Export Workers
# ============================================================================

def _export_frame_worker(args):
    """Worker: load one frame (npz or csv) and write to target format."""
    src_path, out_path, fmt, fields, binary, is_npz = args
    data = load_npz(src_path) if is_npz else load_csv(src_path)
    write_output(out_path, data, fmt, fields, binary)
    return len(data['x'])


# ============================================================================
# Main Entry Point
# ============================================================================

def run_export(args: argparse.Namespace | types.SimpleNamespace):
    """Run the export step: write frames as PLY, PCD or LAS.

    Takes no drop ledger, unlike ``run_process`` and ``run_analyze``: it reads
    only the ``.npz``/``.csv`` an earlier step already vouched for and never
    per-frame metadata, so there is nothing here for one to record. An
    unreadable input still ABORTS the step rather than being recorded -- a known
    gap, parked deliberately, because turning that abort into a recorded drop is
    a behaviour change that needs its own red test.

    Reads processed ``.npz`` when the process step's manifest exists (unless
    ``--raw``), else the raw CSVs; a manifest with no ``.npz`` beside it exits
    1 even when raw CSVs exist, deliberately (the NOTE below). Writes
    ``<output>/export/NNNNNN.<fmt>`` (``sweep_NNNNNN.<fmt>`` for a sweep) per
    frame, or one ``accumulated.<fmt>`` with ``--accumulate``. ``--frame``
    exports that one frame and ignores the range flags; ``--list`` only
    prints the frames.
    Exits 1 when the path, the frames or the named frame is missing.

    Parameters
    ----------
    args : argparse.Namespace | types.SimpleNamespace
        The step's arguments: ``path``, ``output`` (default
        ``<path>/analysis``), ``raw``, ``format``, ``fields``, ``ascii``,
        ``list``, ``frame``, ``accumulate``, ``workers`` and the range flags.

    Returns
    -------
    None
        Nothing; the outcome is the output files and the exit status.
    """
    base_path = args.path
    if not os.path.isdir(base_path):
        print(f"ERROR: {base_path} not found")
        sys.exit(1)

    fields = parse_fields(args.fields)
    binary = not args.ascii
    fmt = args.format

    # List mode
    if args.list:
        output_dir = args.output or os.path.join(base_path, OUTPUT_DIR)
        source_type, proc_info = resolve_data_source(
            base_path, output_dir=output_dir, prefer_raw=args.raw)
        if source_type == 'processed':
            frames = discover_processed_frames(output_dir)
            label = "processed"
        else:
            frames = discover_csv_frames(base_path)
            label = "raw CSV"
        if not frames:
            print("No frames found")
        else:
            print(f"{len(frames)} frames ({label}):")
            for fn, fp in frames:
                size_kb = os.path.getsize(fp) / 1024
                print(f"  {fn:06d}  ({size_kb:.0f} KB)")
        return

    # Resolve data source
    output_dir = args.output or os.path.join(base_path, OUTPUT_DIR)
    source_type, proc_info = resolve_data_source(
        base_path, output_dir=output_dir, prefer_raw=args.raw)

    # NOTE: when the process step dropped every frame it still writes
    # processing.json, so resolve_data_source (core/data.py) chooses
    # 'processed' from the manifest alone; no .npz is found and this exits 1
    # ("No frames found") below, although raw frames exist. That stop is
    # deliberate (owner, 2026-10-30): processed points were asked for and
    # can be in another frame (world space, colorized), so exporting raw ones
    # in their place would pass off different data. analyze falls back to raw
    # there and this does not, on purpose. `lidar run` still saves its
    # pipeline_config.json and drop report before this exit propagates.
    if source_type == 'processed':
        frames = discover_processed_frames(output_dir)
        is_npz = True
        steps = [k for k, v in proc_info.items() if v is True]
        print(f"LiDAR Export: {fmt.upper()}, {'binary' if binary else 'ascii'}, "
              f"from processed ({', '.join(steps)})")
    else:
        frames = discover_csv_frames(base_path)
        is_npz = False
        print(f"LiDAR Export: {fmt.upper()}, {'binary' if binary else 'ascii'}, from raw CSV")

    if not frames:
        print("ERROR: No frames found")
        sys.exit(1)

    # Single frame filter
    if args.frame is not None:
        frames = [(fn, fp) for fn, fp in frames if fn == args.frame]
        if not frames:
            print(f"ERROR: Frame {args.frame} not found")
            sys.exit(1)
    else:
        # Optional frame-range filter (additive; no flags -> unchanged)
        keep = set(filter_frame_range(
            sorted(fn for fn, _ in frames),
            getattr(args, 'start_frame', None), getattr(args, 'end_frame', None),
            getattr(args, 'max_frames', None) or 0))
        frames = [(fn, fp) for fn, fp in frames if fn in keep]
        if not frames:
            print("ERROR: No frames in the requested range")
            sys.exit(1)

    out_dir = os.path.join(output_dir, 'export')
    os.makedirs(out_dir, exist_ok=True)

    print(f"  Fields: {', '.join(fields)}")
    print(f"  Frames: {len(frames)}")

    # Accumulate mode: merge all into one file
    if args.accumulate:
        all_data = {}
        for fn, fp in frames:
            data = load_npz(fp) if is_npz else load_csv(fp)
            for col in data:
                all_data.setdefault(col, []).append(data[col])

        merged = {col: np.concatenate(arrs) for col, arrs in all_data.items()}
        out_path = os.path.join(out_dir, f'accumulated.{fmt}')
        write_output(out_path, merged, fmt, fields, binary)
        print(f"  Accumulated {len(frames)} frames -> {len(merged['x']):,} points -> {out_path}")
        return

    # Per-frame export (auto-parallel)
    t0 = time.perf_counter()
    work_items = []
    for fn, fp in frames:
        stem = f'{fn:06d}' if not os.path.basename(fp).startswith('sweep_') else f'sweep_{fn:06d}'
        out_path = os.path.join(out_dir, f'{stem}.{fmt}')
        work_items.append((fp, out_path, fmt, fields, binary, is_npz))

    workers = resolve_workers(len(work_items), getattr(args, 'workers', None))
    if workers > 1:
        print(f"  Workers: {workers}")

    results = run_parallel(_export_frame_worker, work_items, workers=workers,
                           label="exporting", quiet=False)
    total_points = sum(results)

    elapsed = time.perf_counter() - t0
    print(f"  Done: {len(frames)} files, {total_points:,} points, {elapsed:.1f}s -> {out_dir}")
