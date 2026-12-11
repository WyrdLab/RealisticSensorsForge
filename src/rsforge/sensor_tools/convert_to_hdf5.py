#!/usr/bin/env python3
"""
convert_to_hdf5.py - Convert RealisticSensors output to HDF5 format

Converts the folder-based sensor output structure into a single HDF5 file
while preserving the hierarchy: /ActorName/SensorName/OutputType/...

Usage:
    uv run rsforge convert-hdf5 /path/to/SensorSystem [options]
    
Examples:
    # Convert everything
    uv run rsforge convert-hdf5 ./Saved/RealisticSensors/SensorSystem
    
    # Convert specific sensors only
    uv run rsforge convert-hdf5 ./SensorSystem --sensors FrontCamera,DVSSensor
    
    # Exclude metadata, compress output
    uv run rsforge convert-hdf5 ./SensorSystem --exclude-outputs metadata --compress
    
    # Use config file
    uv run rsforge convert-hdf5 ./SensorSystem --config conversion_config.json
"""  # noqa: D400, D406, D407 -- verbatim: parse_args uses it as the --help epilog

import argparse
import json
import struct
import sys
import zipfile
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

# Optional imports for image formats
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import OpenEXR


# =============================================================================
# File Type Handlers
# =============================================================================

def load_image_pil(filepath: Path) -> Optional[np.ndarray]:
    """Read a PNG/JPG/BMP image with Pillow.

    Parameters
    ----------
    filepath : Path
        The image.

    Returns
    -------
    np.ndarray or None
        The pixels as Pillow decodes them (e.g. (H, W) or (H, W, C)); None,
        with a printed message, without Pillow or when the file does not load.
    """
    if not HAS_PIL:
        print(f"  [WARN] PIL not installed, skipping {filepath.name}")
        return None
    try:
        img = Image.open(filepath)
        return np.array(img)
    except Exception as e:
        print(f"  [ERROR] Failed to load {filepath}: {e}")
        return None


def load_exr(filepath: Path) -> Optional[np.ndarray]:
    """Read an EXR file as float32 with OpenEXR.

    Parameters
    ----------
    filepath : Path
        The EXR file.

    Returns
    -------
    np.ndarray or None
        (H, W, 3) or (H, W, 4) from R, G, B (and A); (H, W) from Y or a lone
        channel; half floats widened to float32. None, with a printed message,
        for another channel layout or any failure.
    """
    try:
        exr = OpenEXR.InputFile(str(filepath))
        header = exr.header()
        dw = header['dataWindow']
        width = dw.max.x - dw.min.x + 1
        height = dw.max.y - dw.min.y + 1
        channels = list(header['channels'].keys())
        n_pixels = width * height

        def to_array(name):
            raw = exr.channel(name)
            if len(raw) == n_pixels * 4:
                return np.frombuffer(raw, dtype=np.float32).reshape(height, width)
            elif len(raw) == n_pixels * 2:
                return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(height, width)
            else:
                raise ValueError(f"Unexpected size for '{name}': {len(raw)} bytes ({width}x{height})")

        if 'R' in channels and 'G' in channels and 'B' in channels:
            r, g, b = to_array('R'), to_array('G'), to_array('B')
            if 'A' in channels:
                return np.stack([r, g, b, to_array('A')], axis=-1)
            return np.stack([r, g, b], axis=-1)
        elif 'Y' in channels:
            return to_array('Y')
        elif len(channels) == 1:
            return to_array(channels[0])
        else:
            print(f"  [WARN] Unsupported EXR channel layout: {channels}")
            return None
    except Exception as e:
        print(f"  [ERROR] Failed to load EXR {filepath}: {e}")
        return None


def load_dvs_csv(filepath: Path) -> dict:
    """Read DVS events from a CSV file: a header, then ``x,y,t,p`` rows.

    Parameters
    ----------
    filepath : Path
        The CSV file.

    Returns
    -------
    dict or None
        ``x``, ``y`` (uint16), ``t`` (int64) and ``p`` (uint8) arrays; None,
        with a printed message, when the file does not load, including a
        header-only file (the FIXME below).
    """
    try:
        # CSV format: x,y,t,p with header
        data = np.loadtxt(filepath, delimiter=',', skiprows=1, dtype=np.int64)
        
        # FIXME: a header-only file (a window with no events) loads as shape
        # (0,), the reshape below makes that (1, 0), the empty branch is never
        # reached, and data[:, 0] raises: the file comes back None and its frame
        # is left out of the HDF5 instead of being written empty.
        if data.ndim == 1:
            # Single event
            data = data.reshape(1, -1)
        
        if data.shape[0] == 0:
            return {'x': np.array([], dtype=np.uint16),
                    'y': np.array([], dtype=np.uint16),
                    't': np.array([], dtype=np.int64),
                    'p': np.array([], dtype=np.uint8)}
        
        return {
            'x': data[:, 0].astype(np.uint16),
            'y': data[:, 1].astype(np.uint16),
            't': data[:, 2].astype(np.int64),
            'p': data[:, 3].astype(np.uint8)
        }
    except Exception as e:
        print(f"  [ERROR] Failed to load DVS CSV {filepath}: {e}")
        return None


def load_dvs_binary(filepath: Path) -> dict:
    """Read DVS events from a binary ``.dvs`` file (DVS2 format).

    Layout: the ``DVS2`` magic; a little-endian header of frame, start_ns,
    end_ns (int64) and width, height, event count (int32); then packed 13-byte
    events: x, y (uint16), t (int64), p (uint8).

    Parameters
    ----------
    filepath : Path
        The ``.dvs`` file.

    Returns
    -------
    dict or None
        ``x``, ``y``, ``t``, ``p`` arrays and ``_meta`` (``frame_number``,
        ``start_ns``, ``end_ns``, ``width``, ``height``); None, with a printed
        message, for a wrong magic or any failure.
    """
    try:
        with open(filepath, 'rb') as f:
            # Magic: DVS2 (4 bytes)
            magic = f.read(4)
            if magic != b'DVS2':
                print(f"  [WARN] Invalid DVS magic: {magic}, skipping {filepath.name}")
                return None
            
            # Header: frame(8) + start_ns(8) + end_ns(8) + width(4) + height(4) + num_events(4)
            header = struct.unpack('<qqqiii', f.read(36))
            frame_num, start_ns, end_ns, width, height, num_events = header
            
            # Events: x(u16) + y(u16) + t(i64) + p(u8) = 13 bytes each
            event_dtype = np.dtype([
                ('x', '<u2'), ('y', '<u2'), ('t', '<i8'), ('p', 'u1')
            ])
            events = np.frombuffer(f.read(num_events * 13), dtype=event_dtype)
            
            return {
                'x': events['x'].copy(),
                'y': events['y'].copy(),
                't': events['t'].copy(),
                'p': events['p'].copy(),
                '_meta': {
                    'frame_number': frame_num,
                    'start_ns': start_ns,
                    'end_ns': end_ns,
                    'width': width,
                    'height': height
                }
            }
    except Exception as e:
        print(f"  [ERROR] Failed to load DVS binary {filepath}: {e}")
        return None


def load_json(filepath: Path) -> Optional[dict]:
    """Read a JSON file.

    Parameters
    ----------
    filepath : Path
        The file.

    Returns
    -------
    dict or None
        The parsed JSON; None, with a printed message, when it does not load.
    """
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"  [ERROR] Failed to load JSON {filepath}: {e}")
        return None


def load_flo(filepath: Path) -> Optional[np.ndarray]:
    """Read a Middlebury ``.flo`` optical-flow file.

    Parameters
    ----------
    filepath : Path
        The ``.flo`` file.

    Returns
    -------
    np.ndarray or None
        (H, W, 2) float32 (dx, dy); None, with a printed message, for a wrong
        magic or any failure.
    """
    try:
        with open(filepath, 'rb') as f:
            magic = np.frombuffer(f.read(4), dtype=np.float32)[0]
            if magic != 202021.25:
                print(f"  [WARN] Invalid .flo magic: {magic}, skipping {filepath.name}")
                return None
            width = np.frombuffer(f.read(4), dtype=np.int32)[0]
            height = np.frombuffer(f.read(4), dtype=np.int32)[0]
            data = np.frombuffer(f.read(), dtype=np.float32)
            return data.reshape(height, width, 2)
    except Exception as e:
        print(f"  [ERROR] Failed to load .flo {filepath}: {e}")
        return None


def load_kitti_bin(filepath: Path) -> Optional[np.ndarray]:
    """Read a KITTI ``.bin`` point cloud.

    Parameters
    ----------
    filepath : Path
        The ``.bin`` file.

    Returns
    -------
    np.ndarray or None
        (N, 4) float32: x, y, z, intensity; None, with a printed message, on
        failure.
    """
    try:
        data = np.fromfile(filepath, dtype=np.float32)
        return data.reshape(-1, 4)
    except Exception as e:
        print(f"  [ERROR] Failed to load .bin {filepath}: {e}")
        return None


def load_kitti_label(filepath: Path) -> Optional[np.ndarray]:
    """Read a SemanticKITTI ``.label`` file.

    Parameters
    ----------
    filepath : Path
        The ``.label`` file.

    Returns
    -------
    np.ndarray or None
        (N, 2) uint16: the semantic id (lower 16 bits) and the instance id
        (upper 16); None, with a printed message, on failure.
    """
    try:
        raw = np.fromfile(filepath, dtype=np.uint32)
        semantic = (raw & 0xFFFF).astype(np.uint16)
        instance = (raw >> 16).astype(np.uint16)
        return np.stack([semantic, instance], axis=-1)
    except Exception as e:
        print(f"  [ERROR] Failed to load .label {filepath}: {e}")
        return None


# =============================================================================
# Discovery
# =============================================================================

def discover_structure(root_path: Path) -> dict:
    """Discover the sensor output structure under a system root.

    Every folder under the root except ``TrackedActors`` is an actor, and
    every folder under an actor a sensor. A sensor's subfolders are its
    outputs, each with its files, sorted; its other files, except
    ``sensor_config.json``, are root files.

    Parameters
    ----------
    root_path : Path
        The SensorSystem output folder.

    Returns
    -------
    dict
        ``{"actors": {actor: {"sensors": {sensor: {"config": Path or None,
        "outputs": {output: [Path, ...]}, "root_files": [Path, ...]}}}},
        "tracked_actors": Path or None}``. An output folder with no files is
        left out; actors and sensors are in listing order.
    """
    structure = {'actors': {}, 'tracked_actors': None}
    
    # Check for TrackedActors
    tracked_path = root_path / 'TrackedActors'
    if tracked_path.exists():
        structure['tracked_actors'] = tracked_path
    
    # Iterate through actor folders
    for actor_path in root_path.iterdir():
        if not actor_path.is_dir():
            continue
        if actor_path.name == 'TrackedActors':
            continue
            
        actor_name = actor_path.name
        structure['actors'][actor_name] = {'sensors': {}}
        
        # Iterate through sensor folders
        for sensor_path in actor_path.iterdir():
            if not sensor_path.is_dir():
                continue
                
            sensor_name = sensor_path.name
            sensor_data = {'config': None, 'outputs': {}, 'root_files': []}
            
            # Check for sensor_config.json
            config_file = sensor_path / 'sensor_config.json'
            if config_file.exists():
                sensor_data['config'] = config_file
            
            # Iterate through sensor folder contents
            for item in sensor_path.iterdir():
                if item.is_file() and item.name == 'sensor_config.json':
                    continue
                    
                if item.is_dir():
                    # Output subfolder (rgb, depth, dvs, metadata, etc.)
                    output_name = item.name
                    files = sorted(item.glob('*'))
                    if files:
                        sensor_data['outputs'][output_name] = files
                elif item.is_file():
                    # Loose file at sensor root (e.g., imu_data.csv)
                    sensor_data['root_files'].append(item)
            
            sensor_data['root_files'].sort()
            structure['actors'][actor_name]['sensors'][sensor_name] = sensor_data
    
    return structure


def filter_structure(structure: dict, config: dict) -> dict:
    """Filter a discovered structure by include and exclude lists.

    An empty include list includes everything; an exclude wins over an
    include. A sensor stays when it keeps an output, a config or a root file;
    an actor when it keeps a sensor.

    Parameters
    ----------
    structure : dict
        As :func:`discover_structure` returns it.
    config : dict
        ``include_actors``, ``exclude_actors``, ``include_sensors``,
        ``exclude_sensors``, ``include_outputs`` and ``exclude_outputs``: lists
        of names, each optional.

    Returns
    -------
    dict
        The same shape, filtered.
    """
    filtered = {'actors': {}, 'tracked_actors': structure.get('tracked_actors')}
    
    include_actors = set(config.get('include_actors', []))
    exclude_actors = set(config.get('exclude_actors', []))
    include_sensors = set(config.get('include_sensors', []))
    exclude_sensors = set(config.get('exclude_sensors', []))
    include_outputs = set(config.get('include_outputs', []))
    exclude_outputs = set(config.get('exclude_outputs', []))
    
    for actor_name, actor_data in structure['actors'].items():
        # Filter actors
        if include_actors and actor_name not in include_actors:
            continue
        if actor_name in exclude_actors:
            continue
            
        filtered_actor = {'sensors': {}}
        
        for sensor_name, sensor_data in actor_data['sensors'].items():
            # Filter sensors
            if include_sensors and sensor_name not in include_sensors:
                continue
            if sensor_name in exclude_sensors:
                continue
                
            filtered_sensor = {
                'config': sensor_data['config'],
                'outputs': {},
                'root_files': sensor_data.get('root_files', []),
            }
            
            for output_name, files in sensor_data['outputs'].items():
                # Filter outputs
                if include_outputs and output_name not in include_outputs:
                    continue
                if output_name in exclude_outputs:
                    continue
                    
                filtered_sensor['outputs'][output_name] = files
            
            if filtered_sensor['outputs'] or filtered_sensor['config'] or filtered_sensor['root_files']:
                filtered_actor['sensors'][sensor_name] = filtered_sensor
        
        if filtered_actor['sensors']:
            filtered['actors'][actor_name] = filtered_actor
    
    return filtered


# =============================================================================
# HDF5 Writing
# =============================================================================

def _is_dvs_csv(filepath: Path) -> bool:
    """Check if a CSV file is DVS event format by reading its header."""
    try:
        with open(filepath, 'r') as f:
            header = f.readline().strip()
        return header == 'x,y,t,p'
    except Exception:
        return False


def get_file_type(filepath: Path) -> str:
    """Classify a file by its extension, ignoring case.

    Parameters
    ----------
    filepath : Path
        The file.

    Returns
    -------
    str
        ``image`` (png, jpg, jpeg, bmp), ``exr``, ``csv``, ``dvs_binary``,
        ``json``, ``flo``, ``kitti_bin`` (``.bin``), ``kitti_label`` or
        ``unknown``.
    """
    ext = filepath.suffix.lower()
    if ext in ['.png', '.jpg', '.jpeg', '.bmp']:
        return 'image'
    elif ext == '.exr':
        return 'exr'
    elif ext == '.csv':
        return 'csv'
    elif ext == '.dvs':
        return 'dvs_binary'
    elif ext == '.json':
        return 'json'
    elif ext == '.flo':
        return 'flo'
    elif ext == '.bin':
        return 'kitti_bin'
    elif ext == '.label':
        return 'kitti_label'
    else:
        return 'unknown'


def write_to_hdf5(structure: dict, output_path: Path, compress: bool = False,
                  dry_run: bool = False):
    """Write the discovered structure to one HDF5 file.

    Groups follow ``/<actor>/<sensor>/<output>``; ``TrackedActors`` JSONs are
    string datasets under ``/TrackedActors``. A sensor's config is its
    group's ``sensor_config`` attribute (JSON text); root files are datasets
    named by their stem. Each output is written by its FIRST file's type:
    images, EXRs and ``.flo`` as one stacked ``data`` dataset plus
    ``frame_numbers``, a row per frame read; a DVS CSV (header
    ``x,y,t,p``) or ``.dvs`` as a group per frame holding ``x``, ``y``, ``t``,
    ``p``; other CSVs, KITTI ``.bin`` and ``.label`` as a dataset per frame;
    JSON as a string dataset per frame. An output that ends up empty is
    removed with a warning. With ``dry_run`` it only prints the plan.

    Parameters
    ----------
    structure : dict
        As :func:`discover_structure` or :func:`filter_structure` returns it.
    output_path : Path
        The ``.h5`` to write; overwritten.
    compress : bool
        gzip, level 4, on the array datasets. Default False.
    dry_run : bool
        Print what would be written and write nothing. Default False.

    Returns
    -------
    None
        Nothing; the file is written.
    """
    compression = 'gzip' if compress else None
    compression_opts = 4 if compress else None
    
    if dry_run:
        print("\n[DRY RUN] Would write the following structure:")
        for actor_name, actor_data in structure['actors'].items():
            print(f"\n/{actor_name}/")
            for sensor_name, sensor_data in actor_data['sensors'].items():
                print(f"  /{sensor_name}/")
                if sensor_data['config']:
                    print("    sensor_config (attribute)")
                for f in sensor_data.get('root_files', []):
                    print(f"    {f.stem} (dataset from {f.name})")
                for output_name, files in sensor_data['outputs'].items():
                    print(f"    /{output_name}/ ({len(files)} files)")
        return
    
    print(f"\nWriting to {output_path}...")
    
    with h5py.File(output_path, 'w') as hf:
        # Store metadata
        hf.attrs['source'] = 'RealisticSensors'
        hf.attrs['version'] = '1.0'
        hf.attrs['compressed'] = compress
        
        # Process TrackedActors if present
        if structure.get('tracked_actors'):
            tracked_path = structure['tracked_actors']
            print("\nProcessing TrackedActors...")
            tracked_grp = hf.create_group('TrackedActors')
            
            for json_file in sorted(tracked_path.glob('*.json')):
                data = load_json(json_file)
                if data:
                    # Store as JSON string
                    frame_name = json_file.stem
                    tracked_grp.create_dataset(
                        frame_name,
                        data=json.dumps(data),
                        dtype=h5py.special_dtype(vlen=str)
                    )
        
        # Process each actor
        for actor_name, actor_data in structure['actors'].items():
            print(f"\nProcessing actor: {actor_name}")
            actor_grp = hf.create_group(actor_name)
            
            for sensor_name, sensor_data in actor_data['sensors'].items():
                print(f"  Sensor: {sensor_name}")
                sensor_grp = actor_grp.create_group(sensor_name)
                
                # Store sensor config as attribute
                if sensor_data['config']:
                    config_data = load_json(sensor_data['config'])
                    if config_data:
                        sensor_grp.attrs['sensor_config'] = json.dumps(config_data)
                
                # Write loose files at sensor root as direct datasets
                for root_file in sensor_data.get('root_files', []):
                    _write_root_file(sensor_grp, root_file, compression, compression_opts)
                
                # Process each output type
                for output_name, files in sensor_data['outputs'].items():
                    print(f"    Output: {output_name} ({len(files)} files)")
                    
                    if not files:
                        continue
                    
                    file_type = get_file_type(files[0])
                    output_grp = sensor_grp.create_group(output_name)
                    
                    if file_type == 'image':
                        _write_stacked(output_grp, files, load_image_pil,
                                       compression, compression_opts)
                    elif file_type == 'exr':
                        _write_stacked(output_grp, files, load_exr,
                                       compression, compression_opts)
                    elif file_type == 'csv':
                        # Detect DVS CSV by header (x,y,t,p)
                        if _is_dvs_csv(files[0]):
                            _write_dvs_events(output_grp, files, 'csv', compression, compression_opts)
                        else:
                            _write_csv_generic(output_grp, files, compression, compression_opts)
                    elif file_type == 'dvs_binary':
                        _write_dvs_events(output_grp, files, 'binary', compression, compression_opts)
                    elif file_type == 'json':
                        _write_json_files(output_grp, files)
                    elif file_type == 'flo':
                        _write_stacked(output_grp, files, load_flo,
                                       compression, compression_opts)
                    elif file_type == 'kitti_bin':
                        _write_kitti_bin(output_grp, files, compression, compression_opts)
                    elif file_type == 'kitti_label':
                        _write_kitti_labels(output_grp, files, compression, compression_opts)
                    else:
                        print(f"      [SKIP] Unknown file type: {files[0].suffix}")
                    
                    # Warn if group ended up empty (e.g., EXR library missing)
                    if len(output_grp) == 0 and len(output_grp.attrs) == 0:
                        print(f"      [WARN] No data written for {output_name}/ — check library support")
                        del sensor_grp[output_name]
    
    print(f"\nDone! Output: {output_path}")
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"File size: {file_size_mb:.2f} MB")


def _write_root_file(grp: h5py.Group, filepath: Path, compression, compression_opts):
    """Write a loose file directly as a dataset on the parent group."""
    file_type = get_file_type(filepath)
    ds_name = filepath.stem
    print(f"    Root file: {filepath.name}")

    try:
        if file_type == 'csv':
            # Read header for column names
            with open(filepath, 'r') as f:
                header_line = f.readline().strip()
            columns = [c.strip() for c in header_line.split(',')]

            data = np.loadtxt(filepath, delimiter=',', skiprows=1)
            ds = grp.create_dataset(
                ds_name, data=data,
                compression=compression, compression_opts=compression_opts
            )
            ds.attrs['columns'] = columns
            ds.attrs['source_file'] = filepath.name

        elif file_type == 'json':
            data = load_json(filepath)
            if data:
                grp.create_dataset(
                    ds_name, data=json.dumps(data),
                    dtype=h5py.special_dtype(vlen=str)
                )

        elif file_type == 'image':
            img = load_image_pil(filepath)
            if img is not None:
                grp.create_dataset(
                    ds_name, data=img,
                    compression=compression, compression_opts=compression_opts
                )

        elif file_type == 'exr':
            img = load_exr(filepath)
            if img is not None:
                grp.create_dataset(
                    ds_name, data=img,
                    compression=compression, compression_opts=compression_opts
                )

        else:
            print(f"      [SKIP] Unknown file type: {filepath.suffix}")

    except Exception as e:
        print(f"      [ERROR] Failed to write {filepath.name}: {e}")


def _write_stacked(grp: h5py.Group, files: list, load, compression,
                   compression_opts):
    """Write same-shaped frames as one stacked ``data`` plus ``frame_numbers``.

    ``load`` reads one file to an array or None. The first file that loads
    is the template: it sets the frame shape and dtype; nothing is written
    when no file loads. Any other file that does not load, or loads at
    another shape or dtype, is skipped with a warning and gets no row (a
    frame is never cast: a 16-bit PNG among 8-bit ones would saturate), so
    ``data[i]`` is frame ``frame_numbers[i]`` and ``data`` holds only the
    frames read.
    """
    # FIXME: an odd-shaped first frame that LOADS is still the template, so
    # frames 0 (odd shape), 1, 2 keep only frame 0 and skip every later one.
    # Choosing the template well needs every frame's shape before the first
    # write (a header pre-pass per kind, or the most common shape).
    ds = None
    frame_numbers = []
    for f in files:
        arr = load(f)
        if arr is not None and ds is None:
            ds = grp.create_dataset(
                'data',
                shape=(len(files),) + arr.shape,
                maxshape=(None,) + arr.shape,  # trimmed to the frames read, below
                dtype=arr.dtype,
                compression=compression,
                compression_opts=compression_opts,
                chunks=(1,) + arr.shape  # Chunk per frame for efficient access
            )
        if arr is not None and arr.shape == ds.shape[1:] and arr.dtype == ds.dtype:
            ds[len(frame_numbers)] = arr
            frame_numbers.append(int(f.stem))
        else:
            print(f"      [WARN] Skipping {f.name} (shape or dtype mismatch, or load error)")
    if ds is None:
        return
    ds.resize(len(frame_numbers), axis=0)

    grp.create_dataset('frame_numbers', data=np.array(frame_numbers, dtype=np.int64))


def _write_dvs_events(grp: h5py.Group, files: list, format_type: str,
                      compression, compression_opts):
    """Write DVS events as separate x, y, t, p datasets per frame."""
    # Create subgroups for each frame
    frame_numbers = []
    
    for f in files:
        if format_type == 'csv':
            events = load_dvs_csv(f)
        else:
            events = load_dvs_binary(f)
        
        if events is None:
            continue
        
        frame_num = int(f.stem)
        frame_numbers.append(frame_num)
        
        frame_grp = grp.create_group(f.stem)
        
        for key in ['x', 'y', 't', 'p']:
            if key in events:
                frame_grp.create_dataset(
                    key,
                    data=events[key],
                    compression=compression,
                    compression_opts=compression_opts
                )
        
        # Store metadata if present (from binary format)
        if '_meta' in events:
            for k, v in events['_meta'].items():
                frame_grp.attrs[k] = v
    
    grp.attrs['frame_numbers'] = np.array(frame_numbers, dtype=np.int64)


def _write_csv_generic(grp: h5py.Group, files: list, compression, compression_opts):
    """Write generic per-frame CSV files (e.g., LiDAR point clouds)."""
    columns = None
    frame_numbers = []

    for f in files:
        try:
            # Read header for column names (from first file only)
            if columns is None:
                with open(f, 'r') as fh:
                    header_line = fh.readline().strip()
                columns = [c.strip() for c in header_line.split(',')]

            data = np.loadtxt(f, delimiter=',', skiprows=1)
            if data.ndim == 1 and len(columns) > 1:
                data = data.reshape(1, -1)

            frame_num = int(f.stem)
            frame_numbers.append(frame_num)

            grp.create_dataset(
                f.stem, data=data,
                compression=compression, compression_opts=compression_opts
            )
        except Exception as e:
            print(f"      [WARN] Failed to load {f.name}: {e}")

    if columns:
        grp.attrs['columns'] = columns
    if frame_numbers:
        grp.attrs['frame_numbers'] = np.array(frame_numbers, dtype=np.int64)


def _write_json_files(grp: h5py.Group, files: list):
    """Write JSON metadata files."""
    frame_numbers = []
    
    # Store each JSON as a string dataset
    for f in files:
        data = load_json(f)
        if data:
            frame_num = int(f.stem)
            frame_numbers.append(frame_num)
            
            # Store as JSON string
            grp.create_dataset(
                f.stem,
                data=json.dumps(data),
                dtype=h5py.special_dtype(vlen=str)
            )
    
    if frame_numbers:
        grp.attrs['frame_numbers'] = np.array(frame_numbers, dtype=np.int64)


def _write_kitti_bin(grp: h5py.Group, files: list, compression, compression_opts):
    """Write KITTI binary point clouds as per-frame (N, 4) datasets."""
    frame_numbers = []

    for f in files:
        pc = load_kitti_bin(f)
        if pc is None:
            continue

        frame_num = int(f.stem)
        frame_numbers.append(frame_num)

        grp.create_dataset(
            f.stem, data=pc,
            compression=compression, compression_opts=compression_opts
        )

    if frame_numbers:
        grp.attrs['frame_numbers'] = np.array(frame_numbers, dtype=np.int64)
        grp.attrs['columns'] = ['x', 'y', 'z', 'intensity']


def _write_kitti_labels(grp: h5py.Group, files: list, compression, compression_opts):
    """Write SemanticKITTI .label files as per-frame (N, 2) uint16 datasets."""
    frame_numbers = []

    for f in files:
        labels = load_kitti_label(f)
        if labels is None:
            continue

        frame_num = int(f.stem)
        frame_numbers.append(frame_num)

        grp.create_dataset(
            f.stem, data=labels,
            compression=compression, compression_opts=compression_opts
        )

    if frame_numbers:
        grp.attrs['frame_numbers'] = np.array(frame_numbers, dtype=np.int64)
        grp.attrs['columns'] = ['semantic_id', 'instance_id']


# =============================================================================
# ZIP Export
# =============================================================================

def write_to_zip(structure: dict, output_path: Path, input_dir: Path,
                 dry_run: bool = False):
    """Write the selected sensor data to a ZIP, keeping the folder layout.

    sensor_config.json and root-level files are always included, then the
    selected output folders' files, then ``TrackedActors/*.json``; entries
    are ``<actor>/<sensor>/...``, deflated. With ``dry_run`` it only prints
    the plan.

    Parameters
    ----------
    structure : dict
        As :func:`discover_structure` or :func:`filter_structure` returns it.
    output_path : Path
        The ``.zip`` to write; overwritten.
    input_dir : Path
        Not used.
    dry_run : bool
        Print what would be written and write nothing. Default False.

    Returns
    -------
    None
        Nothing; the file is written.
    """
    if dry_run:
        print("\n[DRY RUN] Would zip the following:")
        for actor_name, actor_data in structure['actors'].items():
            for sensor_name, sensor_data in actor_data['sensors'].items():
                prefix = f"  {actor_name}/{sensor_name}"
                if sensor_data['config']:
                    print(f"{prefix}/sensor_config.json")
                for f in sensor_data.get('root_files', []):
                    print(f"{prefix}/{f.name}")
                for output_name, files in sensor_data['outputs'].items():
                    print(f"{prefix}/{output_name}/ ({len(files)} files)")
        return

    print(f"\nZipping to {output_path}...")
    file_count = 0

    with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for actor_name, actor_data in structure['actors'].items():
            for sensor_name, sensor_data in actor_data['sensors'].items():
                sensor_prefix = f"{actor_name}/{sensor_name}"
                print(f"  {sensor_prefix}")

                # Always include sensor_config.json
                if sensor_data['config']:
                    arcname = f"{sensor_prefix}/sensor_config.json"
                    zf.write(sensor_data['config'], arcname)
                    file_count += 1

                # Always include root files
                for f in sensor_data.get('root_files', []):
                    arcname = f"{sensor_prefix}/{f.name}"
                    zf.write(f, arcname)
                    file_count += 1

                # Selected output folders
                for output_name, files in sensor_data['outputs'].items():
                    for f in files:
                        arcname = f"{sensor_prefix}/{output_name}/{f.name}"
                        zf.write(f, arcname)
                        file_count += 1

        # TrackedActors
        if structure.get('tracked_actors'):
            tracked_path = structure['tracked_actors']
            for f in sorted(tracked_path.glob('*.json')):
                arcname = f"TrackedActors/{f.name}"
                zf.write(f, arcname)
                file_count += 1

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nDone! {file_count} files → {output_path} ({file_size_mb:.1f} MB)")


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    """Parse the ``rsforge convert-hdf5`` command line.

    The module docstring is the help's epilog.

    Returns
    -------
    argparse.Namespace
        ``input_dir``, ``output``, the comma-separated filters (``sensors``,
        ``exclude_sensors``, ``actors``, ``exclude_actors``, ``outputs``,
        ``exclude_outputs``), ``compress``, ``config``, ``dry_run``,
        ``interactive`` and ``zip``.
    """
    parser = argparse.ArgumentParser(
        description='Convert RealisticSensors output to HDF5 or ZIP format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument('input_dir', type=Path,
                        help='Path to SensorSystem output directory')
    parser.add_argument('-o', '--output', type=Path, default=None,
                        help='Output path or directory (default: {input_dir}.h5)')
    
    # Filtering
    parser.add_argument('--sensors', type=str, default=None,
                        help='Comma-separated sensor names to include')
    parser.add_argument('--exclude-sensors', type=str, default=None,
                        help='Comma-separated sensor names to exclude')
    parser.add_argument('--actors', type=str, default=None,
                        help='Comma-separated actor names to include')
    parser.add_argument('--exclude-actors', type=str, default=None,
                        help='Comma-separated actor names to exclude')
    parser.add_argument('--outputs', type=str, default=None,
                        help='Comma-separated output types to include (rgb, depth, dvs, metadata, etc.)')
    parser.add_argument('--exclude-outputs', type=str, default=None,
                        help='Comma-separated output types to exclude')
    
    # Options
    parser.add_argument('--compress', action='store_true',
                        help='Enable gzip compression (HDF5)')
    parser.add_argument('--config', '-c', type=Path, default=None,
                        help='Path to JSON config file')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be converted without writing')
    parser.add_argument('-i', '--interactive', action='store_true',
                        help='Interactive mode: select actors/sensors/outputs with checkboxes')
    parser.add_argument('--zip', action='store_true',
                        help='Export as ZIP instead of HDF5')
    
    return parser.parse_args()


def main():
    """Run ``rsforge convert-hdf5``: discover, filter, then write HDF5 and/or ZIP.

    The filter comes from the ``--interactive`` prompts, or from ``--config``
    (include/exclude lists, or the interactive tool's ``selections``) with
    the CLI's lists overriding it. The output is the input folder's name with
    ``.h5`` / ``.zip``, beside the input by default or in an ``-o`` folder;
    ``-o`` can also name a file (its suffix says which format it is for). The
    suffix REPLACES a dotted folder name's last part: ``Session_2026.10.30``
    gives ``Session_2026.10.h5`` (the FIXME below). Exits 1 when the input is
    missing, 0 when nothing matches or the prompts are cancelled.
    """
    args = parse_args()
    
    # Validate input
    if not args.input_dir.exists():
        print(f"Error: Input directory not found: {args.input_dir}")
        sys.exit(1)
    
    # Discover structure
    print(f"Discovering structure in {args.input_dir}...")
    structure = discover_structure(args.input_dir)
    
    total_sensors = sum(len(a['sensors']) for a in structure['actors'].values())
    print(f"Found {len(structure['actors'])} actors, {total_sensors} sensors")
    
    if structure.get('tracked_actors'):
        print("Found TrackedActors data")
    
    # Determine output path early (needed by interactive mode for config save location)
    # Defer extension — will be set based on output_format
    # FIXME: output_base.with_suffix() below replaces a dotted folder name's last
    # part instead of appending to it: Session_2026.10.30 -> Session_2026.10.h5.
    # The same holds in an -o folder.
    output_base = args.output
    if output_base is None:
        output_base = args.input_dir.parent / args.input_dir.name
    elif output_base.is_dir() or not output_base.suffix:
        output_base.mkdir(parents=True, exist_ok=True)
        output_base = output_base / args.input_dir.name
    else:
        output_base.parent.mkdir(parents=True, exist_ok=True)
    
    # --- Interactive mode ---
    if args.interactive:
        try:
            import questionary  # noqa: F401
        except ImportError:
            print("Error: Interactive mode requires 'questionary' package.")
            print("Install: uv add questionary")
            sys.exit(1)
        
        try:
            from .interactive_select import run_interactive, apply_selections
        except ImportError:
            from interactive_select import run_interactive, apply_selections
        
        config = run_interactive(structure, args.input_dir,
                                 output_path=output_base.with_suffix('.h5'),
                                 compress=args.compress)
        if config is None:
            print("Cancelled.")
            sys.exit(0)
        
        filtered = apply_selections(structure, config)
        compress = config.get('compress', False)
        output_format = config.get('output_format', 'hdf5')
    
    else:
        # --- Config file or CLI args ---
        config = {
            'include_actors': [],
            'exclude_actors': [],
            'include_sensors': [],
            'exclude_sensors': [],
            'include_outputs': [],
            'exclude_outputs': [],
            'compress': args.compress
        }
        
        if args.config:
            if args.config.exists():
                with open(args.config) as f:
                    file_config = json.load(f)
                    config.update(file_config)
            else:
                print(f"Warning: Config file not found: {args.config}")
        
        # CLI args override config file
        if args.sensors:
            config['include_sensors'] = [s.strip() for s in args.sensors.split(',')]
        if args.exclude_sensors:
            config['exclude_sensors'] = [s.strip() for s in args.exclude_sensors.split(',')]
        if args.actors:
            config['include_actors'] = [s.strip() for s in args.actors.split(',')]
        if args.exclude_actors:
            config['exclude_actors'] = [s.strip() for s in args.exclude_actors.split(',')]
        if args.outputs:
            config['include_outputs'] = [s.strip() for s in args.outputs.split(',')]
        if args.exclude_outputs:
            config['exclude_outputs'] = [s.strip() for s in args.exclude_outputs.split(',')]
        
        # Detect config format: selections-based or include/exclude
        if 'selections' in config:
            try:
                from .interactive_select import apply_selections
            except ImportError:
                from interactive_select import apply_selections
            filtered = apply_selections(structure, config)
        else:
            filtered = filter_structure(structure, config)
        
        compress = config.get('compress', args.compress)
        
        # CLI --zip flag overrides config
        if args.zip:
            output_format = 'zip'
        else:
            output_format = config.get('output_format', 'hdf5')
    
    # Check we have something to convert
    filtered_sensors = sum(len(a['sensors']) for a in filtered['actors'].values())
    if filtered_sensors == 0:
        print("No sensors match the filter criteria.")
        sys.exit(0)
    
    print(f"Converting: {len(filtered['actors'])} actors, {filtered_sensors} sensors")
    
    # Write output(s)
    # If user passed -o with an explicit extension, respect it for the primary format
    if args.output and args.output.suffix:
        primary_path = args.output
    else:
        primary_path = None

    if output_format in ('hdf5', 'both'):
        h5_path = primary_path if (primary_path and primary_path.suffix == '.h5') else output_base.with_suffix('.h5')
        write_to_hdf5(filtered, h5_path, compress=compress, dry_run=args.dry_run)

    if output_format in ('zip', 'both'):
        zip_path = primary_path if (primary_path and primary_path.suffix == '.zip') else output_base.with_suffix('.zip')
        write_to_zip(filtered, zip_path, args.input_dir, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
