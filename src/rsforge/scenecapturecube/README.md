# SceneCaptureCube Analysis

## Overview

Python toolkit for processing and analyzing SceneCaptureCubeSensor output data. Reads 6 face images per frame (PosX, NegX, PosY, NegY, PosZ, NegZ) and produces equirectangular panoramas, cross layouts, per-face quality metrics, and seam analysis.

## Requirements

```bash
uv sync
```

## Quick Start

```bash
# Console mode — print per-face statistics
uv run scenecapturecube-analysis /path/to/SceneCaptureCubeSensor

# Pipeline mode — equirect panoramas + cross layouts + plots
uv run scenecapturecube-analysis /path/to/SceneCaptureCubeSensor -o analysis/

# Custom equirectangular width
uv run scenecapturecube-analysis /path/to/Sensor -o analysis/ --equirect-width 2048 -w 8
```

## Modes

### Console Mode (no `-o`)

Prints per-face brightness, sharpness, and seam quality to terminal.

```bash
uv run scenecapturecube-analysis /path/to/SceneCaptureCubeSensor
```

Output:
```
SceneCaptureCube Analysis -- SceneCaptureCubeSensor
============================================================
Face resolution: 512x512
Faces: 6
Frames: 150

Face                      Brightness      Sharpness
--------------------------------------------------
+X (Forward)                  118.2          420.3
-X (Back)                     105.1          380.5
+Y (Right)                    112.4          395.2
-Y (Left)                     110.8          402.1
+Z (Up)                       145.3          185.7
-Z (Down)                      62.4          290.6

Mean seam difference: 8.2
Worst seam:          14.5 (PosX_top-PosZ_bottom)
Face size:           512x512
```

### Pipeline Mode (`-o`)

Generates equirectangular panoramas, horizontal cross layouts, face strips, sequence plots, and summary files.

```bash
# Full pipeline
uv run scenecapturecube-analysis /path/to/Sensor -o analysis/

# Light mode (rendered frames + stats only, skip matplotlib plots)
uv run scenecapturecube-analysis /path/to/Sensor -o analysis/ --light
```

## Options

```
positional:
  sensor_dir                    Path to cubemap sensor export directory

output:
  --output, -o                  Output directory (triggers pipeline mode)
  --equirect-width              Equirectangular output width (default: 4× face size)
  --light                       Skip matplotlib plots
  --dpi                         Output DPI (default: 150)
  --quiet, -q                   Suppress progress output

frame selection:
  --start-frame                 First frame number to process
  --end-frame                   Last frame number to process

performance:
  --workers, -w                 Parallel workers (default: half the CPUs this process may use)
```

## Expected Directory Layout

```
SceneCaptureCubeSensor/
├── sensor_config.json      # faces[].rotation_offset: REQUIRED (see below)
├── rgb_PosX/               # face images; which way each looks is its rotation_offset
│   ├── 000000.png
│   └── ...
├── rgb_NegX/
├── rgb_PosY/
├── rgb_NegY/
├── rgb_PosZ/
├── rgb_NegZ/
└── metadata/               # Per-frame JSON (optional)
```

## Output Structure

```
analysis/
├── _summary.json                   # Per-face stats + seam quality
├── _summary.png                    # 2-panel composite
├── frame_statistics.csv            # Per-frame per-face brightness, sharpness, seam
├── frames/
│   ├── equirectangular/            # 360° panorama PNGs (2:1 aspect)
│   │   ├── 000000.png
│   │   └── _frame_manifest.json
│   ├── cross/                      # Horizontal cross layout (4×3 grid)
│   │   ├── 000000.png
│   │   └── _frame_manifest.json
│   └── strip/                      # 6 faces side-by-side
│       ├── 000000.png
│       └── _frame_manifest.json
└── sequence/                       # Time-series plots
    ├── face_brightness.png
    ├── face_sharpness.png
    └── seam_quality.png
```

**`--light` mode** skips `sequence/` and `_summary.png`.

## Face Coordinate System

The sensor uses UE5 coordinates (X=forward, Y=right, Z=up). Which way a face
looks is its `rotation_offset` in `sensor_config.json`, relative to the cube
sensor, and the panorama reads it there (`common/cube_faces.py`): a face looks
along its rotation's X axis, the image's right is its Y axis and the image's up
its Z axis (UE `FRotationMatrix`). A face's NAME is not its direction in every
capture. RS wrote three tables:

| Face | Since RS `bca30147` (RS ADR-0046): looks | yaw, pitch | RS `264a0685` (2026-02-16) to `bca30147`: looks | yaw, pitch |
|------|------|-----|------|-----|
| PosX | +X forward | 0°, 0° | −X back | 180°, 0° |
| NegX | −X back | 180°, 0° | +X forward | 0°, 0° |
| PosY | +Y right | 90°, 0° | −Y left | −90°, 0° |
| NegY | −Y left | −90°, 0° | +Y right | 90°, 0° |
| PosZ | +Z up | 0°, 90° | +Z up | 0°, 90° |
| NegZ | −Z down | 0°, −90° | −Z down | 0°, −90° |

The third table is the cube's first commit, RS `e9feb08b` (2026-02-16 14:11),
until RS `264a0685` (15:34 the same day), about 1 h 23 min: the X and Y faces
looked along their names, but PosZ had pitch −90° (it looked down, −Z) and
NegZ pitch 90° (up, +Z). All three record each face's true rotation in
`rotation_offset`, which is why the lane reads it.

Roll is 0° on every face in all three. Image up (current table) is +Z for the
four side faces; the PosZ image's top edge points toward −X and NegZ's toward
+X. A capture with no readable `sensor_config.json` (RS writes it only with
`bExportConfigMetadata` on) still gets stats, cross and strip; pipeline mode
skips only the panorama, and prints a NOTE saying so. A `sensor_config.json`
that is there but does not give every face's `rotation_offset` stops pipeline
mode with a `ValueError` before any frame is read: the names cannot stand in.

The per-face labels in the console table and the plots (`+X (Forward)`, ...)
name the FACE. On a capture from before RS ADR-0046 the `+X (Forward)` row is
the backward view, and the seam pairs and the cross tiles are placed by name
too (see TECHNICAL.md).

Each face captures a 90° FOV square image. Together they form a complete 360° cubemap.

## Dependencies

- numpy
- opencv-python (cv2)
- matplotlib (optional with `--light`)
