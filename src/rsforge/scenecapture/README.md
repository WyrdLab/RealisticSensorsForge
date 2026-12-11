# SceneCapture Analysis

## Overview

Python toolkit for processing and analyzing SceneCaptureSensor output data. Reads RGB PNG images captured from `SCS_FinalColorLDR` (tonemapped, exposure-adjusted output).

## Requirements

```bash
uv sync
```

## Quick Start

```bash
# Console mode — print statistics only
uv run scenecapture-analysis /path/to/SceneCaptureSensor

# Pipeline mode — temporal diffs + plots + summary
uv run scenecapture-analysis /path/to/SceneCaptureSensor -o analysis/

# With frame range and parallel workers
uv run scenecapture-analysis /path/to/SceneCaptureSensor -o analysis/ --start-frame 2 -w 8
```

## Modes

### Console Mode (no `-o`)

Prints image quality statistics to terminal.

```bash
uv run scenecapture-analysis /path/to/SceneCaptureSensor
```

Output:
```
SceneCapture Analysis -- SceneCaptureSensor
============================================================
Resolution: 640x480

Source: rgb/
Frames: 150

Metric                        Min         Mean          Max
---------------------------------------------------------------
Brightness                  98.2        112.5        124.1
Sharpness (Lap var)        210.3        385.6        520.1
Mean R                      95.1        108.2        119.3
Mean G                     102.4        115.8        128.0
Mean B                      97.8        113.5        125.4
Resolution                 307200 pixels
```

### Pipeline Mode (`-o`)

Generates temporal difference frames, sequence plots, and summary files.

```bash
# Full pipeline
uv run scenecapture-analysis /path/to/SceneCaptureSensor -o analysis/

# Light mode (temporal diffs + stats only, skip matplotlib plots)
uv run scenecapture-analysis /path/to/SceneCaptureSensor -o analysis/ --light
```

## Options

```
positional:
  sensor_dir                    Path to scene capture sensor export directory

output:
  --output, -o                  Output directory (triggers pipeline mode)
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
SceneCaptureSensor/
├── sensor_config.json          # Camera parameters
├── rgb/                        # RGB PNG images
│   ├── 000000.png
│   └── ...
└── metadata/                   # Per-frame JSON (optional)
    └── ...
```

## Output Structure

```
analysis/
├── _summary.json               # Brightness + sharpness statistics
├── _summary.png                # 2-panel composite
├── frame_statistics.csv        # Per-frame brightness, sharpness, RGB channels
├── frames/
│   └── temporal_diff/          # Amplified frame-to-frame differences
│       ├── 000001.png
│       └── _frame_manifest.json
└── sequence/                   # Time-series plots
    ├── brightness.png
    ├── sharpness.png
    ├── rgb_channels.png
    └── histogram_brightness.png
```

**`--light` mode** skips `sequence/` and `_summary.png`.

## Dependencies

- numpy
- opencv-python (cv2)
- matplotlib (optional with `--light`)
