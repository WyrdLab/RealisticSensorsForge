# Depth Analysis

## Overview

Python toolkit for processing and analyzing DepthSensor output data. Reads raw EXR files containing float32 depth values in Unreal units (centimeters).

## Requirements

```bash
uv sync
```

## Quick Start

```bash
# Console mode — print statistics only
uv run depth-analysis /path/to/DepthSensor

# Pipeline mode — colorized frames + edge maps + plots
uv run depth-analysis /path/to/DepthSensor -o analysis/

# With frame range and parallel workers
uv run depth-analysis /path/to/DepthSensor -o analysis/ --start-frame 10 --end-frame 100 -w 8
```

## Modes

### Console Mode (no `-o`)

Prints summary statistics to terminal without generating images.

```bash
uv run depth-analysis /path/to/DepthSensor
```

Output:
```
Depth Analysis -- DepthSensor
============================================================
Depth range: [10, 50000] cm
Scale mode: Linear

Source: raw/ (.exr)
Frames: 150

Metric                        Min         Mean          Max
---------------------------------------------------------------
Min depth (cm)               12.3         14.1         15.8
Max depth (cm)            48200.0      49100.0      49800.0
Mean depth (cm)            1820.5       1950.3       2100.1
Coverage                   92.1%        94.5%        96.8%
Resolution                 307200 pixels
```

### Pipeline Mode (`-o`)

Generates colorized frames, depth edge maps, coverage maps, sequence plots, and summary files.

```bash
# Full pipeline
uv run depth-analysis /path/to/DepthSensor -o analysis/

# Light mode (frames + stats only, skip matplotlib plots)
uv run depth-analysis /path/to/DepthSensor -o analysis/ --light
```

## Options

```
positional:
  sensor_dir                    Path to depth sensor export directory

output:
  --output, -o                  Output directory (triggers pipeline mode)
  --light                       Skip matplotlib plots; output frames + stats only
  --dpi                         Output DPI (default: 150)
  --quiet, -q                   Suppress progress output

frame selection:
  --start-frame                 First frame number to process
  --end-frame                   Last frame number to process

performance:
  --workers, -w                 Parallel workers (default: half the CPUs this process may use)
```

## Color Range

Colorization uses the depth range from `sensor_config.json` when available (`depth_config.min_depth` / `max_depth`). Falls back to the observed global min/max across all frames. This ensures consistent colorization so all frames are directly comparable.

## Expected Directory Layout

```
DepthSensor/
├── sensor_config.json          # Depth config + camera parameters
├── raw/                        # Float EXR files (depth in cm)
│   ├── 000000.exr
│   └── ...
└── metadata/                   # Per-frame JSON (optional)
    └── ...
```

## Output Structure

```
analysis/
├── _summary.json               # Statistics + depth range + coverage
├── _summary.png                # 3-panel composite
├── frame_statistics.csv        # Per-frame min, max, mean, std, median, coverage
├── frames/
│   ├── colorized/              # INFERNO colormap depth PNGs
│   │   ├── 000000.png
│   │   └── _frame_manifest.json
│   ├── edges/                  # Sobel depth discontinuity maps
│   │   ├── 000000.png
│   │   └── _frame_manifest.json
│   └── coverage/               # Binary valid-depth masks
│       ├── 000000.png
│       └── _frame_manifest.json
└── sequence/                   # Time-series plots
    ├── depth_range.png
    ├── histogram_mean_depth.png
    ├── coverage.png
    └── depth_std.png
```

**`--light` mode** skips `sequence/` and `_summary.png`.

## Dependencies

- numpy
- opencv-python (cv2)
- matplotlib (optional with `--light`)
- OpenEXR
