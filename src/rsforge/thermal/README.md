// rsforge/thermal/README.md
# Thermal Analysis Toolkit

## Overview

Python toolkit for processing and analyzing ThermalSensor output data. Reads raw EXR files containing float temperature values in degrees Celsius.

## Requirements

```bash
uv sync
```

## Quick Start

```bash
# Console mode — print statistics only
uv run thermal-analysis /path/to/ThermalSensor

# Pipeline mode — colorized frames + plots + summary
uv run thermal-analysis /path/to/ThermalSensor -o analysis/

# With frame range and parallel workers
uv run thermal-analysis /path/to/ThermalSensor -o analysis/ --start-frame 10 --end-frame 100 -w 8
```

## Modes

### Console Mode (no `-o`)

Prints summary statistics to terminal without generating images.

```bash
uv run thermal-analysis /path/to/ThermalSensor
```

Output:
```
Thermal Analysis -- ThermalSensor
============================================================
Config: ambient=20.0°C, sky=-40.0°C, sky_view=0.30, solar_gain=15.0°C, NETD=0.05°C
Display range: [-10.0, 50.0]°C (60.0°C span)
Classes: 29

Source: raw/ (EXR)
Frames: 150

Metric                        Min         Mean          Max
-------------------------------------------------------------
Min temp (°C)                5.21         5.35         5.48
Max temp (°C)               42.10        42.80        43.20
Mean temp (°C)              18.40        19.10        19.80
Resolution                 307200 pixels
```

### Pipeline Mode (`-o`)

Generates colorized frames, legend overlays, sequence plots, and summary files.

```bash
# Full pipeline
uv run thermal-analysis /path/to/ThermalSensor -o analysis/

# Light mode (colorized frames + stats only, skip matplotlib plots)
uv run thermal-analysis /path/to/ThermalSensor -o analysis/ --light

# Explicit color range
uv run thermal-analysis /path/to/ThermalSensor -o analysis/ --temp-range 0 500

# Force log scale (useful for scenes with large temperature spans)
uv run thermal-analysis /path/to/ThermalSensor -o analysis/ --log-temp

# Skip legend frames (faster, no matplotlib needed for colorization)
uv run thermal-analysis /path/to/ThermalSensor -o analysis/ --no-legend

# Parallel with frame range
uv run thermal-analysis /path/to/ThermalSensor -o analysis/ --start-frame 2 --end-frame 50 -w 8
```

## Options

```
positional:
  sensor_dir                    Path to sensor output directory

output:
  --output, -o                  Output directory (triggers pipeline mode)
  --light                       Skip matplotlib plots; output colorized + stats only
  --dpi                         Output DPI (default: 150)
  --quiet, -q                   Suppress progress output

color mapping:
  --temp-range MIN MAX          Explicit color range in °C (default: global min/max)
  --log-temp                    Force logarithmic color scale
  --linear-temp                 Force linear color scale (disable auto-detect)
  --no-legend                   Skip colorized_legend frames

frame selection:
  --start-frame                 First frame number to process
  --end-frame                   Last frame number to process

performance:
  --workers, -w                 Parallel workers (default: half the CPUs this process may use)
```

## Color Range and Scale

By default, colorization uses the **global temperature range** across all frames. A two-pass approach scans every frame's min/max first, then colorizes with a consistent scale so all frames are directly comparable.

**Log scale auto-detection:** When the ratio `max_temp / min_temp > 10` (and all temperatures are positive), log-scale normalization is applied automatically. This prevents scenes with wide dynamic range (e.g., 5°C ambient + 1600°C exhaust) from washing out cool regions. Override with `--log-temp` or `--linear-temp`.

**Explicit range:** `--temp-range 0 500` clamps colorization to 0–500°C. Temperatures outside this range are clipped to the colormap endpoints.

## Expected Directory Layout

```
ThermalSensor/
├── sensor_config.json          # Sensor parameters + class list
├── raw/                        # Float EXR files (temperature in °C)
│   ├── 000000.exr
│   └── ...
└── metadata/                   # Per-frame JSON (optional)
    └── ...
```

## Output Structure

```
analysis/
├── _summary.json                           # Statistics + config + color range
├── _summary.png                            # 2-panel composite (histogram + temporal)
├── frame_statistics.csv                    # Per-frame min, max, mean, std, median
├── frames/
│   ├── colorized/                          # Ironbow colorized PNGs (global range)
│   │   ├── 000000.png
│   │   ├── 000001.png
│   │   ├── ...
│   │   └── _frame_manifest.json            # Frame sync manifest
│   └── colorized_legend/                   # Colorized + temperature colorbar overlay
│       ├── 000000.png
│       ├── 000001.png
│       ├── ...
│       └── _frame_manifest.json
└── sequence/                               # Time-series and aggregate plots
    ├── histogram_mean_temperature.png       # Distribution of per-frame means
    ├── temporal_temperature.png             # Min/mean/max over time
    ├── histogram_pixel_temperature.png      # Pooled pixel temperature distribution
    └── spatial_variance.png                 # Per-pixel std dev heatmap
```

**`--light` mode** skips everything under `sequence/` and `frames/colorized_legend/`, producing only `frames/colorized/`, `frame_statistics.csv`, and `_summary.json`.

**Frame manifests** (`_frame_manifest.json`) are written into each frame image directory for use with `make_grid_video.py --sync`. See the top-level README for details.

## Decoding EXR in Custom Scripts

```python
import OpenEXR, Imath, numpy as np

exr = OpenEXR.InputFile("000000.exr")
dw = exr.header()["dataWindow"]
w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
buf = exr.channel("R", Imath.PixelType(Imath.PixelType.FLOAT))
temperature_c = np.frombuffer(buf, dtype=np.float32).reshape(h, w)
```

## Dependencies

- numpy
- opencv-python (cv2)
- matplotlib (optional with `--light`)
- OpenEXR
