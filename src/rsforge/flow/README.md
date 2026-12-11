# Optical Flow Analysis

A Python toolkit for visualizing and analyzing optical flow data from the RealisticSensors Unreal Engine plugin.

## Installation

```bash
# Clone or copy the rsforge.flow folder to your project
pip install numpy matplotlib opencv-python

# Optional: for native EXR support (faster, more robust)
# included in [all] extras Imath
```

If `OpenEXR` is not installed, the toolkit falls back to OpenCV for EXR reading.

## Quick Start

```bash
# Console stats for all frames
uv run flow-analysis sensor_output/

# Full image pipeline (every frame colorized + sequence plots)
uv run flow-analysis sensor_output/ -o analysis/

# Parallel processing
uv run flow-analysis sensor_output/ -o analysis/ -w 8
```

## Commands

### Console Mode (no `-o`)

Prints statistics to terminal without generating images.

```bash
# All frames — sequence summary
uv run flow-analysis sensor_output/

# Single frame — detailed stats
uv run flow-analysis sensor_output/ --frame 42

# Limit range
uv run flow-analysis sensor_output/ --start-frame 10 --end-frame 100

# Cap at N frames
uv run flow-analysis sensor_output/ --max-frames 200
```

### Pipeline Mode (`-o`)

Generates images and summary files.

```bash
# Full pipeline (every frame colorized + sequence plots)
uv run flow-analysis sensor_output/ -o analysis/

# Parallel with 8 workers
uv run flow-analysis sensor_output/ -o analysis/ -w 8

# Light theme, higher DPI
uv run flow-analysis sensor_output/ -o analysis/ --light --dpi 200

# Control histogram/rose sampling density
uv run flow-analysis sensor_output/ -o analysis/ --sample-frames 32
```

**Output Modes:**

| Mode | Output |
|------|--------|
| Console (no `-o`) | Statistics printed to terminal |
| Pipeline (`-o`) | `_summary.png` + `_summary.json` + `sequence/` plots + `frames/colorized/` per frame |

## Options

```
sensor_dir              Path to sensor output directory
--output, -o            Output directory (triggers image generation)
--frame                 Analyze single frame (console mode only)
--max-frames            Limit analysis to N frames (0=all)
--start-frame           First frame to process
--end-frame             Last frame to process
--sample-frames         Frames to sample for histogram/rose (default: 16)
--workers, -w           Parallel workers (default: half the CPUs this process may use)
--flow-dir              Flow subfolder name (default: raw)
--light                 Light theme (default: dark)
--dpi                   Output DPI (default: 150)
--quiet, -q             Suppress progress output
```

## Input Formats

| Format | Extension | Description |
|--------|-----------|-------------|
| EXR | `.exr` | 2-channel float (R=dx, G=dy). Default RealisticSensors output. |
| FLO | `.flo` | Middlebury format (magic `PIEH` + width + height + float pairs). |

Format is auto-detected from file extensions in the flow subfolder. Both formats store signed pixel displacement per frame.

## Expected Input Structure

```
sensor_output/
├── sensor_config.json              # Optional: sensor configuration
├── raw/
│   ├── 000001.exr                  # Per-frame flow (or .flo)
│   ├── 000002.exr
│   └── ...
└── metadata/
    ├── 000001.json                 # Per-frame metadata with timestamps
    ├── 000002.json
    └── ...
```

## Output Structure

```
analysis/
├── _summary.png                    # Top-level 2×2 composite
├── _summary.json                   # Full statistics (aggregate + per-frame)
├── sequence/
│   ├── magnitude_timeseries.png    # Mean/P95/max magnitude over time
│   ├── direction_timeseries.png    # Mean dx/dy over time
│   ├── temporal_consistency.png    # Frame-to-frame magnitude change
│   ├── magnitude_histogram.png     # Distribution of pixel magnitudes
│   └── direction_rose.png          # Polar direction histogram
└── frames/
    └── colorized/
        ├── 000001.png              # HSV color wheel visualization
        ├── 000002.png
        └── ...                     # Every frame by default
```

## Configuration

### Resolution and Encoding

Resolution is read from flow image dimensions. The `MaxFlow` encoding parameter is recorded in `sensor_config.json` and used during C++ export — the analysis toolkit reads already-decoded pixel displacements, so no decoding configuration is needed.

### Timestamps

Timestamps are read from per-frame metadata JSON files (`metadata/NNNNNN.json`): the frame's `capture_end_ns` — its render instant (RS ADR-0034) — through the shared `common.capture_reader` (which also converts pre-ADR-0034 captures), then the legacy `timestamp_s` or `timestamp` (seconds). When available, all time-series plots use seconds on the X-axis. Without metadata, frame numbers are used.

## Visualizations

| Name | Location | Description |
|------|----------|-------------|
| `magnitude_timeseries` | `sequence/` | Mean, P95, and max flow magnitude over time |
| `direction_timeseries` | `sequence/` | Mean dx and dy components over time |
| `temporal_consistency` | `sequence/` | Frame-to-frame mean magnitude change |
| `magnitude_histogram` | `sequence/` | Log-scale distribution of pixel magnitudes |
| `direction_rose` | `sequence/` | Polar histogram of flow directions |
| `colorized` | `frames/colorized/` | HSV color wheel per frame |
| `_summary` | top-level | 2×2 composite with stats panel |

See `TECHNICAL.md` for detailed descriptions of each visualization.

## Examples

```bash
# Quick sanity check on a single frame
uv run flow-analysis sensor_output/ --frame 0

# Full analysis with parallel processing
uv run flow-analysis sensor_output/ -o flow_report/ -w 8

# Compare two recordings (run separately, compare outputs)
uv run flow-analysis fast_scene/ -o fast_report/
uv run flow-analysis slow_scene/ -o slow_report/

# Analyze specific frame range
uv run flow-analysis sensor_output/ -o analysis/ --start-frame 100 --end-frame 500

# Light theme for presentations
uv run flow-analysis sensor_output/ -o analysis/ --light --dpi 200
```

## Performance

Typical processing speeds (1280×720, 8 workers):

| Stage | Speed |
|-------|-------|
| Data collection (stats per frame) | ~20ms/frame |
| Colorized frame rendering | ~15ms/frame (cv2, no matplotlib) |
| Histogram/rose (16 frames sampled) | ~2s total |
| Sequence plots | ~1s total |

## API Usage

```python
from rsforge.flow import load_flow, compute_flow_stats, collect_sequence_data

# Single frame
flow = load_flow("sensor_output/", frame=42)       # (H, W, 2) float32
stats = compute_flow_stats(flow)
print(f"Mean magnitude: {stats['mean_magnitude']:.3f} px")

# Full sequence
from rsforge.flow.core import discover_frames
frames = discover_frames("sensor_output/")
data = collect_sequence_data("sensor_output/", frames)
for s in data["frame_stats"]:
    print(f"Frame {s['frame']}: mean={s['mean_magnitude']:.3f} px")
```

## License

Dual-licensed under Apache-2.0 OR MIT — see the LICENSE files at the repository root.
