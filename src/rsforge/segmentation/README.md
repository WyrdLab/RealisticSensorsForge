# Segmentation Analysis

A Python toolkit for analyzing and visualizing semantic and instance segmentation data from the RealisticSensors Unreal Engine plugin.

## Installation

This lane is part of the `uv`-managed `rsforge` package:

```bash
uv sync                 # core deps
uv sync --all-extras    # + optional extras (hdf5, las, etc.)
```

## Quick Start

```bash
# Console analysis of a sensor output folder
uv run segmentation-analysis /path/to/SensorOutput

# Full image pipeline
uv run segmentation-analysis /path/to/SensorOutput -o analysis/

# Quick preview (5 sampled frames instead of all)
uv run segmentation-analysis /path/to/SensorOutput -o analysis/ --sample-frames 5

# Only the per-frame class and instance pictures (plus _summary.json)
uv run segmentation-analysis /path/to/SensorOutput -o analysis/ --only frames/class,frames/instance
```

## Modes

### Console Mode (no `-o`)

#### Full Sequence

```bash
uv run segmentation-analysis sensor_output/
uv run segmentation-analysis sensor_output/ --max-frames 50
```

Reports averaged class distributions, per-instance visibility across frames, and flags frames where instance count changes.

#### Single Frame

```bash
uv run segmentation-analysis sensor_output/ --frame 83
```

Reports class distribution and per-instance pixel counts, bounding boxes, and fill ratios for one frame.

#### Pixel Probe

```bash
uv run segmentation-analysis sensor_output/ --frame 83 --pixels 304,105 280,191
```

Reads exact pixel values from semantic and instance images, decodes IDs, and cross-references against `instance_map.json`.

### Image Pipeline (`-o`)

```bash
# All frames, all outputs
uv run segmentation-analysis sensor_output/ -o analysis/

# Parallel processing
uv run segmentation-analysis sensor_output/ -o analysis/ -w 8

# Frame range
uv run segmentation-analysis sensor_output/ -o analysis/ --start-frame 10 --end-frame 100

# Light theme, higher DPI
uv run segmentation-analysis sensor_output/ -o analysis/ --light --dpi 200

# Quick preview
uv run segmentation-analysis sensor_output/ -o analysis/ --sample-frames 5

# Quiet mode (suppress progress, show only results summary)
uv run segmentation-analysis sensor_output/ -o analysis/ -q
```

**Options:**
```
positional:
  sensor_dir                  Path to sensor output directory

output:
  --output, -o                Output directory (triggers image pipeline)
  --light                     Light theme (default: dark)
  --dpi                       Output DPI (default: 150)
  --quiet, -q                 Suppress progress output (results summary still printed)
  --only NAMES                Render only these outputs, comma-separated, named by
                              their path under -o: frames/class, frames/instance,
                              frames/actor, sequence, _summary.png (default: all).
                              _summary.json is always written; the per-instance
                              stage stays under --instance-outputs alone.
  --instance-outputs          Render the per-instance masks and crops (off by default)

frame selection:
  --frame                     Analyze single frame (console mode)
  --max-frames                Limit sequence analysis to N frames (0=all)
  --start-frame               First frame number to process
  --end-frame                 Last frame number to process
  --sample-frames             Limit per-frame overlays to N evenly-spaced samples

performance:
  --workers, -w               Parallel workers (default: half the CPUs this process may use)

input overrides:
  --semantic-dir              Semantic subfolder name (default: raw)
  --instance-dir              Instance subfolder name (default: raw_instance)
  --color-dir                 Colorized subfolder name (default: raw_colorized)

console:
  --pixels                    Pixel coordinates to probe: row,col row,col ...
```

## Input Structure

The toolkit expects a sensor output directory:

```
SensorOutput/
├── raw/                # Grayscale PNGs, pixel value = class ID
│   ├── 000000.png
│   └── ...
├── raw_instance/       # RGB PNGs: R=classID, G+B=instanceID
│   ├── 000000.png
│   └── ...
├── raw_colorized/      # (optional) Palette-mapped RGB PNGs
├── metadata/           # (optional) Per-frame JSON with timestamps
│   ├── 000000.json
│   └── ...
├── sensor_config.json  # (optional) Palette, class list, sensor settings
└── instance_map.json   # (optional) Instance ID → actor name, class, etc.
```

All optional files degrade gracefully — the pipeline skips features that require missing data.

## Output Structure

```
analysis/
├── sequence/
│   ├── class_distribution.png      # Bar chart: avg pixel % per class
│   ├── class_timeseries.png        # Line per class over frames/time
│   ├── instance_visibility.png     # Timeline: when each instance is visible
│   ├── instance_coverage.png       # Stacked area: pixel coverage per instance
│   └── instance_count.png          # Line: visible instances per frame
├── frames/
│   ├── class/
│   │   ├── 000000.png              # Colorized class overlay with legend
│   │   └── ...                     # (one per frame, or --sample-frames N)
│   └── instance/
│       ├── 000000.png              # Instance masks with bboxes and labels
│       └── ...                     # (labels on the 40 largest only; see below)
├── instances/                      # ONLY with --instance-outputs (see below)
│   ├── mask/
│   │   ├── 000001/                 # Instance ID
│   │   │   ├── 000000.png          # Binary mask (white on black)
│   │   │   └── ...                 # (every frame the instance is visible)
│   │   └── 000002/
│   └── crop/
│       ├── 000001/
│       │   ├── 000000.png          # Tight bbox crop with boundary highlight
│       │   └── ...
│       └── 000002/
├── _summary.json                   # Full statistics
└── _summary.png                    # 2×3 composite summary
```

**Labels in `frames/instance` and `frames/actor`.** Every object in view gets
its box. Only the 40 largest by pixel count in that frame get a label (ties to
the lower id, so every run labels the same ones; in `frames/actor` an actor's
size is all its visible parts, and its tie key is the lowest instance id among
its visible parts), in the box's colour, above the box (inside it when too near
the top). At a few hundred labels in a 640x480 picture none can be read, and
each label cost drawing time. A label has no background but a thin dark
outline around its letters: it is drawn in its object's own colour, so where
it lies on that object's fill it could not otherwise be seen. Since
2026-11-24; before, every object had a label on a dark rounded background.

With `--only NAMES`, only the named entries among `frames/class`,
`frames/instance`, `frames/actor`, `sequence` and `_summary.png` are written,
byte-identical to a default run's; `_summary.json` is always written.

### The per-instance stage is opt-in

`instances/mask` and `instances/crop` hold one image per *(instance x visible
frame)*, which makes this stage the lane's dominant cost in both time and
memory — measured on one 69k-frame capture at 617 instances, 2,183,465
observations, 4,366,930 files, and a 29 GB peak against 2.4 GB for the whole
collection phase before it. Nothing else in the lane reads them.

Pass `--instance-outputs` to render it. It is **off by default** as of
2026-08-25 — a cost that large with no in-repo consumer is not what a bare
`segmentation-analysis <dir>` should buy. `run-all --outputs full` passes the
flag for you; `--outputs primary` (the default) does not. (History: before
2026-08-24 segmentation declared no `extra_primary` set, so `primary` and `full`
were the same run and the stage could not be avoided at all; 2026-08-24 gated it
off under `primary` with an opt-OUT flag, and 2026-08-25 replaced that flag with
this opt-in one.)

## Configuration

### Colors

Class colors are resolved automatically from (in priority order):
1. `sensor_config.json` → `semantic_config.class_list[].color_rgb`
2. `raw_colorized/` images (sampled from known class pixels)
3. Generated via golden-ratio HSV spacing

Instance colors are generated once from the full set of known instance IDs, ensuring stable colors across all frames regardless of which instances are visible.

### Class Names

Class names are resolved from:
1. `sensor_config.json` → `semantic_config.class_list[].class_name` (authoritative)
2. `instance_map.json` → per-instance `class_name` entries

### Timestamps

When `metadata/*.json` files are present, x-axes switch from frame numbers to
time in seconds: the frame's `capture_end_ns`, its render instant (RS
ADR-0034, scaled here), read through the shared `common.capture_reader` (which
also converts captures written before ADR-0034); then the legacy `timestamp`,
`timestamp_s` or `time`.

History: until 2026-08-24 this reader checked only the three legacy names, so
it found nothing on every capture and each `_summary.json` recorded
`"has_timestamps": false` on runs that had otherwise fully succeeded. Reading
through the one shared reader is what keeps the lane on the capture's field.

This float is the lane's own time axis. The cross-export join key is the same
field as an exact integer — `capture_end_ns` is identical across sensors and
TrackedActors for one frame (see `fusion/actors.py`) — so a join reads
the integer from `common.capture_reader`, never this float.

## Performance

Typical processing speeds (640×480):

| Workers | Frames | Instance-Frames | Time |
|---------|--------|-----------------|------|
| 1 | 116 | ~500 | ~60s |
| 4 | 116 | ~500 | ~20s |
| 8 | 116 | ~500 | ~12s |

Use `--sample-frames N` for quick previews without processing all frames.

## Dependencies

- numpy
- matplotlib
- opencv-python (cv2)

See `TECHNICAL.md` for detailed output descriptions, JSON schema, and architecture.
