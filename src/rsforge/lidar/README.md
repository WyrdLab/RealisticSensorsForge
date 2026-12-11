# LiDAR Analysis Tools

Python package for processing, analyzing, viewing, and exporting LiDAR sensor data from the RealisticSensors plugin.

## Requirements

```bash
uv sync

# Optional (3D viewer, LAS export, YAML config):
uv sync --all-extras
```

## Quick Start

```bash
# One-liner: process, analyze, and export
uv run lidar-analysis run ./LiDARSensor/ -o analysis/ \
    --colorize --world --per-sweep \
    --report \
    --export ply --fields xyz,rgb

# Or from a reusable config file
uv run lidar-analysis run ./LiDARSensor/ -o analysis/ --config pipeline.json

# Just view the data (no processing needed)
uv run lidar-analysis view ./LiDARSensor/
```

## Workflow

```
run (recommended)     All steps in one command, from config or flags
  └── process         Colorize, world-transform, sweep-merge -> processed/
  └── analyze         Stats, plots, cross-validation
  └── export          Write PLY/PCD/LAS                       -> export/

view                  Interactive 3D viewer (standalone, reads raw or processed)
```

All outputs go to the directory specified by `-o` (or `<sensor_dir>/analysis/` by default):

```
analysis/                    # -o target (or <sensor_dir>/analysis/)
├── processed/               # .npz files + processing.json
├── _summary.png             # multi-frame/sweep overview
├── bev_animation.gif
├── frames/                  # or sweeps/ if process --per-sweep
│   ├── 000000.png
│   ├── 000001.png
│   └── ...
├── export/                  # PLY/PCD/LAS files
├── renders/                 # view --render / --video
├── screenshots/             # view: P key screenshots
└── pipeline_config.json     # what was run (reproducibility)
```

---

## run

Run the full pipeline in one command. Steps are auto-detected from which flags or config sections are present. Skips steps that have no flags set.

### Inline flags

```bash
# Process + analyze + export
uv run lidar-analysis run ./LiDARSensor/ -o output/ \
    --colorize --world --per-sweep \
    --report --animate \
    --export ply --fields xyz,rgb

# Process + export (skip analyze)
uv run lidar-analysis run ./LiDARSensor/ -o output/ \
    --colorize --world \
    --export ply

# Analyze + export (skip process, reads raw)
uv run lidar-analysis run ./LiDARSensor/ -o output/ \
    --report --verify \
    --export ply
```

**Frame selection** (on `run`, `process`, `analyze`, `export`): `--start-frame N`,
`--end-frame N`, `--max-frames N` restrict which frames are processed (via
`common.discovery.filter_frame_range`). **`run --export-ascii`** additionally
writes an ASCII variant of the exported cloud (the standalone `export` subcommand
spells this flag `--ascii`).

### Config file

Save pipeline settings in JSON or YAML for reuse across datasets:

```json
{
  "process":  {"colorize": true, "world": true, "per_sweep": true},
  "analyze":  {"report": true},
  "export":   {"format": "ply", "fields": "xyz,rgb"}
}
```

```yaml
process:
  colorize: true
  world: true
  per_sweep: true

analyze:
  report: true

export:
  format: ply
  fields: xyz,rgb
```

```bash
# Run from config
uv run lidar-analysis run ./LiDARSensor/ -o output/ --config pipeline.json

# Same config on multiple sensors
uv run lidar-analysis run ./LiDARSensor_Front/ -o front_output/ --config pipeline.json
uv run lidar-analysis run ./LiDARSensor_Top/   -o top_output/   --config pipeline.json

# Config + CLI overrides (CLI wins)
uv run lidar-analysis run ./LiDARSensor/ -o output/ --config pipeline.json --export pcd
```

Omit a section to skip that step:

```json
{
  "export": {"format": "ply", "fields": "all"}
}
```

The config used for each run is saved to `pipeline_config.json` in the output directory for reproducibility.

### Config reference

| Section | Key | Type | Default | Description |
|---------|-----|------|---------|-------------|
| `process` | `colorize` | bool | false | Colorize from cubemap |
| | `cubemap_dir` | string | null | Explicit cubemap path |
| | `world` | bool | false | World-space transform |
| | `per_sweep` | bool | false | Merge frames by sweep |
| `analyze` | `report` | bool | false | 9-panel diagnostic plots |
| | `animate` | bool | false | BEV animation GIF |
| | `verify` | bool | false | Cross-check raw vs processed |
| `export` | `format` | string | "ply" | ply, pcd, or las |
| | `fields` | string | "xyz,normals,intensity,rgba" | Comma-separated fields |
| | `ascii` | bool | false | ASCII output |
| | `accumulate` | bool | false | Merge all into one file |

---

## Individual Commands

Each step can also be run independently.

### process

```bash
uv run lidar-analysis process ./LiDARSensor/ -o output/ --colorize --world
uv run lidar-analysis process ./LiDARSensor/ -o output/ --colorize --world --per-sweep
```

### analyze

Reports are generated for **all** frames (or sweeps). Output goes into `frames/` or `sweeps/` subfolder based on the data source, with `_summary.png` at the top level.

```bash
uv run lidar-analysis analyze ./LiDARSensor/
uv run lidar-analysis analyze ./LiDARSensor/ -o output/ --report
uv run lidar-analysis analyze ./LiDARSensor/ -o output/ --frame 42 --verify
uv run lidar-analysis analyze ./LiDARSensor/ -o output/ --animate
uv run lidar-analysis analyze ./LiDARSensor/ -o output/ --raw --report
```

### export

```bash
uv run lidar-analysis export ./LiDARSensor/ -o output/ --format ply
uv run lidar-analysis export ./LiDARSensor/ -o output/ --format ply --fields xyz,rgb
uv run lidar-analysis export ./LiDARSensor/ -o output/ --format pcd --ascii
uv run lidar-analysis export ./LiDARSensor/ -o output/ --format ply --accumulate
uv run lidar-analysis export ./LiDARSensor/ --list
```

### view

```bash
uv run lidar-analysis view ./LiDARSensor/
uv run lidar-analysis view ./LiDARSensor/ --world --accumulate
uv run lidar-analysis view ./LiDARSensor/ --color class
uv run lidar-analysis view ./LiDARSensor/ --render
uv run lidar-analysis view ./LiDARSensor/ --video
```

### Unreadable frames (drop accounting, 2026-08-25)

A source frame whose metadata JSON or CSV will not decode after one page-cache
evict-and-retry is a **recorded drop**: it is placed in no sweep and excluded
from the merged `.npz` (a point cloud placed with an unknown transform is
fabricated geometry), it gets no manifest row, and the run **continues**. One
ledger covers the whole invocation — `run` threads it through process →
analyze → export and writes `pipeline_config.json` before reporting, so a drop
never costs the export. The console prints `DROPPED N of M frames` (M = the
source frames in the requested range, not sweeps) naming each file and stage,
and the command exits non-zero. Absent metadata is not a drop (the frame goes
to sweep 0, as before). lidar writes no `_summary.json`, so the console line
and the exit code are the record. A named `--frame N` still fails loud, and the
interactive viewer raises. A CSV cut mid-row loads short with no signal (no
checksum) — ideas I073.

---

## Data Source Resolution

Every command (except `process`) follows the same priority:

```
if --raw:                     read raw CSV
elif <output_dir>/processed/: read processed .npz (print what was applied)
else:                         read raw CSV
```

## Auto-Parallelization

`process` and `export` auto-select worker count:

```python
workers = max(1, min(available_cpus() // 2, num_items))   # the CPUs this process may use, not the machine
```

Override with `--workers N`. Use `--workers 1` for sequential.

---

## Reference

### Field Selection (export)

| Field | PLY Properties | Notes |
|-------|---------------|-------|
| `xyz` | x, y, z | Always recommended |
| `normals` | nx, ny, nz | Surface normals |
| `intensity` | intensity | Lambertian reflectance [0–1] |
| `incidence` | incidence_angle | Beam-surface angle |
| `rgba` | red, green, blue, alpha | Full color |
| `rgb` | red, green, blue | Color without alpha |
| `class` | class_id | Semantic class |
| `instance` | instance_id | Per-object ID |
| `channel` | channel_id | Vertical ring index |
| `all` | Everything | All fields |

Default: `xyz,normals,intensity,rgba`

### Viewer Controls

| Key | Action |
|-----|--------|
| `SPACE` | Play / Pause |
| `←` `→` | Step frame |
| `A` | Toggle accumulate |
| `W` | Toggle world-space |
| `C` | Cycle color (intensity → height → class → range → rgb) |
| `T` | Toggle trajectory |
| `R` | Reset camera |
| `P` | Screenshot |
| `+` `-` | Point size |

### 9-Panel Frame/Sweep Report

Each frame (or sweep) gets a diagnostic plot with:

| Panel | Content |
|-------|---------|
| BEV Intensity | Bird's-eye-view by reflectance |
| BEV Height | Bird's-eye-view by Z |
| BEV Class | Bird's-eye-view by semantic class |
| Side View | X-Z projection |
| Range Histogram | Distance distribution |
| Intensity Histogram | Reflectance distribution |
| Azimuth Plot | Scan pattern |
| Class Distribution | Points per class |
| Frame Info | Summary stats |

---

## Expected Input Layout

```
LiDARSensor/
├── raw/                     # CSV point clouds (full-fidelity)
│   ├── 000000.csv
│   ├── 000001.csv
│   └── ...
├── raw_labeled/             # SemanticKITTI .label: N × uint32
│   ├── 000000.label
│   └── ...
├── metadata/                # Per-frame JSON
│   └── ...
└── sensor_config.json
```

### CSV Columns

Each CSV file has a header row with these columns:

| Column | Type | Description |
|--------|------|-------------|
| x, y, z | float | Point position (sensor-local) |
| nx, ny, nz | float | Surface normal |
| intensity | float | Lambertian reflectance [0–1] |
| incidence_angle | float | Beam-surface angle |
| class_id | int | Semantic class |
| instance_id | int | Per-object ID |
| channel_id | int | Vertical ring index |
| r, g, b, a | int | Color (0–255) |

### Cubemap Source (for `--colorize`)

```
SceneCaptureCubeSensor/      # Sibling sensor
├── sensor_config.json       # faces[].rotation_offset: which way each face looks
├── rgb_PosX/
├── rgb_NegX/
├── rgb_PosY/
├── rgb_NegY/
├── rgb_PosZ/
└── rgb_NegZ/
```

## Package Structure

```
lidar/
├── __init__.py
├── __main__.py          # uv run lidar-analysis
├── cli.py               # Subcommand CLI
├── run.py               # Pipeline orchestrator (config + inline)
├── core/
│   ├── data.py          # Loading, discovery, source resolution
│   ├── transforms.py    # World transform, coordinate conversions
│   └── colorize.py      # Cubemap projection
├── process.py           # Colorize, world-transform, sweep-merge -> .npz
├── analyze.py           # Stats, plots, cross-validation
├── export.py            # PLY/PCD/LAS writers
├── viewer.py            # Open3D interactive + offline render
└── parallel.py          # Auto-parallelization
```

> Note: example pipeline config files (`pipeline.json`, `pipeline.yaml`,
> `export_only.json`) are not currently shipped with the package. Use the
> `run --config <file>` config schema documented above to author your own.
