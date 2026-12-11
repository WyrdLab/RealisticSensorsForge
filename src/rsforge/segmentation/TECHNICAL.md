# Segmentation Analysis — Technical Reference

This document provides detailed descriptions of all outputs, statistics, and internal architecture in the segmentation analysis toolkit.

---

## Input Decoding

### Semantic Images

**Source:** Grayscale PNGs in `raw/`, one per frame.

**Decoding:** Each pixel's grayscale value is the class ID (0–255). Background/unlabeled pixels are class 0. Values are read as-is with no gamma correction — the RealisticSensors plugin exports via HDR capture to preserve exact stencil values.

### Instance Images

**Source:** RGB PNGs in `raw_instance/`, one per frame.

**Decoding:**

| Channel | Value | Range |
|---------|-------|-------|
| R | Class ID | 0–255 |
| G | Instance ID high byte (ID / 256) | 0–255 |
| B | Instance ID low byte (ID % 256) | 0–255 |

Decode: `class_id = R`, `instance_id = G * 256 + B`. Supports up to 65,535 instances. Instance ID 0 is background.

---

## Sequence Plots

### `class_distribution.png`

**What it shows:** Horizontal bar chart of average pixel percentage per class across all frames.

**Technical:** For each class, computes `mean(pixel_count) / total_pixels_per_frame × 100`. Bars are colored using the resolved class palette. Class 0 (background/None) is included.

**Use cases:** Quick overview of scene composition. Identifying dominant classes and verifying palette coverage.

---

### `class_timeseries.png`

**What it shows:** Line plot of each class's pixel percentage over time.

**Technical:** Per-frame pixel counts per class, normalized to percentage of total pixels. X-axis uses timestamps when available, otherwise frame numbers. Each class gets its palette color. A frame with no class-id result (a dropped frame) is a gap in every line.

**Use cases:** Spotting when classes appear/disappear, detecting sudden scene changes, validating that static geometry (roads, buildings) remains constant.

---

### `instance_visibility.png`

**What it shows:** Horizontal timeline bars showing when each instance is visible.

**Technical:** For each instance, plots a bar spanning the frames where its pixel count > 0. Bar color is assigned from the stable instance color palette. Y-axis labels show actor names from `instance_map.json`.

**Use cases:** Identifying when actors enter/leave the scene, confirming `registered_frame` values from `instance_map.json`, debugging visibility issues.

---

### `instance_coverage.png`

**What it shows:** Stacked area chart of pixel coverage per instance over time.

**Technical:** Per-frame pixel counts per instance, normalized to percentage of total pixels. Instances are stacked by total coverage (largest on bottom). Colors are stable across frames — an instance leaving and re-entering the scene keeps the same color.

**Use cases:** Understanding how much of the frame each actor occupies, detecting occlusion patterns, comparing relative sizes of actors.

---

### `instance_count.png`

**What it shows:** Line plot of the number of visible instances per frame.

**Technical:** Counts instances with pixel_count > 0 per frame (excluding instance 0). A flat line means no actors enter or leave; steps indicate registration or occlusion events.

**Use cases:** Validating dynamic actor registration, detecting unexpected instance count changes.

---

## Per-Frame Overlays

### `frames/class/NNNNNN.png`

**What it shows:** Colorized semantic overlay with class legend.

**Technical:** Each pixel is colored by its class ID using the resolved palette. A legend strip shows class names and colors. Rendered via matplotlib with the selected theme.

**Layman's:** A color-coded map of what the sensor sees — road in one color, cars in another, vegetation in another.

---

### `frames/instance/NNNNNN.png`

**What it shows:** Instance segmentation overlay with bounding boxes and actor labels.

**Technical:** Each instance gets a distinct fill color from the stable instance palette (computed once from all known IDs, not per-frame). A bounding box is drawn for each visible instance. Only the 40 largest instances of the frame by pixel count get an actor name label (ties to the lower instance id, so the choice is the same on every run), in the box's colour, above the box or inside it when too near the top edge. A label has no background box; its letters carry a thin dark outline (a matplotlib stroke path effect), because a label drawn in its object's own colour cannot be seen where it lies on that object's fill. Instance 0 (background) is not rendered. The cost barely grows with the instances in view: the colours come from one lookup table, every extent from one sort of the raster, all the boxes are drawn as one matplotlib artist, and there are at most 40 labels. `frames/actor/` follows the same rule per actor: an actor's size is all its visible parts, and its tie key is the lowest instance id among its visible parts.

**Layman's:** Each object gets its own unique color and a box; the 40 biggest in the picture also get a name label (more could not be read). The same object keeps the same color across all frames, even if it temporarily leaves and returns.

---

## Per-Instance Outputs

> **Opt-in.** Nothing in this section is written unless `--instance-outputs`
> is passed, which `run-all --outputs full` does and `--outputs primary` (the
> default profile) does not. One image per *(instance x visible frame)* makes
> this the lane's dominant cost — 4.37M files and a 29 GB peak on one measured
> 69k-frame capture — and no other stage reads it, so since 2026-08-25 a direct
> `segmentation-analysis` call skips it too.

### `instances/mask/IIIIII/NNNNNN.png`

**What it shows:** Binary mask for one instance at one frame.

**Technical:** White pixels where `instance_id == target_id`, black everywhere else. Exported as grayscale PNG. One image per visible frame per instance.

**Use cases:** Training data for instance segmentation models, computing per-instance metrics, mask R-CNN style annotations.

---

### `instances/crop/IIIIII/NNNNNN.png`

**What it shows:** Tight bounding-box crop of the semantic colorization for one instance.

**Technical:** Computes the instance's bounding box from its pixel mask, then crops the semantic colorized image to that region. A 1-pixel white outer boundary is drawn around the instance mask (computed as `dilate(mask) - mask` to avoid overlapping the semantic colors). One image per visible frame per instance.

**Use cases:** Visual QA of individual instances, understanding what class(es) surround each actor, creating per-instance galleries.

---

## Summary Composite

### `_summary.png`

A 2×3 panel composite showing the most important sequence-level information at a glance.

**Row 1:**
1. **Class Distribution** — Horizontal bar chart of average pixel percentage per class
2. **Class Over Time** — Line plot of class coverage
3. **Instance Count** — Visible instances per frame

**Row 2:**
4. **Instance Visibility** — Timeline bars for each instance
5. **Instance Coverage** — Stacked area chart
6. **Statistics Panel** — Text summary with resolution, frame count, class count, instance count, and top classes by average percentage

---

## Summary JSON

### `_summary.json`

Full statistics in machine-readable format. Schema:

```json
{
  "recording_info": {
    "num_frames": 116,
    "frame_range": [0, 115],
    "image_size": [640, 480],
    "total_pixels_per_frame": 307200,
    "has_timestamps": true,
    "time_range_s": [0.033, 3.867]
  },
  "classes": {
    "0": {
      "class_name": "None",
      "avg_pixels": 180000.0,
      "avg_percent": 58.59,
      "min_pixels": 175000,
      "max_pixels": 185000,
      "std_pixels": 2500.0
    }
  },
  "instances": {
    "1": {
      "actor_name": "CarA",
      "class_id": 14,
      "class_name": "Car",
      "frames_visible": 116,
      "frame_range": [0, 115],
      "avg_pixels": 5000.0,
      "max_pixels": 6200,
      "registered_frame": 0
    }
  },
  "frame_instance_counts": {
    "min": 3,
    "max": 5
  }
}
```

### Field Descriptions

#### recording_info

| Field | Type | Description |
|-------|------|-------------|
| `num_frames` | int | Total frames analyzed |
| `frame_range` | [int, int] | First and last frame numbers |
| `image_size` | [int, int] | Width × height in pixels |
| `total_pixels_per_frame` | int | Width × height (for normalization) |
| `has_timestamps` | bool | Whether metadata timestamps were found |
| `time_range_s` | [float, float] | Start and end time in seconds (only if has_timestamps) |

#### classes (keyed by class ID string)

| Field | Type | Description |
|-------|------|-------------|
| `class_name` | string | Human-readable name from palette |
| `avg_pixels` | float | Mean pixel count across the frames with a class-id result (a dropped frame is in no class statistic) |
| `avg_percent` | float | Mean percentage of frame area |
| `min_pixels` | int | Minimum pixel count in any frame with a class-id result |
| `max_pixels` | int | Maximum pixel count in any frame with a class-id result |
| `std_pixels` | float | Standard deviation of pixel counts |

#### instances (keyed by instance ID string)

| Field | Type | Description |
|-------|------|-------------|
| `actor_name` | string | UE actor name from instance_map.json |
| `class_id` | int | Semantic class of this instance |
| `class_name` | string | Class name from palette |
| `frames_visible` | int | Number of frames where this instance has pixels |
| `frame_range` | [int, int] | First and last frame where visible |
| `avg_pixels` | float | Mean pixel count across visible frames |
| `max_pixels` | int | Peak pixel count |
| `registered_frame` | int | Frame when actor was registered (from instance_map.json) |

#### frame_instance_counts

| Field | Type | Description |
|-------|------|-------------|
| `min` | int | Minimum visible instances in any frame |
| `max` | int | Maximum visible instances in any frame |

---

## Color Resolution

### Class Colors

Colors are resolved in priority order:

1. **sensor_config.json** — reads `semantic_config.class_list[].color_rgb` (RGB 0–255). This is the authoritative source when present.
2. **raw_colorized/ images** — for each class ID, finds corresponding pixels in the first semantic image and samples their color from the first colorized image. Useful when sensor_config.json is absent but colorized outputs exist.
3. **HSV generation** — assigns colors via golden-ratio hue spacing (`hue = (i * 0.618) mod 1.0`) for maximum visual separation.

### Class Names

Names are resolved by merging two sources:

1. **sensor_config.json** — `class_list[].class_name`, keyed by `class_id`. Authoritative.
2. **instance_map.json** — each instance entry has `class_id` and `class_name`. Used to fill gaps not covered by the sensor config.

### Instance Colors

Generated once at pipeline start from the union of all instance IDs known from `instance_map.json` and discovered during data collection. Uses the same golden-ratio HSV strategy as class color fallback.

This ensures **stable colors** — an instance gets the same color regardless of which frames it appears in or which other instances are visible.

---

## Architecture

```
segmentation/
├── __init__.py              Package exports
├── __main__.py              CLI entry point
├── cli.py                   Argument parsing, mode routing
├── console.py               Console print helpers, pixel probe, pipeline summary
├── pipeline.py              Image pipeline orchestrator
├── parallel.py              ProcessPoolExecutor workers for all stages
├── core/
│   ├── data.py              Frame loading, decoding, discovery, config loading
│   ├── colors.py            ThemeConfig, class/instance color resolution
│   └── analysis.py          Per-frame analysis, sequence data collection
└── renderers/
    ├── sequence.py          5 sequence-level plots
    ├── frames.py            Per-frame class and instance overlays
    ├── instances.py         Per-instance binary masks and crops
    └── summary.py           JSON builder and 2×3 composite image
```

### Data Flow

```
CLI args
  │
  ├─ Console mode ──► analyze frames ──► print tables
  │
  └─ Pipeline mode
       │
       ├─ 1. Load config ──► sensor_config.json, instance_map.json
       │
       ├─ 2. Discover frames ──► sorted frame numbers from raw/ + raw_instance/
       │
       ├─ 3. Collect data ──► per-frame analysis (parallel if workers > 1)
       │      └─ returns: class_pixel_counts, instance_visibility,
       │                  instance_pixel_counts, frame_timestamps, ...
       │
       ├─ 4. Resolve colors ──► class_colors (palette chain), instance_colors (stable HSV)
       │
       ├─ 5. Sequence plots ──► 5 images from aggregated data
       │
       ├─ 6. Frame overlays ──► per-frame class + instance images (parallel)
       │
       ├─ 7. Instance outputs ──► per-instance per-frame masks + crops (parallel)
       │
       ├─ 8. Summary ──► _summary.json + _summary.png
       │
       └─ 9. Print summary ──► reads _summary.json, prints table to stdout
```

### Parallelization

Three stages use `ProcessPoolExecutor` with module-level worker functions:

| Stage | Worker | Granularity |
|-------|--------|-------------|
| Data collection | `_analyze_frame_worker` | One frame per task |
| Frame overlays | `_render_frame_worker` | One frame (class + instance) per task |
| Instance outputs | `_render_instance_worker` | One (instance, frame) pair per task |

Default worker count: `max(1, min(available_cpus() // 2, N))` (the CPUs this process may run on — a Slurm cpuset or taskset — not the machine), matching rsforge.dvs conventions. Workers import their dependencies inside the function body to avoid pickling issues.

When workers = 1, the pipeline falls back to sequential loops without subprocess overhead.

---

## References

- CARLA Semantic Segmentation: https://carla.readthedocs.io/en/latest/ref_sensors/#semantic-segmentation-camera
- Cityscapes Dataset: https://www.cityscapes-dataset.com/dataset-overview/
- RealisticSensors Plugin: `README_SemanticSegmentation.md` in the plugin source
