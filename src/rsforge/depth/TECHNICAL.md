# Depth Analysis — Technical Reference

Detailed descriptions of all outputs, statistics, and processing logic in the depth analysis toolkit.

---

## Input Decoding

**Source:** Float32 EXR files in `raw/`, one per frame.

**Decoding:** The R channel is read as a 2D float32 array. Each pixel value represents scene depth from the camera in Unreal units (centimeters). The depth sensor uses `SCS_SceneColorSceneDepth` capture, which stores depth in the alpha channel of the render target — the plugin extracts and writes it as the R channel of a single-channel EXR.

**Valid depth filtering:** Pixels are considered valid by `common.capture_reader.valid_depth_mask`, the one depth-validity policy: finite, `> 0`, and below `65504` — the half-float maximum the depth EXR saturates to for sky / no-hit. Saturated, infinite and NaN pixels are sky, void, or unresolvable regions. The config's `depth_config.max_depth` is not a validity cut here; it is the colorization range.

---

## Per-Frame Outputs

### `frames/colorized/NNNNNN.png`

**What it shows:** False-color depth visualization using the INFERNO colormap.

**Technical:** Depth values are linearly mapped from `[min_d, max_d]` to `[0, 255]`, then colorized with `cv2.COLORMAP_INFERNO`. Invalid pixels (sky/void) are rendered as black. The depth range is determined by `sensor_config.json` when available, otherwise from the global observed min/max across the non-empty frames. An empty frame (no valid pixel: all sky) adds nothing to the range; when every frame is empty and the config does not set both ends there is no range: `depth_range_used` is null and the frames are all black.

**Value:** Provides an immediate visual sense of scene geometry — near objects appear warm, distant objects cool. Consistent range across all frames means brightness changes indicate actual depth changes, not rescaling.

---

### `frames/edges/NNNNNN.png`

**What it shows:** Depth discontinuity map highlighting object boundaries.

**Technical:** Computes Sobel gradient magnitude on the depth array (`ksize=3`). The gradient magnitude is normalized to 0–255 using the 99th percentile as the upper bound, which prevents extreme outliers (e.g., sky-to-foreground transitions) from washing out subtle edges. Invalid pixels are masked to zero.

**Value:** Depth edges correspond to object boundaries in the scene. These are the locations where depth estimation models are typically evaluated (see DBE — Depth Boundary Error metrics). Useful for validating that synthetic depth captures clean discontinuities without bleeding or aliasing.

---

### `frames/coverage/NNNNNN.png`

**What it shows:** Binary mask — white where valid depth exists, black where sky/void.

**Technical:** Pixels passing the valid depth filter above (`valid_depth_mask`) are white (255), all others — sky at the 65504 saturation included — black (0).

**Value:** Quantifies what fraction of the image has usable depth data. Outdoor scenes typically have significant sky regions; coverage dropping unexpectedly between frames can indicate rendering issues, object pop-in, or camera orientation changes.

---

## Sequence Plots

### `sequence/depth_range.png`

**What it shows:** Min, mean, and median depth per frame over time, with the min-max range shown as a shaded band.

**Technical:** Per-frame `min_depth` and `max_depth` form the shaded band. `mean_depth` is the solid line, `median_depth` is dashed. X-axis is frame number.

**Value:** Reveals camera motion patterns (approaching or receding from objects), objects entering/leaving the scene (sudden min changes), and overall scene depth dynamics. The gap between mean and median indicates skew in the depth distribution.

---

### `sequence/histogram_mean_depth.png`

**What it shows:** Distribution of per-frame mean depths across the entire sequence.

**Technical:** Histogram of `mean_depth` values with up to 50 bins.

**Value:** A tight distribution indicates a static scene or locked camera. Bimodal distributions suggest distinct scene phases (e.g., indoor vs outdoor). Wide spread indicates significant camera motion through the environment.

---

### `sequence/coverage.png`

**What it shows:** Percentage of pixels with valid depth over time.

**Technical:** `valid_pixels / total_pixels × 100` per frame. Y-axis is 0–105%.

**Value:** Stable coverage near 100% indicates a well-enclosed scene. Drops correlate with the camera looking at sky or open areas. Sudden drops may indicate rendering glitches or LOD transitions.

---

### `sequence/depth_std.png`

**What it shows:** Standard deviation of depth values per frame over time.

**Technical:** Per-frame `std_depth` computed over valid pixels only.

**Value:** High variance means the scene has both near and far objects visible simultaneously. Low variance means a relatively flat depth plane (e.g., looking at a wall). Sudden changes in variance indicate major scene composition changes.

---

## Summary Outputs

### `_summary.png`

3-panel composite: depth range over time (left), mean depth histogram (center), coverage over time (right). Provides a single-image overview of the entire capture.

### `_summary.json`

Machine-readable statistics:

| Field | Description |
|-------|-------------|
| `depth_range_used.min/max` | Colorization range (from config or observed); null when there is none |
| `depth_stats.global_min/max` | Observed extremes across the non-empty frames; null when every frame is empty |
| `depth_stats.mean_of_means` | Average of the non-empty frames' mean depths; null when every frame is empty |
| `coverage.min/max/mean` | Valid pixel fraction across all frames (an empty frame's is 0) |
| `frames_analyzed` | Number of frames processed, empty ones included |
| `frames_empty` | Frames with no valid pixel (all sky / no hit) |

### `frame_statistics.csv`

Per-frame CSV with columns: `frame, min_depth, max_depth, mean_depth, std_depth, median_depth, valid_pixels, total_pixels, coverage`. An empty frame keeps its row: the five depths read `nan`, its pixel counts and coverage are as measured.

---

## Architecture

```
depth/
├── __init__.py
├── __main__.py          CLI entry point
├── cli.py               Argument parsing, mode routing
├── console.py           Console print helpers
├── core.py              EXR loading, stats, colorization, edge/coverage maps, workers
├── pipeline.py          Two-pass orchestrator (stats -> render)
└── renderers.py         Matplotlib sequence plots and summary composite
```

### Data Flow

```
CLI args
  │
  ├─ Console mode ──► load frames sequentially ──► print stats table
  │
  └─ Pipeline mode
       ├─ 1. Discover data (raw/, sensor_config.json)
       ├─ 2. Pass 1: stats_worker (parallel) ──► FrameStats per frame
       ├─ 3. Determine colorization range (config or observed)
       ├─ 4. Pass 2: render_worker (parallel) ──► colorized + edge + coverage PNGs
       ├─ 5. Write manifests, CSV, sequence plots
       └─ 6. Write _summary.json + _summary.png
```

---

## References

- Depth evaluation metrics (AbsRel, RMSE, δ₁): Eigen et al., "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network"
- Depth boundary error (DBE): Koch et al., "Evaluation of CNN-based Single-Image Depth Estimation Methods"
- RealisticSensors DepthSensor: exports via `SCS_SceneColorSceneDepth` with configurable min/max range and scale mode
