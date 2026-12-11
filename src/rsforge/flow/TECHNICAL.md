# Optical Flow Analysis - Technical Reference

This document provides detailed technical and layman's descriptions of all visualizations and statistics in the Optical Flow Analysis toolkit.

---

## Visualizations

### Sequence Category

These plots summarize the entire recording and are generated once per pipeline run.

#### `magnitude_timeseries`

**What it shows:** Mean, 95th percentile, and maximum flow magnitude for each frame over the recording.

**Technical description:**  
For each frame, computes `|v| = sqrt(dx² + dy²)` per pixel, then extracts `mean(|v|)`, `percentile(|v|, 95)`, and `max(|v|)`. Mean is plotted with a filled area, P95 and max as overlaid lines. X-axis is time (seconds) when timestamps are available, otherwise frame number.

**Layman's description:**  
Shows how much motion there is in each frame. The blue filled area is the average motion, the orange line shows where the strongest 5% of motion is, and the red line is the single fastest-moving pixel. Spikes indicate sudden motion; flat sections indicate steady or no motion.

**Use cases:**
- Identifying high-motion segments in a recording
- Detecting scene cuts or camera jerks
- Validating that motion magnitude matches expected camera/object speed

---

#### `direction_timeseries`

**What it shows:** Mean horizontal (dx) and vertical (dy) flow components over time.

**Technical description:**  
Computes `mean(dx)` and `mean(dy)` across all pixels per frame. Positive dx indicates rightward flow (objects moving right in image), positive dy indicates downward flow. Zero-line reference shown.

**Layman's description:**  
Shows which direction things are generally moving in each frame. Top plot: left-right motion (positive = rightward). Bottom plot: up-down motion (positive = downward). A camera panning left would show consistent positive dx (objects appear to move right). Centered around zero means balanced or no dominant direction.

**Use cases:**
- Detecting camera ego-motion direction
- Verifying pan/tilt movements
- Finding directional bias in flow estimation

---

#### `temporal_consistency`

**What it shows:** Frame-to-frame change in mean flow magnitude.

**Technical description:**  
Computes `|mean_magnitude[i] - mean_magnitude[i-1]|` for consecutive frames. Plots this difference over time. Spike threshold is set at `mean + 2σ` and highlighted with markers.

**Layman's description:**  
Shows how suddenly the motion changes between consecutive frames. Small values mean smooth, consistent motion. Spikes indicate abrupt changes — a camera starting or stopping, a scene cut, or a fast-moving object entering the frame. Red markers flag unusually large jumps.

**Use cases:**
- Detecting scene cuts or discontinuities
- Validating temporal smoothness of flow estimation
- Finding frames where the simulation may have glitched
- Quality control for ML training data (sudden jumps may need filtering)

---

#### `magnitude_histogram`

**What it shows:** Distribution of flow magnitudes across all pixels in sampled frames.

**Technical description:**  
Samples N frames evenly across the recording, collects per-pixel magnitudes (subsampled to 100K pixels per frame for memory), and builds a log-scale histogram. Near-zero pixels (<0.01 px) are counted separately and annotated. Log-scale X-axis handles the typically heavy-tailed distribution where most pixels have small flow and a few have large flow.

**Layman's description:**  
Shows how flow magnitudes are distributed across the image. Most pixels in a typical scene have little or no motion (left side of the histogram), while a small number have large motion (right tail). The annotation shows what percentage of pixels are essentially static.

**Use cases:**
- Understanding the dynamic range of motion in the scene
- Detecting if flow is dominated by background (static) or foreground (moving)
- Choosing appropriate thresholds for motion segmentation
- Validating that MaxFlow encoding parameter was large enough (values shouldn't cluster at the maximum)

---

#### `direction_rose`

**What it shows:** Polar histogram of flow directions, weighted by magnitude.

**Technical description:**  
Samples N frames, computes `angle = atan2(dy, dx)` per pixel, filters pixels with magnitude > 0.5 px. Bins angles into 36 sectors (10° each), weighted by magnitude so that fast-moving pixels contribute more. Bars are colored by HSV hue matching the flow direction. Cardinal labels: Right (0°), Down (90°), Left (180°), Up (270°).

**Layman's description:**  
A compass-style chart showing which directions motion flows toward. Longer bars mean more motion in that direction. If the camera is panning left, you'd see a large bar pointing right (objects appear to move right). A rotating scene would show bars in all directions. The colors match the HSV color wheel used in colorized frames.

**Use cases:**
- Identifying dominant motion direction (ego-motion, wind, traffic flow)
- Validating camera motion direction matches ground truth
- Detecting rotational vs translational motion patterns

---

### Per-Frame Category

Generated for every frame in the recording.

#### `colorized`

**What it shows:** HSV color wheel visualization of flow direction and magnitude.

**Technical description:**  
Maps flow to HSV color space: hue encodes direction (`atan2(dy, dx)` mapped to [0°, 360°]), saturation encodes magnitude (normalized to the 99th percentile), value is fixed at 1.0 (full brightness). Rendered directly with OpenCV (no matplotlib) for speed. Output is a standard PNG.

**Layman's description:**  
Each pixel is colored based on which direction it's moving and how fast. The color tells you the direction (red=right, green=down, cyan=left, yellow=up), and the intensity tells you the speed. White/bright = fast, dark = slow or stationary. This is the standard optical flow visualization used throughout the computer vision community.

**Use cases:**
- Frame-by-frame visual inspection of flow quality
- Creating video sequences from image sequences (ffmpeg)
- Identifying flow artifacts, occlusion boundaries, and error regions
- Presentation and publication figures

---

### Summary Category

#### `_summary.png`

**What it shows:** 2×2 composite overview of the entire recording.

**Technical description:**  
Four panels:
1. **Magnitude** (top-left): Mean/P95/max magnitude timeseries
2. **Direction** (top-right): Mean dx/dy timeseries  
3. **Frame-to-Frame Change** (bottom-left): Temporal consistency plot
4. **Statistics Panel** (bottom-right): Key metrics in monospace text

**Layman's description:**  
A single image that gives you the complete picture of the recording. Top row shows how much motion there is and which direction it goes. Bottom-left shows whether motion changes smoothly or has sudden jumps. Bottom-right lists the key numbers.

---

## Statistics

### `_summary.json` Structure

```json
{
  "recording_info": {
    "num_frames": 300,
    "image_size": [1280, 720],
    "flow_format": "exr",
    "time_range_s": [0.0, 10.0]
  },
  "temporal_consistency": {
    "mean_change": 0.0234,
    "max_change": 1.8721
  },
  "frame_stats": [ ... ]
}
```

### Per-Frame Statistics

Each entry in `frame_stats` contains:

| Statistic | Type | Description |
|-----------|------|-------------|
| `frame` | int | Frame number |
| `image_size` | [int, int] | [width, height] |
| `timestamp` | float or null | Time in seconds (from metadata) |
| `mean_magnitude` | float | Mean pixel displacement magnitude |
| `max_magnitude` | float | Maximum pixel displacement |
| `median_magnitude` | float | Median pixel displacement |
| `std_magnitude` | float | Standard deviation of magnitudes |
| `p95_magnitude` | float | 95th percentile magnitude |
| `p99_magnitude` | float | 99th percentile magnitude |
| `mean_dx` | float | Mean horizontal displacement (px, >0 = rightward) |
| `mean_dy` | float | Mean vertical displacement (px, >0 = downward) |
| `zero_fraction` | float | Fraction of pixels with magnitude < 0.1 px |

### Aggregate Interpretation

| Metric | What to look for |
|--------|-----------------|
| `mean_magnitude` | Typical motion amount. Higher = more dynamic scene. |
| `max_magnitude` | Should be well below `MaxFlow`. If clipping at max, increase `MaxFlow`. |
| `zero_fraction` | High values (>90%) = mostly static scene. Low values (<20%) = lots of motion everywhere. |
| `p95_magnitude` | More robust than max for characterizing "fast" motion. |
| `mean_dx`, `mean_dy` | Non-zero averages indicate ego-motion bias. |

### Temporal Consistency

| Metric | Technical | Layman's |
|--------|-----------|----------|
| `mean_change` | Average frame-to-frame absolute difference in mean magnitude | How smoothly motion changes on average |
| `max_change` | Largest single frame-to-frame jump | The most abrupt motion change in the recording |

**Expected values:**
- Smooth camera motion: `mean_change` < 0.1 px, `max_change` < 1.0 px
- Dynamic scene with cuts: `mean_change` > 0.5 px, `max_change` > 5.0 px
- Spike at start/end is normal (first/last frame transitions)

---

## Encoding Reference

### Flow Data Pipeline

```
UE5 GBuffer Velocity (screen-space UV/frame)
    → Post-process material: encode to [0,1] range
    → Scene capture: RGBA16f render target
    → C++ readback: decode to signed pixel displacement
    → Export: EXR (R=dx, G=dy) or FLO (Middlebury)
    → Analysis toolkit: reads final pixel displacement values
```

### Coordinate Convention

| Axis | Positive direction | Image convention |
|------|-------------------|-----------------|
| dx | Rightward | Standard (column index increasing) |
| dy | Downward | Standard (row index increasing) |

### HSV Color Wheel

| Direction | Hue | Approximate color |
|-----------|-----|-------------------|
| Right (→) | 0° | Red |
| Down (↓) | 90° | Green |
| Left (←) | 180° | Cyan |
| Up (↑) | 270° | Yellow/Magenta |

Saturation encodes speed: white = fast, dark = slow.

---

## Common Issues

### All flow is near-zero

**Possible causes:**
- Static scene with no motion
- Camera and objects both stationary
- `MaxFlow` too large (valid flow exists but is tiny relative to encoding range)
- Post-process material not applied or wrong Blendable Location setting

**Diagnosis:** Check `zero_fraction` in summary. If >99%, inspect raw EXR values.

### Flow appears clipped or saturated

**Possible causes:**
- `MaxFlow` too small for the amount of motion
- Very fast camera motion or close objects

**Diagnosis:** Check if `max_magnitude` equals `MaxFlow`. If so, increase `MaxFlow` in sensor config.

### Temporal consistency shows large spikes

**Possible causes:**
- Scene cuts or level transitions
- Objects spawning/despawning
- Simulation frame rate instability
- Camera teleportation

**Diagnosis:** Check colorized frames at spike locations for visual confirmation.

---

## References

- **Middlebury Optical Flow Benchmark** — FLO format specification, evaluation metrics
- **FlowNet** (Dosovitskiy et al., 2015) — HSV flow visualization convention
- **RAFT** (Teed & Deng, 2020) — Modern optical flow estimation
- **Unreal Engine Velocity Buffer** — Screen-space motion vector source
