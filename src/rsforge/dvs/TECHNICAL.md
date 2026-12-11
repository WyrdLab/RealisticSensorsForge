# DVS Analysis - Technical Reference

This document provides detailed technical and layman's descriptions of all visualizations and statistics in the DVS Analysis toolkit.

---

## Visualizers

### Spatial Category

#### `polarity_frame`

**What it shows:** A 2D image where each pixel is colored based on the events that occurred there during the frame.

**Technical description:**  
Accumulates events per pixel with polarity weighting: positive events (+1) and negative events (-1). The resulting signed count is mapped to a diverging colormap (red → black → blue). Pixels with balanced positive/negative events appear neutral.

**Layman's description:**  
Think of it as a photo taken by the event camera. Blue pixels got brighter during this frame, red pixels got darker. The brighter the color, the more change happened at that spot.

**Use cases:**
- Visualizing motion and edges
- Debugging sensor output
- Quick quality check

---

#### `density_map`

**What it shows:** A heatmap of total event activity regardless of polarity.

**Technical description:**  
Counts total events per pixel (ignoring polarity sign). Uses a "hot" colormap (black → red → yellow → white) with optional log scaling for high dynamic range scenes.

**Layman's description:**  
Shows where the most action happened. Bright spots = lots of activity, dark spots = quiet areas. Useful for finding where motion or texture changes occurred.

**Use cases:**
- Finding activity hotspots
- Detecting sensor issues (hot pixels appear as bright dots)
- Motion trajectory visualization

---

#### `event_frame`

**What it shows:** A binary image where pixels with any event activity are shown in a foreground color against a background color.

**Technical description:**  
Creates a binary mask of event presence per pixel — any pixel that received at least one event (regardless of polarity or count) is set to the foreground color, all others to the background color. Default is white-on-black. Foreground and background colors are configurable as RGB tuples.

**Layman's description:**  
The simplest "what does the camera see" view. White pixels had activity, black pixels didn't. This is the standard DVS visualization seen in most event camera papers and Prophesee demos — it shows edges and motion without the complexity of polarity or density weighting.

**Use cases:**
- Quick intuitive view of scene structure
- Verifying sensor coverage and field of view
- Publication-ready event visualizations matching DVS literature conventions
- Debugging edge detection and motion boundaries

---

### Temporal Category

#### `time_surface`

**What it shows:** An image showing how recently events occurred at each pixel.

**Technical description:**  
For each pixel, stores the timestamp of its most recent event. Applies exponential decay based on time since that event: `brightness = exp(-(t_now - t_event) / τ)`. Separate surfaces for positive (blue channel) and negative (red channel) events create an RGB image.

**Layman's description:**  
Recent events appear bright, older events fade to black. It's like a persistence-of-vision display showing the "trail" of activity. The decay time (τ) controls how long events stay visible.

**Use cases:**
- Visualizing motion direction and speed
- Input preprocessing for ML models
- Tracking feature motion

---

#### `ghost_trail`

**What it shows:** Multi-frame motion trail where recent events are bright and older events fade to background.

**Technical description:**  
Maintains a persistent float32 surface across frames. Each frame, the surface decays by a configurable factor (default 0.85), then new event pixels are stamped to 1.0. The surface is rendered by blending between a foreground color and background color based on the decay value. This is not a standard per-frame `BaseVisualizer` — it processes all frames sequentially in a dedicated pass.

**Layman's description:**  
Like a long-exposure photo where moving objects leave glowing trails. The latest position is brightest, and the trail fades as the object moves away. Great for seeing motion trajectories at a glance.

**Parameters:**
- `decay`: Per-frame decay factor (default 0.85). Higher = longer trails: 0.80 ≈ 10 frames, 0.85 ≈ 15, 0.90 ≈ 22, 0.92 ≈ 30, 0.95 ≈ 60.
- `color`: Foreground RGB tuple (default: teal `0,200,210`)
- `background`: Background RGB tuple (default: black `0,0,0`)

**Use cases:**
- Motion trajectory visualization
- Demo and presentation content
- Understanding object paths across many frames
- Identifying sensor coverage patterns

---

#### `timestamp_histogram`

**What it shows:** Distribution of event timestamps within the frame interval.

**Technical description:**  
Bins event timestamps into histogram buckets across the frame's time span [t_start, t_end]. X-axis shows time in microseconds from frame start, Y-axis shows event count per bin.

**Layman's description:**  
Shows *when* events happened during the frame. A flat histogram means events were spread evenly; spikes mean bursts of activity at specific times.

**Use cases:**
- Validating timestamp interpolation modes
- Detecting temporal artifacts
- Understanding event timing distribution

---

### Summary Category

#### `polarity_distribution`

**What it shows:** Pie chart of positive (ON) vs negative (OFF) event counts.

**Technical description:**  
Simple count of events with polarity=1 (positive/ON) vs polarity=0 (negative/OFF). Healthy DVS recordings typically show ~50/50 balance for natural scenes.

**Layman's description:**  
Shows the balance between "getting brighter" and "getting darker" events. Natural motion usually produces roughly equal amounts of both. Severe imbalance can indicate lighting issues or sensor problems.

**Use cases:**
- Quality check for sensor health
- Detecting directional lighting artifacts
- Validating simulation output

---

#### `statistics_panel`

**What it shows:** Text summary of key frame statistics.

**Technical description:**  
Displays computed metrics including:
- Event count (total, positive, negative)
- Polarity ratio
- Active pixel count and coverage percentage
- Frame duration
- Events per active pixel
- Spatial centroid and hotspot location

**Layman's description:**  
A quick summary of the important numbers: how many events, where they happened, and basic quality metrics.

---

### Validation Category

These visualizers help validate timestamp interpolation modes and compare different DVS implementations.

#### `inter_event_interval`

**What it shows:** Histogram of time gaps between consecutive events at the same pixel.

**Technical description:**  
For each pixel with multiple events, computes Δt between consecutive events and builds a histogram. Log-scale Y-axis handles the typically heavy-tailed distribution. Shows mean, median, and theoretical refractory period.

**Layman's description:**  
How much time typically passes between events at the same spot? A peak near zero means rapid-fire events; a spread-out distribution means more random timing. The refractory period sets the minimum possible gap.

**Use cases:**
- Validating refractory period implementation
- Comparing stochastic vs deterministic timing
- Detecting temporal correlation issues

---

#### `cumulative_timing`

**What it shows:** Cumulative distribution function (CDF) of event timestamps.

**Technical description:**  
Plots the fraction of events that have occurred by each time point. A diagonal line indicates uniform distribution; curves indicate temporal clustering. Compares actual distribution against uniform reference.

**Layman's description:**  
Shows how events accumulated over time. A straight diagonal means events were evenly spread. A curve above the diagonal means more events happened early; below means more happened late.

**Use cases:**
- Validating timestamp modes (Uniform should be diagonal)
- Detecting temporal bias
- Comparing implementations

---

#### `event_rate`

**What it shows:** Events per time bin across the frame duration.

**Technical description:**  
Divides frame interval into bins and counts events per bin. Shows instantaneous event rate over time with mean rate reference line.

**Layman's description:**  
Like a heart rate monitor for the sensor. Shows if activity was constant or had bursts and lulls during the frame.

**Use cases:**
- Detecting temporal artifacts
- Validating rate-based timestamp mode
- Analyzing motion dynamics

---

### ML Category

These visualizers produce representations commonly used in machine learning pipelines.

#### `spatiotemporal_slice`

**What it shows:** A 2D slice through the 3D event volume (X, Y, T).

**Technical description:**  
Takes a horizontal (X-T at fixed Y) or vertical (Y-T at fixed X) slice through the event data. Events are plotted as points with time on one axis and spatial position on the other. Polarity determines color.

**Layman's description:**  
Imagine slicing through the event data like cutting a loaf of bread. The slice shows how events at a line of pixels changed over time. Diagonal streaks indicate motion - steeper = faster.

**Use cases:**
- Visualizing motion speed and direction
- Understanding spatiotemporal structure
- Debugging motion estimation

**Parameters:**
- `slice_position`: Where to slice (0.0-1.0, default 0.5 = center)
- `slice_width`: How many pixels to include (default 5)
- `horizontal`: True for X-T slice, False for Y-T

---

#### `voxel_grid`

**What it shows:** Time-binned event tensor as used in many ML architectures.

**Technical description:**  
Divides the frame interval into N time bins, creating a tensor of shape (2, N, H, W) where the 2 channels are positive and negative event counts. Visualization shows each time bin as a side-by-side strip.

**Layman's description:**  
Chops the frame into time slices (like frames of a very fast video) and shows how activity evolved. This is the format many neural networks expect as input.

**Use cases:**
- Previewing ML input format
- Validating temporal binning
- Understanding time discretization effects

**Parameters:**
- `n_bins`: Number of time bins (default 5)

---

#### `event_tensor_preview`

**What it shows:** Four different tensor representations of the same event data.

**Technical description:**  
Shows a 2×2 grid of:
1. **Event count**: Total events per pixel (both polarities)
2. **Polarity balance**: Ratio of positive to total events (0.5 = balanced)
3. **Mean timestamp**: Average event time per pixel
4. **Latest timestamp**: Time of most recent event (time surface)

**Layman's description:**  
Four different ways to summarize the events into images. Helps understand what information is preserved or lost when converting events to frames for ML.

**Use cases:**
- Understanding ML preprocessing choices
- Comparing tensor representations
- Debugging feature extraction

---

## Batch Summary Statistics

### JSON Structure

```json
{
  "recording_info": {
    "num_frames": 100,
    "resolution": [640, 480],
    "total_events": 1234567
  },
  "aggregate": {
    "events": { "mean", "std", "min", "max", "median" },
    "polarity_ratio": { "mean", "std" },
    "coverage_percent": { "mean", "std" },
    "centroid": { "x_mean", "y_mean", "drift_std" }
  },
  "anomalies": {
    "empty_frames": 0,
    "event_spike_frames": 0,
    "polarity_imbalanced_frames": 0
  },
  "per_frame": [ ... ]
}
```

### Aggregate Statistics

#### Event Count Statistics

| Metric | Technical | Layman's |
|--------|-----------|----------|
| `mean` | Arithmetic mean of events per frame | Average number of events per frame |
| `std` | Standard deviation of event counts | How much event counts vary frame-to-frame |
| `min/max` | Range of event counts | Quietest and busiest frames |
| `median` | 50th percentile | Typical frame (less affected by outliers than mean) |

#### Polarity Ratio

| Metric | Technical | Layman's |
|--------|-----------|----------|
| `mean` | Average fraction of positive events | Overall balance of brightness increases vs decreases |
| `std` | Variation in polarity ratio | How much the balance varies between frames |

**Expected values:** Natural scenes typically produce 45-55% positive events. Significant deviation may indicate:
- Directional lighting (shadows → mostly negative)
- Sensor issues
- Unusual scene content

#### Coverage

| Metric | Technical | Layman's |
|--------|-----------|----------|
| `mean` | Average percentage of pixels with events | How much of the image is "active" |
| `std` | Variation in coverage | Consistency of activity spread |

**Interpretation:**
- Low coverage (< 1%) = Sparse activity (static scene or isolated motion)
- High coverage (> 20%) = Lots of motion or texture
- Very high coverage (> 50%) = Possibly flickering or sensor noise

#### Centroid Drift

| Metric | Technical | Layman's |
|--------|-----------|----------|
| `x_mean, y_mean` | Mean center of mass of event activity | Where activity is typically centered |
| `drift_std` | Standard deviation of centroid positions | How much the activity center moves |

**Use cases:**
- Detecting camera motion vs object motion
- Finding systematic spatial bias
- Validating simulation consistency

---

### Anomaly Detection

Anomalies are flagged using thresholds based on DVS literature (ESIM, DSEC, Prophesee guidelines).

#### Empty Frame

**Threshold:** < 10 events

**Technical:** Frame contains fewer than the minimum expected events for any meaningful activity.

**Layman's:** The sensor saw almost nothing this frame. Could be:
- Static scene with no motion
- Sensor dropout
- Incorrect capture timing

---

#### Event Spike

**Threshold:** Events > mean + 3σ

**Technical:** Frame event count is more than 3 standard deviations above the recording mean, indicating an outlier.

**Layman's:** Unusually high activity burst. Could be:
- Sudden scene change (lights on/off)
- Sensor glitch
- Fast motion through frame

---

#### Polarity Imbalance

**Threshold:** Positive ratio < 30% or > 70%

**Technical:** Significant deviation from expected 50/50 polarity balance for natural scenes.

**Layman's:** Way more "getting brighter" or "getting darker" events than normal. Could be:
- Strong directional lighting change
- Fade in/out
- Sensor asymmetry issue

---

## Summary Plot Panels

The `_summary.png` visualization contains 6 panels:

### Row 1: Time Series

1. **Event Count** - Events per frame over time with mean±std band and spike markers
2. **Polarity Balance** - Positive ratio over time with healthy range (30-70%) highlighted
3. **Pixel Coverage** - Coverage percentage over time

### Row 2: Spatial & Stats

4. **Cumulative Activity** - Sum of all events across all frames (log-scaled heatmap)
5. **Centroid Drift** - Scatter plot of event centroids colored by frame order
6. **Statistics Panel** - Aggregate metrics and anomaly counts

---

## Frame Statistics

Per-frame statistics available in JSON and computed internally:

| Statistic | Type | Description |
|-----------|------|-------------|
| `total_events` | int | Total event count |
| `positive_events` | int | Events with polarity=1 |
| `negative_events` | int | Events with polarity=0 |
| `positive_ratio` | float | positive_events / total_events |
| `active_pixels` | int | Number of unique (x,y) locations |
| `coverage_percent` | float | 100 × active_pixels / (width × height) |
| `duration_us` | float | t_max - t_min in microseconds |
| `events_per_active_pixel` | float | total_events / active_pixels |
| `max_events_per_pixel` | int | Highest event count at any single pixel |
| `hotspot_x, hotspot_y` | int | Location of max_events_per_pixel |
| `centroid_x, centroid_y` | float | Center of mass of event locations |
| `std_x, std_y` | float | Spatial spread of events |

---

## Continuous Event Streams

### Frame-based vs Continuous Data

DVS analysis can work with two types of input:

| Type | Characteristics | Source |
|------|-----------------|--------|
| **Frame-based** | Short duration (~10-50ms), one file per frame, timestamps relative to frame | Simulation output (ESIM, RealisticSensors) |
| **Continuous** | Long duration (seconds to minutes), single file or concatenated chunks, absolute timestamps | Real DVS cameras, some simulators |

### Windowing Strategies

To analyze continuous data, it must be split into discrete windows. Two strategies are supported:

#### Fixed-Time Windows

**Technical:** Divides the recording by elapsed time. Window boundaries are at fixed intervals (e.g., every 33.3ms for 30fps).

**Layman's:** Like chopping a video into frames of fixed duration. Each window covers the same amount of time, but may contain different numbers of events.

**Use when:**
- Comparing with frame-based simulation
- Visualizing at a specific frame rate
- Temporal consistency is important

**Parameters:**
- `window_time_us`: Window duration in microseconds
- Common values: 33333 (30fps), 16667 (60fps), 10000 (100fps)

#### Fixed-Count Windows

**Technical:** Divides the recording by event count. Each window contains exactly N events (except possibly the last).

**Layman's:** Each window has the same "amount of activity" regardless of how long that took. Windows may have different durations.

**Use when:**
- Balanced batches for ML training
- Activity-normalized analysis
- Variable event rate recordings

**Parameters:**
- `window_count`: Events per window
- Common values: 10000-50000 for typical scenes

### Window Overlap

Both strategies support overlapping windows (0-50% overlap):

| Overlap | Effect |
|---------|--------|
| 0% | No overlap, windows are disjoint |
| 25% | Windows share 25% of their events |
| 50% | Maximum overlap, each event appears in ~2 windows |

**Use cases for overlap:**
- Data augmentation for ML
- Smoother temporal transitions
- Higher effective frame rate without losing events

### Continuous Data Detection

The toolkit automatically detects continuous data using these heuristics:

| Indicator | Frame-based | Continuous |
|-----------|-------------|------------|
| Duration | < 100ms | > 100ms |
| Timestamps | Start near 0 | Large absolute values |
| File count | Many small files | One large file or chunks |

---

## Format Conversion & Codec Detection

### Supported Codecs

| Codec | Extension | Detection | Resolution Source |
|-------|-----------|-----------|-------------------|
| CSV | `.csv` | Extension match | `sensor_config.json` or coordinate auto-detection |
| DVS2 (RealisticSensors) | `.dvs` | Extension + magic bytes | Embedded in file header |
| Prophesee EVT2 | `.bin` | Content probing | Coordinate auto-detection (no header metadata) |

### 3-Pass Codec Detection

The codec registry uses a cascading detection strategy:

1. **Pass 1 — Extension match:** Known extensions (`.csv`, `.dvs`) map directly to codecs.
2. **Pass 2 — Magic bytes:** Binary headers are checked against known signatures.
3. **Pass 3 — Content probing:** Each codec's `can_detect()` override is called. For EVT2, this reads the first 32 bytes and checks whether the top 4 bits of each 32-bit word match valid EVT2 type tags (TIME_HIGH `0x8`, CD_OFF `0x0`, CD_ON `0x1`, etc.).

This enables automatic detection of Prophesee `.bin` files, which have no magic bytes or embedded resolution metadata.

### Convert Command Pipeline

The `convert` command follows this flow:

1. Detect codec (3-pass)
2. Quick-scan first ~100K events for resolution estimate
3. Full decode with estimated resolution
4. Post-decode resolution verification against all events
5. Write windowed output files (DVS2 or CSV) with corrected dimensions
6. Write `sensor_config.json` with final resolution
7. Print post-conversion summary report

The pipeline is self-correcting: if quick-scan underestimates resolution (e.g., first 100K events only cover half the sensor), the post-decode verification catches the mismatch and updates output file headers before writing.

---

## Resolution Auto-Detection

### Standard Sensor Table

| Resolution | Sensor |
|------------|--------|
| 320×240 | Prophesee QVGA, DAVIS240 |
| 346×260 | DAVIS346 |
| 640×480 | Prophesee VGA (Gen3/Gen4) |
| 800×600 | CelePixel CeleX-V |
| 1280×720 | Prophesee HD |
| 1280×800 | CelePixel HD |
| 1920×1080 | Future/research |

### Detection Algorithm

Resolution detection from event coordinates uses a two-stage approach:

1. **Paired match:** Both axes must fit a known sensor within 10% tolerance. This prevents mismatched aspect ratios (e.g., 640×720 from independent snapping when the actual sensor is 640×480).
2. **Independent fallback:** If no paired match, each axis is snapped independently to the nearest standard size.
3. **Edge handling:** Sparse edge activity is handled by snapping upward (e.g., max x=638 snaps to 640, not 320).

### Quick-Scan vs Full Verification

| Stage | Events Scanned | Purpose |
|-------|----------------|---------|
| Quick-scan | ~100,000 | Fast estimate for initial decode dimensions |
| Post-decode | All | Final verification and correction |

If resolution changes between stages, output file headers and `sensor_config.json` are updated automatically. No rerun is needed.

---

## Noise Filtering

The `convert` command supports optional noise filtering for real DVS camera data. Filters are applied in the order specified on the command line after full decode but before windowing. Recommended order: `hot-pixel` → `baf` → `refractory`.

Filters require `numba` for JIT-compiled inner loops. First invocation has ~2s compile overhead; subsequent runs use cached compiled code.

### Hot Pixel Filter

**What it does:** Removes stuck or damaged pixels that fire at abnormally high rates.

**Technical description:**  
Counts events per pixel across the entire recording. Pixels with counts above `mean + N×std` (of active pixels) are masked. All events at hot pixels are removed.

**Parameters:**
- `std_threshold` (default 4.0): Sensitivity. Lower = more aggressive (2.0 catches warm pixels, 5.0 only extreme outliers).

**When to use:** Almost always on real camera data. Hot pixels are deterministic and easy to identify.

---

### Background Activity Filter (BAF)

**What it does:** Removes isolated noise events that lack spatiotemporal correlation with neighbors.

**Technical description:**  
For each event, checks the spatial neighborhood (default 3×3 around the event pixel) for recent activity. An event is kept only if at least `min_neighbors` other pixels in the neighborhood had events within the time threshold `dt`. Uses JIT-compiled sequential scan maintaining a per-pixel timestamp surface.

**Parameters:**
- `radius` (default 1): Spatial radius. 1 = 3×3 neighborhood, 2 = 5×5.
- `dt_ns` (default 7ms): Maximum time difference for a neighbor to count as "recent".
- `min_neighbors` (default 1): Required number of recent neighbors. Higher values are more selective but may remove sparse real signal.
- `polarity_aware` (default false): When enabled, only same-polarity neighbors count as support. Real signal produces correlated polarity; random noise doesn't.

**When to use:** Primary filter for background noise. Tune `dt` and `min_neighbors` based on signal density — sparse recordings need more lenient settings.

**Reference:** Guo & Delbruck 2022 (T-PAMI), "NN count" variant.

---

### Refractory Period Filter

**What it does:** Enforces a minimum inter-event interval per pixel, mimicking real photoreceptor dead time.

**Technical description:**  
Maintains per-pixel last-event timestamp. Events arriving at a pixel faster than the refractory period are dropped. Only the kept events update the timestamp, so bursts are decimated rather than shifted.

**Parameters:**
- `period_ns` (default 1ms): Minimum time between events at the same pixel.

**When to use:** Removes per-pixel burst noise. Usually applied last since BAF already handles most spatial noise.

---

### Filter Parameter Tuning

Defaults are chosen for moderate filtering that preserves sparse real signal:

| Parameter | Default | Conservative | Aggressive |
|-----------|---------|-------------|------------|
| `hot-pixel-std` | 4.0 | 5.0 | 2.0 |
| `baf-dt` | 7000μs | 10000μs | 3000μs |
| `baf-neighbors` | 1 | 1 | 2-3 |
| `refractory-period` | 1000μs | 500μs | 3000-5000μs |

For very noisy recordings, adding `--baf-polarity` can help distinguish real signal from random noise without being as destructive as increasing `min_neighbors`.

---

## References

This toolkit's metrics and visualizations are based on:

- **ESIM** (Rebecq et al., 2018) - Event camera simulator validation
- **MVSEC/DSEC** datasets - Quality control procedures
- **Prophesee** sensor characterization guidelines
- **DVS-Voltmeter** (Lin et al., 2022) - Stochastic timing model
- **E2VID** (Rebecq et al., 2019) - Time surface representation
- **Guo & Delbruck** (2022, T-PAMI) - Low-cost noise filtering for event cameras (BAF, refractory filters)
