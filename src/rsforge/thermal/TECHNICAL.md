# Thermal Analysis — Technical Reference

Detailed descriptions of all outputs, colorization logic, and processing in the thermal analysis toolkit.

---

## Input Decoding

**Source:** Float32 EXR files in `raw/`, one per frame.

**Decoding:** The R channel is read as a 2D float32 array. Each pixel value is a temperature in degrees Celsius. NaN pixels represent unlabeled or void regions (e.g., sky without thermal emission model). The thermal sensor computes per-pixel temperatures using material thermal properties, ambient temperature, sky temperature, solar gain, and a noise model (NETD).

**Configuration:** `sensor_config.json` provides the thermal simulation parameters:

| Field | Description |
|-------|-------------|
| `ambient_temperature_c` | Scene ambient temperature (°C) |
| `sky_temperature_c` | Effective sky radiative temperature (°C) |
| `sky_view_factor` | Fraction of hemisphere open to sky (0–1) |
| `solar_gain_c` | Solar heating contribution (°C) |
| `netd_c` | Noise Equivalent Temperature Difference (°C) |
| `display_range` | `[min, max]` — suggested colorization range |
| `class_list` | Per-class thermal properties (emissivity, conductivity, etc.) |

---

## Colorization

### Ironbow Palette

The toolkit uses a custom Ironbow lookup table that approximates the standard FLIR thermal imaging colormap. The LUT maps normalized values [0, 1] through four gradient segments:

| Range | Colors |
|-------|--------|
| 0.00–0.25 | Black → Dark blue |
| 0.25–0.50 | Dark blue → Red-purple |
| 0.50–0.75 | Red → Orange-yellow |
| 0.75–1.00 | Yellow → White |

NaN pixels are rendered as black.

### Normalization Modes

**Linear (default):** `(temp - min_t) / (max_t - min_t)` maps the range linearly to [0, 1].

**Logarithmic (auto or `--log-temp`):** `(log(temp) - log(min_t)) / (log(max_t) - log(min_t))`. Applied automatically when `max_t / min_t > 10` and all temperatures are positive. Prevents high-temperature outliers (e.g., exhaust plumes, furnaces) from washing out the cool end of the scale.

**Range selection:** Uses the `--temp-range MIN MAX` CLI flag when supplied, otherwise the global observed min/max via a two-pass scan (stats pass determines range, colorize pass applies it). An empty frame (every pixel NaN, no hit) adds nothing to the range; when every frame is empty and no `--temp-range` is given there is no range: `color_range` is null with `log_scale` false (even under `--log-temp`), the colorized frames are all black, and no legend frames are drawn (the console says so). With `--temp-range`, that range is used and the legend is drawn. The `display_range` (`min_display_temp_c`/`max_display_temp_c`) from sensor_config.json is **not** consumed by colorization — it is only echoed into `_summary.json` under `sensor_config.display_range`.

---

## Per-Frame Outputs

### `frames/colorized/NNNNNN.png`

**What it shows:** Ironbow false-color thermal image.

**Technical:** Temperature array is normalized (linear or log), quantized to 0–255, and mapped through the Ironbow LUT. NaN pixels are black.

**Value:** Provides immediate visual identification of hot and cold regions. Consistent colorization range across all frames means color differences between frames represent actual temperature changes. This is the primary visual output for thermal inspection workflows.

---

### `frames/colorized_legend/NNNNNN.png`

**What it shows:** Colorized thermal image with a temperature colorbar overlay.

**Technical:** Pure OpenCV, no matplotlib. The colorized PNG is loaded, then a semi-transparent dark backdrop and a horizontal Ironbow gradient strip are drawn along the bottom edge with temperature tick labels (°C) rendered via `cv2.putText`. Tick spacing is linear or log to match the colorization scale.

**Value:** Self-documenting output — the image includes its own scale, making it suitable for reports and presentations without needing to reference external metadata.

---

## Sequence Plots

### `sequence/histogram_mean_temperature.png`

**What it shows:** Distribution of per-frame mean temperatures across the sequence.

**Technical:** Histogram of `mean_temp` values with up to 50 bins. A vertical dashed line marks the configured ambient temperature.

**Value:** The relationship between the distribution and the ambient line reveals scene thermal character. Most frames clustering near ambient indicates a room-temperature scene. Frames well above ambient suggest active heat sources. Bimodal distributions may indicate scene transitions or alternating hot/cold views.

---

### `sequence/temporal_temperature.png`

**What it shows:** Min, mean, and max temperature per frame over time.

**Technical:** Per-frame `min_temp` and `max_temp` form a shaded band, with `mean_temp` as a solid line. A horizontal dashed line marks ambient temperature.

**Value:** Reveals thermal dynamics — heating/cooling processes, objects entering/leaving the field of view, and thermal transients. A widening band indicates increasing temperature diversity in the scene.

---

### `sequence/histogram_pixel_temperature.png`

**What it shows:** Global pixel-level temperature distribution across sampled frames.

**Technical:** Up to 16 frames are sampled uniformly from the sequence. All valid pixel temperatures are pooled and histogrammed with 200 bins on a log Y-axis. Ambient temperature is marked.

**Value:** Shows the true temperature distribution at pixel resolution, not just per-frame averages. Peaks in the distribution correspond to dominant material temperatures. The log scale reveals rare extreme temperatures that would be invisible on a linear scale.

---

### `sequence/spatial_variance.png`

**What it shows:** Heatmap of per-pixel temperature standard deviation across sampled frames.

**Technical:** Stacks the sampled frames and computes `np.nanstd` along the time axis. Displayed as an INFERNO-colored image.

**Value:** Highlights spatial regions with high temporal variability — these are areas where temperature changes over time (moving hot objects, fluctuating surfaces). Static background regions show low variance. Useful for identifying thermally active zones without watching every frame.

---

## Summary Outputs

### `_summary.png`

2-panel composite: mean temperature histogram (left), temporal temperature range (right). Ambient temperature is marked on both panels.

### `_summary.json`

Machine-readable statistics including temperature range, colorization parameters, log scale decision, and per-frame statistics. `frames_analyzed` counts every frame that read; `frames_empty` counts those whose every pixel is NaN (no hit). Empty frames take no part in `color_range` or `temperature_stats`; a value with nothing to reduce is `null`.

### `frame_statistics.csv`

Per-frame CSV with columns: `frame, min_temp_c, max_temp_c, mean_temp_c, std_temp_c, median_temp_c`. An empty frame keeps its row with every temperature `nan`.

---

## Architecture

```
thermal/
├── __init__.py
├── __main__.py          CLI entry point
├── cli.py               Argument parsing, mode routing
├── console.py           Console print helpers
├── core.py              EXR loading, stats, Ironbow LUT, normalization, colorization workers
├── pipeline.py          Two-pass orchestrator (stats -> colorize)
└── renderers.py         Legend overlay worker, matplotlib sequence plots, summary composite
```

### Data Flow

```
CLI args
  │
  ├─ Console mode ──► load frames sequentially ──► print stats table
  │
  └─ Pipeline mode
       ├─ 1. Load sensor_config.json (ambient, display_range, class list)
       ├─ 2. Pass 1: stats_worker (parallel) ──► FrameStats + global range
       ├─ 3. Determine normalization (linear vs log, range)
       ├─ 4. Pass 2: colorize_worker (parallel) ──► Ironbow PNGs
       ├─ 5. Pass 3: legend_worker (parallel, optional) ──► colorbar overlay PNGs
       ├─ 6. Sequence plots (samples up to 16 frames for pixel-level histograms)
       └─ 7. Write _summary.json + _summary.png
```

---

## References

- FLIR Ironbow palette: standard thermal imaging colormap for radiometric cameras
- NETD (Noise Equivalent Temperature Difference): minimum detectable temperature change, models sensor noise floor
- RealisticSensors ThermalSensor: per-pixel temperature from material properties + environmental model
