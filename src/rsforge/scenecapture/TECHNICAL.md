# SceneCapture Analysis — Technical Reference

Detailed descriptions of all outputs, statistics, and processing logic in the scene capture analysis toolkit.

---

## Input Decoding

**Source:** RGB PNG files in `rgb/`, one per frame.

**Decoding:** Read via `cv2.imread` as BGR uint8 (H×W×3). The RealisticSensors plugin exports via `SCS_FinalColorLDR`, which means images include tonemapping and auto-exposure — they represent what a virtual camera would photograph, not raw scene radiance.

---

## Per-Frame Statistics

Each frame produces a `FrameStats` with these fields:

| Field | Computation | Range |
|-------|-------------|-------|
| `mean_brightness` | Mean of luminance channel (0.299R + 0.587G + 0.114B) | 0–255 |
| `std_brightness` | Std deviation of luminance | 0–~128 |
| `sharpness` | Variance of Laplacian on grayscale image | 0–∞ |
| `mean_r/g/b` | Per-channel mean | 0–255 |
| `std_r/g/b` | Per-channel std deviation | 0–~128 |

### Sharpness Metric

Computed as `var(cv2.Laplacian(gray, CV_64F))`. The Laplacian highlights rapid intensity changes — sharp edges produce high values, blur produces low values. This single number captures overall image sharpness and is widely used as a no-reference focus metric (Pech-Pacheco et al., 2000).

**Interpretation:** Typical well-focused rendered scenes produce sharpness values of 100–1000+. Values below 50 suggest motion blur, defocus, or LOD degradation. Sudden drops between frames can indicate rendering glitches or rapid camera motion.

---

## Per-Frame Outputs

### `frames/temporal_diff/NNNNNN.png`

**What it shows:** Absolute difference between the current and previous frame, amplified 4× for visibility.

**Technical:** `cv2.absdiff(current, previous)` produces a BGR uint8 difference image. Values are multiplied by 4 and clamped to 255 to make subtle changes visible. The first frame in the sequence has no difference output.

**Value:** Highlights regions of change between frames — moving objects appear bright, static background stays dark. Useful for detecting rendering artifacts (flickering pixels show as noise), auto-exposure pumping (entire image brightens/darkens), temporal aliasing, and unexpected LOD transitions. In a completely static scene with a locked camera, any non-zero pixels indicate a rendering issue.

---

## Sequence Plots

### `sequence/brightness.png`

**What it shows:** Mean luminance per frame over time.

**Technical:** `mean_brightness` plotted against frame number. Y-axis 0–260.

**Value:** Stable brightness indicates consistent exposure. Drift reveals auto-exposure adaptation. Periodic oscillation suggests flickering lights or temporal rendering issues. Sudden jumps may indicate scene transitions or lighting changes.

---

### `sequence/sharpness.png`

**What it shows:** Laplacian variance per frame over time.

**Technical:** `sharpness` plotted against frame number.

**Value:** Drops indicate motion blur or focus changes. Sustained low values suggest a rendering quality issue. Spikes correlate with high-detail frames (many edges visible). Comparing sharpness to camera velocity (from IMU data) can validate motion blur intensity.

---

### `sequence/rgb_channels.png`

**What it shows:** Per-channel mean values (R, G, B) over time.

**Technical:** Three overlaid lines with standard RGB colors. Y-axis 0–260.

**Value:** Channel imbalance reveals color cast issues. All three channels tracking together confirms neutral lighting. Divergence may indicate white balance drift, colored lighting changes, or post-processing artifacts. A scene lit by warm light will show R consistently above B.

---

### `sequence/histogram_brightness.png`

**What it shows:** Distribution of per-frame mean brightness across the sequence.

**Technical:** Histogram of `mean_brightness` values with up to 50 bins.

**Value:** Tight distribution indicates stable exposure. Bimodal peaks suggest distinct lighting phases (e.g., indoor/outdoor transitions). Wide spread with no structure may indicate erratic auto-exposure behavior.

---

## Summary Outputs

### `_summary.png`

2-panel composite: brightness over time (left), sharpness over time (right). Provides a single-image quality overview.

### `_summary.json`

Machine-readable statistics:

| Field | Description |
|-------|-------------|
| `brightness.min/max/mean/std` | Luminance statistics across all frames |
| `sharpness.min/max/mean` | Laplacian variance across all frames |
| `frames_analyzed` | Number of frames processed |

### `frame_statistics.csv`

Per-frame CSV with columns: `frame, mean_brightness, std_brightness, sharpness, mean_r, mean_g, mean_b, std_r, std_g, std_b`.

---

## Architecture

```
scenecapture/
├── __init__.py
├── __main__.py          CLI entry point
├── cli.py               Argument parsing, mode routing
├── console.py           Console print helpers
├── core.py              Image loading, stats, temporal diff, workers
├── pipeline.py          One pass (parallel, blocked): stats + temporal diff, then plots
└── renderers.py         Matplotlib sequence plots and summary composite
```

### Data Flow

```
CLI args
  │
  ├─ Console mode ──► load frames sequentially ──► print stats table
  │
  └─ Pipeline mode
       ├─ 1. Discover data (rgb/, sensor_config.json)
       ├─ 2. One pass: diff_block_worker (parallel over contiguous frame
       │       blocks) ──► FrameStats + temporal-diff PNGs, ONE decode per frame
       ├─ 3. Write manifests, CSV, sequence plots
       └─ 4. Write _summary.json + _summary.png
```

### Why Temporal Diff Splits Into Blocks, Not Frames

A temporal difference needs the frame before it. Until 2026-08-13 this pass was read as therefore sequential, on the argument that parallelising it "would require either loading each frame twice or coordinating shared state between workers."

That argument holds for exactly one work shape — the per-frame one that pass 1 uses. Hand a worker a single frame and it must decode that frame *and* its predecessor: 2N decodes.

Hand a worker a **contiguous block** instead and neither cost appears. The block reads the one frame before it, once, and then walks its own frames keeping `prev_img` in a local variable — the same local variable the sequential loop kept, now one per worker. Total decodes are `N + (K-1)` for K blocks: eleven extra reads over a 27,913-frame capture at twelve workers. Nothing is shared, so nothing needs coordinating, and there is no leftover seam to sweep up afterwards — the read-ahead in `pipeline.py:diff_block_worker` *is* the seam handling, running in parallel with the rest.

The cost the old rationale wanted to avoid was also one the lane was already paying: a separate stats pass decoded every frame, then the diff pass decoded every frame again — 2N. **Since 2026-08-13 there is no separate stats pass**: the block worker computes `FrameStats` from the array it has already decoded, so the lane costs `N + (K-1)` and reads each frame once. Nothing between the two jobs needed a reduction over all frames, which is exactly what stops depth and thermal from doing the same (ADR 0004).

What was actually understated is the write. The old rationale called the pass "lightweight (just `absdiff` on already-loaded images)"; `absdiff` is indeed cheap, but it is not what the pass spends its time on, and the images are *not* already loaded — pass 1's copies live in other processes. Split single-threaded over 120 synthetic 640x480 frames with the page cache warm: **encode 58%, decode 30%, `absdiff`+amplify 12%**. The dominant cost was the one the rationale did not name, and all of it was serial.

Measured end-to-end on a 300-frame 640x480 synthetic capture (whole-lane wall clock, so pass 1 is included):

| workers | before | after |
|---|---|---|
| 1 | 7.85s | 7.81s |
| 2 | 6.76s | 4.42s |
| 4 | 6.28s | 2.62s |
| 8 | 5.69s | 1.70s |

Before, the lane plateaued at 1.38x however many workers it was given — the serial pass was the floor. Synthetic because the committed fixtures are three frames long; real speedup varies with frame size, content entropy, and storage.

**Boundary semantics.** A block whose read-ahead frame fails to decode skips its own first diff, exactly as the sequential loop skipped the frame after any failed read. That frame is read twice overall (once by the block that owns it, once as the next block's read-ahead), so a failure is reported twice and the parent records it once; see `pipeline.py`. Output is byte-identical at every worker count, which `tests/test_scenecapture_diff_blocks.py` asserts on the PNG bytes — the goldens pin the file *tree*, so they pass green on a wrong-predecessor bug (measured, not assumed).

---

## References

- Laplacian focus metric: Pech-Pacheco et al., "Diatom autofocusing in brightfield microscopy" (2000)
- No-reference image quality: BIQME, NIQMC metrics
- RealisticSensors SceneCaptureSensor: wraps USceneCaptureComponent2D with `SCS_FinalColorLDR`
