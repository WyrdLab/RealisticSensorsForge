# DVS Analysis

A Python toolkit for visualizing and analyzing Dynamic Vision Sensor (DVS/event camera) data from the RealisticSensors Unreal Engine plugin.

## Installation

This lane is part of the `uv`-managed `rsforge` package:

```bash
uv sync                 # core deps
uv sync --all-extras    # + optional extras (hdf5, las, etc.)
```

## Quick Start

```bash
# Visualize a single file
uv run dvs-analysis viz events.csv -o output.png

# Visualize a folder of DVS recordings
uv run dvs-analysis viz recordings/ -o output/

# Generate every visualizer + summary + ghost trail
uv run dvs-analysis viz recordings/ -o output/ --all-outputs
```

## Commands

### `visualize` (alias: `viz`)

Generate visualizations from DVS event data.

```bash
# Single file or folder → the PRIMARY visualizer set, one subfolder each
uv run dvs-analysis viz frame.evt2 -o out/
uv run dvs-analysis viz data/ -o output/

# Fast raw PNG export (no matplotlib, ~10x faster)
uv run dvs-analysis viz data/ -o output/ --raw

# Everything: all 13 visualizers + summary + ghost trail
uv run dvs-analysis viz data/ -o output/ --all-outputs
```

**Output Modes:**
| Flag | Output |
|------|--------|
| (default) | the `primary` visualizers, as `polarity_frame/000001.png`, `density_map/000001.png`, … |
| `--individual`, `-i` | same, explicit |
| `--raw` | Fast PNG export (visualizers with a raw path only) |
| `--summary` | `_summary.json` + `_summary.png` |
| `--all-outputs` | every visualizer + summary + ghost trail |

**Choosing visualizers.** `--preset` takes categories (comma-separated),
`--only`/`--exclude` take visualizer names. `--only` overrides `--preset`.
An unknown name or category is an error, not a silent empty set.

```bash
uv run dvs-analysis viz data/ -o out/ --preset spatial          # polarity_frame, density_map, event_frame
uv run dvs-analysis viz data/ -o out/ --preset spatial,summary  # combine categories
uv run dvs-analysis viz data/ -o out/ --preset all              # all 13
uv run dvs-analysis viz data/ -o out/ --only time_surface       # exactly one
uv run dvs-analysis viz data/ -o out/ --exclude event_tensor_preview
```

| Category | Visualizers | In `primary`? |
|---|---|---|
| `spatial` | **polarity_frame**, **polarity_frame_pos**, **polarity_frame_neg** | yes |
| | density_map, event_frame | no — see below |
| `temporal` | **time_surface**, **timestamp_histogram** | yes |
| `summary` | **polarity_distribution**, **statistics_panel** | yes |
| `validation` | inter_event_interval, cumulative_timing, event_rate | no — timestamp-mode diagnostic |
| `ml` | spatiotemporal_slice, voxel_grid, event_tensor_preview | no — tensor previews for model consumers |

`primary` is a curated list of NAMES (`PRIMARY_VISUALIZERS`), not a set of
categories, because the useful cut does not fall on category lines. It is the
default because it is several times cheaper per frame than `all` and because
what it leaves out is either a diagnostic or redundant:

- **`density_map` and `event_frame` are EXACTLY derivable from
  `polarity_frame`** on this plugin's captures — `density_map ==
  |polarity_frame|` and `event_frame == (polarity_frame != 0)`, verified with
  `np.array_equal`. That holds because a pixel emits only one polarity per
  frame (see `docs/contracts/capture-input.md` hazard 12), so net polarity
  never cancels. On real event-camera hardware a pixel can brighten *and*
  darken inside one window, and there the three genuinely differ — which is
  why both stay registered and one `--only density_map,event_frame` away.

**Polarity views.** `polarity_frame` superimposes brightening and darkening in
one image (colour carries the sign). `polarity_frame_pos` and
`polarity_frame_neg` split it — ON-only and OFF-only — which separates the
leading from the trailing edge of a moving structure. All three share one
scale, so a given brightness means the same event count in each, and
`pos + neg == combined` exactly.

`--exclude` is deliberately NOT `--skip`: `--skip` already means "file listing
frame numbers to exclude".

**Gridded overviews.** There is no composite/contact-sheet renderer here any
more — it re-rendered charts this lane already writes full-size, at ~776 ms per
frame. Build sheets from the written PNGs instead, which also works across
sensors:

```bash
uv run rsforge grid-video grid_config.json --save-frames
```

**Options:**
```
--output, -o       Output path (file or folder)
--individual, -i   Save each visualizer separately
--raw, -r          Fast raw PNG export
--preset           Categories to render (comma-separated), or 'primary'/'all'
--only             Render exactly these visualizers (names, comma-separated)
--exclude          Drop these visualizers (names, comma-separated)
--summary, -s      Generate batch summary after processing
--all-outputs, -a  Every visualizer + summary + ghost trail
--ghost            Generate ghost trail (multi-frame decay visualization)
--ghost-decay      Per-frame decay factor 0.0-1.0 (default: 0.85 ≈ 15 frame trail)
--ghost-color      Ghost trail RGB color (default: '0,200,210' teal)
--preset           Filter visualizers (all|spatial|temporal|validation|summary|ml)
--flat             Flat output naming (frame_vizname.png instead of subfolders)
--workers, -w      Parallel workers (default: half the CPUs this process may use)
--width/--height   Override resolution
--config, -c       Path to sensor_config.json
--light            Light theme (default: dark)
--dpi              Output DPI (default: 150)
--start-frame      First frame number to process (by filename)
--end-frame        Last frame number to process (by filename)
--skip             Path to skip file listing frame numbers to exclude
```

**Frame Filtering:**

Filter which frames to process by their filename number (e.g., `000010.csv` = frame 10):

```bash
# Process only frames 10-100
uv run dvs-analysis viz data/ -o output/ --start-frame 10 --end-frame 100

# Skip specific frames using a skip file
uv run dvs-analysis viz data/ -o output/ --skip skip_frames.txt

# Combine range and skip
uv run dvs-analysis viz data/ -o output/ --start-frame 10 --end-frame 100 --skip skip_frames.txt
```

Skip file format (one entry per line):
```
# skip_frames.txt
5           # single frame
20-30       # range (inclusive)
# comments are ignored
45
```

### `compare` (alias: `cmp`)

Compare two DVS recordings side-by-side.

```bash
# Compare two files
uv run dvs-analysis cmp file_a.csv file_b.csv -o comparison.png

# Compare folders (matches by frame number)
uv run dvs-analysis cmp folder_a/ folder_b/ -o output/

# Timestamp validation comparison
uv run dvs-analysis cmp uniform/ ratebased/ -o output/ --validation

# Custom labels
uv run dvs-analysis cmp cpu/ gpu/ -o output/ --labels "CPU Mode" "GPU Mode"
```

### `summary` (alias: `sum`)

Generate batch statistics for a folder.

```bash
uv run dvs-analysis summary recordings/ -o output/
```

Outputs:
- `_summary.json` - Full statistics in JSON format
- `_summary.png` - Visual summary plot

Streams the capture: it keeps per-frame statistics and one cumulative density
map, never the event data, so memory is flat in the frame count (measured
constant at ~125 MB from 50 to 200 frames of 150k events each). `viz --summary`
produces the same summary as part of a visualization run.

### `stats`

Print statistics for a single file.

```bash
uv run dvs-analysis stats frame.csv
```

### `scan`

List DVS files in a folder.

```bash
uv run dvs-analysis scan recordings/
```

### `load`

Test loading a file and print basic info.

```bash
uv run dvs-analysis load frame.csv
```

### `window` (alias: `win`)

Split continuous event streams into discrete windows for analysis.

Use this when you have:
- A single large CSV file with many seconds of continuous data
- Multiple CSV files that should be treated as one recording
- Real DVS camera recordings that need windowing for comparison with frame-based simulation

```bash
# Split by time (10ms windows)
uv run dvs-analysis window recording.csv -o output/ --time 10

# Split by frame rate (30 fps = 33.3ms windows)
uv run dvs-analysis window recording.csv -o output/ --fps 30

# Split by event count (1000 events per window)
uv run dvs-analysis window recording.csv -o output/ --count 1000

# Process folder of files as one continuous recording
uv run dvs-analysis window chunks/ -o output/ --fps 30

# With 50% overlap between windows
uv run dvs-analysis window recording.csv -o output/ --time 10 --overlap 0.5
```

**Options:**
```
--output, -o      Output folder (required)
--time, -t        Window duration in milliseconds
--count, -n       Events per window (fixed count mode)
--fps             Target frame rate (e.g., 30, 60)
--overlap         Window overlap fraction (0.0-0.5)
--min-events      Minimum events per window (default: 1)
--in-memory       Load and globally sort the whole stream before splitting
--max-events      With --in-memory, refuse inputs above this many events
                  (default: 100000000; 0 disables)
```

**Memory: windowing streams by default.** It reads the input in chunks and
holds only the events a not-yet-emitted window can still claim, so peak memory
is set by the window size, not by how long the recording is — measured at
0.39 bytes/event, i.e. flat. A recording of any length windows in ~32 MB.

`--in-memory` is the older path: load everything into one array and sort it
globally before splitting. That costs ~42 bytes/event (the stream, the sort
index, the reindexed copies, and every window at once), so a 12M-event input
peaks around 500 MB and a billion-event input will not fit anywhere. The
`--max-events` guard refuses such an input up front rather than letting the
machine thrash.

Use `--in-memory` only when the input's timestamps are **not already in time
order**. Streaming cannot sort — a window is written once the reader passes its
end, so an event arriving after that has nowhere to go. Streaming detects a
backward timestamp step and stops with an error naming `--in-memory`; it does
not silently emit different windows. Real camera recordings and per-file
captures are in order, so the default is almost always right.

Both paths produce byte-identical output on in-order input.

After windowing, visualize normally:
```bash
uv run dvs-analysis viz output/ -o output/viz/ --all-outputs
```

### `convert` (alias: `cvt`)

Convert external DVS formats (Prophesee EVT2 `.bin`, etc.) into windowed frames for analysis. Automatically detects codec, resolution, and timing.

```bash
# Fully automatic — codec, resolution, FPS all auto-detected
uv run dvs-analysis convert recording.bin -o converted/

# Specify output format
uv run dvs-analysis convert recording.bin -o converted/ --out-format csv

# Override resolution if auto-detection is wrong
uv run dvs-analysis convert recording.bin -o converted/ --width 640 --height 480

# Custom frame rate
uv run dvs-analysis convert recording.bin -o converted/ --fps 60

# Apply noise filtering (recommended for real camera data)
uv run dvs-analysis convert recording.bin -o converted/ \
    --filter hot-pixel --filter baf --filter refractory

# Aggressive filtering for noisy recordings
uv run dvs-analysis convert recording.bin -o converted/ \
    --filter hot-pixel --hot-pixel-std 2.0 \
    --filter baf --baf-neighbors 2 --baf-dt 3000 \
    --filter refractory --refractory-period 3000
```

**Options:**
```
--output, -o       Output folder (required)
--out-format       Output frame format: dvs (default), csv
--fps              Target frame rate (default: 30)
--width/--height   Override resolution (auto-detected if omitted)
--codec            Force codec (auto-detected if omitted)
```

> **Memory:** unlike `window`, `convert` still decodes the whole input into
> memory — it collects the codec's streamed chunks into a list and then merges
> them, holding the stream twice. Sized by the input file, not by a frame
> count, so it is fine for ordinary camera recordings; a very large `.raw`
> would need the same streaming treatment `window` now has.

**Noise Filtering Options:**

Filters are applied in the order specified. Recommended order: `hot-pixel` → `baf` → `refractory`.

```
--filter           Apply noise filter (repeatable: baf, refractory, hot-pixel)
--baf-radius       BAF spatial radius: 1=3x3, 2=5x5 (default: 1)
--baf-dt           BAF time threshold in μs (default: 7000 = 7ms)
--baf-neighbors    BAF minimum supporting neighbors (default: 1)
--baf-polarity     BAF only counts same-polarity neighbors
--refractory-period  Refractory period in μs (default: 1000 = 1ms)
--hot-pixel-std    Hot pixel threshold: mean + N*std (default: 4.0)
```

**Auto-detection pipeline:**
1. **Codec** — 3-pass detection: file extension → magic bytes → content probing (e.g., EVT2 type-tag analysis)
2. **Resolution** — Quick-scan first ~100K events, snap to nearest standard sensor size, verify against full dataset after decode
3. **Post-conversion report** — Shows source info, resolution, duration, event statistics, density warnings, and FPS suggestions

After conversion, visualize or compare normally:
```bash
uv run dvs-analysis viz converted/ -o converted/viz/ --all-outputs
```

## Comparing Real vs Simulated Data

Typical workflow for comparing real DVS camera data with simulation:

```bash
# 1. Convert real camera data (auto-detects codec, resolution)
uv run dvs-analysis convert real_camera.bin -o real_converted/ --fps 30

# 1b. Or with noise filtering for noisy recordings
uv run dvs-analysis convert real_camera.bin -o real_converted/ --fps 30 \
    --filter hot-pixel --filter baf --filter refractory

# 2. Or window pre-converted CSV data to match simulation frame rate
uv run dvs-analysis window real_camera.csv -o real_windowed/ --fps 30 --width 640 --height 480

# 3. Both datasets now have matching frame structure
uv run dvs-analysis compare real_converted/ simulated/ -o comparison/ --labels "Real" "Simulated"

# 4. Generate summaries for both
uv run dvs-analysis summary real_converted/ -o real_converted/
uv run dvs-analysis summary simulated/ -o simulated/
```

## Configuration

### Resolution

Resolution is detected automatically from:
1. Command line (`--width`, `--height`)
2. `sensor_config.json` in the data folder
3. Smart auto-detection from event coordinates (quick-scans first ~100K events, snaps to nearest standard sensor size, verifies against full dataset)

Standard sensor sizes recognized: 320×240 (DAVIS240), 346×260 (DAVIS346), 640×480 (Prophesee VGA), 800×600 (CelePixel), 1280×720 (Prophesee HD), 1280×800 (CelePixel HD), 1920×1080.

### Colors

Colors from `sensor_config.json` are used automatically. Override with:
```bash
--positive-color "0,0,255"    # Blue
--negative-color "255,0,0"    # Red
--background-color "0,0,0"    # Black
--ignore-config-colors        # Use defaults
```

## Input Formats

| Format | Extension | Description |
|--------|-----------|-------------|
| CSV | `.csv` | `x,y,t,p` columns (header optional) |
| Binary | `.dvs` | DVS2 binary format from RealisticSensors |
| Prophesee EVT2 | `.bin` | Prophesee camera raw event stream (auto-detected via content probing) |

## Output Structure

Default (subfolder mode):
```
output/
├── polarity_frame/
│   ├── 000001.png
│   └── 000002.png
├── density_map/
│   └── ...
├── _summary.json
└── _summary.png
```

With `--flat`:
```
output/
├── 000001_polarity_frame.png
├── 000001_density_map.png
└── ...
```

## Examples

```bash
# Basic workflow: visualize recordings and get summary
uv run dvs-analysis viz D:/recordings/dvs/ -o D:/output/ --all-outputs

# Quick check of a single frame
uv run dvs-analysis stats frame.csv
uv run dvs-analysis viz frame.csv -o preview.png

# Convert Prophesee camera recording and visualize
uv run dvs-analysis convert camera_recording.bin -o converted/
uv run dvs-analysis viz converted/ -o converted/viz/ --all-outputs

# Compare CPU vs GPU implementations
uv run dvs-analysis cmp cpu_output/ gpu_output/ -o comparison/ --labels "CPU" "GPU"

# Validate timestamp modes
uv run dvs-analysis cmp uniform/ stochastic/ -o validation/ --validation

# Fast batch export for ML training
uv run dvs-analysis viz data/ -o output/ --raw --workers 16

# Ghost trail visualization (object motion trails)
uv run dvs-analysis viz data/ -o output/ --ghost
uv run dvs-analysis viz data/ -o output/ --ghost --ghost-decay 0.92  # longer trail

# Generate only ML-friendly visualizations
uv run dvs-analysis viz data/ -o output/ -i --preset ml
```

## Visualizers

| Name | Category | Description |
|------|----------|-------------|
| `polarity_frame` | spatial | Event polarity map (red=OFF, blue=ON) |
| `density_map` | spatial | Event density heatmap |
| `event_frame` | spatial | Binary event presence (white on black, configurable) |
| `ghost_trail` | temporal | Multi-frame decay trail (teal on black, configurable) |
| `time_surface` | temporal | Recent events visualization |
| `timestamp_histogram` | temporal | Event timing distribution |
| `polarity_distribution` | summary | ON/OFF ratio pie chart |
| `statistics_panel` | summary | Key metrics text |
| `inter_event_interval` | validation | Time between events histogram |
| `cumulative_timing` | validation | CDF of event timestamps |
| `event_rate` | validation | Events per time bin |
| `spatiotemporal_slice` | ml | X-T or Y-T slice |
| `voxel_grid` | ml | Time-binned tensor preview |
| `event_tensor_preview` | ml | Multiple tensor representations |

See `TECHNICAL.md` for detailed descriptions.

## Performance

Typical processing speeds (640×480, 8 workers):
- Composite: ~500ms/frame
- Individual (13 visualizers): ~1500ms/frame
- Raw PNG: ~50ms/frame

## License

Dual-licensed under Apache-2.0 OR MIT — see the LICENSE files at the repository root.
