// rsforge/README.md
# RealisticSensors Python Tools

Post-processing and visualization tools for RealisticSensors plugin output. Each sensor type has its own analysis package with consistent CLI conventions.

| ![Demo](./../docs/images/example_overview.png) |
|:---:|
| *Example of "run all analysis" then processed with the grid video compositor* |

## Status: no releases yet

There are no releases. A consumer pins a commit (a submodule pin, or a checked-out commit id) and moves the pin on
purpose: anything can change from one commit to the next, names, layouts and file formats included.

## Clone

```bash
git clone <repo URL> RealisticSensorsForge
cd RealisticSensorsForge
```

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
# Install core dependencies
uv sync

# Or with all optional dependencies (open3d, laspy, etc.)
uv sync --all-extras
```

## Sensor Analysis Packages

| Package | Command | Description |
|---------|---------|-------------|
| [dvs](./src/rsforge/dvs/README.md) | `dvs-analysis` | DVS/event camera visualizers (polarity, density, time surface, etc.) |
| [flow](./src/rsforge/flow/README.md) | `flow-analysis` | Optical flow colorization and magnitude analysis |
| [imu](./src/rsforge/imu/README.md) | `imu-analysis` | Accelerometer/gyroscope time series and trajectory |
| [segmentation](./src/rsforge/segmentation/README.md) | `segmentation-analysis` | Semantic/instance segmentation class maps and consistency |
| [lidar](./src/rsforge/lidar/README.md) | `lidar-analysis` | Point cloud processing, BEV rendering, and export |
| [thermal](./src/rsforge/thermal/README.md) | `thermal-analysis` | Temperature colorization (Ironbow) and distribution analysis |
| [depth](./src/rsforge/depth/README.md) | `depth-analysis` | Depth colorization, edge detection, and coverage |
| [scenecapture](./src/rsforge/scenecapture/README.md) | `scenecapture-analysis` | RGB quality metrics (brightness, sharpness, temporal diff) |
| [scenecapturecube](./src/rsforge/scenecapturecube/README.md) | `scenecapturecube-analysis` | Cubemap panoramas, seam analysis, and equirectangular projection |

All commands can also be accessed via the unified CLI: `uv run rsforge <sensor> ...`

## Single-Sensor Analysis

To run **one lane independently**, give its console command (or the unified CLI)
the path to that sensor's output folder — the directory that contains its
`sensor_config.json` and method subfolders (`raw/`, `rgb/`, etc.) — plus `-o`
for the output directory:

```bash
# Unified CLI:  rsforge <sensor> <sensor_dir> -o <out> [flags]
uv run rsforge depth   /path/to/Capture/<Actor>/DepthSensor   -o out/depth
uv run rsforge thermal /path/to/Capture/<Actor>/ThermalSensor -o out/thermal
uv run rsforge imu     /path/to/Capture/<Actor>/IMUSensor     -o out/imu

# Equivalent direct console commands:
uv run depth-analysis   /path/to/Capture/<Actor>/DepthSensor -o out/depth
```

Two lanes use a **subcommand** before the path (see their READMEs). Note `dvs`
reads the event files directly, so point it at the `raw/` subfolder:

```bash
uv run rsforge dvs   viz /path/to/Capture/<Actor>/DVSSensor/raw -o out/dvs --all-outputs
uv run rsforge lidar run /path/to/Capture/<Actor>/LiDARSensor   -o out/lidar --world --per-sweep --report
```

The sensor folder is `<Capture>/[<Group>/]<Actor>/<SensorName>` — e.g.
`SimpleScene/SensorSystem/BP_TestSensor/DepthSensor` or
`MultiCamera/BP_TestSensor_XAxis/DepthSensor`. Each lane's own README (linked in
the table above) documents its sensor-specific flags and outputs.

## Run All

Discovers sensors **by structure** — it walks the path you give it for folders
containing `sensor_config.json` and classifies each by its `sensor_type` (not by
folder name), so you can point it at any level:

- a **session root** (e.g. `…/SimpleScene` or `…/MultiCamera`),
- a **controller/group** folder (e.g. `…/SensorSystem`),
- a single **actor** folder, or
- a single **sensor** folder.

```bash
uv run rsforge run-all /path/to/capture
uv run rsforge run-all /path/to/capture -o results/ -w 8 --light
uv run rsforge run-all /path/to/capture -q
uv run rsforge run-all /path/to/capture --skip-lanes scenecapture
uv run rsforge run-all /path/to/capture --keep dvs/polarity_frame segmentation/frames/class
```

`--skip-lanes KIND ...` leaves every sensor of those kinds unrun; `run_manifest.json`
lists each under `lanes_skipped` (`"reason": "by request"`), apart from kinds the
capture does not hold and from failed lanes, and a run whose other lanes pass is
`complete` and successful. `--keep LANE/OUTPUT ...` makes a lane render only the
named outputs, each named by its path under the lane's output folder (supported:
`dvs/<visualizer>` and `segmentation/{frames/class,frames/instance,frames/actor,sequence,_summary.png}`;
`run-all --help` lists every value). For a kept lane the keep replaces the
`--outputs` profile, `full` included: DVS writes no summary and no ghost trail, and
segmentation always writes `_summary.json`. The manifest records the selection under
`keep` and the request under `skip_lanes`, both always present. Name the capture
before either switch: each takes every word that follows it.

When the capture contains **more than one actor** (e.g. MultiCamera's two
actors), output is namespaced per actor: `<out>/<Actor>/<sensor>/…`. With a
single actor it stays flat: `<out>/<sensor>/…`. Folders that don't look like a
known sensor are reported and skipped (never silently processed).

### Common CLI Flags

All sensor packages share these flags (LiDAR uses subcommands but accepts them on `run` and `analyze`):

| Flag | Default | Description |
|------|---------|-------------|
| `--start-frame` | — | First frame to process |
| `--end-frame` | — | Last frame to process |
| `-w, --workers` | auto | Parallel worker count |
| `--dpi` | 150 | Plot resolution |
| `--light` | — | Skip heavyweight outputs (sequence plots, legends) |
| `-q, --quiet` | — | Suppress progress output |

Per-sensor defaults (start frames, extra flags) are defined in the `SENSORS` config table in [run_all_analysis.py](./src/rsforge/run_all_analysis.py).

## Cross-Sensor Fusion

Proof-of-concept fusion across lanes — projects one sensor's data into another's
frame using only published outputs + capture-time poses/intrinsics (no re-running
anything). See `src/rsforge/fusion/README.md`.

```bash
# LiDAR points -> an RGB frame (timestamp-joined). --full-sweep fills the FOV;
# --color-by depth|label. Point at a session that has both a LiDAR and an RGB camera.
uv run rsforge fuse-lidar-rgb /path/to/SimpleScene
uv run rsforge fuse-lidar-rgb /path/to/SimpleScene --full-sweep

# Camera-to-camera: back-project one actor's depth into another actor's camera
# (real parallax from two separated actors). --color-by rgb|depth.
uv run rsforge fuse-cam-cam /path/to/MultiCamera

# 2D/3D bounding-box labels drawn onto another camera. --list-targets first.
uv run rsforge fuse-annotate /path/to/series0 --list-targets
uv run rsforge fuse-annotate /path/to/series0 --draw 3d
# Two or more sensor sets: name each set's segmentation sensor, one run per set.
uv run rsforge fuse-annotate /path/to/SensorSystem --all-targets \
    --source-sensor BP_TestSensor_Offset/SemanticSegmentationSensor -o /path/to/out/BP_TestSensor_Offset
# Slice a long capture (target frame numbers); the index then says partial: true.
uv run rsforge fuse-annotate /path/to/series0 --start-frame 43315 --limit 1000
# Did a run finish? _index.json is written last; --check reads a tree, writes nothing.
uv run rsforge fuse-annotate --check /path/to/series0/analysis_output/fusion/annotate
```

Each writes an overlay PNG plus a JSON record (frames joined, timestamps, point
counts). Both reuse the shared geometry in `src/rsforge/fusion/`.

**Output location.** `-o/--out` is optional: a fusion tool defaults to
`<session_dir>/analysis_output/fusion/<tool>/` — the same root `run-all` uses for
the sensor lanes, so one capture keeps one analysis tree. Pass `-o` to override.
(`splat-verify` is the exception: it is rooted at a splat export directory and
defaults to `<export_dir>/verify/`.)

## Grid Video

Creates a multi-cell video compositing analysis output from multiple sensors. See [examples/grid_config.json](./examples/grid_config.json) for configuration format.

```bash
uv run rsforge grid-video grid_config.json
uv run rsforge grid-video grid_config.json --sync
uv run rsforge grid-video grid_config.json --duration 15 --fps 60
```

Cell format: `["path", "label"]` or `["path", "label", rowspan, colspan]` or `["path", "label", rowspan, colspan, "manifest.json"]`. Paths are resolved relative to the config file. With `--sync`, cells are synchronized by logical frame number using `_frame_manifest.json` files written by each analysis pipeline.

> **`--sync` needs a shared timeline.** It composites only frame numbers common to
> all synced cells, so it works on a real capture (all sensors share one
> timeline) but produces no video if the cells' frame ranges don't overlap (e.g.
> per-sensor test slices captured at different frames). Without `--sync`, each
> cell plays its own frames independently.

**Holes are counted, never blackened.** A cell's frame is PRESENT, ABSENT (no
file, or a frame number this cell's map doesn't carry) or UNREADABLE (present,
won't decode — retried once after a page-cache evict first). Both holes render a
**dark-grey placeholder** naming the frame (`no frame NNNNNN` / `unreadable
NNNNNN`), and the closing summary prints per-cell `absent` / `unreadable`
counts. An unreadable frame always exits 1; absence is printed but only fails
past `--max-missing N`, because `run-all` starts the camera lanes at frame 2 and
dvs at 1, so some cross-cell absence is routine. `--check` reports absence from
the frame sets and honours `--max-missing`, but reads no frames, so it prints
`unreadable unknown`.

A **black** cell is not a hole: it is a deliberate blank — a cell with
`"path": null`, or a cell that named a path, found no frames at all, and was
allowed through with `--allow-empty-cells`. Neither appears in the hole summary.

| Option | Description |
|--------|-------------|
| `--sync` | Synchronize cells by logical frame number |
| `--grid` | ROWSxCOLS (overrides config) |
| `--cell` | WxH per cell in pixels (overrides config) |
| `--duration` | Video duration in seconds (overrides config) |
| `--fps` | Frame rate (overrides config) |
| `--save-frames` | Also save individual grid frames as PNG |
| `--fill-missing` | `--sync` composites the union of the cells' frame numbers instead of the intersection; a frame a cell lacks renders a `no frame NNNNNN` placeholder |
| `--max-missing N` | Fail when any one cell is missing more than N frames (off by default; unreadable frames fail regardless) |
| `--crf N` | libx264 constant rate factor, 0 (lossless) to 51, higher is smaller (default 23; config `crf`) |
| `--x264-preset NAME` | libx264 preset, `ultrafast` to `placebo`; it trades encode time against file size, and which is smallest depends on the content (`--crf` is the size and quality setting) (default `veryfast`; config `x264_preset`) |
| `-w, --workers N` | Threads that build the video frames (default: half the CPUs this process may use, at most 16; fewer on a grid too large for the memory budget). `1` builds them on the main thread |

**Encoding.** The video is H.264 from ffmpeg at `--x264-preset veryfast --crf 23` by
default (it was `ultrafast` and 18, larger files). Without a working ffmpeg on PATH,
grid-video falls back to OpenCV's `cv2/mp4v` writer, single-threaded and several times
larger, and prints a Warning saying why; install ffmpeg and put it on PATH to avoid it.

**Frames are built on threads and written in order.** Each worker builds whole
video frames; the main thread writes them to the encoder in frame order, saves
the `--save-frames` images and counts the holes. The video, the frame images,
the hole summary and the exit code are the same for any `-w`, and each source
image is loaded once. The frames in flight and the cached cell images stay
inside a fixed memory budget (1 GiB), so a large grid gets fewer frames in
flight rather than more memory; the `Writing ...` line prints the workers, the
look-ahead and the cache size chosen. The floor is one frame in flight and two
cached images per animated cell, kept even when they exceed the budget: for a
grid of animated cells that happens past a third of it, a frame of about 119
million pixels (an 8x8 grid of 1920x1080 cells is 133 million). A downstream
measurement reported the single encoder as the limit past about 16 threads;
that was not measured here.

## Sensor Tools

Miscellaneous cross-sensor utilities
- Requires `uv sync --all-extras` for HDF5 support.

| Tool | Command | Description |
|------|---------|-------------|
| Timestamp Analysis | `rsforge timestamps` | Cross-sensor synchronization verification |
| HDF5 Conversion | `rsforge convert-hdf5` | Convert folder-based output to HDF5 and/or ZIP |
| Declared Context | `rsforge context` | Print the stretches each declared context value holds (RS ADR-0047) |
| Pack | `rsforge pack` | Write a recording folder into one MCAP file; `--verify` checks it, `--delete-source` deletes the folder once it is proven |
| Unpack | `rsforge unpack` | Give back every file of a packed recording or analysis folder; `--recover` reads a file that was cut off |
| Extract | `rsforge extract` | Take chosen sensors inside a frame or time range out of a packed recording, as a folder |
| Pack Analysis | `rsforge pack-analysis` | Write a recording's `analysis_output` folder into one MCAP file |

```bash
# Timestamp analysis across all sensors
uv run rsforge timestamps ./SensorSystem

# Compare specific sensor pairs
uv run rsforge timestamps ./Actor/SensorA ./Actor/SensorB

# Convert to HDF5 (interactive mode)
uv run rsforge convert-hdf5 ./SensorSystem -o ../temp/ -i

# Declared context: one row per stretch of frames a key holds one value
uv run rsforge context ./SensorSystem
```

See [sensor_tools/README.md](./src/rsforge/sensor_tools/README.md) for full documentation.
What a packed file holds, and every promise of the four packing commands: [docs/contracts/packed-recording.md](./docs/contracts/packed-recording.md).
