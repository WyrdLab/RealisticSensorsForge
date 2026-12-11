# Sensor Tools

Cross-sensor utilities for timestamp analysis and data export.

| Tool | Command | Description |
|------|---------|-------------|
| [Timestamp Analysis](#timestamp-analysis) | `rsforge timestamps` | Cross-sensor timestamp synchronization verification |
| [HDF5 Conversion](#hdf5--zip-conversion) | `rsforge convert-hdf5` | Convert folder-based sensor output to HDF5 |
| [Declared Context](#declared-context) | `rsforge context` | Print the stretches each declared context value holds |
| [One file per recording](#one-file-per-recording) | `rsforge pack`, `unpack`, `extract`, `pack-analysis` | Pack a recording folder into one MCAP file, give it back, or take sensors and a range out of it |

---

## Timestamp Analysis

Compares `capture_end_ns` — the frame's render instant, THE join key (RS ADR-0034) — across sensors and against TrackedActors, which must all carry the same integer for one frame, to verify synchronization quality. (On `capture_start_ns` a DVS/IMU window would show one frame of false drift.) Pre-ADR-0034 captures are converted by `common.capture_reader`. Produces plots and statistics for debugging timing issues.

### Usage

```bash
# Analyze all sensors under a SensorSystem directory
uv run rsforge timestamps ./Saved/RealisticSensors/SensorSystem

# Analyze specific sensor folders
uv run rsforge timestamps ./BP_TestSensor/DVSSensor ./BP_TestSensor/DepthSensor

# Analyze all sensors under an actor folder
uv run rsforge timestamps ./BP_TestSensor

# Mix: system root + individual sensors
uv run rsforge timestamps ./SensorSystem ./OtherActor/ExtraSensor

# Specify reference sensor and output directory
uv run rsforge timestamps ./SensorSystem --reference "BP_TestSensor/DVSSensor" -o ./results/

# Statistics only (no plots)
uv run rsforge timestamps ./SensorSystem --no-plots
```

### Path Auto-Detection

Each input path is classified automatically:

| Has `metadata/` directly | → Sensor folder (e.g., `DVSSensor/`) |
|---|---|
| Children have `metadata/` | → Actor folder (e.g., `BP_TestSensor/`) |
| Grandchildren have `metadata/` | → System root (e.g., `SensorSystem/`) |

Multiple paths of any type can be combined in a single invocation.

### Reference Sensor Selection

The reference sensor for drift calculation is selected by priority:

1. User-specified via `--reference`
2. TrackedActors (if present in the data)
3. First sensor found (alphabetically)

### Outputs

| File | Description |
|------|-------------|
| `statistics.json` | Per-sensor and global drift/interval statistics |
| `capture_end_alignment.png` | All sensors' capture end (render instant) vs frame overlaid |
| `timestamp_drift.png` | Drift from reference sensor (signed and absolute) |
| `frame_intervals.png` | Inter-frame time intervals with distribution box plot |

### CLI Options

```
positional:
  input_paths             Sensor, actor, or SensorSystem directories (one or more)

options:
  -o, --output            Output directory (default: ./timestamp_analysis/)
  --reference             Reference sensor (e.g., "BP_TestSensor/DVSSensor" or "TrackedActors")
  --format                Plot format: png, pdf, svg (default: png)
  --no-plots              Skip plot generation, only compute statistics
```

---

## HDF5 / ZIP Conversion

Converts folder-based sensor output to a single HDF5 file or ZIP archive while preserving the actor/sensor/output hierarchy. Supports interactive selection for choosing exactly which data to include.

### Usage

```bash
# Interactive mode — select actors/sensors/outputs, choose HDF5/ZIP/Both
uv run rsforge convert-hdf5 ./SensorSystem -i

# Reuse a saved config from interactive mode
uv run rsforge convert-hdf5 ./SensorSystem -c SensorSystem.export.json

# Convert everything to HDF5
uv run rsforge convert-hdf5 ./Saved/RealisticSensors/SensorSystem

# Export as ZIP instead (preserves raw folder structure)
uv run rsforge convert-hdf5 ./SensorSystem --zip

# Filter with CLI flags
uv run rsforge convert-hdf5 ./SensorSystem --sensors FrontCamera,DVSSensor
uv run rsforge convert-hdf5 ./SensorSystem --exclude-outputs metadata --compress

# Custom output path
uv run rsforge convert-hdf5 ./SensorSystem -o ./export/sensors.h5

# Dry run (preview without writing)
uv run rsforge convert-hdf5 ./SensorSystem --dry-run
```

### Interactive Mode

The `-i` flag walks through a checkbox-based selection of actors, sensors, and output folders, then asks for output format (HDF5, ZIP, or both). After selection, the config is saved alongside the output file for future reuse.

`sensor_config.json` and root-level files (e.g., `imu_data.csv`, `instance_map.json`) are always included — the interactive UI only controls which output subfolders to convert.

### ZIP Export

ZIP output preserves the exact folder structure from the sensor system, making it easy to share raw data or load files with tools that expect the original layout. The `--zip` flag works in non-interactive mode too.

The ZIP always includes `sensor_config.json` and root-level files for each selected sensor.

### Config Files

Interactive mode saves a selections-based config:

```json
{
  "selections": {
    "BP_TestSensor": {
      "DepthSensor": ["raw", "rgb", "metadata"],
      "DVSSensor": ["raw", "raw_colorized", "metadata"]
    }
  },
  "output_format": "hdf5",
  "compress": false
}
```

The `output_format` field can be `"hdf5"`, `"zip"`, or `"both"`. The include/exclude format also works:

```json
{
  "include_actors": ["Vehicle", "Drone"],
  "include_sensors": ["FrontCamera", "DVSSensor"],
  "exclude_outputs": ["raw_colorized"],
  "compress": true
}
```

CLI flags override config file values.

### HDF5 Structure

```
/ActorName/
    /SensorName/
        sensor_config          (attribute: JSON string)
        imu_data               (dataset from root CSV, with 'columns' attribute)
        instance_map           (dataset from root JSON)
        /rgb/
            data               (N, H, W, C) uint8
            frame_numbers      (N,) int64
        /raw/
            data               (N, H, W) or (N, H, W, C) float32
            frame_numbers      (N,) int64
        /metadata/
            000000             (JSON string)
            000001             ...
```

Root-level sensor files (like `imu_data.csv` or `instance_map.json`) are stored as datasets directly on the sensor group. CSV datasets include a `columns` attribute preserving header names.

### CLI Options

```
positional:
  input_dir               Path to SensorSystem output directory

options:
  -o, --output            Output path (default: {input_dir}.h5 or .zip)
  -i, --interactive       Interactive mode with checkbox selection
  -c, --config            Path to JSON config file
  --zip                   Export as ZIP instead of HDF5
  --sensors               Comma-separated sensor names to include
  --exclude-sensors       Comma-separated sensor names to exclude
  --actors                Comma-separated actor names to include
  --exclude-actors        Comma-separated actor names to exclude
  --outputs               Comma-separated output types to include
  --exclude-outputs       Comma-separated output types to exclude
  --compress              Enable gzip compression (HDF5)
  --dry-run               Preview what would be converted
```

### Supported File Types

| Type | Extension | Storage in HDF5 |
|------|-----------|-----------------|
| Images | `.png`, `.jpg`, `.bmp` | `data` (N, H, W, C) uint8 + `frame_numbers` |
| EXR (depth, thermal, flow) | `.exr` | `data` (N, H, W) or (N, H, W, C) float32 + `frame_numbers` |
| Optical flow | `.flo` | `data` (N, H, W, 2) float32 + `frame_numbers` |
| DVS events (CSV) | `.csv` | Per-frame `x`, `y`, `t`, `p` datasets |
| DVS events (binary) | `.dvs` | Per-frame `x`, `y`, `t`, `p` datasets |
| LiDAR point clouds (CSV) | `.csv` | Per-frame datasets + `columns` attribute |
| LiDAR point clouds (KITTI) | `.bin` | Per-frame (N, 4) float32 + `columns` attribute |
| Semantic labels (SemanticKITTI) | `.label` | Per-frame (N, 2) uint16 [semantic_id, instance_id] |
| Metadata | `.json` | JSON strings per frame |
| Root CSV (e.g., `imu_data.csv`) | `.csv` | Float64 array + `columns` attribute |
| Root JSON (e.g., `instance_map.json`) | `.json` | JSON string dataset |

---

## Declared Context

Prints the declared context of a capture (RS ADR-0047: `properties.rs.context` on every TrackedActors frame) as stretches, one tab-separated row each: a key, the value it holds, and the first and last frame and `capture_end_ns` of the run of consecutive frames that hold it. A stretch ends where the value changes, where the key is absent, and at a missing frame number. Each frame is read as written; nothing carries forward (capture-input contract §6c). A capture from before ADR-0047 prints "no declared context". The reader is `rsforge.common.context` (`read_properties`, `context_stretches`).

The key and the value are written as JSON string literals, ASCII only (`"trial"`, `"caf\u00e9"`, `"a\tb"`): a value may hold tabs and newlines (RS refuses only NUL and lone surrogates), so each row is always one line of exactly six tab-separated fields, and `json.loads` of the first two gives the key and value back. The frame numbers and times are plain integers. The reader's progress line goes to stderr, so stdout is the table alone. A path that does not exist exits 2.

```bash
uv run rsforge context ./SensorSystem
```

```
key	value	first_frame	last_frame	first_capture_end_ns	last_capture_end_ns
"trial"	"t01"	28	29	1150000059	1183333395
"phase"	"settling"	73	74	2650000138	2683333473
```

(Two of the rows for the test fixture `tests/fixtures/context/ContextBoundary`.)

---

## One file per recording

A recording folder can hold tens of thousands of files. `rsforge pack` writes it into one MCAP file (an open format
for logged data that general viewers open) and `rsforge unpack` gives every file back, byte for byte. `rsforge
extract` takes chosen sensors inside a frame or time range out of the file, as a folder the lanes read.
`rsforge pack-analysis` writes the recording's `analysis_output` folder into a second file. What each file holds,
every promise and every refusal, and what is not carried: the contract page,
[docs/contracts/packed-recording.md](../../../docs/contracts/packed-recording.md).

Each command prints one JSON report on stdout and exits 0; a refusal prints `refused: <reason>` on stderr and exits
1. The lanes do not read a packed file: unpack or extract it first.

The lines below were run as written, in that order, in a folder holding a copy of a small recording named
`SixSensors` (six sensors on two hosts, 7 frames, 213 files, with an `analysis_output` folder). From a checkout, put
`uv run` in front of each `rsforge`.

```bash
# Pack the whole recording into SixSensors.mcap beside it, and check the file before it gets its name
rsforge pack SixSensors --verify

# What a part (some sensors, some outputs) would hold, without writing anything; a dry run is refused too
# when the output file exists, hence -o
rsforge pack SixSensors -o SixSensors.depth.mcap --sensors GoldenDepth --exclude-outputs raw_norm8,raw_norm16 --dry-run

# Give the whole recording back, into a new folder
rsforge unpack SixSensors.mcap SixSensors.back

# A file that was cut off (here a copy of its first 1,000,000 bytes) cannot be unpacked; --recover gives back
# every whole file before the cut, never the session marker
head -c 1000000 SixSensors.mcap > Cut.mcap
rsforge unpack Cut.mcap Cut.back --recover

# One sensor, frames 2 to 4, ends included
rsforge extract SixSensors.mcap Depth.2to4 --sensors GoldenDepth --start-frame 2 --end-frame 4

# Every sensor, world time 10 s to 15 s, ends included
rsforge extract SixSensors.mcap Seconds.10to15 --start-s 10 --end-s 15

# The analysis folder into SixSensors.analysis.mcap; after the lanes ran again, replace that file
rsforge pack-analysis SixSensors --verify
rsforge pack-analysis SixSensors --verify --replace
```

What those runs reported: the pack carried 204 messages and 9 attachments and left out the 157 files of the
analysis folder; the dry run counted 43 files in; the unpack wrote 213 files; the recovery wrote 56 files (every
TrackedActors file and the JSON files, no picture: the cut fell in the one chunk that held them all); the frame
extract wrote frames 2 to 4 of the depth sensor; the seconds extract wrote frames 1 to 3 of each sensor (frames are
about 2.1 s apart in that recording); the second `pack-analysis` reported `"replaced": true`.

### Deleting the recording once it is packed

> **Warning.** `--delete-source` deletes the recording's files. There is no undo: afterwards the packed file is the
> only copy. It is safe against accidents and other programs working normally (the engine still writing, a viewer
> or a virus scanner holding a file, a copy or sync tool, a link inside the recording), and not a defence against a
> program that deliberately rearranges the folder while it runs. A file another program holds open stops the delete
> under Windows; on POSIX it is deleted, and that program keeps what it has open. Read its section of the contract
> page first.

```bash
rsforge pack SixSensors.back --delete-source
```

It packs and always checks the file, then deletes exactly the files it packed, the session marker first, and removes
the folders that end up empty. Run above on the unpacked copy, it deleted 213 files and the folder, and the file it
wrote was byte-identical to `SixSensors.mcap`. It refuses with any choosing option, with `--dry-run`, and for a folder
without a session marker. Anything it finds changed stops it, leaves the rest, and exits 1. A second run under the
same output name is refused (the packed file exists); when the session marker is already gone every run is refused,
so what is left is removed by hand.
