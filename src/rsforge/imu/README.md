# IMU Analysis

A Python toolkit for visualizing and analyzing Inertial Measurement Unit (IMU) data from the RealisticSensors Unreal Engine plugin.

## Installation

```bash
# Clone or copy the rsforge.imu folder to your project
pip install numpy matplotlib
```

No additional dependencies required.

## Quick Start

```bash
# Console stats
uv run imu-analysis sensor_output/

# Full image pipeline
uv run imu-analysis sensor_output/ -o analysis/
```

## Commands

### Console Mode (no `-o`)

Prints statistics to terminal without generating images.

```bash
# Full summary with per-axis stats, motion events, jerk, dead reckoning
uv run imu-analysis sensor_output/
```

### Pipeline Mode (`-o`)

Generates images and summary files.

```bash
# Full pipeline
uv run imu-analysis sensor_output/ -o analysis/

# Light theme, higher DPI
uv run imu-analysis sensor_output/ -o analysis/ --light --dpi 200

# Quiet mode (summary only)
uv run imu-analysis sensor_output/ -o analysis/ -q
```

## Options

```
sensor_dir              Path to sensor output directory
--output, -o            Output directory (triggers image generation)
--light                 Light theme (default: dark)
--dpi                   Output DPI (default: 150)
--quiet, -q             Suppress progress output
```

IMU is a **time-series lane** keyed by capture time, not a per-frame index, and
runs **sequentially**. There are no frame-range flags, and `--workers/-w > 1` is
rejected (the lane has no parallel path).

## Input Formats

| Format | File | Description |
|--------|------|-------------|
| CSV (primary) | `imu_data.csv` | `capture_start_ns,capture_end_ns,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z` |
| Metadata (fallback) | `metadata/NNNNNN.json` | Per-frame JSON with `accelerometer` and `gyroscope` arrays |

The toolkit tries CSV first, then falls back to reconstructing data from per-frame metadata JSONs.

**Time (RS ADR-0034).** Each sample is a WINDOW, previous capture -> this
capture (`capture_start_ns` .. `capture_end_ns`) — its velocity/acceleration
are backward differences over exactly that span. The lane's time axis is
`capture_end_ns`: the instant the sample completes, which is the same integer
every other sensor and TrackedActors carry as `capture_end_ns` for that frame
(THE join key). `_summary.json` reports the covered interval as
`capture_start_ns_min` / `capture_end_ns_max`.
Captures written before ADR-0034 (a single `timestamp_ns` column) still load:
`common.capture_reader.imu_csv_windows` converts them to instants (the window
cannot be recovered) and says so once on stderr.

## Expected Input Structure

```
sensor_output/
├── sensor_config.json          # Optional: sensor configuration
├── imu_data.csv                # Primary: CSV with header row
└── metadata/
    ├── 000001.json             # Fallback: per-frame metadata
    ├── 000002.json
    └── ...
```

### CSV Format

```csv
capture_start_ns,capture_end_ns,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z
0,0,0.000000,0.000000,9.806650,0.000000,0.000000,0.000000
0,33333333,0.012345,-0.003210,9.815432,0.001234,-0.000567,0.000089
```

### Units

| Measurement | Unit | Convention |
|-------------|------|------------|
| Timestamps | nanoseconds | Monotonic from recording start |
| Accelerometer | m/s² | Sensor body frame, includes gravity |
| Gyroscope | rad/s | Sensor body frame |

## Output Structure

```
analysis/
├── _summary.png                # Top-level 2×3 composite
├── _summary.json               # Full statistics
└── sequence/
    ├── accel_timeseries.png    # 3-axis accelerometer
    ├── gyro_timeseries.png     # 3-axis gyroscope
    ├── magnitude.png           # Total + dynamic acceleration magnitude
    ├── frequency_spectrum.png  # FFT power spectrum
    ├── jerk.png                # Rate of acceleration change
    └── trajectory_2d.png       # Dead reckoning XY path
```

## Visualizations

| Name | Location | Description |
|------|----------|-------------|
| `accel_timeseries` | `sequence/` | 3-axis accelerometer over time |
| `gyro_timeseries` | `sequence/` | 3-axis gyroscope over time |
| `magnitude` | `sequence/` | Total and dynamic acceleration magnitudes |
| `frequency_spectrum` | `sequence/` | FFT power spectrum for accel and gyro |
| `jerk` | `sequence/` | Jerk (dAccel/dt) — motion smoothness |
| `trajectory_2d` | `sequence/` | Dead reckoning XY path estimate |
| `_summary` | top-level | 2×3 composite with stats panel |

See `TECHNICAL.md` for detailed descriptions of each visualization.

## Examples

```bash
# Quick stats check
uv run imu-analysis sensor_output/

# Full analysis
uv run imu-analysis sensor_output/ -o imu_report/

# Compare two recordings (run separately, compare outputs)
uv run imu-analysis handheld_scene/ -o handheld_report/
uv run imu-analysis tripod_scene/ -o tripod_report/

# Light theme for presentations
uv run imu-analysis sensor_output/ -o analysis/ --light --dpi 200
```

## Performance

IMU analysis is fast since it operates on 1D time-series data (no image I/O):

| Stage | Typical Speed |
|-------|---------------|
| CSV loading + derived quantities | < 1s for 100K samples |
| All 6 plots + summary | ~3s total |

## API Usage

```python
from rsforge.imu import load_imu_data, compute_derived, compute_stats

# Load data
data, source = load_imu_data("sensor_output/")
print(f"Loaded {len(data['capture_end_ns'])} samples from {source}")

# Compute derived quantities
derived = compute_derived(data)
print(f"Sample rate: {derived['sample_rate']:.1f} Hz")
print(f"Gravity estimate: {derived['gravity_estimate']}")

# Full statistics
stats = compute_stats(data, derived)
print(f"Dynamic accel mean: {stats['dynamic_mag_mean']:.4f} m/s²")
print(f"Jerk mean: {stats['jerk_mag_mean']:.4f} m/s³")
```

## License

Dual-licensed under Apache-2.0 OR MIT — see the LICENSE files at the repository root.
