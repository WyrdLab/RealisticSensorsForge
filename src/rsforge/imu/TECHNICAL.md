# IMU Analysis - Technical Reference

This document provides detailed technical and layman's descriptions of all visualizations and statistics in the IMU Analysis toolkit.

---

## Visualizations

### Time-Series Category

#### `accel_timeseries`

**What it shows:** Three stacked plots of accelerometer X, Y, and Z axes over time.

**Technical description:**  
Raw accelerometer readings in m/s² plotted per axis in the sensor body frame. Includes gravity component (a stationary sensor shows ~9.81 m/s² on the gravity-aligned axis). Zero reference lines shown.

**Layman's description:**  
Three charts showing acceleration in each direction over time. A sensor sitting still on a table would show one axis reading ~9.8 (gravity pulling downward) and the other two near zero. When the sensor moves, you'll see bumps and waves on the affected axes.

**Use cases:**
- Inspecting raw sensor output for correctness
- Identifying which axis gravity is aligned with
- Detecting accelerometer saturation or noise issues
- Verifying sensor orientation

---

#### `gyro_timeseries`

**What it shows:** Three stacked plots of gyroscope X, Y, and Z axes over time.

**Technical description:**  
Raw gyroscope readings in rad/s plotted per axis in the sensor body frame. A stationary sensor should read near zero on all axes. Rotation around an axis produces a proportional signal on that axis.

**Layman's description:**  
Three charts showing rotational speed around each axis. Zero means no rotation. Positive or negative values indicate spinning in one direction or the other. A sensor mounted on a car turning left would show a spike on the vertical (yaw) axis.

**Use cases:**
- Inspecting raw gyroscope output
- Detecting gyroscope bias or drift
- Identifying rotation events
- Verifying angular velocity scale

---

#### `magnitude`

**What it shows:** Two stacked plots — acceleration magnitude (total and dynamic) and angular velocity magnitude over time.

**Technical description:**  
Top panel: `|a| = sqrt(ax² + ay² + az²)` (total, including gravity) and `|a_dyn| = |a - g_est|` (dynamic, gravity removed). Gravity estimate `g_est` is the mean acceleration vector across the entire recording. Bottom panel: `|ω| = sqrt(ωx² + ωy² + ωz²)`.

**Layman's description:**  
Top chart shows overall acceleration strength. The blue "total" line includes gravity, so it hovers around 9.8 even when stationary. The red "dynamic" line subtracts gravity, showing only the actual movement forces. When the sensor is still, dynamic should be near zero. Bottom chart shows how fast the sensor is rotating regardless of direction.

**Use cases:**
- Quickly distinguishing active motion from rest periods
- Validating gravity removal
- Correlating motion intensity with other sensor data (flow, DVS)
- Detecting free-fall (total magnitude drops to zero)

---

### Frequency Category

#### `frequency_spectrum`

**What it shows:** FFT power spectrum of accelerometer and gyroscope signals.

**Technical description:**  
Computes the discrete Fourier transform of each axis signal (mean-subtracted to remove DC component). Plots single-sided amplitude spectrum `|FFT(x)| / N` on a log-scale Y-axis. Frequency axis extends to Nyquist frequency (sample_rate / 2).

**Layman's description:**  
Shows what frequencies are present in the motion data, like a graphic equalizer for movement. Low frequencies represent slow, gradual motion (swaying, drifting). High frequencies represent vibrations, jitter, or noise. Peaks at specific frequencies indicate periodic motion — like an engine vibration or a repeating animation cycle.

**Use cases:**
- Identifying periodic vibrations (vehicle engine, machinery)
- Distinguishing signal from noise (noise is typically flat across frequencies)
- Validating simulation sampling rate (aliasing appears as unexpected peaks)
- Characterizing sensor noise floor
- Detecting resonance frequencies in mounted sensor setups

---

### Derived Quantities Category

#### `jerk`

**What it shows:** Jerk — the rate of change of acceleration over time.

**Technical description:**  
Top panel: 3-axis jerk computed as `j[i] = (a[i] - a[i-1]) / dt[i]` in m/s³. Bottom panel: jerk magnitude `|j| = sqrt(jx² + jy² + jz²)`. First sample is zero (no history). Jerk quantifies motion smoothness — low jerk means gentle acceleration changes, high jerk means sudden impacts or direction reversals.

**Layman's description:**  
Jerk is what you "feel" when motion changes suddenly. Imagine riding in a car: smooth acceleration feels gentle (low jerk), while slamming the brakes feels jarring (high jerk). The bottom chart shows the overall intensity of these sudden changes. Spikes indicate impacts, direction reversals, or abrupt starts/stops.

**Use cases:**
- Quantifying motion smoothness for comfort analysis
- Detecting impacts, collisions, or sudden events
- Validating that simulated motion profiles are physically realistic
- Robotics: ensuring actuator commands don't produce excessive jerk
- Comparing motion quality between recordings

---

#### `trajectory_2d`

**What it shows:** Estimated 2D position from double-integrating acceleration (dead reckoning).

**Technical description:**  
Removes gravity estimate from acceleration, then double-integrates: `v[i] = v[i-1] + a_dyn[i] * dt` and `p[i] = p[i-1] + v[i] * dt`. Plots X vs Y position colored by time (viridis colormap). Start marked with green circle, end with red square. Equal aspect ratio maintained.

**⚠️ Important caveat:** Dead reckoning from accelerometer data drifts significantly due to integration of noise and bias. Position accuracy degrades quadratically with time. This plot is useful for visualizing *motion patterns* (loops, straight lines, stops) but **not** for accurate positioning.

**Layman's description:**  
Traces the path the sensor took, viewed from above. Think of it like a GPS track, but much less accurate. The color changes from purple (start) to yellow (end) so you can see the direction of travel. Short recordings or recordings with distinct motion patterns (figure-8, back-and-forth) will show recognizable shapes. Long recordings will drift away from the true path.

**Use cases:**
- Visualizing motion patterns (circular, linear, stationary)
- Sanity-checking that a "stationary" recording doesn't show large displacement
- Comparing motion profiles between recordings
- Quick visual confirmation that a vehicle simulation is producing expected trajectories

**NOT suitable for:**
- Accurate position estimation
- Navigation
- Replacing GPS/SLAM

---

### Summary Category

#### `_summary.png`

**What it shows:** 2×3 composite overview of the entire recording.

**Technical description:**  
Six panels:
1. **Accelerometer** (top-left): 3-axis accel timeseries
2. **Gyroscope** (top-center): 3-axis gyro timeseries
3. **Accel Magnitude** (top-right): Total and dynamic magnitudes
4. **Jerk Magnitude** (bottom-left): Jerk magnitude timeseries
5. **Dead Reckoning** (bottom-center): XY trajectory colored by time
6. **Statistics Panel** (bottom-right): Key metrics in monospace text

**Layman's description:**  
A single image that gives you the complete picture of the recording. Top row shows the raw signals and their magnitudes. Bottom row shows derived quantities (smoothness, trajectory) and summary numbers.

---

## Statistics

### `_summary.json` Structure

```json
{
  "n_samples": 3000,
  "sample_rate_hz": 30.0,
  "duration_s": 100.0,
  "gravity_estimate": [0.0, 0.0, 9.8066],
  "gravity_magnitude": 9.8066,
  "accel_x_mean": 0.0012,
  "accel_x_std": 0.0345,
  "accel_x_min": -0.5678,
  "accel_x_max": 0.4321,
  "accel_y_mean": ...,
  "accel_z_mean": ...,
  "gyro_x_mean": ...,
  "gyro_y_mean": ...,
  "gyro_z_mean": ...,
  "accel_mag_mean": 9.8070,
  "gyro_mag_mean": 0.000123,
  "dynamic_mag_mean": 0.0234,
  "dynamic_mag_max": 1.2345,
  "jerk_mag_mean": 0.5678,
  "jerk_mag_max": 15.432,
  "dead_reckoning_displacement_m": 0.0456
}
```

### Per-Axis Statistics

For each of `accel_x/y/z` and `gyro_x/y/z`:

| Statistic | Type | Description |
|-----------|------|-------------|
| `*_mean` | float | Arithmetic mean |
| `*_std` | float | Standard deviation |
| `*_min` | float | Minimum value |
| `*_max` | float | Maximum value |

### Aggregate Statistics

| Metric | Technical | Layman's |
|--------|-----------|----------|
| `sample_rate_hz` | 1 / median(dt) | How many readings per second |
| `duration_s` | t_last - t_first | Total recording length |
| `gravity_estimate` | mean(accel) vector | Which direction gravity points (in sensor frame) |
| `gravity_magnitude` | \|gravity_estimate\| | Should be ~9.81 m/s² on Earth |
| `accel_mag_mean` | mean(\|accel\|) | Average total acceleration (includes gravity) |
| `dynamic_mag_mean` | mean(\|accel - gravity\|) | Average non-gravitational acceleration |
| `dynamic_mag_max` | max(\|accel - gravity\|) | Peak non-gravitational acceleration |
| `gyro_mag_mean` | mean(\|gyro\|) | Average rotational speed |
| `jerk_mag_mean` | mean(\|d(accel)/dt\|) | Average motion smoothness (lower = smoother) |
| `jerk_mag_max` | max(\|d(accel)/dt\|) | Peak jerk (sudden impact or reversal) |
| `dead_reckoning_displacement_m` | \|position_last - position_first\| | Estimated total displacement from start |

### Gravity Estimation

**Method:** Mean of all accelerometer readings across the recording.

**Assumption:** The sensor is stationary or in uniform motion for the majority of the recording. Under this assumption, the mean acceleration equals gravity (dynamic forces average to zero over time).

**Limitations:**
- Constant-acceleration motion (e.g., rocket) will bias the estimate
- Very short recordings with all-motion may produce poor estimates
- Sensor mounting angle is encoded in which axis gravity appears on

**Validation:** `gravity_magnitude` should be close to 9.80665 m/s². Significant deviation indicates either the assumption is violated or the sensor has calibration issues.

---

## Derived Quantities

### Dynamic Acceleration

```
a_dynamic = a_raw - gravity_estimate
```

Removes the gravity component to isolate forces from actual motion. A stationary sensor should show dynamic acceleration near zero.

### Jerk

```
jerk[i] = (accel[i] - accel[i-1]) / dt[i]
```

Units: m/s³. Jerk is the time derivative of acceleration, measuring how abruptly forces change. Relevant for:
- **Comfort analysis:** Human perception of motion quality correlates with jerk
- **Mechanical stress:** High jerk causes wear on mechanical systems
- **Animation quality:** Smooth animations have low jerk profiles

**Reference values:**

| Context | Typical Jerk (m/s³) |
|---------|---------------------|
| Stationary sensor (noise floor) | < 1 |
| Smooth vehicle acceleration | 1–5 |
| Walking/running | 5–20 |
| Impact/collision | 50–500+ |

### Dead Reckoning

```
velocity[i] = velocity[i-1] + a_dynamic[i] * dt[i]
position[i] = position[i-1] + velocity[i] * dt[i]
```

Double integration of dynamic acceleration produces position estimates. Drift characteristics:
- **Position error** grows as O(t²) due to accelerometer bias
- **Typical drift:** 0.1–10 m over 10 seconds depending on sensor quality and motion
- **Useful for:** Pattern recognition over short durations (<5s)
- **Not useful for:** Absolute positioning

---

## Motion Event Detection

The console output detects motion events using a threshold of `mean + 2σ` on dynamic acceleration magnitude. Contiguous samples above threshold are grouped into events (gaps of 3+ samples separate events).

Each event reports:
- Time range (start to end)
- Peak magnitude and its timestamp

**Interpretation:**
- Many small events = vibration or noisy environment
- Few large events = distinct motion phases (start, stop, turn)
- No events = stationary recording

---

## Warmup Behavior

The IMU sensor requires history for derivative computation:

| Frame | Accelerometer | Gyroscope | Jerk |
|-------|--------------|-----------|------|
| 0 | Gravity only | Zero | Zero |
| 1 | Gravity only | Active (1st derivative) | Zero |
| 2+ | Full output | Full output | Active (2nd derivative) |

The analysis toolkit handles this gracefully — early samples with zero values are included in statistics but don't affect derived quantities significantly in recordings longer than a few frames.

---

## Common Issues

### Gravity magnitude is wrong

**Possible causes:**
- `Config.GravityMagnitude` doesn't match the UE5 world gravity setting
- Sensor was in constant acceleration for most of the recording
- Very short recording with insufficient averaging

**Diagnosis:** Check `gravity_magnitude` in summary. Should be ~9.81 m/s².

### Gyroscope reads non-zero when stationary

**Possible causes:**
- Constant bias in noise configuration (`FIMUNoiseConfig::ConstantBias`)
- Sensor mounted on a slowly rotating platform
- Numerical precision at very low angular velocities

**Diagnosis:** Check `gyro_*_mean` values. Bias is visible as consistent non-zero mean.

### Dead reckoning displacement is very large for a stationary sensor

**Expected behavior.** Accelerometer noise integrates to produce drift. For a stationary sensor:
- 1 second: ~0.01 m drift typical
- 10 seconds: ~0.1–1.0 m drift typical
- 100 seconds: ~10–100 m drift typical

This is not a bug — it's a fundamental property of inertial navigation without external corrections.

### FFT shows unexpected peaks

**Possible causes:**
- Periodic motion in the simulation (rotating platform, oscillating object)
- Simulation frame rate appears as a frequency component
- Aliasing if sample rate is too low for the motion frequency

**Diagnosis:** Check if the peak frequency corresponds to a known periodic element in the scene. If the peak is at half the sample rate (Nyquist), aliasing is likely.

---

## References

- **IEEE Std 952-1997** — Standard specification for inertial sensors
- **Allan Variance** — Standard method for characterizing inertial sensor noise (future addition)
- **Titterton & Weston, "Strapdown Inertial Navigation Technology"** — Dead reckoning fundamentals
- **Woodman (2007), "An introduction to inertial navigation"** — Accessible overview of IMU error sources
