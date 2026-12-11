# LiDAR Analysis — Technical Reference

Detailed descriptions of all outputs, processing stages, and analysis logic in the LiDAR analysis toolkit.

---

## Input Decoding

### Raw CSV

**Source:** CSV files in `raw/`, one per frame. Header row with typed columns.

| Column | Type | Description |
|--------|------|-------------|
| x, y, z | float | Point position in sensor-local space (meters) |
| nx, ny, nz | float | Surface normal vector |
| intensity | float | Lambertian reflectance [0–1] |
| incidence_angle | float | Angle between beam and surface normal |
| class_id | int | Semantic class from stencil buffer |
| instance_id | int | Per-actor ID |
| channel_id | int | Vertical ring index (0 = bottom ring) |
| r, g, b, a | int | Color (0–255, from scene capture if available) |

### SemanticKITTI Labels

**Source:** `.label` files in `raw_labeled/`, one per frame. Each file is `N × uint32` where the lower 16 bits are the semantic class and the upper 16 bits are the instance ID.

### Metadata

**Source:** JSON files in `metadata/`, one per frame. Contains sensor pose (location, rotation), LiDAR rotation angles, sweep ID, and timing.

---

## Processing Pipeline (`process`)

Processing transforms raw CSV data into `.npz` files in `processed/`. Three optional steps can be combined:

### Colorize (`--colorize`)

Projects each point onto the SceneCaptureCubeSensor cubemap faces to sample RGB color. Points are in sensor-local coordinates, so colorization runs before world-space transform; the cube and the LiDAR are assumed co-located and co-oriented.

**Which face, and where on it:** each face's `rotation_offset` in the cube's `sensor_config.json` (UE `FRotationMatrix`: the face looks along the rotated X, the image's right is the rotated Y, its up the rotated Z). A point takes the face whose forward is closest to its direction, and the pixel at `(d·right, −d·up) / d·forward` on it (`common/cube_faces.py`). The face NAME is never read as a direction: RS wrote the X and Y faces swapped from RS `264a0685` (2026-02-16) until RS `bca30147` (RS ADR-0046), so in those captures `PosX` looks along sensor −X and `PosY` along −Y.

**Requirements:** A sibling `SceneCaptureCubeSensor/` directory (or one named by `--cubemap-dir`) with face images (`rgb_PosX/`, etc.; the prefix is read from the `*_PosX` folder) and a `sensor_config.json` that gives every face's `rotation_offset` (pitch, yaw and roll). Requires Pillow for image loading.

**When something is missing:**
- No cube folder found: a warning, and the points go uncoloured.
- A cube folder found, but no readable `sensor_config.json` (RS writes it only with `bExportConfigMetadata` on): a warning, and the points go uncoloured. The same cube NAMED by `--cubemap-dir` is a usage error (`ERROR: cannot colorize: ...`, exit 1).
- A `sensor_config.json` that is there but does not give every face's `rotation_offset`: a usage error either way, before any frame is read.
- A frame with no face images: that frame's points are left uncoloured (they keep the CSV's `r, g, b`). In a frame that is coloured, a point whose face has no image, or that is at the sensor origin or has a non-finite coordinate, gets no colour: white (255).

**Output:** `r, g, b, a` columns are updated with cubemap-sampled colors.

### World Transform (`--world`)

Applies the sensor's world pose from metadata to transform points and normals into Unreal world space. Uses a 4×4 affine matrix constructed from the per-frame sensor location and rotation.

**Output:** `x, y, z` and `nx, ny, nz` columns are transformed to world coordinates.

### Sweep Merge (`--per-sweep`)

Groups consecutive frames by sweep ID (from metadata) and concatenates their points into single `.npz` files. A sweep represents one full rotation of the LiDAR scanner.

**Output:** Merged files named by sweep ID rather than frame number.

### Processing Manifest

A `processing.json` file is written to `processed/` recording which steps were applied. Downstream commands use this to report what processing has been done.

---

## Analysis Outputs (`analyze`)

### 9-Panel Frame Report

Each frame (or sweep) generates a diagnostic plot with a 3×3 grid:

| Panel | Position | Content | Technical |
|-------|----------|---------|-----------|
| BEV Intensity | Row 0, Col 0 | Bird's-eye scatter colored by reflectance | `scatter(x, y, c=intensity, cmap='viridis')` |
| BEV Height | Row 0, Col 1 | Bird's-eye scatter colored by Z | `scatter(x, y, c=z, cmap='coolwarm')` |
| Side View | Row 0, Col 2 | X-Z projection colored by intensity | Forward/up view of the point cloud |
| Range Histogram | Row 1, Col 0 | Distance distribution | `norm(xyz)` with 100 bins, mean marked |
| Intensity Histogram | Row 1, Col 1 | Reflectance distribution | 100 bins, reveals material properties |
| Scan Pattern | Row 1, Col 2 | Azimuth vs elevation | `arctan2` projections, shows scan coverage |
| Class Distribution | Row 2, Col 0 | Bar chart of points per class | From SemanticKITTI labels if available |
| BEV Class | Row 2, Col 1 | Bird's-eye colored by semantic class | `tab20` colormap on class IDs |
| Frame Info | Row 2, Col 2 | Text summary | Point count, range, intensity, XYZ bounds |

**Value:** Single-image diagnostic that captures geometry, material response, scan quality, and semantic content. Useful for quickly validating that the LiDAR sensor is configured correctly and producing expected data.

---

### Summary Plot (`_summary.png`)

3-panel time-series overview:

| Panel | Content | Technical |
|-------|---------|-----------|
| Points per Frame | Point count over time | Drops indicate scan occlusion or config issues |
| Rotation Angles | Start/end rotation angles per frame | From metadata `lidar.rotation_angle_start_deg/end_deg` |
| Angular Coverage | Angular span per frame | `end - start`, mean marked |

**Value:** Validates LiDAR rotation consistency. Stable point counts and angular spans confirm the sensor is scanning correctly. Gaps or irregularities may indicate frame drops or timing issues.

---

### BEV Animation (`bev_animation.gif`)

**What it shows:** Animated bird's-eye view cycling through frames.

**Technical:** Up to 60 frames sampled uniformly. Each frame rendered as a BEV intensity scatter. Saved as GIF at 10 fps using `PillowWriter`. Global axis limits computed from all frames for consistent framing.

**Value:** Quickly communicates temporal dynamics — rotating scans, moving objects, changing scenes — without needing to inspect individual frames.

---

## Verification (`--verify`)

### Binary vs CSV Cross-Check

Compares `.bin` and `.csv` outputs for the same frame, reporting per-field maximum absolute differences. Tolerance: `1e-4`. Catches format conversion bugs or precision issues.

### Label Count Validation

Confirms that the number of SemanticKITTI labels matches the number of points. Mismatches indicate label file corruption or frame sync issues.

---

## Export Formats

### PLY (`--format ply`)

Stanford Polygon Format. Default binary little-endian. Supports all field combinations. Widely supported by MeshLab, CloudCompare, Open3D, and PCL.

### PCD (`--format pcd`)

Point Cloud Data format (PCL native). Binary or ASCII. Supports all field combinations. Direct import into PCL and Open3D pipelines.

### LAS (`--format las`)

ASPRS LAS format for geospatial point clouds. Requires `laspy`. Stores XYZ with classification and intensity. Standard format for aerial/terrestrial scanning workflows.

### Field Selection

| Field | PLY Properties | Notes |
|-------|---------------|-------|
| `xyz` | x, y, z | Position — always recommended |
| `normals` | nx, ny, nz | Surface normals |
| `intensity` | intensity | Lambertian reflectance [0–1] |
| `incidence` | incidence_angle | Beam-surface angle |
| `rgba` | red, green, blue, alpha | Full color with alpha |
| `rgb` | red, green, blue | Color without alpha |
| `class` | class_id | Semantic class label |
| `instance` | instance_id | Per-object ID |
| `channel` | channel_id | Vertical ring index |
| `all` | Everything | All available fields |

Accumulate mode (`--accumulate`) merges all frames/sweeps into a single file.

---

## Interactive Viewer (`view`)

### Controls

| Key | Action |
|-----|--------|
| `SPACE` | Play / pause animation |
| `← →` | Step frame |
| `A` | Toggle accumulate (show all frames simultaneously) |
| `W` | Toggle world-space transform |
| `C` | Cycle color: intensity → height → class → range → rgb |
| `T` | Toggle trajectory overlay |
| `R` | Reset camera |
| `P` | Screenshot to `screenshots/` |
| `+ -` | Point size |

### Render Mode

`--render` generates offline screenshots for each frame. `--video` creates an MP4 from those screenshots. Both use the Open3D offscreen renderer.

---

## Architecture

```
lidar/
├── __init__.py
├── __main__.py          CLI entry point
├── cli.py               Subcommand CLI (run, process, analyze, export, view)
├── run.py               Pipeline orchestrator (config + inline flags)
├── core/
│   ├── data.py          CSV/NPZ/label loading, discovery, source resolution
│   ├── transforms.py    World-space affine transform
│   └── colorize.py      Cubemap face projection for RGB
├── process.py           Colorize + world-transform + sweep-merge → .npz
├── analyze.py           9-panel reports, summary plot, BEV animation, verify
├── export.py            PLY/PCD/LAS writers with field selection
├── viewer.py            Open3D interactive viewer + offline render
└── parallel.py          ProcessPoolExecutor with auto worker count
```

### Data Source Resolution

All commands except `process` follow this priority:

1. If `--raw` flag: read raw CSV directly
2. If `processed/` directory exists in output: read `.npz` files, report applied processing steps
3. Otherwise: fall back to raw CSV

This allows iterative workflows — process once, then analyze and export without reprocessing.

---

## References

- PLY format: Stanford Computer Graphics Laboratory
- PCD format: Point Cloud Library (PCL) documentation
- LAS format: ASPRS LAS Specification
- SemanticKITTI: Behley et al., "SemanticKITTI: A Dataset for Semantic Scene Understanding of LiDAR Sequences"
- RealisticSensors LiDARSensor: mechanical rotating scanner with configurable channels, range, rotation speed, and semantic labeling
