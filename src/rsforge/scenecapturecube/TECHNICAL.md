# SceneCaptureCube Analysis — Technical Reference

Detailed descriptions of all outputs, projections, and processing logic in the cubemap analysis toolkit.

---

## Input Decoding

**Source:** RGB PNG files in 6 face directories (`rgb_PosX/` through `rgb_NegZ/`), one image per face per frame.

**Decoding:** Each face is read via `cv2.imread` as BGR uint8. All 6 faces must be square and the same resolution. The analysis only processes frames where all 6 faces are present — if any face is missing for a given frame number, that frame is skipped entirely.

**Frame discovery:** Frame numbers are extracted from filenames in each face directory. The working set is the intersection of frame numbers across all 6 faces, ensuring every processed frame has a complete cubemap.

---

## Per-Frame Statistics

### Per-Face Metrics

| Metric | Computation | Description |
|--------|-------------|-------------|
| `face_brightness` | Mean of luminance (0.299R + 0.587G + 0.114B) | Overall face exposure level |
| `face_sharpness` | Variance of Laplacian on grayscale | Edge detail / focus quality |

### Seam Analysis

The toolkit evaluates 12 edge adjacency pairs covering all seams where cubemap faces meet. For each pair, a 2-pixel border strip is extracted from both edges, and the mean absolute pixel difference is computed.

**Adjacency pairs checked:**

| Face A Edge | Face B Edge |
|-------------|-------------|
| PosX right | PosY left |
| PosX left | NegY right |
| PosX top | PosZ bottom |
| PosX bottom | NegZ top |
| NegX left | PosY right |
| NegX right | NegY left |
| NegX top | PosZ top |
| NegX bottom | NegZ bottom |
| PosY top | PosZ right |
| PosY bottom | NegZ right |
| NegY top | PosZ left |
| NegY bottom | NegZ left |

The pairs are named by face, so they assume the face table RS writes since RS ADR-0046 (each face looks along its name). On a capture from RS `264a0685` to `bca30147` (`PosX` looking back, `PosY` left; see README "Face Coordinate System") the four PosX/NegX ↔ PosY/NegY pairs still meet, and the eight involving PosZ or NegZ pair edges that do not.

**Interpretation:** Low seam differences (< 5) indicate clean stitching. High values suggest exposure differences between faces, temporal aliasing (faces captured at slightly different simulation times), or lighting discontinuities. The "worst seam" metric in console output identifies the most problematic edge pair.

---

## Per-Frame Outputs

### `frames/equirectangular/NNNNNN.png`

**What it shows:** 360° equirectangular panorama synthesized from the 6 cubemap faces.

**Technical:** For each pixel in the output image (2:1 aspect ratio), the toolkit computes the corresponding 3D direction in UE5 coordinates, determines which cubemap face that direction falls on, and samples the face using bilinear interpolation. Remap tables are precomputed once per face size, output width and face rotations, and cached for subsequent frames. The panorama's left edge looks along sensor +X and azimuth grows toward +Y.

**Projection math:** Output pixel `(u, v)` maps to spherical coordinates `θ = u × 2π` (azimuth), `φ = v × π` (polar). The 3D direction `(dx, dy, dz)` is computed as:

```
dx = sin(φ) × cos(θ)    # X = forward
dy = sin(φ) × sin(θ)    # Y = right  
dz = cos(φ)             # Z = up
```

The face is the one whose stored forward is closest to the direction, and the UV on it is `(d·right, −d·up) / d·forward`, from that face's `rotation_offset` in `sensor_config.json` (`common/cube_faces.py`), never from its name: before RS ADR-0046 `PosX` looked along −X.

**Value:** Equirectangular images are the standard format for VR content, environment maps, and 360° video. They can be imported directly into VR viewers, used as HDRI lighting sources, or processed by panoramic stitching pipelines.

**Default width:** 4× face resolution (e.g., 512px faces → 2048×1024 equirect). Override with `--equirect-width`.

---

### `frames/cross/NNNNNN.png`

**What it shows:** Horizontal cross layout — the standard unfolded cubemap format.

**Technical:** 6 faces arranged on a 4×3 grid of face-sized tiles:

```
     [    ][  Up  ][    ][    ]
     [Left][ Fwd  ][Right][Back]
     [    ][ Down ][    ][    ]
```

Empty cells are black. The image dimensions are `(4×face_size) × (3×face_size)`. Tiles are placed by face NAME (the frozen table in `api.py`), so the labels above hold for captures since RS ADR-0046. On one from RS `264a0685` to `bca30147` the `Fwd` tile holds the backward view and `Left`/`Right`/`Back` are swapped likewise; the middle row still joins edge to edge, but the Up and Down tiles do not join the `Fwd` tile.

**Value:** The cross layout is a widely recognized cubemap format used in game engines, texture tools, and image editors. Useful for visual inspection of all 6 faces in their spatial relationship, identifying seam discontinuities, and verifying face orientations.

---

### `frames/strip/NNNNNN.png`

**What it shows:** All 6 faces side-by-side in a horizontal strip (PosX, NegX, PosY, NegY, PosZ, NegZ).

**Technical:** Simple `np.hstack` of all 6 face images. Dimensions: `(6×face_size) × face_size`.

**Value:** Compact representation useful as a texture atlas for engine import, quick visual comparison of face exposure levels, and space-efficient archival format.

---

## Sequence Plots

### `sequence/face_brightness.png`

**What it shows:** 6 colored lines tracking mean luminance per face over time.

**Technical:** Each face's `mean_brightness` plotted against frame number. Colors are assigned per face for consistent identification.

**Value:** Reveals per-face exposure differences. In a static scene with uniform lighting, all 6 lines should track closely. Divergence indicates directional lighting (e.g., sun hitting the forward face but not the back). The up face (+Z) often reads brighter in outdoor scenes due to sky exposure, while the down face (-Z) reads darker (ground).

---

### `sequence/face_sharpness.png`

**What it shows:** 6 colored lines tracking Laplacian variance per face over time.

**Technical:** Each face's `face_sharpness` plotted against frame number.

**Value:** Identifies faces with consistently lower detail — the up/down faces often show less texture (sky, ground). Sudden drops in a single face may indicate LOD transitions visible from that direction. Uniform drops across all faces suggest global rendering quality changes.

---

### `sequence/seam_quality.png`

**What it shows:** Mean seam difference across all 12 edge pairs over time.

**Technical:** For each frame, the 12 seam pair differences are averaged into a single value. Lower is better.

**Value:** Stable low values confirm consistent rendering across faces. Spikes indicate frames where face captures were temporally inconsistent or where dynamic lighting caused per-face exposure differences. This is particularly relevant for VR applications where seam artifacts are noticeable.

---

## Summary Outputs

### `_summary.png`

2-panel composite: per-face brightness over time (left), mean seam quality over time (right).

### `_summary.json`

Machine-readable statistics:

| Field | Description |
|-------|-------------|
| `face_size` | Resolution of each cubemap face |
| `equirect_width` | Width of generated equirectangular images |
| `mean_face_brightness` | Average brightness per face across all frames |
| `seam_quality.mean/max` | Seam difference statistics |
| `frames_analyzed` | Number of complete cubemap frames processed |

### `frame_statistics.csv`

Per-frame CSV with columns for each face's brightness and sharpness, plus mean seam difference: `frame, brightness_PosX, ..., brightness_NegZ, sharpness_PosX, ..., sharpness_NegZ, mean_seam_diff`.

---

## Architecture

```
scenecapturecube/
├── __init__.py
├── __main__.py          CLI entry point
├── cli.py               Argument parsing, mode routing
├── console.py           Console print helpers
├── core.py              Face loading, stats, equirect projection, cross/strip layouts, workers
├── pipeline.py          Two-pass orchestrator (stats -> render)
└── renderers.py         Matplotlib sequence plots and summary composite
```

### Data Flow

```
CLI args
  │
  ├─ Console mode ──► load all faces per frame sequentially ──► print stats table
  │
  └─ Pipeline mode
       ├─ 1. Discover face directories, intersect frame numbers
       ├─ 2. One probe read ──► face_size ──► equirect width (skipped when
       │       --equirect-width is given)
       ├─ 3. One pass: stats_render_worker (parallel) ──► FrameStats +
       │       equirect/cross/strip PNGs, ONE cubemap load per frame (ADR 0004)
       ├─ 4. Write manifests, CSV, sequence plots
       └─ 5. Write _summary.json + _summary.png
```

### Performance Notes

**Remap table caching:** The equirectangular projection requires computing a face index and UV coordinate for every output pixel. These tables depend only on face size, output width and the faces' rotations, so they are computed once and cached at module level. For 512px faces at 2048px equirect width, the tables are ~24 MB — negligible compared to the image I/O.

**Bilinear interpolation:** The toolkit implements manual bilinear sampling rather than calling `cv2.remap` per-face because the face selection step (determining which of 6 faces to sample) is not expressible as a single remap operation. The manual approach processes all pixels for each face in one vectorized operation, which is efficient for typical cubemap sizes.

**Worker serialization:** Face directory paths are passed to workers as JSON strings to avoid pickling Path objects across process boundaries.

---

## References

- Cubemap projection: OpenGL cubemap specification, Khronos Group
- Equirectangular conversion: py360convert (GitHub), sphere-to-cube projection math
- RealisticSensors SceneCaptureCubeSensor: 6× USceneCaptureComponent2D with 90° FOV, FRotator offsets per face
