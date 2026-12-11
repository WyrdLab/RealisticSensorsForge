# Splat export

Export a capture into **Gaussian-splat trainer inputs**. The pipeline already
publishes everything 3D Gaussian Splatting (3DGS) needs as ground truth — posed
RGB + a LiDAR cloud — so this lane skips Structure-from-Motion and feeds known
poses directly, seeding the point cloud from LiDAR (à la LiGSM).

Like `fusion`, it reads only published lane output + capture-input geometry
(doctrine §6.3), discovers lanes via `common.sensor_discovery`, and reuses the
unit-pinned `fusion.geometry` chain. The new UE→COLMAP/Nerfstudio pose
composition lives in `geometry.py`.

## Command

```bash
uv run rsforge splat-export <session_dir> \
    [--max-points N] [--no-copy-images]
```

- Walks every planar-RGB lane (each frame = one posed view) and every LiDAR lane
  (accumulated into the seed cloud, each frame placed by its own pose — G3).
- `-o/--out` is optional; defaults to
  `<session_dir>/analysis_output/fusion/splat_export/`.
- `--max-points N` caps the seed cloud by deterministic decimation (reproducible).
- `--no-copy-images` references the RGB frames in place instead of copying them
  into `<out>/images/`.

## Output

Emits **two** interchange formats from one capture:

```
<out>/
  ├── sparse/0/cameras.txt     # COLMAP PINHOLE intrinsics
  ├── sparse/0/images.txt      # COLMAP world→camera poses (quaternion + translation)
  ├── sparse/0/points3D.txt    # LiDAR-seeded cloud (RH metres, neutral-grey init)
  ├── images/<actor>_<sensor>_NNNNNN.png   # the posed RGB frames
  ├── transforms.json          # Nerfstudio camera-to-world (OpenGL convention)
  └── splat_export.json        # provenance/summary record
```

- **COLMAP** (`sparse/0/` + `images/`) feeds inria 3DGS, gsplat, and a
  RealityScan/PostShot path (RealityScan v2.1.1 is a COLMAP front-end, not a splat
  generator — it consumes this).
- **Nerfstudio** `transforms.json` feeds the gsplat/Nerfstudio path directly.

## Coordinate composition (`geometry.py`)

World frame is right-handed metres via `Φ(p) = (x, -y, z)/100` (UE LH cm → RH m),
applied to both camera centres and the LiDAR cloud. The COLMAP world→camera pose
is `R = S·R_ue·D`, `C = Φ(O)`, `t = -R·C` (S = the UE-camera→optical swap,
det −1; D = diag(1,−1,1), det −1; so `det(R) = +1`, a valid quaternion). This is
**verified to machine precision against `fusion.geometry.project_world_to_rgb`**
in `tests/test_splat_geometry.py` — projecting any world point through `(R, t)` +
pinhole reproduces the validated fusion pixel.

## Validation status

The pose math is unit-proven; the remaining empirical check is a held-out
**render** from a trained model. That needs a multi-view static-scene capture —
the ready `render_api/configs/render_config_SplatOrbit.json` in RS records one.

## See also

- `../fusion/` — shares `geometry.py`.
