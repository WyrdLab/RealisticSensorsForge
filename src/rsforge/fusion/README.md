# Fusion

Cross-lane fusion: combine **published output from two sensor lanes** into one
geometric product, using only lane output + capture-input geometry (per-frame
`metadata` poses, `sensor_config` intrinsics) — never lane internals (Lane
Doctrine §6.3). This module discharges the doctrine's §6.4 proof obligation: that
the lane structure actually supports fusion.

All coordinate math lives in `geometry.py` (the shared, unit-pinned chain reused
by the splat lane too). Lane discovery is structure-based via
`common.sensor_discovery` (`discovery.py` is a thin filter over it).

## Commands

### `fuse-lidar-rgb` — project LiDAR points into an RGB frame (§6.4 proof)

```bash
uv run rsforge fuse-lidar-rgb <session_dir> \
    [--rgb-frame N] [--lidar-frame N] [--tolerance-ns NS] \
    [--color-by depth|label] [--full-sweep] [--no-image]
```

Walks the session, timestamp-joins the LiDAR + planar-RGB lanes (nearest within
tolerance; fails loud past it), and projects LiDAR points into one RGB frame.
`--full-sweep` accumulates every frame sharing the matched frame's `sweep_id`,
each placed in world by its **own** pose (G3), filling more of the FOV than a
single half-sweep. Writes `projection.json` (join record + counts) and an overlay
PNG (unless `--no-image`).

### `fuse-cam-cam` — reproject one camera's depth into another camera

```bash
uv run rsforge fuse-cam-cam <session_dir> \
    [--source-actor NAME] [--target-actor NAME] \
    [--rgb-frame N] [--tolerance-ns NS] [--color-by rgb|depth] [--no-image]
```

For a capture with ≥2 separated actors, back-projects the source actor's depth to
a world point cloud (each frame by its own pose, G3) and projects it into the
target actor's camera — demonstrating real parallax fusion on existing data.
Writes a join record + overlay PNG.

### `fuse-annotate` — annotation rows (schema 1)

Every per-frame record and `_index.json` carry `schema_version: 1`.

`_index.json` also publishes the capture's own `semantic_config.class_list` (id,
name, colour) beside the `filters` block, so an export directory is
self-describing — a consumer decodes a `class_id` without our source, the same
reason each per-frame record embeds its camera model. It is copied from the
capture every run, never from a constant: the palette is per-capture and has
been renumbered between two captures taken four hours apart.

Filter names are validated against that palette and against `instance_map.json`'s
actor list **before any frame work**, so `--classes Karr` fails loud instead of
writing an empty dataset at exit 0. A palette class with no instances present
(`Truck`) is a legitimate empty query, not an error; `--exclude-*` is validated
too, since a typo'd exclusion silently fails to exclude.

A class token is read by SHAPE: `10` is a class **id**, `1-7` an inclusive **id
range**, anything else a **name** — a glob if it holds `*` `?` `[`. Ranges are
id-only, globs are name-only, and `--actors`/`--components` have no id form at all,
so every token there is a name; `--instances` is the mirror image and takes ids and
ranges only. Commas split (`--classes 1-7,10 Tree*`). A literal that does not
exist is an error; a pattern or range may skip gaps but must match at least one
entry, and every expansion is printed. `--dry-run` shows what a filter set selects
(REGISTERED counts — it decodes no raster) and writes nothing. Full rules in
`TECHNICAL.md`.

**Target selection — the default is one camera.** With no target flag,
`fuse-annotate` annotates the planar RGB camera *only*, if exactly one exists; the
other cameras are not touched. That is a deliberate convention (the human-viewable
reference modality), but it reads as breakage when a capture has several cameras
and only one gets output — so the run now prints which candidates it skipped. Use
`--all-targets` for every camera, `--target-sensor <NAME>` for specific ones, or
`--list-targets` to see what a capture offers without writing anything, or
`--list-classes` to see what the class filters accept. Full tables in
`TECHNICAL.md`.

**Four allow-list axes, and they are different axes.** Class lives on the
*component*; an actor owns components that may span several classes (on `series0`,
618 of 808 actors do). So `--classes` cannot isolate one object — `--actors NAME`
keeps the whole object, `--components NAME` keeps a KIND of part scene-wide
(`Blocks`, `SM_Fork`), and `--instances ID` is the only one that addresses exactly
one object, because `instance_id` is the only unique per-object identity in the
export. All four AND together: `--actors Vehicle_run1 --classes ForkLift` is one
part of one object, and so is `--instances 1427`. Excludes are evaluated first and
beat inclusions.

**Overlay folders name their rendering.** `--draw` picks `2d` (the default), `3d`
or `2d3d`, and each writes its own `<overlay_stream>_<mode>/` folder — there is no
bare mirrored folder. `2d3d` is the only view that shows whether the 2D box and the
projected 3D box agree. The drawn label defaults to `actor_name/class_name` and
`--label` replaces it with any list of published row fields, applied literally.

**Several sensor sets — `--source-sensor <Sensor | Actor/Sensor>`.** A capture
with two or more sensor sets has a segmentation sensor per set, and the run
refuses it, listing them, until this flag names one. It names the segmentation
sensor whose boxes are drawn, resolved as `--target-sensor` names are (exactly
one match, never a guess; any other kind of sensor is refused). It also bounds
the targets by that sensor's actor: `--all-targets`, the default RGB camera and
`--list-targets` cover that actor only, and a `--target-sensor` on another actor
is refused. Keep the whole capture as the session, not one actor's folder —
`TrackedActors` sits beside the actors, and without it every `box_3d` and the
fields derived from it are lost — and make one call per set, each with its own
`-o`:

```bash
uv run rsforge fuse-annotate /path/to/SensorSystem --all-targets \
    --source-sensor BP_TestSensor/SemanticSegmentationSensor \
    -o /path/to/SensorSystem/analysis_output/fusion/annotate/BP_TestSensor
uv run rsforge fuse-annotate /path/to/SensorSystem --all-targets \
    --source-sensor BP_TestSensor_Offset/SemanticSegmentationSensor \
    -o /path/to/SensorSystem/analysis_output/fusion/annotate/BP_TestSensor_Offset
```

On a capture with one set the flag changes nothing: naming the only source
gives the same output, byte for byte. `_index.json`'s `source_sensor` holds the
chosen sensor's name, as before.

`--all-targets` (and `--list-targets`) include the **source segmentation
camera**. It was excluded through v1 on the grounds that "boxes on its own
colorized image are what the seg lane already draws" — true of images, but never
reasoned about for label files, which are the point of the ML export.

**Checking an output tree — `--check <out_dir>`.** `_index.json` is the last
file a run writes, so its presence is the completion marker and `--check` is how
to ask about it: it reads the tree (no capture, no `session_dir`), writes
nothing, and exits 0 only when the tree accounts for itself. It reports a missing
index, any `ok` target whose `annotations/<stream>/` holds fewer records than the
index says it processed, an index that will not parse (that write is not atomic),
and an index that admits it covers only a slice (`partial: covers a–b`).
Named drops and failed targets are printed as information and do **not** fail the
check: that run already exited non-zero, the index names what went wrong, and the
tree it left is an accurate record of it. This exists because a run that dies
mid-flight leaves a tree that looks populated and is detectable only by the
*absence* of a summary nobody was looking for.

**Running part of a capture — `--start-frame N` / `--limit N`.** Both are in
**target frame numbers** (the numbers the output files are keyed by), as every
lane's `--start-frame` is; `--limit` takes the first N of what `--start-frame`
left. This is a **slice, not a resume**. The per-frame files are frame-keyed, so
two slices' records sit in one tree without colliding — but `_summary.json`,
`_index.json` and every `_frame_manifest.json` describe **only their own slice**,
so two slices never merge into a tree that describes the union. The index records
`partial: true` and `frame_range: [first, last]`, and `--check` reports
`partial: covers a–b` and will not call such a tree complete. A real resume
(enumerate everything, skip what already exists, closing files whole-run) is
parked as idea I071. A slice that leaves a *named* target with no frames is
an error, not an empty tree — same failure shape as any other empty frame set —
and one that empties every *discovered* target still marks the run `partial`
(`--check`: `partial: covers nothing`), so an empty tree can never report itself
complete. Both flags count from 1; below that is a usage error.

Two field notes that are semantics, not bugs:

- **`occluded` is always `null` in schema 1** and is not computed. Two
  independent reasons, each measured on a **different** capture — check the
  named one before concluding this is stale:
  1. A zero-pixel object cannot be told apart from a never-rendered one.
     Measured on the **series0 captures (2026-08-05)**, anchored in
     `docs/contracts/capture-input.md` ("Presence in the map does not imply
     visibility"): 1389 of 1427 instances never appear in any raster, and
     `BP_Fork_Lift_C_0`'s `PalletMesh` sits on a *visible* actor yet renders in
     0 of 447 frames. The 2026-08-19 SimpleScene capture is 8 actors / 8
     instances / 422 frames with no forklift — it does not carry this evidence,
     and finding only 8 instances there is **not** a refutation.
  2. Partial occlusion needs an unoccluded silhouette reference that **no**
     capture carries. `bbox_fill` is not a substitute: measured on the **owner
     capture (2026-08-19)**, a completely unoccluded `CubeA4` fills only 0.592
     of its own box.

  The principled route, if ever wanted, is a depth z-test against the aligned
  depth sensor — new data, not a rearrangement of these fields.
- **`in_frame_fraction` == `1 - truncated` on both row paths, and that identity
  is the only supported way to get it.** On a *raster* row `bbox_2d` is modal
  (visible pixels) while `bbox_2d_unclipped` is amodal (projected 3D box), so
  their area ratio is a different number. `image_fraction` answers the other
  question — how much of the *image* the object covers — and is `null` on every
  metadata-path row. `distance_cm` is **Euclidean range** to the 3D box centre,
  not the depth lane's planar optical-z; the two differ off-axis by design.

## Geometry (`geometry.py`)

The pure coordinate chain `pixel = K · inv(E_rgb) · T_lidar→world · p_lidar`
(KITTI RH/m → UE LH/cm → world → camera → optical → pinhole), plus the inverse
helpers used by `fuse-cam-cam` and the splat lane. Unit-guarded by
`tests/test_fusion_geometry.py` with deliberately separated poses (the G3 guard —
the characterization tests can't isolate a shared-pose bug).

## Output

`-o/--out` is **optional**. Omitted, a fusion tool writes to

```
<session_dir>/analysis_output/fusion/<tool>/
```

— the same root `run-all` uses for the sensor lanes, so one capture has one
analysis tree, namespaced under `fusion/` because ADR 0003 already separates
lanes from fusion in the dependency graph and the filesystem should not
contradict it (it also keeps a future lane named `annotate` from colliding with
the fusion product of the same name). `<tool>` is the command name without its
`fuse-` prefix, dashes as underscores: `annotate`, `cam_cam`, `lidar_rgb`,
`splat_export`, `splat_seed`, `splat_channels`. An explicit `-o` is always
honoured verbatim. This is the convention `run-all`'s deferred fusion phase
(ADR 0003 d.8) will adopt — decided once, in `common/output_paths.py`.

**One deliberate exception:** `splat-verify` is rooted at a splat *export*
directory rather than a capture session and already defaults to
`<export_dir>/verify/`, which is the better default for it.

```
<out>/
  ├── projection.json                    # join record: frames, timestamps, counts,
  │                                        intrinsics, tolerance, sweep azimuth
  └── lidar_rgb_projection/NNNNNN.png     # overlay (fuse-lidar-rgb)
```

## See also

- `../splat/` — the splat-export lane, which reuses `geometry.py`.
