# Capture-Input Contract (Realistic Sensors C++ output)

> Status: VERIFIED against owner-provided captures
> `…/Saved/RealisticSensors/MultiCamera` (2 actors × {RGB, depth, segmentation})
> and `…/Saved/RealisticSensors/SimpleScene` (1 actor × 9 sensors), 2026-06-12,
> plugin source at commit 74ddbc3. Where the captures and the C++ header
> comments disagreed, the captures won; corrections are marked **[capture]**.

> A recording folder as described here can be packed into one MCAP file and given back byte for byte
> (`rsforge pack`, `rsforge unpack`): `packed-recording.md`. This page describes the folder.

> **Amended 2026-09-25 — capture time (RS ADR-0034).** The per-frame time
> fields changed at the source, by a coordinated RS change (the thermal host project's plan
> `docs/plans/2026-09-25-capture-time-fields.md`, approved by the owner):
> `timestamp_ns` / `world_time` / `delta_time` are gone from every per-frame
> record, replaced by `capture_start_ns` / `capture_end_ns` (§4 "Timing").
> Captures written before it are still READ (§4 "Old captures"); nothing in
> rsforge writes the old names.

This is the **fixed input contract** for `rsforge` (kickoff decision
D1). Claims cite the producing C++ source and/or the verifying capture.
Remaining unknowns are marked **UNCONFIRMED** with what would settle them.

## 1. Session directory layout

```
<OutputPath>/<SessionName>/
├── workflow.log                      # render_api launch log [capture]
└── [<GroupName>/]                    # OPTIONAL extra level — see below [capture]
    ├── <ActorName>/
    │   └── <SensorName>/
    │       ├── sensor_config.json    # one-time config metadata [capture]
    │       ├── <method>/NNNNNN.<ext> # one subfolder per output method
    │       ├── metadata/NNNNNN.json  # per-frame metadata (if enabled)
    │       └── <loose files>         # e.g. imu_data.csv, instance_map.json
    └── TrackedActors/NNNNNN.json     # sibling of the actor folders
```

- **[capture] Tree depth varies.** MultiCamera: `<Session>/<Actor>/<Sensor>`,
  `TrackedActors/` at session root. SimpleScene: `<Session>/SensorSystem/<Actor>/<Sensor>`
  with `TrackedActors/` under `SensorSystem/`. Consumers must discover sensor
  folders **by structure** (a folder containing `metadata/` and/or method
  subfolders + `sensor_config.json`), never by fixed depth; `TrackedActors/`
  is a *sibling of the actor folders*, not necessarily at session root.
  Cause (owner-confirmed + source): the export path is always
  `<base>/<ActorName>/<SensorName>` (`SensorInterfaceUtils.cpp:148
  BuildSensorExportPath`, called from `SensorController.cpp:222` /
  `SensorWorldSubsystem.cpp:343`); the group level is part of the configured
  session/output base path. Convention: sensors recorded **as part of a
  session** sit under a group folder (e.g. `SensorSystem/`); **independently
  controlled** sensors sit at the capture root under their owning actor's
  name. Both shapes can coexist in one capture root, and these two are the
  only "standard folder approaches" the toolkit must handle (multiple
  sessions polluting one root is explicitly out of scope — owner decision).
- Path assembly: `SensorWorldSubsystem.cpp:252-262` via
  `FSensorInterfaceUtils::BuildSensorExportPath()`; method/frame file via
  `SensorExportUtils.h: BuildExportFilePath()` → `BasePath/MethodName/NNNNNN.Extension`.
- Frame numbers are **6-digit zero-padded**
  (`SensorExportUtils.h: SENSOR_FRAME_NUMBER_PADDING = 6`).
- **[capture] First frame number is sensor-dependent**, NOT uniformly 0:
  sync-pipeline sensors (LiDAR, IMU, cube, TrackedActors) start at `000000`;
  async camera sensors (RGB, depth, segmentation, thermal, flow, DVS frames)
  start at `000001`; DVS event files start at `000002` (events need a prior
  frame). Frame counts differ across sensors in the same session (observed
  418–420). Never assume a common start index, count, or contiguity.
- `OutputPath` resolution: relative → `ProjectSavedDir`; absolute → as-is
  (root `AGENTS.md`). Session folder = `SessionName`, or timestamp when empty
  (`USensorWorldSubsystem::StartRecording`).
- `ActorName` = the actor's `RS_Name` tag value if it has one, else its FULL
  internal name, unstripped (`BP_Drone_C_1`) — never the editor label, so it is
  the same in editor and cooked builds (`SensorExportUtils.h:
  GetActorExportName()`; RS ADR-0024 amendment 2026-09-25, from the thermal host project's
  export-contract fixes). The same string is TrackedActors' `name` and instance_map's
  `actor_name`. Captures before that used the editor label if set, else the
  FName with Blueprint (`_C_...`) and numeric suffixes stripped.
- `SensorName` = the FULL component name, nothing stripped
  (`SensorExportUtils.h: GetComponentExportName()`; RS since the thermal host project's
  export-contract fixes of 2026-09-25). Captures before that stripped a trailing `_<digits>` or bare
  trailing digits (`Cam_1`/`Cam_2` -> `Cam`, `P1` -> `P`), so two such sensors on
  one host shared — and overwrote — one folder. `attach_sensor` defaults the name
  to the sensor type and refuses a name in use on the host or one that is not a
  safe folder name.
- Both names pass `SanitizePathName`: path separators, Windows-forbidden
  characters and control characters → `_`, trailing dots → `_`, and a Windows
  device name (CON, PRN, AUX, NUL, COM1-9, LPT1-9) gets a leading `_`.

## 2. Recording configurations

| Config | Resulting tree shape | Verified by |
|---|---|---|
| Single actor, many sensors | one actor folder, N sensor folders | SimpleScene (9 sensors) |
| Multiple actors with sensors | one folder per actor; sensors nested per actor; single shared `TrackedActors/` | MultiCamera (`BP_TestSensor_XAxis`, `BP_TestSensor_YAxis`) |
| Multiple same-type sensors on one actor | distinct component names → distinct `<SensorName>` folders | RS automation test `RealisticSensors.Export.SensorFolderIsFullComponentName` (`Cam_1`/`Cam_2`/`P1`/`P2`) |
| Combinations | compose the above; possibly under an extra group level | partially (SimpleScene group level) |

**Collisions:** a sensor folder cannot collide on one host, and a host folder
collides only when two hosts carry the same `RS_Name` value or share an FName
across sublevels — an authoring error. RS then REFUSES the second sensor on the
folder (since the thermal host project's export-contract fixes, 2026-09-25): it is not
recorded in that session (an Error names both; `start_recording.refused_sensors`
/ `attach_sensor.refused` name it), so one folder is always one sensor's. An
`RS_Name` value that is not a safe folder name (spaces, separators, `: * ? " < > |`,
trailing dots, Windows device names) is refused as identity — the host folder is
then its FName.
Captures from before the thermal host project's export-contract fixes (2026-09-25) could collide sensors that differed
only by a numeric suffix, and hosts whose labels or stripped FNames coincided.

## 3. Per-sensor outputs

Subfolder names are configurable per output (`Outputs.Subfolder`); values
below are the defaults, all confirmed in the captures except where noted.
"Start" = first frame number observed.

| Sensor | Class (header) | Method subfolder(s) | Format / data layout | Start |
|---|---|---|---|---|
| RGB | `USceneCaptureSensor` (`CameraSensors/SceneCaptureSensor.h`) | `rgb` | PNG (also JPG/EXR/BMP; RGBA8 sRGB LDR or RGBA32F linear HDR) | 1 |
| Cube | `USceneCaptureCubeSensor` (`CameraSensors/SceneCaptureCubeSensor.h`) | `rgb_{PosX,NegX,PosY,NegY,PosZ,NegZ}` (6 folders) | PNG RGBA8 per face (`FaceResolution`, default 512) | 0 |
| Depth | `UDepthSensor` (`CameraSensors/DepthSensor.h`) | `rgb`, `raw`, `raw_colorized`; `raw_normalized_16` optional (absent in captures) | `raw`: EXR float32 depth; PNG colorized heatmap | 1 |
| Segmentation | `USemanticSegmentationSensor` (`CameraSensors/Segmentation/SemanticSegmentationSensor.h`) | `raw`, `raw_instance`, `raw_colorized` + root `instance_map.json` | PNG uint8 class ID; PNG RGB R=classID GB=instanceID (uint16 LE); palette PNG. **[capture 2026-08-05]** `instance_map.json` is **schema 2** — per-COMPONENT instances plus a separate `actors[]` block (§6b); schema 1 is rejected (hazard 13) | `raw` 1, `raw_instance` **2** (hazard 15) |
| Thermal | `UThermalSensor` (`CameraSensors/Segmentation/ThermalSensor.h`) | `raw`, `raw_colorized`; optional normalized/`debug_*` (absent in captures) | EXR float32 °C (**[capture]** no-hit pixels NaN); PNG false-color | 1 |
| Optical flow | `UOpticalFlowSensor` (`CameraSensors/OpticalFlowSensor.h`) | `raw`, `raw_colorized` **[capture]**; `.flo` export optional (absent in captures) | EXR 2-ch float32 (dx, dy px, signed); HSV-wheel PNG | 1 |
| DVS | `UDVSSensor` (`CameraSensors/DVS/DVSSensor.h`) | `raw` (events), `rgb` (source frames), `raw_colorized` (viz) | **[capture]** events CSV, header `x,y,t,p` (t = ns int, p ∈ {0,1}); `.dvs` binary mode {uint16 x, uint16 y, uint8 polarity, uint64 t_ns} also supported; **[capture 2026-07-31]** `EDVSOutputType::EventsEVT2` writes `<frame>.evt2` — bare Prophesee EVT 2.0 words, **no `.raw` container header** (t = µs in-stream, ×1000 to ns on read) — see hazards §9–§11 | rgb 1, events 2 |
| LiDAR | `ULiDARSensor` (`LiDARSensors/LiDARSensor.h`) | `raw`, `raw_labeled` | **[capture]** `raw` CSV, 15 cols `x,y,z,nx,ny,nz,intensity,incidence_angle,class_id,instance_id,channel_id,r,g,b,a` (meters); KITTI `.bin` (float32 ×4 {x,y,z,intensity}) also supported; `raw_labeled`: `.label` uint32 (low 16 semantic, high 16 instance) | 0 |
| IMU | `UIMUSensor` (`InertialSensors/IMUSensor.h`) | root `imu_data.csv` (buffered; flushed at shutdown / FlushInterval) + per-frame `metadata/` | CSV header `capture_start_ns,capture_end_ns,accel_x..z,gyro_x..z` (RS ADR-0034; each sample a window previous -> this capture; before it: `timestamp_ns,accel_x..`); accel m/s² body frame (gravity 9.80665 incl. by default), gyro rad/s | 0 |

## 4. Metadata JSON

**Two-tier scheme [capture]:**

**(a) `sensor_config.json`** — once per sensor at the sensor folder root,
written when `export_sensor_config` is true. Carries identity + config:
`sensor_name`, `sensor_type` (below), `control_mode`,
`export_*` flags, and sensor-specific config (cameras: `resolution`,
`projection`, `intrinsics`, `ortho`, `capture_source`, `is_hdr`, …). Produced
via `PopulateConfigMetadata()`.

`sensor_type` (RealisticSensorsTestbed 2.1d, decision D6). RS writes the BARE
enum name, the cube has its own value, and depth writes `DepthCamera`. Old
captures wrote the C++-prefixed name, gave the cube the planar camera's value,
and named depth `RGBDepthCamera`; they are still read
(`common/sensor_discovery.py`):

| Sensor | Old captures | New captures | kind |
|---|---|---|---|
| RGB (planar) | `"ESensorType::RGBCamera"` | `"RGBCamera"` | `scenecapture` |
| Cube | `"ESensorType::RGBCamera"` (same as RGB) | `"RGBCubeCamera"` | `scenecapturecube` |
| Depth | `"ESensorType::RGBDepthCamera"` | `"DepthCamera"` | `depth` |
| DVS | `"ESensorType::DVSCamera"` | `"DVSCamera"` | `dvs` |
| IMU | `"ESensorType::IMU"` | `"IMU"` | `imu` |
| LiDAR | `"ESensorType::LiDAR"` | `"LiDAR"` | `lidar` |
| Optical flow | `"ESensorType::OpticalFlowCamera"` | `"OpticalFlowCamera"` | `flow` |
| Segmentation | `"ESensorType::SemanticCamera"` | `"SemanticCamera"` | `segmentation` |
| Thermal | `"ESensorType::ThermalCamera"` | `"ThermalCamera"` | `thermal` |

Only the old `"ESensorType::RGBCamera"` is ambiguous: it is told apart by folder
layout (`rgb/` → planar, `rgb_<Face>/` → cube). A bare `"RGBCamera"` is always
the planar camera; no folder is consulted.

Camera projection (from the thermal host project's export-contract fixes, 2026-09-25). Every planar camera config (RGB,
depth, segmentation, thermal, DVS, optical flow) carries all three keys; the model
that does not apply is `null`:
- `projection`: `"perspective"` or `"orthographic"`.
- `intrinsics {fx, fy, cx, cy, fov_degrees, camera_matrix[9]}` for a perspective
  camera (pinhole from the horizontal FOV); `null` for an orthographic one.
- `ortho {ortho_width, ortho_height, cm_per_pixel, cx, cy}` for an orthographic
  camera, lengths in cm: `ortho_width` is the image's horizontal extent,
  `ortho_height` = `ortho_width · H / W` (square pixels), and pixel (u, v) sees
  the ray parallel to the view axis offset `(u − cx)·cm_per_pixel` to the camera's
  right and `(v − cy)·cm_per_pixel` down; `null` for a perspective camera.
Captures from before the field carry `intrinsics` only: read them as perspective.
An ORTHO camera from then (e.g. S12's top-down thermal) exported a pinhole from an
FOV its render never used, and nothing in the file says so. `camera_model()`
(`common/capture_reader.py`) is the one pinhole reader: it refuses any projection
but perspective, and warns once per capture when `projection` is missing.
The CUBE sensor is not a planar camera and carries none of the three keys: six
perspective faces share one 90° pinhole, `face_intrinsics {fx, fy, cx, cy, width,
height}`, with per-face rotations (`fusion/camera.py` reads it). One `projection`
would claim a single camera where there are six.

Every camera sensor also carries a **warm-up declaration** (RS ADR-0034 "Coverage", 2026-09-25): `warmup_frames`
(int ≥ 0 — the number of leading session frames that ARE written but may be unsettled or
missing a channel) and `warmup_channels` (`{channel: frames}`, each ≤ `warmup_frames`;
e.g. thermal in Material mode `warmup_frames: 1` (stencil mode 0); optical flow
`warmup_frames: 1`; segmentation `{"instance": 0|1}` — see `docs/sensors/segmentation.md` #9 for
when each applies. Captures from 2026-09-25 before RS ADR-0035 may also carry thermal
`{"material_type": 1}` and segmentation `{"instance": 2}`: a late companion copy was then read as
missing on a free-running session's first frame). Both are always written (0 / `{}`
when there is none); the value is fixed for the session. Every session frame from the
session's first frame through its last is on disk — a declared frame is suspect, not absent.
Both values are COUNTS from the session's first frame, not frame numbers: a session started
at frame number k declares frames k, k+1, …. A sensor's frame numbers need not start
at 0, for two reasons. A sensor that joins a running recording starts at the recording's frame
number of that moment (`L00_Labels_direct`, numbered from 0: `SegB` starts at 000056,
`ThermalAfterSeg` at 000087, `SegAfterThermal` at 000104). And OLD recordings may start
at another number altogether: the plugin had a `start_recording(start_frame_number=k)`
argument and no longer has it, so a new recording starts numbering at 0, while
recordings made with it still exist and are still read. One of those, an old folder
reused with continuous numbering (a restart into the same session folder), holds only
the LAST session's `sensor_config.json`, so only that session's declaration survives
there. Captures from before
2026-09-25 carry neither key but `async_warmup_frames` (readback latency — it never described
data quality; ignore it); read a missing `warmup_frames` as 0. `run-all` starts each camera
lane at the sensor's lowest frame number on disk plus `warmup_frames`
(`run_all_analysis.py:warmup_start_frame`).
Correction 2026-11-02: `docs/sensors/segmentation.md` is archived and is not in the public repository. Its #9 said
when each applies: with the dual-pass instance channel, `warmup_channels.instance` is 1 in the sensor's first session
(its first instance render is discarded, once per sensor lifetime) and 0 (the key absent) in every later session, in
every mode; without dual-pass instances it is always 0.

Every camera sensor also carries **`session_stats`** (RS ADR-0035, 2026-09-25): the session's
readback account. **Read it only when `final` is true** — it is written with `final: false` (zeros,
not the session's numbers) as the session opens and rewritten with `final: true` when it ends; a
non-final object means the numbers are unknown (a session that was killed before it stopped).
Fields: `queue_capacity`, `frames_captured`, `frames_exported`, `frames_complete`,
`frames_exported_at_session_end`, `frames_dropped_overflow`, `frames_dropped_incomplete`,
`frames_discarded_at_session_end`, `frames_unaccounted` (captured − exported − dropped − discarded: a
loss no rule saw), `max_frames_exported_in_one_tick`; `channels.<companion>` (`material_type`,
`instance`): `exported_without` split `missed` / `timed_out` / `copy_failed`; `queues.<name>`:
`dropped_ready`, `dropped_failed`, `dropped_in_flight`, `orphans_discarded`,
`discarded_at_session_end`, `max_depth`, `depth_at_session_end`. Every field is always written. A
frame RS lost to a readback overflow is lost WHOLE (absent from every channel), never half; a frame
exported without a companion channel is counted under that channel. Captures before ADR-0035 carry
no `session_stats` — treat that as unknown, not as "nothing lost".

**(b) `metadata/NNNNNN.json`** — per frame. Common fields (all sensors):

```json
{
  "frame": 1,                          // == filename number
  "capture_start_ns": 266666680,       // int64 ns, world time: begins the window (== end for an instant sensor)
  "capture_end_ns": 266666680,         // int64 ns: the frame's render instant — THE join key
  "extrinsics": {
    "position": [x, y, z],             // cm, Unreal coords
    "rotation_pyr": [pitch, yaw, roll],// degrees
    "forward_vector": [x, y, z],
    "transform_matrix_4x4": [16 floats, row-major]
  },
  "output_files": ["rgb/000001.png"]   // relative to the sensor folder
}
```

**[capture] Frame JSONs do NOT contain `sensor_name`/`sensor_type`** (despite
the `SensorMetadata.h` header example) — identity comes from the folder path
and `sensor_config.json`.

Sensor-specific per-frame fields (`PopulateFrameMetadata()`) nest
**inconsistently** across sensors **[capture]**: DVS under `"dvs_stats"`,
LiDAR under `"lidar"`, IMU flat at top level (`accelerometer`, `gyroscope`,
`warmup_complete`); depth adds `depth_stats`, flow adds `max_magnitude`.
Consumers must handle both nested and flat extensions.

**Timing (RS ADR-0034, 2026-09-25).** `extrinsics` is the **capture-time**
pose (`CaptureTransform`), not the pose at export time — async GPU readback
delays data 1–2 frames. Every per-frame record carries exactly two time
fields, written as exact integers (ns, **world time**, one shared base):

- `capture_end_ns` — **the frame's render instant: THE join key**, the same
  integer on every sensor and on TrackedActors for one frame;
- `capture_start_ns` — begins a window: `== capture_end_ns` for an instant
  sensor (thermal, RGB, cube, depth, flow, segmentation, LiDAR — every ray is
  cast at the render instant, the slice angles in `lidar` are descriptive
  only) and for TrackedActors. **DVS**: the PREVIOUS render (window previous
  render -> this render, its events inside it). **IMU**: the previous capture
  (the backward differences it reports span exactly that).

Join on `capture_end_ns`, never on `capture_start_ns`: a window's start is the
previous frame, so a start join puts DVS/IMU one frame early (plan
of the thermal host project, `docs/plans/2026-09-25-capture-time-fields.md` §1 3b). The frame
gap is the difference of consecutive ends; a duration is end − start.
rsforge reads both fields only through `common.capture_reader.capture_window`.
**[capture]** World time does *not* start at 0 — recording begins mid-world
(first observed instants ≈ 0.23 s).

**Old captures (before ADR-0034)** carry `timestamp_ns` / `world_time` /
`delta_time` instead, and they meant something different: sensor
`timestamp_ns` was the render instant PLUS one nominal step (`instant +
int64(double(delta_time)*1e9)`, a truncating cast, `SensorTimingTypes.h`
`FromWorldTime` at RS cd1fff2), while TrackedActors `timestamp_ns` was the
render instant itself. (The line this section
carried until 2026-09-25, "`timestamp_ns == world_time * 1e9`", was FALSE for
sensors — off by one whole step — and only approximate for TrackedActors: in
the committed fixtures `world_time` is float32-rounded, e.g. TrackedActors
frame 1 of SimpleSceneOBB has `world_time` 0.25 and `timestamp_ns`
250000013.) `capture_window` converts every old record to an INSTANT
(start == end), and says so once per capture on stderr:

| old record | `capture_end_ns` (= `capture_start_ns`) |
|---|---|
| sensor metadata | `timestamp_ns - int(delta_time * 1e9)` (TRUNCATED — `round()` is 1 ns early whenever float32 `delta_time` sits above the integer) |
| DVS / IMU metadata, old `imu_data.csv` | the same — the window is NOT recoverable (best effort, flagged in a second note) |
| TrackedActors (recognised by its `actors` key / directory, never by a missing `delta_time`) | `timestamp_ns` |

A conversion is exact to what RS WROTE. The committed SimpleScene DVS fixture
carries `delta_time` 0.049999997 against its peers' 0.050000001, so its
converted instant lands 3 ns off theirs — a property of that fixture, pinned
as such in `tests/test_capture_reader.py`.

## 5. Coordinate and unit conventions

- Extrinsics and tracked-actor transforms: **Unreal coordinates** — left-handed,
  Z-up, centimeters, rotations Pitch/Yaw/Roll degrees, matrices row-major
  (`Core/SensorMetadata.h`). ROS/OpenCV conversion is the consumer's job.
- **LiDAR exception** (`LiDARSensors/LiDARSensor.h:48-54`): exported points
  are sensor-local, right-handed, X-forward, **meters**:
  `kitti_x = unreal_x/100; kitti_y = -unreal_y/100; kitti_z = unreal_z/100`.
  Confirmed: CSV positions are meters-scale.
- IMU: SI units in sensor body frame — m/s², rad/s; gravity 9.80665 included
  by default (confirmed: stationary z ≈ 9.80665).

## 6. TrackedActors stream

`USensorWorldSubsystem::ExportActorMetadata()` (`SensorWorldSubsystem.cpp:632+`)
writes `TrackedActors/NNNNNN.json` per frame (start 0) for every actor tagged
`RS_Track` (identifier overridable with `RS_Name:<id>`; `render_api` auto-tags
sequenced actors). Poses are at the frame's render instant, and
`capture_end_ns` (== `capture_start_ns`) EQUALS every sensor's
`capture_end_ns` for the same frame — the exact join key (RS ADR-0034; old
captures: §4 "Old captures"). Shape:

```json
{
  "frame": 0, "capture_start_ns": 233333345, "capture_end_ns": 233333345,
  "actors": [{
    "name": "CanA", "class": "BP_Can_C",
    "transform": {"position": [..], "rotation_pyr": [..], "scale": [..]},
    "forward_vector": [..],
    "bounding_box": {"origin": [..], "extent": [..]},
    "velocity": {"linear": [..], "angular": [..]},  // first frame = zeros
    "components": [                                 // schema 2 — see §6a
      {"instance_id": 812,
       "relative_transform": {"location": [..], "rotation_pyr": [..], "scale": [..]}}
    ]
  }],
  "removed": {"actors": [..], "components": [..]},  // every frame, RS ADR-0054 — see §6a "removed"
  "properties": {"rs": {"context": {}, "environment": {..}}}  // every frame — see §6c
}
```

### 6a. The stream is DELTA-COMPRESSED — actors AND components [capture 2026-08-05]

**Both** actor records and their `components` entries are emitted only when they
change. Field shapes are unchanged; an unchanged **record is omitted**.

1. **First appearance** always emits the full record.
2. Thereafter, emit on change. An **actor** record uses an EXACT comparison of
   its serialized payload — not a tolerance — which automatically covers
   `bounding_box` and `velocity`. That matters: `bounding_box` is re-queried per
   frame for skeletal meshes, so an actor animating in place changes bounds
   without moving, and a transform-only test would freeze a box that is
   genuinely changing. A **component** record uses the
   `sensor_config.component_pose_epsilon` tolerance instead (`location_cm`,
   `rotation_deg`, `scale` — 0.01 / 0.01 / 1e-4 on `series0`), because its
   relative pose is *computed* against the actor's transform and carries float
   noise whenever the actor moves.
Component records also carry the component's own `bounding_box_local` **[capture
2026-08-05b]**. Read the box from HERE rather than from `instance_map.json`:
the map's copy is written once at registration, so an animated mesh outgrows it,
while this one is per-frame by construction. **As of this capture the plugin
writes the same static value into both** — verified byte-identical for all 1404
components, none of which varies across the 450 frames — so the two agree today
and the distinction is latent, not yet observable.

That constancy is CORRECT, not a defect: a static mesh's own local box does not
change when it moves (only its relative_transform does), and the scene's two
skeletal components emit once because the engine's `CalcBounds` returns a
constant box for them. An actor's box, by contrast, is a **union over its
components**, so it varies whenever a rigid child moves — do not read a varying
actor box as evidence that any shape is animating.

3. A record absent from a frame **holds its last emitted value**, until a frame
   lists it under `removed` (below, RS ADR-0054). A component absent before any emission
   means "at the `relative_transform` reference in `instance_map.json`". An
   actor absent before any emission is not in the capture yet — consult its
   `periods`.

**`removed`: what is gone [RS ADR-0054; capture 2026-11-30].** Source: RS
ADR-0054 ("one folder, one recording; and every TrackedActors frame says who
left", accepted 2026-11-30). Confirmed on a testbed recording of 2026-11-30
that carries the key on all six of its frames: a removed actor (`destroyed`)
at frame 2, and three parts removed (`untagged`, `reclassified`) while the
same frame writes the actor with two new part numbers at frame 4; this
reader's replay agrees with the writer at every frame (the
`RemovedStream` test fixture holds those six frames).

Absence means "unchanged", so absence alone can never say that an actor or a
part LEFT. Without this key a stream cannot say it at all: a replay keeps a
destroyed actor, or a part that lost its label, at its last pose for ever, and
only `instance_map.json`'s `periods` (§6b) tell an actor's end, and nothing
tells a part's. Every frame of a recording made with the key carries it beside
`actors`:

```json
"removed": {"actors":     [{"name": "Vehicle_run03", "reason": "destroyed"}],
            "components": [{"actor": "Forklift_2", "instance_id": 41, "reason": "untagged"}]}
```

1. The key is on **every** frame of a recording that can say "gone"; both
   lists are empty when nothing left. A recording whose frames do not carry it
   is an OLD recording: it cannot say "gone", and it reads exactly as before
   (carry-forward for ever).
2. An entry means: **from this frame on** that actor, or that part, is not in
   the recording. Its last record is the one before this frame.
3. An actor that leaves takes its parts with it: only the actor is listed.
4. Something that comes back is written again **in full** in its first frame
   back, as a first appearance is (§6a's numbered point 1, "First
   appearance").
5. Within one frame the removals come **first**, then that frame's records. A
   part listed as removed under number 41 and a record for number 41 in the
   same frame mean: the old holder of 41 left, a new holder is here, and the
   new record is in force at that frame.
6. `reason` is a word for people and for checks; a reader treats every reason
   alike.
7. A reader ignores keys it does not know, inside `removed` as everywhere.

What the writer does (RS ADR-0054):

- A part whose number changes is listed under its OLD number and written
  again under its new one in the same frame, whether it moved or not.
- Only something the stream has written can be listed.
- The `reason` words it writes today, for information only — a reader does not
  depend on them, and the list may grow: for actors `destroyed` and `renamed`
  (an actor listed under its OLD name and written in full under the new one in
  the same frame); for parts `destroyed`, `untagged`, `unlabeled`,
  `reclassified`, `renumbered`, `unnumbered` and `unregistered`.

How rsforge reads it (`rsforge.fusion.actors.SessionTracking`):

- A removed actor or part has no record in force: `actor_at` /
  `component_record_at` give None, as they do for one never written yet.
- `part_removed_at(instance_id, actor_name, frame)` is the lookup for "is this
  part gone": True when its actor is removed (rule 3, whether or not the part
  ever had a record of its own) or its id is. False means the part is in the
  recording, at its record in force or, with none, at its
  `instance_map.json` reference pose. `actor_removed_at` answers for an actor.
  `component_removed_at(instance_id, frame)` answers for an id alone: a part
  listed itself, or a part whose own record was written under an actor
  removed since; it is False for a part with no record of its own whose actor
  left, because nothing in the stream ties that id to the actor.
- A part's removal is keyed by `instance_id`, the key the stream's component
  records use. `removed.components[].actor` is required but the reader does
  not check it against the actor whose record last carried that id.
- `instance_id`, in a component record and in a removal alike, is what
  Python's `int()` makes an integer (`41`, `41.0`, `"41"`; a fraction is
  truncated), but never a JSON `true`/`false`.
- When a returning actor's record does not carry one of its parts, rsforge
  keeps that part gone until a record carries it. That is not one of the seven
  rules above; it is this reader's choice, which follows from rule 4 (a return
  is written in full).
- `fuse-annotate` gives a removed actor or part no projected box. On the
  metadata path the row is dropped and counted in `rows_culled_absent`. On the
  raster path the row stays with its pixel fields (`bbox_2d`, the box drawn
  round its pixels, `pixels`, `bbox_fill`, `image_fraction`), and `--draw 2d`
  still draws `bbox_2d`; its projected fields are null: `box_3d`,
  `box_3d_source`, `corners_2d`, `bbox_2d_unclipped`, `truncated`,
  `in_frame_fraction`, `distance_cm`.
- `can_say_removed` is True when any frame carries the key. A recording where
  SOME frames carry it and some do not should not exist: the reader warns once,
  naming the `TrackedActors/` folder and how many frames lack it, and reads a
  frame without it as "nothing left".
- A `removed` that is not an object, a list in it that is not a list, an actor
  entry without a string `name`, or a component entry without `actor` and an
  `instance_id` by the rule above is RS output gone wrong, and the reader
  refuses the file, naming it.

**Consequence: a single TrackedActors file is NOT self-describing.** Poses
resolve only by replaying in frame order, so a partial copy of the directory is
silently wrong rather than merely incomplete. The `SeriesMultiComponent` fixture
therefore ships ALL 450 frames, filtered to its own actors — never a subset of
frames.

Measured on `series0` (450 frames, 794 streamed actors): **2,949 actor records
where an uncompressed stream carries 356,876 — 99.19% redundant, 317 MB.**
Components: 1,878 emitted. At frame 300 only 4 of 794 actors are emitted, so a
consumer indexing `frames[f]["actors"][name]` fails for **790 of them**.

`relative_transform` is relative to the **ACTOR**, not to the component's
immediate parent — this matters for nested components (the forklift's `SM_Fork`
hangs off its skeletal mesh). Compose: actor world pose ∘ component relative ∘
local box.

**[capture]** the component rotation key is `rotation_pyr` here but `rotation`
in `instance_map.json` — matching the convention already split across those two
files (`transform.position`/`rotation_pyr` vs `initial_transform.location`/
`rotation`). The upstream design doc shows `rotation` in both; the capture wins.

## 6b. `instance_map.json` schema 2 [capture 2026-08-05]

Written by `USemanticSegmentationSensor::ExportInstanceMap`. **Schema 1 is not
readable by rsforge and is rejected loudly** — see hazard 13.

```jsonc
{
  "schema_version": 2,
  "instance_method": "dual_pass",       // or "per_instance_stencil"
  "instance_unit": "component",         // or "actor" (single-pass) — READ THIS
  "instance_count": 1427, "actor_count": 808,
  "encoding": {"R": "class_id", "G": "instance_id_high", "B": "instance_id_low",
               "decode": "instance_id = G * 256 + B"},
  "actors": [{
    "actor_id": 7, "actor_name": "Cylinder_0045", "registered_frame": 0,
    "initial_transform": {"location": [..], "rotation": [..], "scale": [..]},
    "bounding_box_extent": [..],                    // world AABB half-extent
    "bounding_box_local": {"center": [..], "extent": [..]},
    "instance_ids": [41, 42],                       // O(1) actor->components join
    "tracked_frames": {"first": 210, "last": 447},  // observed in the stream, or null
    "periods": [{"start_frame": 210, "end_frame": 448,
                 "end_reason": "destroyed"}]        // "destroyed"|"untagged"|"reclassified"|"unlabeled"|"unresolved"|null
  }],
  "instances": [{
    "instance_id": 41,                              // THIS is what the raster carries
    "actor_id": 7, "component_name": "Cylinder",
    "class_id": 1, "class_name": "Cylinder_30B", "registered_frame": 0,
    "bounding_box_local": {"center": [..], "extent": [..]},   // the COMPONENT's own
    "relative_transform": {"location": [..], "rotation": [..], "scale": [..]}
  }]
}
```

Consumer notes:

- `instances[]` is **per labeled component**, not per actor. `actor_name` lives
  **only** in `actors[]` — join on `actor_id`.
- Both blocks carry a `bounding_box_local` under the same key and they are
  **different boxes**. Actor-level geometry (an actor's OBB, its
  `initial_transform`) must come from `actors[]`; a flat merge of the two
  records silently substitutes a part's extent for its actor's.
- `instance_ids` is a back-reference that makes the actor→components join O(1).
  Verified consistent with the `actor_id` links on `series0` (all 808 actors).
- **Lifetime: two fields answering two different questions.** `tracked_frames`
  is what was OBSERVED in the stream — use it to decide whether an absence from
  a frame is legitimate. `periods` is when the actor's instance IDs were VALID.
  Records are **closed, never deleted**: an earlier build removed them on
  destruction, leaving already-exported frames referencing IDs that resolved to
  nothing. `tracked_frames` is null for actors that never stream (static actors
  are never `RS_Track`-tagged — use `initial_transform`). Re-tagging reuses
  `actor_id` and appends a period; so does a retag to ANOTHER class while the
  actor is registered, which ends the old period with `end_reason`
  `"reclassified"` (RS since the thermal host project's export-contract fixes of 2026-09-25) — its instances in the new
  period carry the new class. A retag to a value that resolves to NO class (an
  unknown class name, a number outside 0-255) ends it with `"unlabeled"` instead
  (RS since 2026-09-25; before, `"reclassified"` with no new period): the actor
  renders as class 0 until a valid tag re-opens it under the same `actor_id`. In single-pass, a re-opened period has a fresh
  instance id and `unique_stencil`. Destruction is terminal, so a later
  same-named actor gets a NEW `actor_id`. `end_frame` is EXCLUSIVE —
  `Vehicle_run1` streams 210..447 and its period reads 210..448.
- **One actor-name rule across files.** `TrackedActors.name` and
  `instance_map.actor_name` are the same string — and the host folder name (§1):
  the `RS_Name` tag, else the full FName, in ALL of them (RS since 2026-09-25;
  before, an untagged actor was its editor label or cleaned FName). They previously disagreed — the forklift
  was `Vehicle_run1` in one and `BP_Fork_Lift_C_0` in the other — and the
  documented join silently failed. Never hardcode either spelling.
- **One frame base.** `registered_frame`, `periods[].start_frame`/`end_frame`
  and `tracked_frames` are all on the recording frame base that
  `TrackedActors.frame` stamps, so they are directly comparable. They previously
  were not (0..449 vs 1..448), which made an actor read as destroyed at 446
  while still streaming at 447.
- **Never hardcode a class ID.** The palette is per-capture and was RENUMBERED
  between the two 2026-08-05 `series0` captures (`ForkLiftForks` moved 18 → 8).
  Read `semantic_config.class_list` from the capture's own `sensor_config.json`.
- **Presence in the map does not imply visibility.** On `series0`, 1389 of 1427
  instances never appear in any raster — mostly stacks outside the fixed
  camera's frustum, but also `BP_Fork_Lift_C_0`'s `PalletMesh`, which is on a
  visible actor yet renders in 0 of 447 frames. Derive "what is in this frame"
  from the raster, never from the map.
- Single-pass mode declares `instance_unit: "actor"`, one record per actor with
  `component_name: null` and a `unique_stencil` field.

`sensor_config.json` gained `semantic_config.{schema_version, instance_unit}`
alongside the existing `class_list` palette, plus top-level
`component_pose_epsilon`.

## 6c. The `properties` block and declared context [RS ADR-0047]

Since RS ADR-0047, `properties` is on **every** TrackedActors frame, never left
out. It holds one entry per writer: `properties.rs` is RS's own, and each
Property Tracker of the project writes `properties.<tracker name>` beside it (a
tracker that set nothing is left out of that frame). `properties.rs.context` is
the context declared for the capture — values set by whoever runs it, such as a
trial or a phase: a flat map of string to string, `{}` when nothing is
declared, keys written sorted. A key that is not declared is absent, never `""`.

**The reading rule: read each frame as written; nothing carries forward.** This
is the opposite of `actors[]` (§6a): a frame's `properties` describes that
frame alone, and a frame without a key does not hold the key's earlier value.
A reader tells four cases apart:

```
old capture, no trackers:   {"frame": 12, "actors": [...]}
old capture, trackers:      {..., "properties": {"BP_MyTracker": {...}}}
new, nothing declared:      {..., "properties": {"rs": {"context": {}}}}
new, declared:              {..., "properties": {"rs": {"context": {"trial": "t07"}}}}
newer (RS ADR-0048):        {..., "properties": {"rs": {"context": {...}, "environment": {...}}}}
```

Since RS ADR-0048 (decision 11), `properties.rs.environment` is on every frame
too: the world's runtime weather and climate state as the `get_environment {}`
RPC returns it, `{"volumes": {"<name>": layer}, "world": layer}`, each layer
`{"authored": {"climate": {...}, "weather": {...}}, "overrides": {...}}`, keys
sorted. Read it by the same rule: each frame as written. A frame without it
predates ADR-0048, never an error. rsforge does not read it yet.

A frame with no `properties.rs` (the two old cases) has **no context**: not an
error, and not a guess. So has an old capture whose Property Tracker was named
exactly `rs` (allowed before ADR-0047, which reserves the name): its
`properties.rs` is that tracker's object, without a `context` key, and is
kept as written in `properties`. An `rs` that is not an object, or an
`rs.context` that is present but not a flat map of string to string, is RS
output gone wrong, and a reader refuses the frame rather than guess. A file is
read from its bytes: RS wrote one as UTF-16LE with a BOM when it held a
non-ASCII character (a context value such as `café`), until it forced UTF-8
without a BOM (RS `090c4430`). `rsforge.common.context` reads it: `read_properties`
gives each frame's block with its `capture_end_ns`, and `context_stretches`
the runs of consecutive frames in which a key holds one value (a run also ends
at a missing frame number, since an export can be skipped). `rsforge context
<session>` prints them.

## 7. Known caveats consumers must handle

1. **Frame drops are silent at two stages**: readback queue overflow drops
   oldest (`Core/SensorAsyncReadback`, `MaxPendingRequests = 4`); export queue
   *skips* new files when full (`SensorExportUtils.h: MaxPendingExports`,
   default 100). Index by filename; never assume contiguity.
2. **Per-sensor start offsets and counts differ** (§1): aligning lanes
   requires joining on `capture_end_ns`, not on frame number.
3. **DVS sees pre-postprocess HDR** (`SCS_SceneColorHDR`): no eye adaptation;
   scene-luminance DC shifts above threshold fire every pixel simultaneously
   (full-image bursts). `dvs_diagnostic.csv` appears next to event outputs
   when `FDVSConfig::bEnableDiagnosticLog` is set (root `AGENTS.md`).
4. **IMU is not frame-foldered for data**: one buffered CSV; a crashed
   session may lose tail samples. Its `metadata/` frames still exist per tick.
5. **Cube sensor multiplies folders**: six method folders per instance.
6. **Name sanitization can alias entities** (§2 hazard, unconfirmed).
7. **[resolved by RS ADR-0034]** Old captures carried a float `world_time`
   that lost sub-ms precision on long sessions; capture time is now exact
   integer ns only. (Old records still read through the shim, §4.)
8. **Variable tree depth** (§1): structure-based discovery is mandatory;
   `workflow.log` and other loose session-root files must be ignored.
9. **Consecutive DVS event files OVERLAP in time — this is not corruption.**
   **[measured 2026-07-31, owner-provided capture]** The plugin emits
   a ~50 ms capture window every ~33.3 ms (`dvs_stats.capture_start_ns` ..
   `capture_end_ns` vs the frame period), so frame N's last event postdates frame
   N+1's first by ~8.9 ms. Each file is internally monotonic (0 backsteps
   measured over 20 frames); only the across-file sequence is not. The overlap
   contains **zero duplicated `(x,y,t,p)` events** — they are genuinely distinct
   events, so concatenating a folder must **sort by time, never deduplicate**
   (`load_continuous(sort_by_time=True)` is correct as-is). A session that reads
   the non-monotonic across-file sequence as a decode bug will "fix" a contract
   property. Per-file counts are verifiable against `dvs_stats.event_count` /
   `positive_events` / `negative_events`, which matched the reader exactly.
   **[RS ADR-0034, 2026-09-25]** The measurement above is of the OLD placement
   (events in `[start, start + nominal step]`). ADR-0034 moves the DVS window
   to previous render -> this render (the frame's top-level `capture_start_ns`
   .. `capture_end_ns`), which should make consecutive windows abut rather
   than overlap — **UNCONFIRMED** until a new capture is measured; the
   sort-by-time rule above stays correct either way.
10. **`raw_colorized` is a free decode cross-check** **[owner-provided capture, 2026-07-31]**: it renders
   the same events independently of any rsforge code (positive = blue `(0,0,255)`,
   negative = red `(255,0,0)`, background black, per `visualization_colors` in
   `sensor_config.json`). Decoded events rasterized to a mask matched it at IoU
   1.0000 with 100% polarity agreement; a y-flipped control scored 0.0021, so the
   check discriminates. Reuse whenever an event codec or coordinate convention is
   added — it pins geometry and polarity, which event counts alone cannot.
11. **Bare `.evt2` files carry no frame number and no resolution.** The frame
   number lives only in the filename (`000003.evt2`); resolution comes from
   `sensor_config.json:resolution`. Both must be supplied by the reader — see
   `dvs/io/codecs/prophesee_evt2.py:_events_to_batch`.

12. **Within ONE DVS frame, a pixel emits only ONE polarity** **[measured 2026-08-05]**.
   Measured on `series0` (6 frames, 83k-367k events each): the number of pixels
   carrying both an ON and an OFF event in the same frame was exactly **0**,
   while each active pixel fired 5-7 same-sign events and ~3,000 pixels per
   frame flipped polarity *between* frames. The plugin evidently derives events
   from a per-frame brightness delta, so the sign is fixed per pixel per window.

   Consequences for anything reducing events to an image: net polarity can
   never cancel, so `|net polarity| == event count` EXACTLY, and three of the
   lane's spatial visualizers collapse into one — `density_map == |polarity|`
   and `event_frame == (polarity != 0)`, both verified with `np.array_equal`.
   Do NOT generalise this to real event-camera hardware, where a pixel can
   brighten then darken inside one window; there the three genuinely differ.
   Which regime a capture is in is one line to check:
   `((on > 0) & (off > 0)).sum()` over per-pixel polarity counts.

13. **Pre-`b4ac2a9` segmentation captures carry silently WRONG class data**
   **[capture 2026-08-05]**. In schema 1 the sensor wrote a single actor-wide class into
   every one of the actor's meshes (`AssignInstanceIDs`), which its own
   `ResyncClassLUTFromWorld` heuristic then read back as "another sensor
   remapped this stencil" and aliased away for the whole recording. On the old
   `series0` this erased class 1 (`Cylinder_30B`) from **448 of 448** class
   rasters, in `raw` and `raw_colorized` alike; the forklift escaped only
   because it spawned after the one-shot resync ran.

   No consumer can repair this — the true class is simply not in the file — so
   `common/instance_map.py` **rejects an unversioned map rather than reading
   it**. The distinction that matters: an ABSENT map is fine (a capture may have
   none; the seg lane degrades to raster labels), a PRESENT schema-1 map raises.

14. **The class raster and the instance raster's class channel agree only on
   LABELLED pixels** **[capture 2026-08-05]**. The upstream design doc claims
   pixel-for-pixel agreement; measured on the 2026-08-05 `series0` re-capture
   they differ on ~0.013% of pixels (31-53 per 640x480 frame). Every one is a
   class-11 (`Tree`) pixel the class pass drew where the instance pass left
   background — class 11 is exclusively `SM_TreeWind*`, wind-animated foliage
   whose thin silhouette resolves differently between the two passes.

   So the invariant worth asserting is over pixels the instance pass CLAIMS:
   `cls[iid != 0] == R[iid != 0]`, which holds EXACTLY (0 disagreements). A
   literal pixel-for-pixel assert fires on any capture containing vegetation.

15. **`raw_instance/` starts at frame 2 while `raw/` starts at frame 1**
   **[capture 2026-08-05]**. The plugin now discards the first instance
   readback: frame 1 rendered before the instance material's proxies were
   recreated, so 48,906 of its 68,739 labeled pixels decoded to nonexistent
   classes and unmapped ids. A missing `raw_instance/000001.png` beside an
   existing `raw/000001.png` is expected and correct, not a dropped frame.
