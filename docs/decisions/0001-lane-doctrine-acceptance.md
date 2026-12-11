# ADR 0001 — Lane Doctrine acceptance

Status: Accepted (Phase 2, 2026-06-14)
Context: `docs/specs/2026-06-14-lane-doctrine.md`, after a 5-agent adversarial
review (attack lenses: dvs, lidar, configs, fusion, imu) plus synthesis.
Correction 2026-11-02: the doctrine spec named above, `2026-06-14-lane-doctrine.md`, is archived; its §0–§7 and §8.0
are this ADR's appendix, as adopted.

## Decision
Adopt the Lane Doctrine as the binding template for all lanes. Phase 3 pins
behavior and Phase 4 migrates lanes to conformance; any later deviation
requires a new ADR.

## Adversarial review outcome
Review run `wf_4ab61b76-e4c` (5 attackers + synthesis). 6 blockers, 6 gaps,
1 nit — all judged real; two were confirmed against actual code
(`common/manifest.py` writes no `timestamp_ns`/single file;
`common/discovery.py:discover_frames` requires a numeric stem while
`build_frame_map` strips non-digits — the two disagree on what a frame file
is). All were fixed in the doctrine; none were waived.

**Blockers fixed**
- B1 — manifest schema vs its own mandated writer → §5.3 row schema
  `{frame_number, timestamp_ns, timestamp_span_ns?, pose, files[]}`; the
  `common/manifest.py` + `discovery.py` upgrade is now the gating Phase-4
  prerequisite (§8.0).
- B2 — `timestamp_ns` source undefined (incl. windowed frames) → §5.3 defines
  the per-frame world-time source per lane and the span rule
  (`timestamp_ns` = span end + `timestamp_span_ns`).
- B3 — fusion geometry had no published home → §6 sources pose/intrinsics from
  capture-input metadata (a blessed third category, §6.3); §6.2 shows the
  projection is reachable.
- B4 — walker could not assign group/actor structurally → §5.2 decides by
  content (actor = parent of instances; group = only-actor folders), the
  sanctioned exception to no-depth.
- B5 — "recurse until instance" undecidable + TrackedActors name-only → §5.1
  shallowest-instance rule, method subfolder never an instance, TrackedActors
  identified by shape.
- B6 — imu was named fusion input yet interface-less → VP4 narrowed: image-
  manifest-exempt but MUST publish a `timestamp_ns` index.

**Gaps closed**
- G1 window/convert toolchain → VP3 extended to transform-and-re-emit verbs;
  re-emitted stream re-enters at `discover`.
- G2 non-image / single-file manifests → §4.3/§5.3 sidecar `_frame_manifest.json`
  with `internal_index`; manifest applies to any frame stream regardless of ext.
- G3 per-stream matched-frame pose → §6.2 requires each stream's own pose.
- G4 lidar→colorized aspirational → marked designed-for (§4.4/VP5).
- G5 `--format` overloaded → split into `--tensor-format` / `--geometry-format`
  / `--event-format` (§2).
- G6 walker cannot detect pre-disk collision → duty moved to upstream exporter;
  walker flags only duplicate `timestamp_ns` within a folder.

**Nit fixed**
- N1 DSEC-HDF5 marked designed-for / not-yet-implemented in VP3.

## Gaps parked to Phase 4 (§8)
All 53 inventory drift items remain dispositioned in §8.1/§8.2; §8.0 adds the
gating shared-helper upgrade. No new drift was introduced by the fixes.
Correction 2026-11-02: of the spec's §8, only §8.0 is in this ADR's appendix; §8's introduction and §8.1–§8.3 (the
drift items and parked questions, the Phase-4 worklist cited here) are archived with the spec and are not in the
public repository.

## Residual tensions accepted (not resolved by the doctrine)
- **Same-numeric-suffix folder collision** (contract §2, G6): the C++ exporter
  aliases `Sensor_0`/`Sensor_1` → `Sensor` before disk; the Python walker
  cannot recover it. Doctrine flags only the on-disk-detectable case (duplicate
  `timestamp_ns`). Real fix is upstream (C++), out of scope per D1; an
  idea entry for the exporter is the correct home.
- **DSEC-HDF5, E2VID intensity reconstruction, lidar→colorized stream, tensor
  HDF5 export**: all *designed-for, not implemented*. The doctrine reserves
  their shape; building them is later work.

## Consequences
Owner decisions 1–3 (DSEC-HDF5 primary, E2VID design-for, tensor opt-in) are
encoded in §3/§4. Phase 4 begins with the §8.0 shared-helper upgrade before any
lane migrates.

## Appendix — the Lane Doctrine as adopted (folded from the spec, 2026-11-02)

Copied verbatim from the spec "Lane Doctrine (rsforge)" (2026-06-14), which this ADR adopts; the spec is kept in
the archive and is not in the public repository. It holds §0 (glossary), §1 (the lane template), §2 (the I/O option
matrix), §3 (variation points), §4 (output channels, §4.1–4.4), §5 (discovery and the session model, §5.1–5.4), §6
(cross-lane and fusion readiness, §6.1–6.4), §7 (the conformance checklist) and §8.0 (the gating Phase-4
prerequisite, which runtime errors and the frame-file rule cite), under their own section numbers, so "Lane
Doctrine §N" elsewhere, for one of these, is §N here; its headings are one level deeper. Left out: the status
preamble, §8's introduction and §8.1–§8.3 (the drift found then and the questions parked for Phase 4, a worklist).
Later decisions override it where they differ: ADRs 0002–0008 here, and the contracts in `docs/contracts/` (for one, frames now carry
`capture_start_ns` / `capture_end_ns`, lane-output schema 2, where §5.3 speaks of `timestamp_ns`).

### 0. Glossary (one vocabulary; code and docs use these exact words)
- **Capture** — the on-disk output of one Realistic Sensors recording
  (`docs/contracts/capture-input.md`). Read-only input. NOT "dataset".
- **Session** — one recording's folder; may contain a group level
  (e.g. `SensorSystem/`), actor folders, and a sibling `TrackedActors/`.
- **Group** — optional folder grouping sensors recorded as one session
  (vs independently-controlled sensors at capture root). Owner convention.
- **Actor** — an owning actor folder under a session/group.
- **Sensor instance** — one `<ActorName>/<SensorName>` folder. The thing a
  lane analyzes one of.
- **Lane** — the analysis pipeline for one sensor *type* (depth, dvs, …).
  A lane processes one sensor instance per invocation.
- **Stage** — a step in a lane's pipeline (see §1). Same five names everywhere.
- **Method / stream** — a capture output subfolder (`rgb/`, `raw/`, `events/`).
- **Representation** — a derived numeric array from raw data (voxel grid,
  time surface). Distinct from a rendered image of it.
- **Derived modality** — a new sensor-like stream a lane produces from its
  input (events→intensity, points→colorized) that other lanes/fusion may read.
- **Manifest** — `_frame_manifest.json` mapping logical frame number →
  output file(s), written per output stream. The cross-lane join key.
- **Frame manifest timestamp join** — aligning lanes on `capture_end_ns`
  (NOT frame number — per-sensor offsets differ, contract §1).
- **Output channel** — a category of lane output: **image** (PNG/EXR),
  **stats** (JSON/CSV), **tensor** (npy/HDF5 arrays). §4.

### 1. The lane template (stages)

Every lane is a pipeline of these five stages, in order. A lane MAY make a
stage a no-op, but MUST NOT rename, reorder, or merge them — the names are the
contract Phase 3 tests and the grid-video tool rely on.

| Stage | Responsibility | Mandatory? | Input | Output |
|---|---|---|---|---|
| **discover** | Find frames/records for one sensor instance via structure (§5). | Yes | sensor-instance dir | ordered frame ids + paths |
| **load** | Decode one frame/record + its metadata into in-memory typed data. | Yes | frame id + paths | typed frame object |
| **analyze** | Compute per-frame and aggregate statistics/derived data. | Yes (may be stats-only) | typed frames | stats + optional derived arrays |
| **render** | Produce human-facing artifacts (images, plots, video frames). | No (a headless/stats-only run skips it) | analyze output | image-channel files |
| **manifest** | Write `_frame_manifest.json` for every emitted frame stream. | Yes when any frame stream is written | emitted files | manifest per stream |

Rules:
1. **One sensor instance per invocation.** Multi-instance/multi-actor handling
   lives in discovery + the run-all orchestrator (§5), never inside a lane.
2. **Stages communicate through typed objects, not files re-read from disk.**
   (Inventories flagged depth/cube/scenecapture re-decoding every frame twice —
   permitted only when a documented two-pass range requirement forces it, VP6 §3.)
3. **`manifest` is not optional when frames are emitted.** Inventories found
   lidar `--light`, dvs `ghost_trail/`, and several lanes silently skipping
   manifests — that breaks grid-video `--sync`. The doctrine forbids it.
4. **`discover` and `load` use the shared `common/` helpers** unless a named
   variation point (§3) justifies otherwise — this kills the per-lane drift the
   inventories documented (depth, scenecapture, dvs, lidar each reimplement
   discovery slightly differently today).

**Time-series exemption (imu, VP4 — narrowed per review B6).** A lane whose
modality is not a per-frame *image* set (imu: one `imu_data.csv` → aggregate
plots) still has all five stages, and `discover` may treat the capture as a
time series. It is exempt only from the *image* manifest — it MUST still
publish a capture-time index so fusion can join it (§6): a manifest with one
row per sample (or per emitted plot window) built from imu's own
`metadata/NNNNNN.json`, which already carries `{frame, capture_start_ns,
capture_end_ns}` (contract §4b). The exemption removes per-frame *images*, never the join key — without it
the lane would have no public interface (resolves the §6.1 paradox).


### 2. I/O option matrix

Common options. A lane MUST accept every "Core" option with the stated name
and semantics (even if it maps to a no-op, it must not error or silently
ignore — inventories found both). "Extended" options are standard names a
lane uses *when applicable*.

#### Core (every lane)
| Flag | Meaning | Notes |
|---|---|---|
| `<capture_dir>` (positional) | sensor-instance dir OR a parent the lane discovers under (§5) | |
| `-o, --output DIR` | output root | every stage that writes honors it (lidar `view` did not — fix in Phase 4) |
| `--start-frame N` / `--end-frame N` | inclusive frame-number range filter | via `common/discovery.py:filter_frame_range`; lanes with no frame index (imu) accept-and-ignore *with a logged note*, never silently |
| `-w, --workers N` | parallelism; `0`/unset = `common` default | a lane that is sequential MUST reject `-w>1` with a clear message OR honor it — not accept-and-ignore |
| `--light` | skip heavy render; still write stats AND manifests | manifest is NOT part of "heavy" (fixes lidar `--light`) |
| `--dpi N` | render DPI | render-bearing lanes only |
| `-q, --quiet` | suppress console chatter | run-all passes this to ALL lanes; every lane MUST define it (fixes the dvs `run-all -q` crash) |

#### Extended (when the modality applies)
| Flag | Meaning | Lanes |
|---|---|---|
| `--subfolder NAME` | override the method subfolder read | image lanes (resolves flow `--flow-dir` default-vs-README drift) |
| `--config FILE` | pipeline/config file | lanes with multi-step config (lidar, dvs) |
| `--tensor` + `--tensor-format {npy,hdf5}` | emit tensor channel (§4.3) | opt-in per lane |
| `--geometry-format {ply,pcd,las}` | point-cloud / geometry export | lidar |
| `--event-format {csv,dvs,dsec}` | event-stream re-emit (VP3) | dvs |
| `--preset NAMES` | which output *categories* to render, comma-separated, plus `primary` (the lane's default set) and `all` | lanes with categorised outputs (dvs) |
| `--only NAMES` / `--exclude NAMES` | render exactly / drop these named outputs; `--only` overrides `--preset` | lanes with named per-output artifacts (dvs; segmentation `--only` since 2026-11-20) |

**`--skip` is NOT a selection flag.** In dvs it already means *"path to a file
listing frame numbers to exclude"*; a second meaning would break the one-name-
one-meaning rule below, which is why output exclusion is `--exclude`.

A lane adopting `--preset`/`--only`/`--exclude` MUST resolve them in ONE place
shared by every mode. dvs's `--preset` previously meant "draw a 2x2 grid image"
for a single file but "filter which charts to render" in batch — one flag, two
behaviours, and no test could see it because each mode was pinned separately.

Run-level counterpart (run-all, not a lane flag): `--outputs {primary,full}`
selects each lane's flag set from the `SENSORS` table (`extra_primary` vs
`extra`). It defaults to `primary` because a run's cost is set almost entirely
by how much each lane is asked to RENDER — on a 640×480 DVS capture the
`validation` and `ml` categories were ~48% of per-frame cost while being a
timestamp diagnostic and ML tensor previews respectively. Pinned by
`tests/characterization/test_run_all_unit.py`. (2026-11-20) Beside it,
`--skip-lanes KIND ...` leaves a kind unrun and `--keep LANE/OUTPUT ...` makes a
lane render only the named outputs (dvs and segmentation, through their
`--only`), replacing that lane's `--outputs` flags.

Rule: **a flag name means one thing across all lanes.** New per-lane flags are
allowed but must not collide with a Core/Extended name with different meaning.
The three export flags above are deliberately distinct names (not one
overloaded `--format`) so event/geometry/tensor targets never collide (G5).


### 3. Variation points (named, justified deviations)

A lane MAY deviate from the default shape ONLY at one of these named points.
Anything else is drift and is forbidden without an ADR.

| VP | What may differ | Justified by (inventory) | Constraint |
|---|---|---|---|
| **VP1 multi-step pipeline** | a lane may add `process`/`export` sub-stages around the five core stages | lidar (process→analyze→export→view) | sub-stages wrap, never replace, the five stages; each emitted frame stream still writes manifests |
| **VP2 coordinate convention** | exported geometry may use a non-Unreal convention | lidar (KITTI, meters, right-handed) | conversion is explicit and documented at the lane boundary (contract §5) |
| **VP3 format/codec + transform toolchain** | a lane may own (a) a codec registry, (b) the multi-format / skip-file frame discovery its formats require, and (c) transform-and-re-emit verbs (windowing, noise filtering, format conversion) that synthesize a new capture-shaped stream | dvs (CSV/DVS2/EVT2 codecs; multi-ext + skip-file discovery; `window`/`convert` verbs) | codecs are the format seam (new formats are codecs, not lanes); lane-owned discovery is allowed ONLY for the extra formats/skip-files the common helper cannot express, and still yields the same ordered frame ids; a re-emitted stream is itself a capture that re-enters a lane at `discover` (G1) and is manifested if a frame stream (§4/§5.3) |
| **VP4 non-frame data shape** | a lane may be 1-D/time-series, not per-frame images | imu (single CSV + aggregate plots) | still has the five stages; manifest exempt only when no per-frame stream exists (§1) |
| **VP5 multi-input completeness** | a lane may require multiple coherent inputs per frame | cube (6 faces), lidar+cubemap colorize | discovery enforces completeness; partial input fails loudly, never silently (§5) |
| **VP6 two-pass range** | a lane may read frames twice to fix a global range before render | depth/thermal/cube global colorization | documented; second pass justified by a cross-frame range need, not convenience |

VP3 carries owner decision 1: **DSEC-style indexed HDF5 is the primary event
read/write format** — *designed-for, not yet implemented* (no DSEC codec exists
today; N1). Other event formats are secondary codecs behind the same registry.


### 4. Output channels

A lane's outputs fall into exactly these channels. The doctrine defines one
shape for each so consumers (humans, fusion, ML) find them in predictable
places.

#### 4.1 Image channel
Rendered PNG/EXR + plots. Human- and grid-video-facing. Per-frame image
streams MUST have a manifest (§1 rule 3).

#### 4.2 Stats channel
Per-frame + aggregate JSON/CSV. `_summary.json` is the aggregate name across
all lanes. Stats are produced by `analyze` and survive `--light`.

**Drop accounting (added 2026-08-10, after a corrupt-PNG report).** Every `_summary.json` carries
`frames_dropped` — an integer, always present, `0` on a healthy run — plus a
`dropped_frames` list of `{frame, stage, path}` when it is non-zero. A lane that
dropped one or more frames MUST exit non-zero, so run-all's `run_manifest.json`
records `ok: false` for it. The rule exists because "nothing dropped" has to be
*assertable*: a lane that silently filtered an undecodable frame out of its
results wrote a stats file one row short, a stream two frames short, and exited
0, and nothing in the output distinguished that from a complete run.
Implementation: `rsforge.common.frame_drops`. A frame file that is ABSENT is not
a drop (discovery never enumerated it) — only one that is present and will not
decode. The rule binds every tool that reads capture frames, fusion included;
`read_image` in `common/capture_reader.py` is the one read path and encodes
ABSENT != WRONG as `FileNotFoundError` vs `FrameDecodeError` (2026-08-25).

#### 4.3 Tensor channel (owner decision 3 — standard, opt-in)
Any lane MAY emit full-precision arrays (the actual numbers, not a picture):
- Opt-in via `--tensor` + `--tensor-format {npy,hdf5}` (§2, G5).
- Per-frame `npy`: `<out>/tensor/NNNNNN.npy`, manifested like any frame stream.
- Single indexed `hdf5`: one container whose internal frame index IS its
  manifest; it publishes a sidecar `_frame_manifest.json` mapping
  `frame_number → {capture_start_ns, capture_end_ns, pose, internal_index}`
  (§5.3, G2).
- DVS is the first user (voxel grid, time surface). Depth/flow are candidates
  (raw depth array, raw dx/dy) — same path, enabled per lane.
- The tensor channel is OFF by default; enabling it MUST NOT change image/stats
  output.

#### 4.4 Derived modality (owner decision 2 — design-for, build later)
A lane MAY publish a new sensor-like stream consumable by other lanes/fusion:
- Examples, all **designed-for, not yet implemented as published streams**:
  DVS events→intensity (E2VID-style); lidar points→colorized (today colorize is
  only a per-point RGB field baked into `processed/*.npz`/export `--fields rgb`,
  NOT a manifested `colorized/` stream — G4).
- When built, published as its own method stream WITH a manifest, so downstream
  treats it like any capture stream (timestamp-join, §6); a windowed derived
  frame carries its window as `capture_start_ns`..`capture_end_ns` (§5.3).
- MAY require heavy/optional dependencies; these MUST be optional extras, never
  required by the base lane.


### 5. Discovery & the session model

Discovery is **structure-based**: it relies on fixed structural landmarks
(`sensor_config.json`, `metadata/`, method subfolders, the reserved
`TrackedActors/` folder) and folder *content* — never on matching arbitrary
sensor/actor names to a hardcoded list, and never on a fixed tree depth
(contract §1: tree depth varies, frame offsets differ per sensor). The reserved
landmark names above are part of the capture contract, not per-capture names.

#### 5.1 Identifying a sensor instance
A sensor-instance dir is the **shallowest** folder that contains a
`sensor_config.json` AND/OR a `metadata/` dir. Its method subfolders (`rgb/`,
`raw/`, …) are its *children*, NOT themselves instances — a method subfolder
holds `NNNNNN.<ext>` files but lacks `sensor_config.json`/`metadata/` (B5).
The `TrackedActors/` stream is identified structurally — a folder of bare
`NNNNNN.json` with no method subfolder and no `sensor_config.json` — not by its
name. Lanes are matched to instances by the run-all detector's structural
markers (e.g. `events/` or `raw/*.csv` headers).

#### 5.2 Walking a capture
The session walker (orchestrator, not a lane) yields
`(group?, actor, sensor_instance)` tuples, identifying the three levels by
**content, not depth** (the sanctioned exception to the no-depth rule, B4):
- an **actor** folder is the direct parent of one or more sensor-instance dirs;
- a **group** folder contains only actor folders (or nested groups) and has no
  `sensor_config.json` / `metadata/` / method subfolder of its own;
- recursion stops at the shallowest §5.1 instance; a method subfolder is never
  an instance (B5).

`TrackedActors/` is yielded as a session-level sibling stream (identified
structurally, §5.1); loose session-root files (`workflow.log`) are ignored.
This resolves no-group (MultiCamera: actor at depth 1) and group (SimpleScene
`SensorSystem`: actor at depth 2) without counting depth, and handles multiple
actors and multiple same-type instances (distinct `SensorName` → distinct
tuples).

**Collision (G6):** the `Sensor_0`/`Sensor_1` → `Sensor` aliasing happens in
the C++ exporter *before* anything reaches disk, so the walker cannot recover
the two instances — by then they are one folder. This is a capture-side hazard
the Python toolkit cannot fix (contract §2, D1); the only collision that
survives to disk and the walker MUST flag is duplicate `capture_end_ns` rows
*within* one folder. Write-time disambiguation is an upstream (C++) idea, out
of scope here.

#### 5.3 Frame identity and alignment
- Frame numbers are per-sensor and DO NOT align across sensors (contract §1:
  start offsets 0/1/2, differing counts).
- **`capture_end_ns` is THE join key (the frame's render instant);
  `capture_start_ns` begins a window (== end for instant sensors)** (RS
  ADR-0034, plan §1 3b). It is the ONLY cross-sensor alignment key and the
  TrackedActors join key: every sensor frame's `capture_end_ns` EQUALS the
  TrackedActors `capture_end_ns` of the same frame, matched exactly. Any
  cross-lane or fusion join is a capture-time join, never a frame-number
  join — and never on `capture_start_ns`, which for a WINDOW (DVS, IMU:
  previous capture -> this capture) is the previous frame's instant.
  (Amended 2026-09-25: before ADR-0034 sensor stamps marked frame END and
  TrackedActors frame START, so the TrackedActors join ran on a float world
  time instead (the 2026-07-09 box-annotation v2 review). That split is gone.)
- **Capture-time source (B2).** A lane fills each manifest row's
  `capture_start_ns`/`capture_end_ns` from the frame's `metadata/NNNNNN.json`,
  read through `common.capture_reader` (the ONE reader, which also converts
  pre-ADR-0034 captures). DVS included since 2026-09-25: its metadata carries
  the DVS window (previous render -> this render), which the event stream's
  own min/max t cannot give (nothing at all on a frame with no events).
- **Derived / accumulated frames (B2).** A frame synthesized from a *span* of
  source frames (ghost trail, lidar sweep merge, E2VID window) carries the
  span as `capture_start_ns` (oldest contributing) .. `capture_end_ns`
  (newest). Windowed and per-frame streams then join on the same key.
- **Manifest row schema (B1, B3, G2).** Each row is
  `{frame_number, capture_start_ns, capture_end_ns, pose, files[]}` (both time keys
  always present, null when the frame has no capture metadata), where
  `pose` is the frame's capture-time transform (contract §4) and `files[]` is
  the (≥1) artifacts for that frame. Camera intrinsics are recorded once in the
  manifest header from `sensor_config.json`. A single indexed container (HDF5
  tensor, §4.3) substitutes a sidecar `_frame_manifest.json` mapping
  `frame_number → {capture_start_ns, capture_end_ns, pose, internal_index}`
  for `files[]`.
- **Row set (2026-08-25).** A row is written for every discovered frame file in
  the stream, with one exception: a frame whose `metadata/NNNNNN.json` is
  PRESENT and will not decode (after `read_with_retry`) gets **no row** and is
  recorded in the lane's drop ledger at stage `read` — as does one whose
  capture time is present but unusable (2026-09-25). The row exists to carry
  `capture_end_ns`, the only cross-sensor key above, so a row without one is
  worse than no row — it reads as a frame that HAS no timestamp rather than one
  whose timestamp could not be read. ABSENT metadata is different and still
  gets a row with null capture time and `pose`.
- **Prerequisite (B1).** `common/manifest.py` today writes only
  `{frame_number: filename}` — no timestamp, single file — and disagrees
  with `common/discovery.py` on what a frame file is (`discover_frames`
  requires a purely-numeric stem; `build_frame_map` strips non-digits).
  Upgrading the helper to this row schema **and** reconciling the frame-file
  definition is the **gating Phase-4 task** all manifest conformance depends
  on, done once before any lane migrates (§8.1).

#### 5.4 Out of scope
Multiple recording sessions polluting one capture root is NOT handled (owner
decision): the toolkit assumes one session per capture root, plus the
group-vs-independent split above.


### 6. Cross-lane & fusion readiness

The doctrine makes fusion possible without privileging it (North Star: fusion
is the first consumer, not the architecture's master).

#### 6.1 The contract a lane publishes
After a lane runs, it has published, for each output stream: files on disk + a
manifest whose rows are `{frame_number, capture_start_ns, capture_end_ns,
pose, files[]}` (§5.3). That manifest, **plus the read-only capture input**
(metadata `extrinsics`/pose and `sensor_config.json` intrinsics, contract
§4/§5), is the lane's public interface. Nothing reads a lane's *in-memory*
internals.

**Clarification (2026-06-15) — the timestamp index for single-stream sensors.**
The §7 obligation that a time-series / image-exempt lane (VP4) "publishes a
capture-time index" does NOT mandate per-frame files or a per-frame manifest.
Some sensors' data should *not* be split into one file per frame — a high-rate
1-D stream (IMU) belongs in a single timestamped file (`imu_data.csv`, with
`capture_start_ns,capture_end_ns` columns), not hundreds of tiny per-frame
JSONs. For such a sensor
the single timestamped stream **is** the timestamp index, and because the
capture input is an explicitly sanctioned fusion source (§6.3, category 2),
fusion reads it directly — the lane need not re-publish it. The obligation is
satisfied when imu's timestamps are discoverable on disk in a timestamped
stream (capture input or lane output), keyed by capture time so the §6.2
join works; it is NOT a requirement to manufacture per-frame artifacts. This
generalizes: any future sensor whose natural representation is one stream (not
per-frame files) publishes its index as that stream, not as fabricated frames.

#### 6.2 How fusion consumes lanes (T2)
A fusion step:
1. Walks the session (§5.2) to enumerate sensor instances.
2. Loads each lane's manifests AND the capture's per-frame metadata.
3. Joins streams on `capture_end_ns` — within a tolerance across sensors
   (they share a world-time base — contract §4), EXACTLY against TrackedActors
   (the same integer for the same tick, RS ADR-0034).
4. For each joined stream uses **that stream's own matched-frame `pose`**
   (never a single shared pose — sensors are at offsets 0/1/2 and may move,
   G3) plus its intrinsics to place data in a common frame, then reads the
   joined files (or a published derived modality, §4.4).

This makes the Phase-5 proof reachable: `pixel = K_rgb · inv(E_rgb) ·
T_lidar→world · p_lidar` draws `p_lidar` from the lidar files, the two poses
`E_rgb` / `T_lidar` from each stream's matched-frame manifest `pose`, and
`K_rgb` from the RGB `sensor_config.json` — all published or capture-input,
none a lane internal (resolves B3).

#### 6.3 The three source categories (what fusion may and may not read)
- **Published lane output** (manifest + files): OK.
- **Capture input metadata** (pose, intrinsics, timestamps): OK — shared
  read-only input, not a lane's internal. Geometry for projection comes from
  here, not from any lane's private transform state.
- **Another lane's in-memory objects / private derived state**: FORBIDDEN.
  E.g. scenecapture-validates-blur-vs-IMU (futures §4, T2) reads IMU's
  *published* stats + a timestamp join, never IMU's Python objects; and it must
  recompute world-space points from the published points + capture pose, never
  read lidar's already-transformed in-memory points.
- A lane MUST NOT assume frame-number equality across sensors.

#### 6.4 Phase 5 proof obligation (recorded, not built now)
Phase 5 delivers ONE thin proof: walk a multi-actor capture → timestamp-join
two sensors → one cross-sensor artifact (lidar points projected into an RGB
frame). The doctrine is wrong if that proof needs **another lane's in-memory
internal** (category 3, §6.3). Reading published outputs or capture-input
geometry (categories 1–2) is expected, not a violation.


### 7. Conformance checklist (a lane is doctrine-conformant iff all hold)

Structure
- [ ] Implements discover/load/analyze/render/manifest by those names (§1).
- [ ] Uses `common/` discovery + config helpers, or cites a VP (§3) for not.
- [ ] One sensor instance per invocation; no multi-actor logic inside the lane.

I/O
- [ ] Accepts every Core option (§2) with correct semantics; defines `--quiet`.
- [ ] No Core/Extended flag name reused with a different meaning.
- [ ] Sequential lane rejects `-w>1` loudly or honors it — never accept-and-ignore.

Output
- [ ] Writes a manifest for every emitted frame stream (any extension, not just
      images), including under `--light` (§1 rule 3); rows are
      `{frame_number, capture_start_ns, capture_end_ns, pose, files[]}` (§5.3).
- [ ] Windowed/accumulated frames carry their window in
      `capture_start_ns`..`capture_end_ns` (§5.3).
- [ ] Capture time is read only through `common.capture_reader` — never a
      raw metadata key (§5.3, RS ADR-0034).
- [ ] A time-series lane (VP4) still publishes a capture-time index even when
      image-manifest-exempt (§1 exemption, §6.1).
- [ ] Single-file tensor container publishes a sidecar `_frame_manifest.json`
      with `internal_index` (§4.3).
- [ ] Aggregate stats file is named `_summary.json` (§4.2).
- [ ] `_summary.json` always carries `frames_dropped`; a lane that dropped any
      frame exits non-zero and lists them (§4.2).
- [ ] Tensor output, if any, is opt-in and off by default (§4.3).
- [ ] Derived modalities, if any, publish a manifest and isolate heavy deps (§4.4).
- [ ] Export flags use the distinct names `--tensor-format` / `--geometry-format`
      / `--event-format`, never one overloaded `--format` (§2).

Discovery/alignment
- [ ] Discovery is structure-based; partial multi-input fails loudly (§5).
- [ ] No cross-sensor frame-number equality assumed (§5.3).
- [ ] Duplicate `capture_end_ns` rows within one folder are flagged loudly
      (the only on-disk-detectable collision; same-name aliasing is upstream, §5.2/G6).

Cross-lane
- [ ] Reads other lanes only through published outputs + timestamp join,
      never their in-memory objects (§6.3).

Deviation
- [ ] Every deviation maps to a named VP (§3) or has an ADR in docs/decisions/.

### 8. Drift resolved / open questions parked

Of §8, only §8.0 is copied here (see the introduction above).

#### 8.0 Gating Phase-4 prerequisite (from adversarial review B1)
Before any lane migrates, `common/manifest.py` is upgraded to the §5.3 row
schema (`{frame_number, capture_start_ns, capture_end_ns, pose, files[]}` +
intrinsics header / HDF5 sidecar), and `common/discovery.py:discover_frames`
is reconciled with `build_frame_map` on the frame-file definition (they
currently disagree: numeric-stem-only vs strip-non-digits). All manifest- and
discovery-conformance below depends on this single shared-helper upgrade.
