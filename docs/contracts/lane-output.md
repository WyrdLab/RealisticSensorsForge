# Lane output contract — what the files rsforge writes guarantee

**Status:** active, 2026-08-24. **Audience:** anything that reads files rsforge
writes without importing rsforge — the results viewer (`rsviewer`), fusion
tools, external scripts. Companion to `capture-input.md` (what rsforge READS,
fixed by the C++ plugin); this page is what rsforge WRITES. Origin: the viewer's
brief of 2026-08-18 (Q1–Q3); answered in
`docs/2026-08-24-reply-to-rsviewer-handoff.md`.
Correction 2026-11-02: that reply, `2026-08-24-reply-to-rsviewer-handoff.md`, is archived and is not in the public
repository; this page holds the answer.

A recording folder, and its `analysis_output` folder, can also be packed into one MCAP file each
(`rsforge pack`, `rsforge pack-analysis`): `packed-recording.md`. The lanes read and write folders only.

**Changes** — newest first; check the copy you read against this list:

- **2026-11-20** — **output selection.** `segmentation-analysis` takes `--only
  NAMES` (comma-separated, from `frames/class`, `frames/instance`,
  `frames/actor`, `sequence`, `_summary.png`) and then writes only those;
  `_summary.json` is written on every run. `run-all --keep LANE/OUTPUT ...`
  passes it to segmentation, and `--individual --only` to dvs (no summary, no
  ghost trail); `run-all --skip-lanes KIND ...` leaves a kind unrun. So a stream
  missing from a run may have been left out on purpose: `run_manifest.json`
  says so under `keep` and `lanes_skipped` (both always present, empty when
  unused). A run with neither switch writes what it did before.
- **2026-09-25** — **capture time (RS ADR-0034).** `_frame_manifest.json` is
  **schema 3**: rows are `{frame_number, capture_start_ns, capture_end_ns,
  pose, files[]}` — both time keys always present (null when the frame has no
  capture metadata), integer ns of world time, `capture_end_ns ==
  capture_start_ns` for an instant sensor. `timestamp_ns` and
  `timestamp_span_ns` are GONE (no alias). DVS rows carry the DVS frame's own
  window from its capture metadata (previous render -> this render), no longer
  the event stream's min/max t. **Readers — the viewer included — key on
  `capture_end_ns`**: it is the frame's render instant, one integer for every
  sensor and TrackedActors of a frame; `capture_start_ns` is the previous
  render for a DVS/IMU window. `fuse-annotate` records and `_index.json` are
  **schema 2**: `world_time` and `timestamp_ns` became `capture_start_ns` /
  `capture_end_ns`. `fuse-lidar-rgb`'s `projection.json` says
  `rgb_capture_end_ns` / `lidar_capture_end_ns`, `fuse-cam-cam`'s
  `reprojection.json` `source_capture_end_ns` / `target_capture_end_ns` (the
  joined keys); imu's `_summary.json` says `capture_start_ns_min` /
  `capture_end_ns_max`; `rsforge timestamps` compares `capture_end_ns` and
  writes `capture_end_alignment.<fmt>`. Lane outputs of an OLD capture carry
  the new names too (converted on read — capture-input §4). A frame whose
  capture time is present but unusable is contained like an undecodable
  metadata file: no row, a recorded drop, a non-zero exit.
- **2026-08-25 (later still)** — segmentation's `instances/mask/` + `instances/crop/`
  subtree is **opt-in**: it is written only when the lane is given
  `--instance-outputs`, which `run-all --outputs full` passes and `--outputs
  primary` (the default) does not. A default `segmentation-analysis` run now
  writes no `instances/` at all. The `--no-instances` flag is gone.
- **2026-08-25 (later)** — a frame whose `metadata/NNNNNN.json` will not decode
  has **no `_frame_manifest.json` row** and is a recorded drop (stage `read`) in
  the lane's `_summary.json` + non-zero exit. Previously such a file aborted the
  lane after its images were on disk and before any manifest or summary was
  written. ABSENT metadata is unchanged: the row is written with a null
  timestamp and `pose`. lidar writes no `_summary.json`, so there the drop
  surfaces as the console `DROPPED` report and the non-zero exit only. A
  manifest's `frame_count` therefore counts manifest ROWS, not files in the
  directory: on a run with such a drop it is smaller than the stream's file
  count, and a consumer that needs the file count must scan the directory.
- **2026-08-25** — fusion summaries carry the drop accounting every lane
  `_summary.json` already carried (Doctrine §4.2): each `streams.<stream>` block
  in a `fuse-annotate` `_summary.json` has `frames_dropped` (int, always present,
  `0` on a healthy run) plus `dropped_frames` (`[{frame, stage, path}]`) when it
  is non-zero, and `_index.json`'s `totals.frames_dropped` is their sum. The unit
  is a (target, frame) pair: one unreadable SOURCE frame drops once per target
  paired to it. A run that dropped anything exits non-zero.
- **2026-08-24 (later)** — `fuse-annotate` writes `_frame_manifest.json` into every
  `annotations/<stream>/` and overlay directory (§3), from metadata it already
  held — no per-frame re-read.
- **2026-08-24 (later)** — **lane outputs are now DECLARED to the viewer**: the
  provider declaration's discovery returns one group per lane output found under
  `<capture>/analysis_output/[<Actor>/]<lane>/`, with explicit streams for every
  frame-stream directory (§3), role = the directory name except
  `colorized`/`colorized_legend` → `raw_colorized`, `stems: numeric`, `fusion/`
  not scanned. The lane-dir → kind mapping is read from `run_all_analysis.SENSORS`
  at call time (flow writes `optical_flow/`). The viewer chose default semantics
  for every other role (no vocabulary lines) — its reply of 2026-08-24.
- **2026-08-24** — first published. Inventory taken against `main` @ `cfc590f`.

---

## 1. Where lane outputs live

| invocation | root |
|---|---|
| a lane CLI run directly | `<out>/` — whatever the caller passed |
| `rsforge run-all` | `<capture>/analysis_output/[<Actor>/]<lane>/` — the `<Actor>` level appears only for multi-actor captures (`run_all_analysis.py`) |
| fusion tools | `<session>/analysis_output/fusion/<tool>/` (`common/output_paths.py`) |

`analysis_output` therefore sits **inside** the capture it was computed from.
`common.sensor_discovery.discover_sensors` walks into it unless told not to;
every rsforge caller that scans a capture for sensors passes
`exclude=[<path>/analysis_output]` (fusion since 2026-08-21, the viewer
declaration since 2026-08-24), and an external consumer must do the same or it
will index rendered frames as sensors' worth of files (measured 60 s on DrvFs,
2026-08-13). The viewer declaration then reads `analysis_output` SEPARATELY, as
lane outputs: one group per `[<Actor>/]<lane>` directory whose `frames/*` (or
root-level) subdirectories are frame streams under §2's rules, scanned with a
bounded look (≤ 64 entries per candidate directory) so a 69,000-frame stream is
never listed to be recognised.

## 2. Frame streams — the guarantees

A **frame stream** is a directory of per-frame files, one frame per file.

- **G1 — numeric stems.** A frame file's stem is purely numeric, written
  zero-padded to six digits (`000123.png`), and **is the source frame number**
  — the capture's own numbering, so two streams from one capture align by
  stem. One shared parser, `common.discovery.frame_number_from_stem`; a stem
  that is not purely numeric is not a frame (Lane Doctrine §8.0, a recorded
  invariant). The exceptions are enumerated in §4 — there are no others.
- **G2 — leading underscore = not a frame.** `_frame_manifest.json`,
  `_summary.json`, `_summary.png` and any future `_*` file are metadata that
  live beside frames. `common.manifest.build_frame_index` skips them; a
  consumer counting files must skip them too (a viewer's `ordinal` rule would
  otherwise shift every key after them).
- **G3 — the manifest.** Every stream directory written by a lane in §3 marked
  *manifest: yes* carries `_frame_manifest.json`, schema 3: a header with the
  camera intrinsics once, rows `{frame_number, capture_start_ns,
  capture_end_ns, pose, files[]}`, plus the legacy `frame_map`
  (`{frame_number: filename}`) as a superset. `files[]` is ≥1 artefact per
  frame. `capture_start_ns` / `capture_end_ns` are the frame's capture window
  (RS ADR-0034; integer ns, world time; equal for an instant sensor, a window
  for DVS), copied from the capture metadata through
  `common.capture_reader`. **`capture_end_ns` is THE cross-export join key —
  the frame's render instant**, identical across every sensor and
  TrackedActors of one frame (capture-input §4, §6); `capture_start_ns`
  begins a window (== end for an instant sensor, the PREVIOUS render for a
  DVS row), so never join on it. Both keys are always present; null means
  the frame had no capture metadata. **Rows are not files** (2026-08-25): a
  frame whose capture metadata will not decode, or whose capture time is
  unusable, has NO row — it is a recorded drop, named in `_summary.json` and
  the lane exits non-zero — so a stream directory may hold a frame file with
  no manifest row, and `frame_count` counts rows. A consumer that needs the
  file count scans the directory; one that joins on `capture_end_ns` reads
  the rows.
- **G4 — streams do not all start at the same frame.** `temporal_diff` begins
  one frame late (it needs a predecessor); under `run-all` the camera lanes
  start at frame 2. Align by stem number, never by position.
- **G5 — rendered, not raw.** Lane frame outputs are images drawn as-is (PNG,
  producer-rendered). No lane output re-encodes the capture's physical units;
  units, encodings and no-hit values belong to the capture streams and are
  specified in `capture-input.md`. The two non-image frame streams (`lidar
  processed/*.npz`, `fuse-annotate annotations/*.json`) are named as such
  below.

## 3. Inventory — frame streams per lane

Paths are relative to the lane root of §1. *primary* is `run-all`'s default
output profile; a viewer will most often meet primary output.

| lane | stream dir | format | stem | in primary | manifest |
|---|---|---|---|---|---|
| depth | `frames/colorized/`, `frames/edges/`, `frames/coverage/` | png | numeric | yes | yes |
| thermal | `frames/colorized/`, `frames/colorized_legend/` | png | numeric | yes (legend skipped only by `--light`) | yes |
| scenecapture | `frames/temporal_diff/` | png | numeric (starts one frame late) | yes | yes |
| scenecapturecube | `frames/equirectangular/`, `frames/cross/`, `frames/strip/` | png | numeric | yes | yes |
| flow | `frames/colorized/` | png | numeric | yes | yes |
| segmentation | `frames/class/`, `frames/instance/`, `frames/actor/` | png | numeric | yes (`actor/` only when an actor has >1 component) | yes |
| segmentation | `instances/mask/<iid>/`, `instances/crop/<iid>/` — one dir per 6-digit instance id | png | numeric | **no** — and the whole subtree is **opt-in** (`--instance-outputs`, off by default since 2026-08-25; `run-all --outputs full` passes it, `primary` does not; measured 4.37 M files on one capture) | no |
| lidar | `sweeps/` (or `frames/` without `--per-sweep`) | png | numeric = **sweep id** in sweep mode, frame number otherwise | yes (`--report`; suppressed by `--light`) | yes — in sweep mode one PNG is expanded to one row per source frame |
| lidar | `processed/` | npz | `000123.npz`, or `sweep_000123.npz` per sweep | yes | no (`processing.json` instead) |
| dvs | `<visualizer>/` — one dir per visualizer (`polarity_frame/`, `time_surface/`, … 13 in all, 7 in primary) | png | numeric = the source event file's stem | yes (`--individual`) | yes |
| dvs | `ghost_trail/` | png | numeric | yes (`--ghost`) | yes |
| fusion `fuse-annotate` | `<Actor>/<Sensor>/annotations/<stream>/` | json | numeric | n/a (not a run-all lane) | yes (since 2026-08-24; rows from metadata already read for pairing) |
| fusion `fuse-annotate` | `<Actor>/<Sensor>/<stream>_2d/`, `_3d/`, `_2d3d/` | png | numeric | n/a | yes (since 2026-08-24) |
| fusion `fuse-lidar-rgb` | `lidar_rgb_projection/` | png | numeric | n/a | no — single-frame proof, one PNG per invocation |
| fusion `fuse-cam-cam` | `camcam_reprojection/` | png | numeric | n/a | no — single-frame proof |
| imu | — | — | no frame streams: plots and `_summary.*` only, by design | n/a | no |

## 4. The enumerated exceptions to G1

These are the ONLY outputs whose file names do not obey G1. A consumer that
sees a non-numeric stem anywhere else has found a defect, not a convention.

| output | naming | why |
|---|---|---|
| `make_grid_video --save-frames` → `<video>_frames/` | `000000.png`, **0-based video ordinal** | a video's frames are positions, not source frames |
| `dvs window` / `dvs convert` outputs | `.dvs`/`.csv`, **1-based ordinal** | re-windowed events have no source frame |
| `dvs --flat` | `000001_polarity_frame.png` (trailing visualizer suffix) | one flat folder of every visualizer; not manifest-indexable, the lane warns and skips |
| `dvs compare` | `000123_comparison.png` | a two-source composite |
| `splat-export images/` | `<Actor>_<Sensor>_000123.png`, several actors in one dir | a nerfstudio/colmap image set, not a stream |
| `splat-verify verify/` | `reproj_<Actor>_<Sensor>_000123.png` | idem |
| `splat-channels channels/` | `<channel>.npz`, one per channel | not per frame at all |
| `lidar export/` | `000123.<fmt>` or `sweep_000123.<fmt>` (fmt: ply, pcd, las, bin); `accumulated.<fmt>` under `--accumulate` | point clouds for external tools |
| `lidar` interactive `renders/`, `screenshots/` | `000123.png` / `lidar_000123_<mode>.png` | interactive `view` output, not a lane run |

Beside-the-frames files a consumer must not count as frames (G2 covers the
`_`-prefixed ones; these are the rest): `processing.json` in `lidar processed/`,
`sensor_config.json` in `dvs window` outputs, `projection.json` /
`reprojection.json` at the fusion proofs' roots, `accumulated.<fmt>` in
`lidar export/`.

## 5. Open — display hints in the files (brief Q3)

**Not committed.** In code, the viewer declaration carries a `kind` per group
and a `role` per stream, which is enough while a provider is present. A
file-level form — hints that survive with no code running — has no consumer
yet. If one appears, the home is the `_frame_manifest.json` header, with
provider-neutral field names (`display: {kind, role, label, units?, cmap?,
range?}`) as schema 3, and this page gets a dated Changes line. Until then this
section is the placeholder, not a promise.
