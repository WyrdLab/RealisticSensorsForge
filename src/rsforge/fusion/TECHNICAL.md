# Fusion — Technical Reference

Detailed description of what `fuse-annotate` writes: every file, every field, and
where each one is produced in the code.

> **Status.** This page records the output format. Its *form* is provisional — a
> later documentation effort may render this as HTML, move
> it, or restructure it. The content is what matters; the location is not settled.
> Code references name **symbols, not line numbers**, because line anchors in this
> repo have gone stale within a day of being written.
> Correction 2026-11-02: ideas.md is an agent record, archived and not in the public repository.

Covers `fuse-annotate` only. `fuse-lidar-rgb`, `fuse-cam-cam` and the splat tools
are not documented here yet; they belong as sibling sections on this page.

---

## Output Structure

```
<out>/                                  default: <session>/analysis_output/fusion/annotate/
├── _index.json                         the whole run
└── <Actor>/<Sensor>/
    ├── _summary.json                   one sensor, all its streams
    ├── annotations/<stream>/
    │   ├── 000003.json                 ONE FILE PER FRAME — the labels
    │   └── 000004.json
    └── <overlay_stream>_<draw mode>/   one folder per --draw mode: _2d (default),
        └── 000003.png                  _3d, _2d3d — the boxes drawn on the image
                                        (absent under --no-image)
```

**Every overlay folder names its rendering.** `rgb_2d/`, `rgb_3d/`, `rgb_2d3d/` —
the capture's own suffix convention for "same grid, different rendering" (`raw` →
`raw_colorized`). There is no bare `rgb/` under an output directory: until
2026-08-21 the combined rendering kept one while the two single-geometry
renderings were suffixed, so two of three said what they were and the third could
not be told from a folder of source frames by its name. A mode's path is the same
whatever else the run asked for, so `--draw 2d 2d3d` writes `rgb_2d/` and
`rgb_2d3d/` and nothing else. Source: `_overlay_dirs`.

| `--draw` | Draws | Folder |
|---|---|---|
| `2d` (default) | the 2D boxes | `<overlay_stream>_2d/` |
| `3d` | the projected 3D wireframes | `<overlay_stream>_3d/` |
| `2d3d` | both geometries on one image | `<overlay_stream>_2d3d/` |

`2d` is the default because it stays legible at the box counts a real capture
produces: measured on capture A frame 3 (33 boxes), `2d3d` visibly changes
**7.8% of the frame** on top of what `2d` already draws — 9.8% across the left
third, where the amodal tree wireframes pile up — while the 2D-only image reads
cleanly. (Instrument: pixels differing at all between the two rendered PNGs. An
earlier figure of 3.9% was the same measurement behind an unstated >12/255
threshold, which reads about 2x low.) `2d3d` is kept because it is the ONLY view that shows whether the 2D box
and the projected 3D box **agree**, which is the containment relationship this
project uses as its correctness discriminator (amodal vs modal: under occlusion
IoU collapses legitimately while containment holds). Name several modes to write
several sets from one annotation pass — the rows are computed once and each mode
is one more render.

**Why `annotations/` has a stream folder under it.** A sensor can publish more than
one image plane. The cube camera publishes six — `rgb_PosX` … `rgb_NegZ` — and each
face is a genuinely different view needing its own labels. A flat `annotations/`
would let the six faces overwrite each other. Planar sensors have exactly one data
stream, so the folder looks redundant there; it is the same rule, and it keeps a
consumer's path logic identical for every sensor kind.

**Which targets you get.** This decides which `<Actor>/<Sensor>/` folders exist
at all, and the default is narrower than it looks:

| Invocation | Targets |
|---|---|
| no target flag | **ONE** — the planar RGB camera, iff exactly one exists. Zero or several ⇒ error listing the candidates. |
| `--target-sensor NAME…` | exactly those. A named target is a contract: its guard failure is an error and exits non-zero. |
| `--all-targets` | every annotatable camera **including the source segmentation sensor**. Discovery, not contract: unusable ones are skipped and reported, exit stays zero. |
| `--list-targets` | prints candidates, streams and a sampled alignment check. Writes nothing. |
| `--source-sensor NAME` (with any of the above) | names the segmentation source (`Sensor` or `Actor/Sensor`, exactly one match, segmentation only) and bounds the rows above by its actor: `--all-targets`, the default and `--list-targets` see that actor's sensors only, and a `--target-sensor` on another actor is an error. Without it the capture must hold one segmentation sensor. |

The single-RGB default is a named convention — the human-viewable reference
modality — not a first-found pick. On the default path the run prints a notice
naming the candidates it did **not** select, because the silence was misread as
the other cameras failing (2026-08-20). `_index.json`'s `selection` field records
which of these applied. Source: `select_targets`, `_annotatable`,
`_source_scope`.

**Which stream you get.** The *data* stream is the sensor's real output, because a
label is only useful paired with the ground truth it describes:

| Sensor kind | data stream | overlay stream |
|---|---|---|
| `scenecapture` (planar RGB) | `rgb/` | `rgb/` |
| `depth`, `thermal`, `flow`, `dvs`, `segmentation` | `raw/` | `raw_colorized/` |
| `scenecapturecube` | one per face (`rgb_PosX` …) | same face |

Source: `_KIND_STREAMS`, `_expand_units`.

**Other stream folders are not annotated, by design.** `raw_colorized/` is a
*rendering* of the same instant on the same pixel grid — a box at pixel (100, 200)
is at (100, 200) in both — so a second copy would be duplicate labels free to drift
apart. The annotation geometry is stream-agnostic within one pixel grid.

**What is NOT here: masks.** No annotation field carries a mask, polygon or
run-length encoding. This output is detection-grade (boxes), not
segmentation-grade. Per-pixel labels live in the capture — `raw/` (a PNG whose
pixel value *is* the class id) and `raw_instance/` (R = class id, G+B = instance id
as uint16 LE) — and pre-cut per-instance masks come from the segmentation lane's
`instances/mask/<id>/`. Join them to these annotations on `instance_id`; it is the
same number. **Pairing hazard:** `raw_instance/` starts at frame 2 while `raw/`
starts at frame 1 (capture-input hazard 15) — match on the frame number in the
filename, never on position in a directory listing.

---

## `annotations/<stream>/NNNNNN.json` — the per-frame record

One file per frame. A header describing the frame and camera, plus an
`annotations` list holding one entry per object.

### Header fields

Source: `_frame_record`.

| Field | Type | Description | Null when |
|---|---|---|---|
| `schema_version` | int | Format version of this record. Bumped when a field's MEANING changes or a field is removed; adding a field is not a bump. Source: `SCHEMA_VERSION`. **2** since 2026-09-25 (RS ADR-0034: the two old time keys became `capture_start_ns`/`capture_end_ns`). | never |
| `frame` | int | Frame number of the TARGET sensor. Matches the filename. | never |
| `capture_start_ns` | int | Where the target frame's capture window begins, integer ns of world time (RS ADR-0034), read through `common.capture_reader`. Equals `capture_end_ns` for an instant camera; the PREVIOUS render for a DVS target. Never a join key. | never |
| `capture_end_ns` | int | The target frame's render instant. **THE join key** — to the segmentation frame (nearest within `--tolerance-ns`, default exact) and to TrackedActors (exactly: the same integer for the same frame) — not the frame number, and not `capture_start_ns`. | never |
| `tracked_frame` | int | The TrackedActors frame this instant joined to. | no tracking data joined |
| `image_size` | [int, int] | `[width, height]` of this stream's image plane. | never |
| `source_sensor` | str | The segmentation sensor the labels came from. | never |
| `target_sensor` | str | The sensor being labelled. | never |
| `target_actor` | str | Actor owning the target sensor. | never |
| `target_stream` | str | Data stream folder (`rgb`, `raw`, `rgb_NegX` …). | never |
| `overlay_stream` | str | Stream the overlay PNG was drawn on. | `--no-image` |
| `alignment` | str | `identical` (target shares the segmentation camera's viewpoint) or a non-aligned state. Decides which box path runs. | never |
| `camera` | dict | `intrinsics` (`fx`, `fy`, `cx`, `cy`) + `extrinsics_4x4` (16 floats, row-major, translation in the LAST ROW). Makes the directory self-describing. | combined cube views (no single camera) |
| `source_frame` | int | Segmentation frame that supplied the labels. | metadata-only path |
| `timestamp_delta_ns` | int | Gap between source and target instants; `0` under the default exact-match tolerance. | metadata-only path |

### Annotation row fields

One row per object. **Both paths emit ALL keys** — what a path cannot know is
`null`, never absent. Source: `_ROW_KEYS`, `_metadata_rows`, `_project_actor_box`.

| Field | Type | Description | Null when |
|---|---|---|---|
| `instance_id` | int | Per-component instance id. **The same number encoded in `raw_instance`'s G/B channels** — the join key to pixel masks. | never |
| `actor_name` | str | Owning actor. `"(unknown)"` for a raster id absent from `instance_map`. Source: `UNKNOWN_ACTOR`. | never |
| `component_name` | str | The component this instance IS — under schema 2 an instance is a component, not a whole actor (`StaticMeshComponent0`, `Blocks`, `Cylinder`). Published so the drawn label is computable from the exported file rather than from a lookup only the annotator can do. | a raster id absent from `instance_map` (the class id comes from the raster; the component name cannot) |
| `class_id` | int | Semantic class id, from the capture's own palette. **Capture-specific** — palettes have renumbered between captures hours apart. | never |
| `class_name` | str | The palette's name for `class_id`. | never |
| `bbox_2d` | [x0,y0,x1,y1] int | Box CLIPPED to the image. On a raster row this is drawn around visible PIXELS; on a metadata row it is the projected 3D box. | object projects entirely off-screen |
| `bbox_2d_unclipped` | [float×4] | The projected box BEFORE image-bounds clipping (after near-plane clipping). **Amodal on both paths.** Source: `obb.project_obb`. | no projection available |
| `truncated` | float 0–1 | Fraction of the unclipped box area lying outside the image. KITTI's `truncated`, same meaning. | no projection available |
| `in_frame_fraction` | float 0–1 | `1 - truncated`. How much of the object is on screen. Source: `_in_frame_fraction`. | as `truncated` |
| `occluded` | always null | **Not computed in schema 1**, deliberately — see the note below. | always |
| `pixels` | int | Visible pixel count for this instance in the segmentation raster. | metadata-path rows (no raster) |
| `bbox_fill` | float 0–1 | `pixels ÷ bbox_2d area`. An unoccluded cube fills ~0.59 of its own box — this is NOT an occlusion measure. | as `pixels` |
| `image_fraction` | float 0–1 | `pixels ÷ (width × height)`. How much of the PICTURE this object covers. Source: `_image_fraction`. | as `pixels` |
| `distance_cm` | float | **Euclidean range**, camera origin → `box_3d` centre, in centimetres. Source: `_distance_cm`. | no `box_3d` |
| `bbox_2d_source` | `"raster"` \| `"metadata"` | Which path produced `bbox_2d`. Distinguishes a modal (visible-pixel) box from an amodal (projected) one. | never |
| `box_3d_source` | `"metadata"` \| null | Which path produced `box_3d`. | no 3D box |
| `box_3d` | dict | World-frame oriented box: `frame` (`world_ue_cm`), `center`, `extent`, `rotation_pyr`. Built from the frame's OWN pose and scale — scale animates. Source: `_project_actor_box`. | no tracking join, a sheared-component self-check rejection, or (raster rows) an actor or part TrackedActors lists as removed: that row keeps `bbox_2d`, `pixels`, `bbox_fill` and `image_fraction` (`--draw 2d` still draws its pixel box) and its projected fields are null — `box_3d`, `box_3d_source`, `corners_2d`, `bbox_2d_unclipped`, `truncated`, `in_frame_fraction`, `distance_cm` (capture-input §6a `removed`, RS ADR-0054) |
| `corners_2d` | [[u,v]×8] | The 3D box's eight corners projected to pixels. | box straddles the near plane (no valid pixel) |

**Three semantics traps** — modal-vs-amodal mixing on raster rows, `distance_cm`
not matching the depth lane, and `in_frame_fraction` saturating on very large
objects — are documented in `README.md`'s `fuse-annotate` section. Read them before
consuming these fields; they are the difference between using this data and
misreading it.

**Why `occluded` is null.** A zero-pixel object cannot be distinguished from a
never-rendered one: the capture contract records `BP_Fork_Lift_C_0`'s `PalletMesh`
sitting on a *visible* actor and rendering in 0 of 447 frames on the `series0`
capture, where 1389 of 1427 instances never appear in any raster. Partial occlusion
needs an unoccluded silhouette reference that does not exist, and `bbox_fill` is not
a substitute. A wrong `occluded` is worse than an honest null. The reasoning is
force-commented at `_ROW_KEYS`.

---

## `_summary.json` — one per sensor

Written per `<Actor>/<Sensor>`. Source: the `by_sensor` block in `run_annotate`.

| Field | Type | Description |
|---|---|---|
| `target` | str | Qualified `<Actor>/<Sensor>`. |
| `actor`, `sensor`, `kind` | str | The target's actor, sensor name, and discovered kind. |
| `session_dir`, `source_dir`, `target_dir` | str | Absolute paths — machine-specific, stripped from goldens. |
| `source_sensor` | str | Segmentation sensor supplying the labels. |
| `tolerance_ns` | int | Join tolerance used; `0` = exact-instant match. |
| `filters` | dict | Filters actually applied. `classes`, `exclude_classes`, `actors`, `exclude_actors`, `instances`, `components` are the **raw tokens** the caller passed, comma-split — the meaning they have always had. Each gains a `<name>_resolved` sibling: the published **mirror of what `_keep` tests**, i.e. `sorted()` of that exact set, with patterns and ranges already expanded. A pattern alone is unreadable six months later; the expansion alone hides that a pattern was used. The class sets carry both the stringified id and the name of each resolved class (`_keep` tests both). When a dimension could not be validated the sets hold the raw tokens, so `*_resolved` mirrors those — no special case (`instances_resolved` still holds ints there: an unvalidatable id token is cast, because `instance_id` is an integer on every row and a string would match nothing). Plus `min_pixels`, `min_bbox_area`. |
| `streams` | dict | One entry per data stream — the table below. |

### Per-stream statistics (`streams.<stream>`)

| Field | Type | Description |
|---|---|---|
| `status` | str | `ok`, `skipped`, or `error`. |
| `alignment` | str | Viewpoint relationship to the segmentation camera. |
| `box_source` | str | Path actually used: `raster` or `metadata`. |
| `image_size` | [int, int] | This stream's pixel grid. |
| `frames_available` | int | Frames the target publishes. |
| `frames_processed` | int | Frames that produced a record. |
| `frames_skipped` | int | Frames with no joinable instant within tolerance. |
| `annotations` | int | Total rows written across all frames. |
| `per_frame_counts` | dict | Frame → row count. **Keys are STRINGS** (JSON has no integer keys) and the file is written with `sort_keys=True` for byte-determinism, so they read `"10", "100", "101", "11"` — alphabetical, not numeric. The source dict IS sorted numerically; the writer re-sorts it. **Convert keys to int before sorting.** |
| `instances` | dict | Roster of every instance seen, with actor and class. |
| `rows_culled_behind` | int | Objects dropped: entirely behind the camera's near plane. |
| `rows_culled_offscreen` | int | Objects dropped: in front, but zero area inside the image. |
| `rows_culled_absent` | int | Objects dropped: not present at that frame — outside their `instance_map` `periods`/`tracked_frames`, or (metadata path) an actor or part TrackedActors lists as removed (capture-input §6a `removed`, RS ADR-0054). A removed object on the RASTER path is not dropped: see `box_3d`. |
| `overlay_missing` | int | Frames whose overlay source image was ABSENT. Not a drop — discovery never enumerated the file (Doctrine §4.2). |
| `frames_dropped` | int | (target, frame) pairs that produced no output because a PNG was PRESENT and would not decode. Always present, `0` on a healthy run. `stage: read` = the segmentation raster failed, so the rows are lost for every target paired to that source frame and no annotation JSON is written; `stage: render` = the target's own overlay source failed, so the annotation JSON stays and only the overlay is lost. |
| `dropped_frames` | list | `[{frame, stage, path}]`, **present only when `frames_dropped` is non-zero** — the Doctrine §4.2 shape, written by `DropLedger.as_summary`. `frame` is the TARGET frame; `path` the file that would not decode. |
| `overlay_stream` | str | Stream the overlay was drawn ON; null under `--no-image`. The images are written to `<this>_<draw mode>/`, one folder per requested mode — see `_index.json`'s `draw`. |

Culled objects get **no row**. A fully occluded object likewise gets no row on the
raster path — the label file lists what the camera could see.

---

## `_index.json` — one per run

Source: the `index` block in `run_annotate`.

| Field | Type | Description |
|---|---|---|
| `schema_version` | int | As the per-frame record. (The file is dumped `sort_keys=True`, so it is not first *in the file*.) |
| `session_dir`, `source_dir` | str | Absolute paths. |
| `source_sensor` | str | Segmentation sensor used as the label source. |
| `selection` | str | How targets were chosen: `default-rgb`, `explicit`, or `all-targets`. |
| `box_source` | str | Requested box path (`auto`, `raster`, `metadata`). |
| `draw` | list | Requested overlay renderings (`2d`, `3d`, `2d3d`), in the order asked. Each names a folder: `<overlay_stream>_<mode>/`. |
| `label` | list | `--label` fields used to draw the overlay labels; `[]` means the default, which is the literal field list `actor_name class_name`. So a published overlay set says what drew it. |
| `mask_tint` | bool | Whether `--mask-tint` alpha-blended the instance mask under the boxes. |
| `tolerance_ns` | int | Join tolerance. |
| `filters` | dict | As `_summary.json`. |
| `class_list` | list | **The capture's own palette** — every `class_id`, `class_name`, `color_rgb`. Copied from that capture's `sensor_config.json`, never from a constant, so an export directory is self-describing and a consumer can build a label map without reading the capture. Source: `capture_class_list`. |
| `partial` | bool | `true` when `--start-frame` or `--limit` NARROWED some target's frame set — emptying one counts, and is the most narrowed a frame set can get — i.e. this tree is a slice, not the whole capture. Taken from the slice itself, per target, not from comparing `frames_processed` to `frames_available`: a dropped frame also makes those differ and a drop is not a narrowed frame set. Always written. |
| `frame_range` | list \| null | `[first, last]` over the frames that actually produced a record, across every target; `null` when the run produced none. Always written. |
| `targets` | list | One entry per target stream — same statistics as `_summary.json`'s per-stream block, plus `target_stream`. A skipped target carries a `reason`. |
| `totals` | dict | `targets_ok`, `targets_error`, `targets_skipped`, `annotations`, `frames_dropped` — the last being the sum of every stream's `frames_dropped`. The CLI exits `EXIT_DROPPED_FRAMES` (1) when it is non-zero, so an incomplete run is never reported as `ok` by run-all. A read that RECOVERED on retry prints `RECOVERED ...` and is not a drop: no data was lost, so the run exits 0. |

**`_index.json`'s presence IS the completion marker.** It is the last file
`run_annotate` writes — after every annotation record, every overlay, every
`_summary.json` and every `_frame_manifest.json` — so a tree that has one is a
tree whose run reached the end. There is no `_COMPLETE` sidecar to keep in sync
with it, and adding one would only create a second thing that can be stale.

`fuse-annotate --check <out_dir>` is how to ask. It reads the tree, writes
nothing, prints one line per finding and then `complete` or `INCOMPLETE`, and
exits 0 only when complete:

| Finding | Line | Fails? |
|---|---|---|
| `<out_dir>` is not a directory | `not a directory: <path>` | yes |
| no `_index.json` | `incomplete: no _index.json (the run did not finish)` | yes |
| `_index.json` exists and will not parse (the write is not atomic) | `incomplete: _index.json unreadable (truncated write?)` | yes |
| an `ok` target's `annotations/<stream>/` holds fewer numeric-stem records than its `frames_processed` | `<target>: annotations/<stream> holds N of M records` | yes |
| the index says `partial: true` (a slice — `frame_range`) | `partial: covers <first>–<last>`, or `partial: covers nothing` when the slice emptied every target | yes |
| a target with `status: "error"` | `<target>: error — <reason>` | **no** |
| a target with a non-zero `frames_dropped` | `<target>: N frame(s) dropped — see _summary.json` | **no** |

The last two are **information, not a verdict**. That run already exited non-zero
— `1` for a failed named target, `EXIT_DROPPED_FRAMES` for a drop — and the tree
it left is an accurate record: the index names the failure and every file it
promises is on disk. A `skipped` target is not reported at all; discovery
declining a target it cannot use is routine, not a run event. A tree holding MORE
records than the index counts is not flagged either — a slice writes frame-keyed
files into a shared tree while its index describes only the slice. The drop count
is read from the index's own target record, not from a second read of
`_summary.json`: one dict carries the ledger's summary into both files. As a
READER of trees past runs wrote, `--check` tolerates a `frames_dropped` that is
absent — it only reached the index record in `1d2d28c` (2026-08-25), so an index
written before that has none. The writer never omits it. Source: `check_output`.

---

## Slicing a run — `--start-frame` / `--limit`

`--start-frame N` skips target frames numbered below `N`; `--limit N` then takes
the first `N` of what is left. Both are in **target frame numbers** — the numbers
the output files are keyed by — the same convention as every lane's own
`--start-frame`. One rule, one function (`_slice`), applied identically on all
three prepare paths (raster pairs, metadata joins, combined-view joins); the
truncation used to be three copies, and a copy applied on one path and forgotten
on another is invisible to a test that exercises a single path.

**A slice is not a resume, and the tree says so.** The per-frame files are keyed
by frame number, so a second slice's records drop into the same tree without
colliding with the first's. Everything the run writes at the END does not
compose that way: `_summary.json`, `_index.json` and every `_frame_manifest.json`
describe **only the frames of the slice that wrote them**. Two slices therefore
do not merge into one tree that describes their union — the last one's closing
files simply overwrite the first's and describe half the records on disk. That is
exactly why the index records `partial: true` and `frame_range`, and why
`--check` reports `partial: covers a–b` and refuses `complete`: a consumer that
took a slice for a whole capture would be wrong in the one way that command
exists to prevent.

A true resume — enumerate ALL frames, skip the work for those whose outputs
already exist, and write closing files that describe the whole run — is a
different feature (idea I071), deliberately not built here.

**A slice that leaves a target with no frames fails**, in the shape the empty
frame set already had (`no target frame joins TrackedActors on capture_end_ns`): the
prepare step raises `SliceEmptied`, and the router decides error-vs-skip by
explicitness — a NAMED target that ends up empty is an error and exits 1, a
discovery-selected one is skipped and reported. The *skip* is why the exception
is typed: skipping is routine and exits 0, so `--all-targets --start-frame 99`
would otherwise publish an EMPTY tree whose index said `partial: false` and which
`--check` called `complete` — the "looks populated" lie in its smallest costume.
The router therefore also sets a run-level flag, so an emptied slice writes
`partial: true` with `frame_range: null` and `--check` reports
`partial: covers nothing`. A slice may not produce a tree that calls itself
complete.

---

## Overlay labels

**`--label FIELD[,FIELD...]`** picks what is drawn beside each box, joined with
`/`. Valid fields — all of them published row fields, which is the point:
`actor_name`, `component_name`, `class_name`, `class_id`, `instance_id`. An
unknown name fails loud and lists the valid ones. Source: `overlay_label`,
`_validate_label_fields`.

**One rule, no modes: the list is always literal.** The fields are joined with
`/` in the order given, on every row. With no flag the list is
`actor_name class_name`, applied by the same code path — so `--label
actor_name,class_name` and no flag at all produce the identical string, and there
is no default-only branch left to diverge. An empty or missing field is skipped
rather than drawn as `"None"`; if every selected field is empty the label falls
back to `inst_<instance_id>`.

**Why the class and not the component.** Schema 2 makes an instance a
*component*, so an actor's parts would otherwise all draw the same string:
measured on capture A, **618 of 808 actors** own more than one component, and
their sibling boxes all read the identical actor name. `actor_name/class_name`
tells those siblings apart — `Cylinder_0045/Block_Wood` beside
`Cylinder_0045/Cylinder_30B` — while staying readable on the single-component
majority of other captures.

**That safety is a CAPTURE property, and it is guarded.** `actor/class`
disambiguates siblings only while no two components of one actor carry the same
class. Measured on capture A (2026-08-21): of the 618 multi-component actors,
**zero** have a class collision. Nothing in the capture format promises that — an
actor with two `Block_Wood` components is perfectly legal, and would silently draw
duplicate labels again. What the guard actually covers, precisely: it asserts the property on the
`SeriesMultiComponent` **fixture** (12 of its 30 actors are multi-component, so
the check has something to bite on), so it catches a fixture that drifts and a
future refactor that reintroduces a colliding one —
`tests/test_fusion_annotate.py::test_no_two_components_of_one_actor_share_a_class_name`.
It does **not** run against your capture, and nothing does: a real capture whose
actor owns two same-class components would draw duplicate labels and redden
nothing. Check it with `--label actor_name,component_name`, which is
unambiguous by construction.

`component_name` remains a published row field and remains selectable — `--label
actor_name,component_name` draws it on every row. It is the label DEFAULT that
stopped using it, not the data.

**A conditional default used to live here.** Until 2026-08-21 the default
qualified the actor name to `actor/component` only for actors owning more than one
registered component — the segmentation lane's own rule
(`segmentation/renderers/frames.py::instance_label`), which fusion matched. The
owner replaced it with the literal list above. That rule, its
`_multi_component_actors` derivation, the frozenset it shipped on every overlay
job, and the seg-lane cross-check test were all **deleted** rather than left
unused: with a literal default nothing consulted them. The seg lane keeps its own
conditional rule, which is still correct there.


**Overlay PNG bytes are not golden-pinned** (`_fingerprint` covers the index, the
summaries, the annotation JSON and the file tree), so label behaviour is verified
by unit tests against `overlay_label` directly, not by the characterization
goldens.

> **If you hand-compare overlay PNGs across two revisions, run both from the
> project root.** `uv run` resolves its environment from the CURRENT DIRECTORY, so
> a comparison launched after `cd`-ing into a scratch directory silently renders
> the second half under a *different* venv — different matplotlib, different
> bytes. The symptom is that EVERYTHING differs, which reads as a real
> regression; the fix is to keep the cwd fixed and vary only `PYTHONPATH`. Cost
> the 2026-08-20 review a false reject before it was caught.

---

## Filters

All filters are validated against the capture's own palette and `instance_map`
**before any per-frame work** — an unknown name exits non-zero and lists the valid
ones, rather than silently producing an empty dataset. A valid class with zero
instances in this capture is not an error. **Every bad token in one flag is
reported together**, in one message shape shared by both flags — literals, globs
and ranges alike — so three typos cost one run, not three. Source:
`_validate_filters`, `_miss_report`, `capture_class_list`.

A palette whose class names are **purely numeric** (`--classes 10` unreadable
against class id 10) or **empty** (an empty name matches every row with a missing
`class_name`, widening the filter instead of narrowing it) is rejected the moment a
class filter is used. Neither is present in either known palette.

**Three token shapes, one universe each.** Before 2026-08-20 there was no
id-vs-name rule at all: validation built a flat `valid_ids | valid_names` and
`_keep` tested every token against BOTH the stringified class id and the class
name. That was accidental, and it leaves `1*` unanswerable — id 1? ids 10-19? any
name starting `1`? A token's SHAPE now decides, and each shape reaches exactly one
universe:

| Token | Read as | Universe |
|---|---|---|
| `^\d+$` (`10`) | an exact class **ID** | ids only |
| `^\d+-\d+$` (`1-7`) | an inclusive class **ID range** | ids only — there is no name range |
| anything else (`Tree`, `Tree*`) | a **NAME**; a **glob** if it holds `*` `?` `[`, else a literal | names only — there is no id glob |

So a class literally named `1-7` is NOT what `--classes 1-7` selects, and `1*`
cannot pick up id 1 or ids 10-19.

**Each flag reaches only the universes its column has.** The shapes above are the
whole vocabulary; which of them a flag accepts follows from what its row field
actually is:

| Flag | Row field | Accepts |
|---|---|---|
| `--classes`, `--exclude-classes` | `class_id` + `class_name` | id, id range, name, name glob |
| `--actors`, `--exclude-actors` | `actor_name` | name, name glob |
| `--components` | `component_name` | name, name glob |
| `--instances` | `instance_id` | id, id range |

**`--actors` / `--exclude-actors` / `--components` have no id form at all** — an
annotation row carries `actor_name` and `component_name` and no id for either — so
every token there is a name: a numeric one is just a name, and `1-7` is a name
too. **`--instances` is the mirror image**: `instance_id` is a number and nothing
else, so `--instances Blocks` and `--instances 1*` are usage errors, not empty
selections. **The NAME half is one implementation**: `_resolve_name_tokens` serves
`--actors`, `--exclude-actors` and `--components`, so a change to the name rule
cannot apply to one of them and miss the others — verified by sabotage, where
widening its universe reddened the actor guards and the component guard together.
**The ID half is deliberately two**: `_resolve_class_tokens` also carries a name
universe and a palette, while `_resolve_instance_tokens` is ids only, so their
range expansions are separate code and a change to one does *not* redden the
other (sabotaging the instance range reddened instance tests alone). Each has its
own range guards; do not read the shared-name property as covering ids.

**Commas split first.** `--classes 1-7,10 Tree*` is three tokens (`1-7`, `10`,
`Tree*`); the split happens before classification, so a comma never has to mean
anything to the shape rules.

**Strict literals, lenient patterns — a deliberate asymmetry.** A literal name or
id is a **contract**: it must exist, and a typo exits non-zero (the
silent-empty-dataset defect this validation exists to kill). A pattern or range is
a **query**: `1-7` against a palette missing ids 3 and 5 selects the five that do
exist, and that is a success, not a partial failure. A pattern or range matching
**zero** entries still fails loud, naming the pattern and its count — a pattern no
capture matches is a typo wearing a wildcard (owner's call, 2026-08-20: "if it
returns none we can still fail as before"). This asymmetry reads like a bug and
will attract a "fix"; it is pinned by
`tests/test_fusion_annotate.py::test_an_id_range_is_inclusive_at_both_ends_and_tolerates_gaps`
and force-commented at `_resolve_class_tokens`.

**A purely-numeric class NAME is rejected** the moment a class filter is used: with
one in the palette, `--classes 10` cannot be told from class id 10 and no rule can
pick. Neither known palette has one (0 of 20 on series0, 0 of 29 on CARLA), so this
costs nothing today and cannot misfire silently later.

**Expansion is printed, never silent.** Every pattern and range prints one note
saying what it selected — `--actors Cylinder_00* -> 56 actors: …` — capped at 30
names. `--actors 'Cylinder_00*'` quietly selecting 56 actors is the same silent
over-selection this tool fails loud about everywhere else. On an annotation RUN
these notes are suppressed by `--quiet`, like the other run notices; `--dry-run` is
a report and prints them regardless (`--quiet` does not apply to it). A printed
NOTICE, never a prompt: the harness runs `main()` in-process and `run-all` pipes
stdout, and a prompt on a lane CLI's default path hangs both.

`_keep` never learns any of this — expansion happens at validation and `_keep`
receives plain resolved sets, keeping its exact-membership tests.

**Actor vs class — they are different axes, and the difference bites.** An *actor*
is the Unreal scene object (`instance_map.json`'s `actors[]`: `actor_id`,
`actor_name`, transform, bounds). An *instance* is one labeled **component** inside
it, and the instance id is what the raster's G/B channels carry. Class lives on the
**component**, not on the actor. Measured on the 2026-08-20 `series0` capture: 808
actors own 1427 instances, and **618 of those actors span more than one class** —
`Cylinder_extra_223` carries a `Block_Wood` component and a `Cylinder_30B` one, and
`Vehicle_run1` carries `ForkLift` + `ForkLiftForks` + `Pallet`. So one class spans
many actors (781 of them have a `Cylinder_30B`), and one actor spans many classes.
`--classes` therefore cannot isolate a single object, and `--actors` alone keeps
every component of that object.

**How the flags compose** — `_keep` is a chain of early returns:

| | |
|---|---|
| across flags | **AND** — a row must survive every one |
| within one flag | **OR** — any listed name matches |
| order | `--min-pixels` → `--min-bbox-area` → `--exclude-actors` → `--exclude-classes` → `--classes` → `--actors` → `--instances` → `--components` (a reading aid, not an observable — see below) |
| precedence | an excluded row is dropped whatever the allow-lists say — an exclusion beats an inclusion |

**The order in that table describes the code, not a behaviour you can test.**
Every branch in `_keep` either returns `False` or falls through; nothing returns
`True` early. So moving a check changes no result, and the "excludes run first"
line is a description of how the function reads, not a property any test can pin
— measured, by moving both new allow-lists above every exclude and watching all
132 tests stay green. What IS observable, and is guarded, is the outcome: naming
a row in an allow-list cannot rescue it from an exclusion.

Isolating one part of one object is therefore `--actors Vehicle_run1 --classes
ForkLift`, which needs no special logic — the AND already does it. Verified on the
capture: `--actors SM_TreeWind --classes Tree` keeps that row; `--actors SM_TreeWind
--classes Fence` is empty; `--actors SM_TreeWind --exclude-actors SM_TreeWind` is
empty.

**`--instances` — the only unique per-object identity.** `instance_id` is the
number the raster's G/B channels carry, one per component, and it is the only
column that addresses exactly one object: `actor_name` covers every component of
one actor (618 of capture A's 808 own several) and `component_name` is a role name
that repeats across actors (`Blocks` names hundreds of distinct objects there).
Ids and inclusive ranges only, validated against `instance_map`'s registered ids —
an unknown id or a range matching zero registrations fails loud, a range with gaps
is a success (the same strict/lenient asymmetry as the class side). `--instances
540,1424` is two objects; `--instances 540-543` is four.

**`--components` — a KIND of part, scene-wide.** The component is the mesh inside
the actor (`StaticMeshComponent0`, `Blocks`, `SM_Fork`); its name is a role that
recurs, so this selects that role across every actor at once. Names and globs,
validated against the set of `component_name` values in `instance_map`. A row
whose `component_name` is **null** — a raster id the map does not carry, where the
class id came from the raster and the component name could only have come from the
map — is never selected: it has no name to match, and matching it on the empty
string would widen the filter instead of narrowing it. There is no component-side
sentinel to filter those rows by name, deliberately. Reach them through the ACTOR
side instead: an unmapped raster id is labelled `(unknown)`, so `--actors
'(unknown)'` keeps exactly those rows and `--exclude-actors '(unknown)'` drops
them — quoted, because the shell would otherwise eat the parentheses. (`(unknown)`
is the literal string on the row; `UNKNOWN_ACTOR` is the Python constant holding
it and is **not** a token the flag accepts — passing it raises "no such actor".
Nor can `--instances` reach these rows: it validates against `instance_map`'s
registered ids, and an unmapped instance is by definition absent from there.)

Both are ordinary allow-lists: they AND with everything else, excludes still run
first and win, their expansions are printed, `--dry-run` reports them, and
`_index.json`/`_summary.json` record `instances`/`components` plus their
`*_resolved` mirrors exactly like the existing four. Neither has an
`--exclude-` counterpart. Source: `_resolve_instance_tokens`,
`_resolve_component_tokens`, `_keep`.

Filtering removes rows, which also removes their boxes from the overlay images.

**`--dry-run`** resolves the filters, prints what they select, writes nothing and
exits 0: every pattern's expansion, the surviving palette classes (id, name,
registered instance count — a class with zero is still listed, the `Truck` case),
the surviving actors (count, and every name — uncapped, unlike the fail-loud
listings: telling a reader already running `--dry-run` to "see `--dry-run`" is no
advice, and the full expansion is what this report is for), and the total
registered instances selected. Two actor counts appear and they answer different
questions: how many actors passed the ACTOR filters, and how many of those own an
instance that also survived the CLASS filters. **Every filter flag is resolved and
listed**, the two per-component ones included — a filter missing from the report is
a filter the reader cannot see was applied. Source: `dry_run_filters`, which runs the selection
through `_keep` itself rather than re-deriving the rule — a dry run that disagrees
with the run it previews is the one defect this cannot have.

**A dry run reports REGISTERED counts, never rendered ones.** It decodes no raster,
so it cannot say how many boxes a run will write, and it says so in its own output.
Per the capture contract, this capture family renders only a fraction of its
registered instances (1389 of 1427 `series0` instances appear in no raster at all);
a dry run implying box counts it cannot promise would be worse than no dry run.

**`--list-classes`** prints what the CLASS filters will accept: every palette class
with its registered instance and actor counts. Writes nothing. Source:
`list_filterable`. It does not list actor or component names, nor instance ids —
808 actors and 1427 ids are not lists a human browses; those are copied out of an
annotation row, and the printed footer says so.
It lists the whole palette; `--dry-run` answers the narrower "what does THIS filter
set select?".

**Three tiers disagree, and only two are cheap.** On the 2026-08-20 `series0`
capture: **20** classes in the palette, **10** of them with registered instances
(1427 across 808 actors), and — per the capture contract for that same capture
family — only a small fraction of those instances ever appear in any raster.
`--list-classes` reports the first two, one JSON read each. It does **not** report
"which classes actually render": that needs decoding every instance PNG, and
inferring it from the map would repeat the error the contract warns about —
presence in the map does not imply visibility. So a class listed with instances
can still yield zero boxes, and that is not a bug.

**Palettes are per-capture.** `series0` has a 20-class palette (`Cylinder_30B`,
`Block_Wood`, `ForkLift`, `Pallet` …) where `Truck` is id **9** and `Car` id
**10**; the SimpleScene capture has the 29-class CARLA palette where the same two
names are **15** and **14**. Never carry ids between captures — read them from the
capture, or from `--list-classes`.

**Fail-loud messages are capped** at 30 names before eliding to a count. Both known
palettes print in full; an 808-actor list does not. Measured 2026-08-20: before the
cap, one typo'd `--exclude-actors` produced a 15,823-character error.

---

## See also

- `README.md` — commands, the output-location convention, and the three semantics traps.
- `docs/contracts/capture-input.md` — the capture format these labels are derived from.
