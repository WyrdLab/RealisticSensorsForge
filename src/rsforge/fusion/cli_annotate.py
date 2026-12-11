"""CLI for segmentation-derived box annotation: ``rsforge fuse-annotate``."""
from __future__ import annotations

import argparse
import sys

from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES, FrameDecodeError
from rsforge.common.output_paths import resolve_fusion_output
from rsforge.fusion import annotate
from rsforge.fusion.annotate import run_annotate
from rsforge.fusion.annotate_listing import (dry_run_filters, list_filterable,
                                             list_targets)


def _print_filterable(info: dict) -> None:
    """Print what the class filters will accept, and where the other flags' names live."""
    print(f"Source: {info['source_sensor']}   "
          f"palette {info['palette_size']} classes · "
          f"{info['instance_count']} registered instances · "
          f"{info['actor_count']} actors")
    print()
    print(f"  {'id':>4}  {'class_name':<24} {'instances':>9}  {'actors':>6}")
    for c in info["classes"]:
        mark = "" if c["instances"] else "   (none in this capture)"
        print(f"  {c['class_id']:>4}  {c['class_name']:<24} "
              f"{c['instances']:>9}  {c['actors']:>6}{mark}")
    print()
    print("  --classes / --exclude-classes accept a NAME, an ID, an inclusive ID")
    print("  RANGE (1-7), or a name GLOB (Tree*) from this table. Ranges are")
    print("  id-only, globs are name-only; commas separate tokens (1-7,10).")
    print("  A class with no instances is a valid (empty) query, not an error.")
    print("  REGISTERED IS NOT RENDERED: an instance in the map may never appear")
    print("  in any raster, so a class listed here can still yield zero boxes.")
    print("  --actors / --exclude-actors take actor NAMES (--dry-run lists the")
    print("  selected ones), --components takes component NAMES with globs, and")
    print("  --instances takes instance IDS and inclusive ranges, never names.")
    print(f"  All of them live in {info['source_sensor']}/instance_map.json "
          f"({info['actor_count']} actors,")
    print(f"  {info['instance_count']} ids) — which is where a fail-loud message "
          "sends you too.")


def _print_dry_run(info: dict) -> None:
    """Print what --dry-run resolved to. Writes nothing; the point is to say so."""
    print(f"Source: {info['source_sensor']}   "
          f"palette {info['palette_size']} classes · "
          f"{info['instance_count']} registered instances · "
          f"{info['actor_count']} actors")
    for note in info["notes"]:
        # An elided expansion note carries the fail-loud hint "(see --dry-run)",
        # which is no advice to someone already running --dry-run — and here the
        # full expansion IS printed below (F7).
        print(f"note: {note.replace('(see --dry-run)', '(listed in full below)')}")
    print()
    print("Filters requested:")
    for flag, key in (("--classes", "classes"),
                      ("--exclude-classes", "exclude_classes"),
                      ("--actors", "actors"),
                      ("--exclude-actors", "exclude_actors"),
                      ("--instances", "instances"),
                      ("--components", "components")):
        req = info["filters"][key]                 # RAW tokens, comma-split
        print(f"  {flag:<18} {req if req else '(none)'}")
    print(f"  {'--label':<18} "
          f"{info['label'] if info['label'] else '(default: actor_name class_name)'}")
    print()
    print(f"Classes selected: {len(info['classes'])} of {info['palette_size']}")
    print(f"  {'id':>4}  {'class_name':<24} {'instances':>9}  {'actors':>6}")
    for c in info["classes"]:
        # "no SELECTED instances" — the class is in the palette and passed the
        # class filters; what it has none of is instances surviving the whole
        # filter set (an --actors, --instances or --components filter alone can
        # empty a class).
        mark = "" if c["instances"] else "   (no selected instances)"
        print(f"  {c['class_id']:>4}  {c['class_name']:<24} "
              f"{c['instances']:>9}  {c['actors']:>6}{mark}")
    print()
    actors = info["actors"]
    asked = info["filters"]["actors"] or info["filters"]["exclude_actors"]
    if not asked:
        # 808 names nobody filtered on is noise, not information.
        print(f"Actors selected: all {info['actor_count']} (no actor filter)")
    else:
        print(f"Actors selected: {len(actors)} of {info['actor_count']}")
        # UNCAPPED, unlike every other listing here: "and 26 more (see
        # --dry-run)" is useless advice to someone already running --dry-run,
        # and showing the full expansion is what this report is FOR (F7).
        for name in actors:
            print(f"  {name}")
    print()
    # Two actor numbers, two questions — spelled out, because adjacent
    # unexplained counts read as a bug (F15): the line above counts actors that
    # PASSED THE ACTOR FILTERS; this one counts how many of those actually own a
    # selected instance, which every PER-INSTANCE filter can reduce further —
    # --classes, and since 2026-08-21 --instances and --components too.
    print(f"Registered instances selected: {info['instances_selected']} of "
          f"{info['instance_count']} (after the class, instance and component "
          f"filters), held by "
          f"{info['actors_with_selected_instances']} of the "
          f"{len(actors)} selected actor(s)")
    print()
    # The one thing this report must not be read as promising.
    print("  THESE ARE REGISTERED COUNTS. Rendering was NOT checked: no raster")
    print("  was decoded, so this does not say how many BOXES a run will write.")
    print("  An instance in the map may appear in no frame at all.")
    print("  Nothing was written.")


def _print_targets(rows: list[dict]) -> None:
    if not rows:
        print("no annotatable targets found")
        return
    w = max(len(r["target"]) for r in rows)
    for r in rows:
        streams = ""
        if r.get("data_stream"):
            streams = (f"data={r['data_stream']}/ ({r.get('data_frames', '?')} frames)  "
                       f"overlay={r['overlay_stream']}/")
        line = f"  {r['target']:<{w}}  {r['kind']:<16}  {streams:<52}{r['status']}"
        print(line.rstrip())
        if r.get("detail"):
            print(" " * (w + 22) + f"  ^ {r['detail']}")


def main() -> None:
    """Run ``rsforge fuse-annotate``: segmentation boxes onto other cameras.

    ``--check OUT_DIR`` reads an output tree instead of a capture and prints
    ``complete`` or ``INCOMPLETE`` last (exit 0 or 1). ``--list-classes``,
    ``--dry-run`` and ``--list-targets`` print and write nothing. Otherwise
    the flags go to :func:`~rsforge.fusion.annotate.run_annotate` and a line
    per target is printed. A flag error exits 2 through argparse (no
    ``session_dir`` without ``--check``, ``--start-frame`` or ``--limit``
    below 1, a value outside a flag's choices). Exits 1 on a ValueError (a
    usage error the capture decides, such as an unknown ``--label`` field or
    a filter token that matches nothing, or a data fault) or a failed named
    target, and ``EXIT_DROPPED_FRAMES`` on a FrameDecodeError or when a
    completed run dropped frames.
    """
    p = argparse.ArgumentParser(
        prog="rsforge fuse-annotate",
        description="Draw segmentation instance 2D boxes onto one or more cameras "
                    "(canonical annotation JSON + QA overlay). v2: raster copy onto "
                    "aligned cameras; projected metadata OBBs onto any target with a "
                    "published camera model (Lane Doctrine §6). "
                    "WITH NO TARGET FLAG only ONE camera is annotated — the planar "
                    "RGB camera, if exactly one exists. Pass --all-targets to "
                    "annotate every camera, --list-targets to see what a capture "
                    "offers, --list-classes to see what the CLASS filters accept, or "
                    "--dry-run to see what a set of filters selects before "
                    "paying for the run. "
                    "EVERY LIST FLAG (--target-sensor, the four filter "
                    "allow/deny lists, --instances, --components, --label) "
                    "accepts its values space-separated or comma-separated, or "
                    "both: `--classes 1-7,10 Tree*` is three tokens.",
    )
    p.add_argument("session_dir", nargs="?",
                   help="Capture session directory. Optional ONLY under "
                        "--check, which is handed an output tree instead and "
                        "never reads the capture.")
    p.add_argument("-o", "--out", default=None,
                   help="Output directory "
                        "(default: <session_dir>/analysis_output/fusion/annotate/).")
    p.add_argument("--target-sensor", nargs="+", default=[], metavar="NAME",
                   help="Sensor(s) to annotate. Use <Actor>/<Sensor> to disambiguate. "
                        "A NAMED TARGET IS A CONTRACT: one that cannot be "
                        "annotated is an error and the run exits non-zero "
                        "(under --all-targets the same target is skipped and "
                        "reported). Default: the planar RGB camera, if exactly "
                        "one exists.")
    p.add_argument("--source-sensor", default=None, metavar="NAME",
                   help="The segmentation sensor whose boxes are drawn, "
                        "<Sensor> or <Actor>/<Sensor>, resolved as "
                        "--target-sensor names are (exactly one match, never "
                        "a guess); it must be a segmentation sensor. With it, "
                        "--all-targets, the default camera and --list-targets "
                        "cover that sensor's actor only, and a --target-sensor "
                        "on another actor is refused. Needed when a capture "
                        "has several sensor sets (one run per set, each with "
                        "its own -o); the session stays the whole capture, so "
                        "TrackedActors is still read. Default: the capture's "
                        "one segmentation sensor. Also taken by --dry-run and "
                        "--list-classes; --check reads an output tree and "
                        "ignores it.")
    p.add_argument("--all-targets", action="store_true",
                   help="Annotate every aligned camera, including the source "
                        "segmentation sensor; unusable ones are skipped and reported. "
                        "This is the alternative to the default, which annotates the "
                        "single planar RGB camera only.")
    p.add_argument("--list-classes", action="store_true",
                   help="List the classes this capture offers --classes and "
                        "--exclude-classes, with registered instance counts. "
                        "Writes nothing.")
    p.add_argument("--dry-run", action="store_true",
                   help="Resolve EVERY filter flag and print what they select "
                        "— each pattern's and range's expansion, the surviving "
                        "classes and actors, and REGISTERED instance counts. "
                        "Writes nothing, exits 0. Decodes no raster, so it "
                        "cannot say how many boxes a run will produce.")
    p.add_argument("--check", default=None, metavar="OUT_DIR",
                   help="Read an EXISTING output tree and report whether the "
                        "run that wrote it finished: _index.json is written "
                        "last and is the completion marker, and every ok "
                        "target's annotations/<stream>/ must hold as many "
                        "records as the index says it processed. Named drops "
                        "are printed as information, not failure — that run "
                        "already exited non-zero. Writes nothing; exits 1 when "
                        "the tree is incomplete or partial.")
    p.add_argument("--list-targets", action="store_true",
                   help="List annotatable targets, their streams, and a sampled "
                        "alignment check. Writes nothing.")
    p.add_argument("--target-stream", default=None, metavar="FOLDER",
                   help="Data stream that defines the frame set (default per sensor kind: "
                        "rgb/ for the RGB camera, raw/ for depth/thermal/flow/dvs).")
    p.add_argument("--overlay-stream", default=None, metavar="FOLDER",
                   help="Viewable stream the overlay is drawn ON (default: rgb/ "
                        "for the RGB camera, raw_colorized/ otherwise). The "
                        "images are WRITTEN to <this>_<draw mode>/ — see "
                        "--draw; no output folder is ever the bare stream "
                        "name.")
    p.add_argument("--exclude-actors", nargs="*", default=[], metavar="NAME|GLOB",
                   help="Actor names to drop (e.g. --exclude-actors Plane). NAMES "
                        "only — a token with * ? [ is a name GLOB; there is no "
                        "actor id, so a numeric token is a name too and a range "
                        "(1-7) is not a range here. Beats every allow-list: "
                        "excludes are evaluated first and win.")
    p.add_argument("--exclude-classes", nargs="*", default=[],
                   metavar="ID|RANGE|NAME|GLOB",
                   help="Classes to drop. Same token rules as --classes.")
    p.add_argument("--classes", nargs="*", default=[],
                   metavar="ID|RANGE|NAME|GLOB",
                   help="Allow-list: if set, keep only these classes. A token is "
                        "a class ID (10), an inclusive ID RANGE (1-7), or a NAME "
                        "— a GLOB if it holds * ? [ (Tree*), else a literal. "
                        "Ranges are id-only, globs are name-only. A literal "
                        "that does not exist is an error; a pattern or range "
                        "may skip gaps but must match at least one class. "
                        "See --list-classes, --dry-run.")
    p.add_argument("--actors", nargs="*", default=[], metavar="NAME|GLOB",
                   help="Allow-list: if set, keep only these actors. NAMES only "
                        "(an annotation row carries no actor id), glob with "
                        "* ? [ . An actor owns every component in it, which may "
                        "span several classes, so this keeps the WHOLE object — "
                        "narrow it with --classes or --components, or address "
                        "one component outright with --instances.")
    p.add_argument("--instances", nargs="*", default=[], metavar="ID|RANGE",
                   help="Allow-list: if set, keep only these instance ids. The "
                        "only UNIQUE per-object identity in the export — an "
                        "actor name covers every component of one object and a "
                        "component name repeats across objects. IDS only: an "
                        "id (10) or an inclusive range (1-7). No globs and no "
                        "names; a range may skip gaps but must match at least "
                        "one registered instance.")
    p.add_argument("--components", nargs="*", default=[], metavar="NAME|GLOB",
                   help="Allow-list: if set, keep only these component names "
                        "(the part inside an actor: StaticMeshComponent0, "
                        "Blocks, SM_Fork). NAMES only, glob with * ? [ . A "
                        "role name repeats across actors, so this selects a "
                        "KIND of part scene-wide. A row whose component_name "
                        "is null — a raster id instance_map does not carry — "
                        "is never selected by it.")
    p.add_argument("--min-pixels", type=int, default=0,
                   help="Drop instances smaller than this many MASK pixels. "
                        "Raster path only — a run whose targets take the "
                        "metadata path fails loud rather than silently "
                        "no-opping; use --min-bbox-area there.")
    p.add_argument("--box-source", choices=["auto", "raster", "metadata"],
                   default="auto",
                   help="auto: aligned targets keep pixel-tight raster boxes "
                        "(the accuracy ceiling) + metadata box_3d; misaligned "
                        "targets get projected metadata boxes. metadata: the "
                        "amodal path everywhere (uniform semantics across "
                        "sensors). raster: v1 behaviour; fails loud on a "
                        "misaligned target.")
    p.add_argument("--min-bbox-area", type=int, default=0, metavar="PX2",
                   help="Drop boxes smaller than this area in px² (defined on "
                        "both the raster and metadata paths, unlike --min-pixels).")
    # nargs="+" not "*": for --classes an empty list naturally reads "no
    # filter", but a bare --label reads "draw nothing" and silently meant "use
    # the default" instead. Requiring a value makes the flag say what it does.
    p.add_argument("--label", nargs="+", default=[], metavar="FIELD",
                   help="Row field(s) to draw beside each box, joined with '/'. "
                        "Choose from: actor_name, component_name, class_name, "
                        "class_id, instance_id — all of them published row "
                        "fields, so a drawn label is recomputable from the "
                        "exported JSON. DEFAULT (no flag): actor_name "
                        "class_name, applied literally to every row. The list "
                        "is ALWAYS literal — the fields you name, in the order "
                        "you name them, on every box; there is no conditional "
                        "case. Empty fields are skipped, not drawn as 'None'; "
                        "a row where all of them are empty falls back to "
                        "inst_<instance_id>.")
    p.add_argument("--mask-tint", action="store_true",
                   help="Alpha-blend the instance mask under the boxes (coverage QA).")
    p.add_argument("--draw", nargs="+", choices=["2d", "3d", "2d3d"],
                   default=["2d"], metavar="MODE",
                   help="Overlay rendering(s) to write, one image set per mode, "
                        "each in its OWN folder <overlay_stream>_<mode>/: "
                        "2d = the 2D boxes (the default — legible at the box "
                        "counts a real capture produces), 3d = the projected "
                        "3D wireframes alone, 2d3d = both geometries on one "
                        "image. 2d3d is the ONLY view that shows whether the "
                        "2D box and the projected 3D box AGREE — the "
                        "containment relationship this project uses as its "
                        "correctness discriminator — which is why it exists; "
                        "it is not the default because on a 33-box frame it "
                        "visibly changes another 7.8%% of the image on top of "
                        "the 2D boxes, densest where the amodal boxes pile up. "
                        "Name several modes to write several sets in one run. "
                        "(The %% is doubled because argparse expands help text "
                        "through printf formatting — a bare one crashes "
                        "--help.)")
    p.add_argument("--lane-output", default=None, metavar="DIR",
                   help="A lane's OUTPUT directory, required when the target "
                        "stream is a lane-produced view (cube cross/strip: the "
                        "-o directory of a prior scenecapturecube-analysis run "
                        "— the cube lane must run FIRST).")
    p.add_argument("--tolerance-ns", type=int, default=None,
                   help="Max timestamp gap for the seg<->target join "
                        "(default: 0 = exact same-instant match; non-exact frames skipped).")
    p.add_argument("--start-frame", type=int, default=None,
                   help="Skip target frames numbered below N. In TARGET frame "
                        "numbers — the numbers the output files are keyed by — "
                        "like every lane's --start-frame is in that lane's own "
                        "frame numbers. Combines with --limit (start first, "
                        "then take N). A SLICE, not a resume: the files it "
                        "writes are frame-keyed and will not collide with "
                        "another slice's in the same tree, but _summary.json, "
                        "_index.json and every _frame_manifest.json describe "
                        "ONLY this slice — two slices do not merge, and the "
                        "index says partial: true so --check never calls the "
                        "tree complete.")
    p.add_argument("--limit", type=int, default=None,
                   help="Process only the first N paired frames per target "
                        "(quick runs). Applied AFTER --start-frame; marks the "
                        "run partial for the same reason.")
    p.add_argument("-w", "--workers", type=int, default=None, metavar="N",
                   help="Workers for overlay rendering (default: half the CPUs this process may use, "
                        "capped by the number of source frames). The annotation "
                        "pass itself is sequential; only the overlay images fan "
                        "out. No effect with --no-image.")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="Suppress the run's progress and notices: both progress "
                        "stages, the filter-validation and pattern-expansion "
                        "notes, and the default-target notice. Errors still "
                        "print. No effect on --dry-run/--list-*, which ARE "
                        "output.")
    p.add_argument("--no-image", action="store_true",
                   help="Write only annotation JSON, skip the overlay PNGs.")
    args = p.parse_args()

    # First, and before session_dir is resolved into anything: --check is the
    # only mode that does not take a capture at all. It reads an output tree.
    if args.check:
        ok, lines = annotate.check_output(args.check)
        for line in lines:
            print(line)
        # The verdict is the LAST line, always present, so a caller reading a
        # log tail never has to infer completeness from what is missing -- which
        # is the failure mode this whole mode exists to end.
        print("complete" if ok else "INCOMPLETE")
        sys.exit(0 if ok else 1)

    # A usage error raises before any per-target handling.
    if args.session_dir is None:
        p.error("session_dir is required (or pass --check OUT_DIR)")

    # Both slice flags COUNT frames, and frames count from 1. Unvalidated,
    # `--start-frame 0`/`-5` were silent no-ops and `--limit -1` dropped the LAST
    # frame (plain Python slicing) while reporting the run partial -- a meaning
    # nobody would guess from the word "limit". Rejected HERE, so the run never
    # starts, rather than deep in `_slice` where it would read as a data fault.
    for flag, value in (("--start-frame", args.start_frame),
                        ("--limit", args.limit)):
        if value is not None and value < 1:
            p.error(f"{flag} must be >= 1 (frames are numbered from 1); got {value}")

    args.out = resolve_fusion_output(args.out, args.session_dir, "annotate")

    if args.list_classes:
        try:
            _print_filterable(list_filterable(args.session_dir,
                                              source_sensor=args.source_sensor))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(1)
        return

    if args.dry_run:
        try:
            _print_dry_run(dry_run_filters(
                args.session_dir, classes=args.classes,
                exclude_classes=args.exclude_classes, actors=args.actors,
                exclude_actors=args.exclude_actors, instances=args.instances,
                components=args.components, label=args.label,
                source_sensor=args.source_sensor))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(1)
        return

    if args.list_targets:
        try:
            _print_targets(list_targets(args.session_dir,
                                        tolerance_ns=args.tolerance_ns,
                                        source_sensor=args.source_sensor))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(1)
        return

    try:
        rec = run_annotate(
            args.session_dir, args.out,
            source_sensor=args.source_sensor,
            target_sensors=args.target_sensor,
            all_targets=args.all_targets,
            target_stream=args.target_stream,
            overlay_stream=args.overlay_stream,
            exclude_actors=args.exclude_actors,
            actors=args.actors,
            instances=args.instances,
            components=args.components,
            exclude_classes=args.exclude_classes,
            classes=args.classes,
            min_pixels=args.min_pixels,
            box_source=args.box_source,
            min_bbox_area=args.min_bbox_area,
            mask_tint=args.mask_tint,
            label=args.label,
            draw=args.draw,
            lane_output=args.lane_output,
            tolerance_ns=args.tolerance_ns,
            start_frame=args.start_frame,
            limit=args.limit,
            write_image=not args.no_image,
            workers=args.workers,
            quiet=args.quiet,
        )
    # A decode fault is not a usage error and must not read like one: it names a
    # FILE the caller cannot fix by changing a flag. It reaches here only from a
    # read fusion does not yet attribute to a frame (the annotation and overlay
    # paths report their own drops and complete the run).
    except FrameDecodeError as exc:
        print(f"decode error: {exc}", file=sys.stderr)
        sys.exit(EXIT_DROPPED_FRAMES)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Source: {rec['source_sensor']}  ({rec['selection']} selection)")
    for t in rec["targets"]:
        if t["status"] == "ok":
            print(f"  [  OK  ] {t['target']:<40} {t['target_stream']}/  "
                  f"{t['frames_processed']}/{t['frames_available']} frames · "
                  f"{t['annotations']} boxes"
                  + (f" · {t['overlay_missing']} missing overlays"
                     if t.get("overlay_missing") else "")
                  # Same shape as the missing-overlay note, and for the same
                  # reason: a drop that only shows up in _summary.json is a drop
                  # nobody reads. The DROPPED block above names the frames.
                  + (f" · {t['frames_dropped']} dropped"
                     if t.get("frames_dropped") else ""))
        else:
            tag = "FAILED" if t["status"] == "error" else " SKIP "
            print(f"  [{tag}] {t['target']:<40} {t['reason']}")
    tot = rec["totals"]
    print(f"Output: {args.out}/  ({tot['targets_ok']} target(s), "
          f"{tot['annotations']} boxes; see _index.json)")

    # Explicit names are a contract: a named target that failed must not exit 0.
    if tot["targets_error"]:
        sys.exit(1)

    # A completed run that dropped frames exits non-zero too (Doctrine §4.2), so
    # run-all records ok: false for it. The DROPPED block that names the frames
    # was already printed by run_annotate, through the ledger. A RECOVERED read
    # is not a drop and exits 0 — it is reported, and the output is complete.
    if tot["frames_dropped"]:
        sys.exit(EXIT_DROPPED_FRAMES)


if __name__ == "__main__":
    main()
