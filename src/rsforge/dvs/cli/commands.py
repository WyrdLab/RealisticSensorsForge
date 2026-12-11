"""CLI commands for rsforge.dvs."""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rsforge.dvs.io.batch import FileInfo


def resolve_config_and_resolution(args: argparse.Namespace, data_path: Path):
    """Resolve the sensor size, and the sensor config when one is read.

    In order: ``--width`` and ``--height`` both positive win outright (no
    config is read, so its colours are not used either); then ``--config``,
    if it carries a size; then the ``sensor_config.json`` in the data folder
    or its parent (:func:`~rsforge.dvs.io.find_sensor_config`; for a file,
    in its folder or that folder's parent), if it carries a size. One of
    ``--width``/``--height`` alone is ignored.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments; ``width``, ``height`` and ``config`` are read when
        present.
    data_path : Path
        The input file or folder.

    Returns
    -------
    tuple
        ``(width, height, sensor_config)``, the SensorConfig the size came
        from (None when the flags gave it).

    Raises
    ------
    ValueError
        If no source gives a size.
    """
    from rsforge.dvs.io import find_sensor_config, load_sensor_config
    
    width = getattr(args, 'width', 0) or 0
    height = getattr(args, 'height', 0) or 0
    sensor_config = None
    
    # If resolution already specified, use it
    # FIXME: only one of --width/--height given is silently ignored (the size
    # then comes from a config); a half-given size should be a usage error.
    if width > 0 and height > 0:
        return width, height, None
    
    # Try explicit config path
    config_path = getattr(args, 'config', None)
    if config_path:
        sensor_config = load_sensor_config(config_path)
        if sensor_config.has_resolution:
            return sensor_config.width, sensor_config.height, sensor_config
    
    # Auto-detect config
    search_path = data_path if data_path.is_dir() else data_path.parent
    found_config = find_sensor_config(search_path)
    
    if found_config:
        sensor_config = load_sensor_config(found_config)
        if sensor_config.has_resolution:
            print(f"Using resolution from {found_config}")
            return sensor_config.width, sensor_config.height, sensor_config
    
    # No config found - error for safety
    raise ValueError(
        f"Could not determine resolution. Please provide --width and --height, "
        f"or ensure sensor_config.json exists in {search_path} or its parent."
    )


def cmd_load(args: argparse.Namespace):
    """Run `dvs load`: print one event file's resolution, counts and statistics.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of `dvs load`.
    """
    from rsforge.dvs.io import load_events
    from rsforge.dvs.core.statistics import compute_statistics
    
    file_path = Path(args.file)
    width, height, _ = resolve_config_and_resolution(args, file_path)
    
    batch = load_events(args.file, width, height)
    stats = compute_statistics(batch)
    
    print(f"File: {args.file}")
    print(f"Format: {file_path.suffix}")
    print(f"Resolution: {batch.width} x {batch.height}")
    print(f"Frame: {batch.frame_number}")
    print()
    print(f"Events: {stats.total_events:,}")
    print(f"  Positive (ON):  {stats.positive_events:,} ({stats.positive_ratio*100:.1f}%)")
    print(f"  Negative (OFF): {stats.negative_events:,} ({(1-stats.positive_ratio)*100:.1f}%)")
    print()
    print(f"Duration: {stats.duration_us:.1f} µs ({stats.duration_ms:.3f} ms)")
    print(f"Time range: {stats.t_min_ns:,} - {stats.t_max_ns:,} ns")
    print()
    print(f"Active pixels: {stats.active_pixels:,} ({stats.coverage_percent:.2f}%)")
    print(f"Events/pixel: {stats.events_per_active_pixel:.2f}")
    print(f"Hotspot: ({stats.hotspot_x}, {stats.hotspot_y}) with {stats.max_events_per_pixel} events")
    print(f"Centroid: ({stats.centroid_x:.1f}, {stats.centroid_y:.1f})")
    print(f"Spread: σx={stats.std_x:.1f}, σy={stats.std_y:.1f}")


def cmd_scan(args: argparse.Namespace):
    """Run `dvs scan`: list a folder's event files (and its sensor_config.json).

    With ``--verbose`` each file is loaded and its event count printed; a
    file that fails prints its error and the listing goes on, and without a
    resolvable size the files' own sizes are detected.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of `dvs scan`.

    Returns
    -------
    None
        Nothing; the outcome is printed.
    """
    from rsforge.dvs.io.batch import scan_folder
    from rsforge.dvs.io import find_sensor_config
    
    folder = Path(args.folder)
    files = scan_folder(folder, args.pattern)
    
    if not files:
        print(f"No DVS files found in {folder}")
        if args.pattern:
            print(f"  Pattern: {args.pattern}")
        return
    
    print(f"Found {len(files)} DVS file(s) in {folder}")
    if args.pattern:
        print(f"  Pattern: {args.pattern}")
    
    # Check for config
    config_path = find_sensor_config(folder)
    if config_path:
        print(f"  Config: {config_path}")
    
    print()
    
    if args.verbose:
        from rsforge.dvs.io import load_events
        
        # Get resolution
        try:
            width, height, _ = resolve_config_and_resolution(args, folder)
        except ValueError:
            print("  Warning: No resolution found, using auto-detection")
            width, height = 0, 0
        
        total_events = 0
        for f in files:
            try:
                batch = load_events(f.path, width, height)
                count = batch.num_events
                total_events += count
                print(f"  {f.name:40s}  Frame {f.frame_number:6d}  {count:>10,} events")
            except Exception as e:
                print(f"  {f.name:40s}  ERROR: {e}")
        
        print()
        print(f"Total: {total_events:,} events across {len(files)} files")
    else:
        for f in files:
            print(f"  {f.name}")


def cmd_stats(args: argparse.Namespace):
    """Run `dvs stats`: load every event file in a folder and print batch statistics.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of `dvs stats`.

    Returns
    -------
    None
        Nothing; the outcome is printed.
    """
    from rsforge.dvs.io.batch import scan_folder
    from rsforge.dvs.io import load_events
    from rsforge.dvs.core.statistics import compute_statistics, compute_batch_statistics
    
    folder = Path(args.folder)
    files = scan_folder(folder, args.pattern)
    
    if not files:
        print(f"No DVS files found in {folder}")
        return
    
    # Get resolution
    width, height, _ = resolve_config_and_resolution(args, folder)
    
    print(f"Computing statistics for {len(files)} files...")
    print(f"Resolution: {width} x {height}")
    
    frame_stats = []
    for i, f in enumerate(files):
        batch = load_events(f.path, width, height)
        stats = compute_statistics(batch)
        frame_stats.append(stats)
        
        if (i + 1) % 10 == 0 or i == len(files) - 1:
            print(f"  Processed {i + 1}/{len(files)}")
    
    batch_stats = compute_batch_statistics(frame_stats)
    
    print()
    print("=== Batch Statistics ===")
    print(f"Frames: {batch_stats.num_frames}")
    print(f"Resolution: {batch_stats.width} x {batch_stats.height}")
    print()
    print(f"Total events: {batch_stats.total_events:,}")
    print(f"Events/frame: {batch_stats.avg_events_per_frame:,.0f} ± {batch_stats.std_events_per_frame:,.0f}")
    print(f"  Min: {batch_stats.min_events_per_frame:,}")
    print(f"  Max: {batch_stats.max_events_per_frame:,}")
    print()
    print("Polarity:")
    print(f"  Total positive: {batch_stats.total_positive:,}")
    print(f"  Total negative: {batch_stats.total_negative:,}")
    print(f"  Avg positive ratio: {batch_stats.avg_positive_ratio*100:.1f}%")
    print()
    print(f"Avg coverage: {batch_stats.avg_coverage_percent:.2f}%")


def cmd_visualize(args: argparse.Namespace):
    """Run `dvs visualize` (`viz`): render the selected visualizers for a file or a folder.

    One file: each selected visualizer to ``<output>/<name>/<stem>.png`` (or
    ``<stem>_<name>.png`` with ``--flat``), with matplotlib, or the raw
    renders only with ``--raw``; the default output is the file's path
    with a ``.png`` suffix, used as a folder. A folder: the files (after
    ``--pattern`` and the frame filters) go through
    :func:`~rsforge.dvs.renderers.parallel.process_batch_parallel` (default
    output ``<input>/visualizations``), then optionally the ghost trail,
    frame manifests for every output folder, and with ``--summary`` (or
    ``--all-outputs``) ``_summary.json``, ``_summary.png`` and the panels
    under ``summary/`` (six PNGs and ``statistics.json``). Colours come
    from the sensor config (unless ``--ignore-config-colors``), then the
    ``--*-color`` flags. A frame that failed to load or render, whose
    capture metadata would not decode, or that failed in the ghost pass is
    named on the console.

    Exits 2 when the selection flags name an unknown visualizer or category
    or exclude every visualizer, and ``EXIT_DROPPED_FRAMES`` (1) when any
    frame was dropped; an error raised here exits 1 through :func:`main`.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of `dvs visualize`.

    Returns
    -------
    None
        Nothing; the outcome is printed.
    """
    from rsforge.dvs.io import load_events
    from rsforge.dvs.io.batch import scan_folder
    from rsforge.dvs.core.statistics import compute_statistics
    from rsforge.dvs.visualizers import (
        ColorConfig, ThemeConfig, resolve_visualizers,
    )
    from rsforge.dvs.renderers import render_single
    from rsforge.dvs.renderers.raw_image_renderer import save_all_raw
    from rsforge.dvs.renderers.parallel import BatchConfig, process_batch_parallel
    from rsforge.common.parallel import resolve_workers
    
    input_path = Path(args.input)
    
    # Resolve output
    if args.output:
        output_path = Path(args.output)
    else:
        if input_path.is_file():
            output_path = input_path.with_suffix('.png')
        else:
            output_path = input_path / 'visualizations'
    
    # Get resolution and config
    width, height, sensor_config = resolve_config_and_resolution(args, input_path)
    
    # Build color config
    if sensor_config and not args.ignore_config_colors:
        colors = ColorConfig(
            positive_rgb=sensor_config.colors.positive_rgb,
            negative_rgb=sensor_config.colors.negative_rgb,
            background_rgb=sensor_config.colors.background_rgb,
        )
    else:
        colors = ColorConfig()
    
    # Override colors from args if specified
    if args.positive_color:
        colors.positive_rgb = tuple(map(int, args.positive_color.split(',')))
    if args.negative_color:
        colors.negative_rgb = tuple(map(int, args.negative_color.split(',')))
    if args.background_color:
        colors.background_rgb = tuple(map(int, args.background_color.split(',')))
    
    # Build theme config
    theme = ThemeConfig(
        dark_mode=not args.light,
        dpi=args.dpi,
    )
    
    # --all-outputs means "everything", so it widens the selection. Must run
    # BEFORE the resolve below, and applies to single-file mode too.
    if getattr(args, 'all_outputs', False):
        if not getattr(args, 'only', None):
            args.preset = 'all'
        args.individual = True
        args.summary = True
        args.ghost = True

    # Which visualizers to render — resolved ONCE here so single-file mode,
    # batch mode and the raw path can never disagree about what a selection
    # flag means (they used to: --preset drew a grid image for a single file
    # but filtered charts in batch).
    try:
        viz_names = resolve_visualizers(preset=getattr(args, 'preset', None),
                                        only=getattr(args, 'only', None),
                                        exclude=getattr(args, 'exclude', None))
    except ValueError as e:
        print(f"error: {e}")
        sys.exit(2)
    if not viz_names:
        print("error: the selection flags exclude every visualizer")
        sys.exit(2)

    # Single file mode
    if input_path.is_file():
        batch = load_events(input_path, width, height)
        stats = compute_statistics(batch)

        if args.raw:
            frame_stem = input_path.stem
            saved = save_all_raw(batch, output_path, stats, colors,
                                frame_stem=frame_stem, flat=args.flat,
                                names=viz_names)
            print(f"Saved {len(saved)} raw images to {output_path}")
            for name, path in saved.items():
                print(f"  {name}: {path}")
        else:
            output_path.mkdir(parents=True, exist_ok=True)
            frame_stem = input_path.stem
            for viz_name in viz_names:
                if args.flat:
                    out = output_path / f"{frame_stem}_{viz_name}.png"
                else:
                    viz_folder = output_path / viz_name
                    viz_folder.mkdir(parents=True, exist_ok=True)
                    out = viz_folder / f"{frame_stem}.png"
                render_single(batch, viz_name, out, stats, colors, theme)
            print(f"Saved {len(viz_names)} visualizations to {output_path}")
        return

    # Batch mode - use parallel processing
    files = scan_folder(input_path, args.pattern)
    if not files:
        print(f"No DVS files found in {input_path}")
        return
    
    # Apply frame filters
    files = apply_frame_filters(files, args)
    if not files:
        print("No files remaining after frame filter")
        return
    
    # Determine output modes (can have multiple, all run in one pass)
    output_modes = []
    if args.raw:
        output_modes.append("raw")
    if args.individual:
        output_modes.append("individual")

    # Default to rendering the selected visualizers individually.
    if not output_modes:
        output_modes = ["individual"]
    
    # Get worker count
    workers = resolve_workers(len(files), getattr(args, 'workers', None))

    quiet = getattr(args, 'quiet', False)

    import time
    start_time = time.perf_counter()

    # Single parallel pass for all output modes
    mode_label = "+".join(output_modes)
    if not quiet:
        print(f"\nGenerating {mode_label} output for {len(files)} files with {workers} workers...")
    
    batch_config = BatchConfig(
        width=width,
        height=height,
        colors_rgb=(colors.positive_rgb, colors.negative_rgb, colors.background_rgb),
        dark_mode=not args.light,
        dpi=args.dpi,
        output_modes=tuple(output_modes),
        flat_output=args.flat,
        viz_names=tuple(viz_names),
        # Have the workers carry each frame's summary payload back, so the
        # summary below needs no second load of the whole capture.
        collect_summary=bool(getattr(args, 'summary', False)),
    )
    
    def progress_callback(completed, total, result):
        if quiet:
            return
        if completed % max(1, total // 20) == 0 or completed == total:
            if result.success:
                print(f"  [{completed}/{total}] {Path(result.input_path).name}: {result.num_events:,} events ({result.processing_time_ms:.0f}ms)")
            else:
                print(f"  [{completed}/{total}] {Path(result.input_path).name}: ERROR - {result.error}")
    
    # Density map for the batch summary, accumulated during the pass below so
    # the summary needs neither a second load of the capture nor a per-frame
    # hold in this process.
    import numpy as np
    density = (np.zeros(width * height, dtype=np.int64)
               if batch_config.collect_summary else None)

    results = process_batch_parallel(
        [f.path for f in files],
        output_path,
        batch_config,
        workers=workers,
        progress_callback=progress_callback,
        density_out=density,
    )
    
    successful = sum(1 for r in results if r.success)
    total_events = sum(r.num_events for r in results if r.success)
    
    elapsed = time.perf_counter() - start_time

    if not quiet:
        print()
        print(f"Done. Processed {successful}/{len(files)} files in {elapsed:.1f}s")
        print(f"Total events: {total_events:,}")
        print(f"Average: {elapsed/max(len(files),1)*1000:.0f}ms per frame ({len(files)/max(elapsed,0.001):.1f} fps)")
        print(f"Output saved to {output_path}")
    
    # Ghost trail (multi-frame decay pass; parallel over contiguous blocks when
    # the capture is long enough to afford the warm-up — see the module docstring)
    ghost_dropped = None
    if getattr(args, 'ghost', False) and successful > 0:
        from rsforge.dvs.visualizers.ghost_trail import render_ghost_trail
        ghost_color = _parse_color_arg(getattr(args, 'ghost_color', None), (0, 200, 210))
        ghost_decay = getattr(args, 'ghost_decay', 0.85)
        if not quiet:
            print()
            print(f"Generating ghost trail ({len(files)} frames, "
                  f"decay={ghost_decay}, color={ghost_color})...")

        def ghost_progress(completed, total):
            if not quiet:
                print(f"  [{completed}/{total}] ghost_trail")

        ghost_dropped = render_ghost_trail(
            files, width, height, output_path,
            decay=ghost_decay,
            color=ghost_color,
            progress_callback=ghost_progress,
            workers=workers,
            quiet=quiet,
        )
        if not quiet:
            print(f"  Saved to {output_path / 'ghost_trail'}/")

    # === Frame manifests (Lane Doctrine §5.3) ===
    # Run AFTER ghost trail so ghost_trail/ is manifested too (dvs#7). A row's
    # capture window is the DVS frame's OWN (RS ADR-0034: previous render ->
    # this render, the events inside it; its capture_end_ns is the join key),
    # read from the capture metadata through common.manifest — not the event
    # stream's min/max t, which is only the span of the events that happened
    # to fire (and nothing at all on a frame with no events). pose stays None:
    # fusion reads dvs pose from the capture input (§6.3). Metadata ABSENT -> a
    # null window (the lane may be pointed at a bare event folder); PRESENT but
    # undecodable or with an unusable capture time -> no row and a recorded
    # drop, the one rule common.manifest.frame_time_and_pose holds for every
    # manifest writer.
    from rsforge.common.frame_drops import DropLedger
    from rsforge.common.manifest import (
        build_frame_index, frame_time_and_pose, make_frame_row,
        write_frame_manifest_rows,
    )
    from rsforge.dvs.io import find_sensor_config

    found = find_sensor_config(input_path)
    sensor_dir = found.parent if found is not None else None
    meta_dropped = DropLedger()     # folded into the lane ledger below
    windows: dict = {}  # frame -> (window | None,) or None for "no row"; once

    def _window(n):
        if n not in windows:
            got = (None, None) if sensor_dir is None else \
                frame_time_and_pose(sensor_dir, n, dropped=meta_dropped)
            windows[n] = None if got is None else (got[0],)
        return windows[n]

    if output_path.is_dir():
        missing_ts = []
        for subdir in sorted(output_path.iterdir()):
            if not subdir.is_dir():
                continue
            index = build_frame_index(subdir)
            if not index:
                continue
            rows = []
            for n in sorted(index):
                got = _window(n)
                if got is None:              # recorded drop: no row
                    continue
                (win,) = got
                if win is None:
                    missing_ts.append((subdir.name, n))
                rows.append(make_frame_row(n, index[n], capture_window=win,
                                           pose=None))
            write_frame_manifest_rows(subdir, "dvs", rows)
        if missing_ts and not quiet:
            print(f"  WARNING: {len(missing_ts)} manifest row(s) had no "
                  f"capture metadata (left capture_start_ns/capture_end_ns "
                  f"null): {missing_ts}")

    # A failed frame was already visible as "Processed 26/27" and nothing else:
    # no name, no non-zero exit, so run_manifest.json still said ok. Results are
    # sorted by path string, not aligned with `files`, so the frame number comes
    # from each result's own input_path.
    from rsforge.common.frame_drops import (
        DropLedger, EXIT_DROPPED_FRAMES, STAGE_READ)
    from rsforge.dvs.io.batch import extract_frame_number
    dropped = DropLedger()
    for r in results:
        if not r.success:
            dropped.record(extract_frame_number(Path(r.input_path).name),
                           r.input_path, STAGE_READ)
    # The ghost pass reads every file a SECOND time and keeps its own ledger; a
    # frame can succeed in the batch pass and fail here (a transient read fault),
    # so fold it in rather than reporting twice — but only once per frame.
    if ghost_dropped:
        dropped.merge(ghost_dropped)
    dropped.merge(meta_dropped)

    # Generate summary if requested. The ledger is built BEFORE this rather than
    # after, so _summary.json's drop accounting is the same ledger the console
    # DROPPED line and the non-zero exit are computed from — one ledger, not a
    # second implementation of it (which is what would drift).
    if getattr(args, 'summary', False) and successful > 0:
        if not quiet:
            print()
            print("Generating batch summary...")
        _generate_batch_summary(files, results, density.reshape(height, width),
                                output_path, colors, theme, drops=dropped)

    dropped.report(len(files),
                   consequence="Absent from every output stream and from the "
                               "batch summary's per-frame statistics. A frame "
                               "missing from the ghost pass is also absent from "
                               "every LATER frame's trail (the surface carries "
                               "forward).")
    if dropped:
        sys.exit(EXIT_DROPPED_FRAMES)


def _generate_batch_summary(files, results, cumulative, output_path,
                            colors, theme, drops=None):
    """Generate batch summary JSON and plot from the main pass's results.

    The visualization pass already loads and stats every frame, so the summary
    reuses those results instead of re-loading the whole capture (it used to be
    a second full parallel load) and instead of accumulating every EventBatch
    in this process. What is retained per frame is now only FrameStatistics —
    flat scalars — with the density map summed during the pass.
    """
    from rsforge.dvs.core.batch_summary import compute_batch_summary_from_frames
    from rsforge.dvs.renderers.summary_renderer import render_batch_summary

    # Restore scan_folder's ordering — (frame_number, name) — which the
    # per-frame summary list is keyed on. process_batch_parallel sorts its
    # results by path string, which differs from numeric frame order whenever
    # stems are not zero-padded to a common width.
    order = {str(f.path): i for i, f in enumerate(files)}
    ordered = sorted((r for r in results if r.success and r.stats is not None),
                     key=lambda r: order.get(r.input_path, len(order)))

    if not ordered:
        print("  No valid batches for summary")
        return

    summary = compute_batch_summary_from_frames(
        [r.stats for r in ordered], cumulative)
    # Doctrine §4.2: always an integer, 0 on a healthy run, plus the named list
    # when non-zero. Taken from the caller's DropLedger, not recomputed here —
    # `ordered` has already had the failures filtered out, so counting from it
    # could only ever say 0.
    if drops is not None:
        summary.drops = drops

    # Save JSON
    json_path = output_path / "_summary.json"
    summary.save_json(json_path)
    print(f"  Saved statistics to {json_path}")
    
    # Render summary plot
    plot_path = output_path / "_summary.png"
    render_batch_summary(summary, plot_path, colors=colors, theme=theme)
    print(f"  Saved summary plot to {plot_path}")
    
    # Print key metrics
    total_anomalies = summary.empty_frames + summary.event_spike_frames + summary.polarity_imbalanced_frames
    print(f"\n  Summary: {summary.num_frames} frames, {summary.total_events:,} total events")
    print(f"  Events: {summary.events_mean:,.0f} ± {summary.events_std:,.0f} per frame")
    if total_anomalies > 0:
        print(f"  Anomalies: {total_anomalies} frames flagged ({summary.empty_frames} empty, {summary.event_spike_frames} spikes, {summary.polarity_imbalanced_frames} polarity)")


def cmd_compare(args: argparse.Namespace):
    """Run `dvs compare` (`cmp`): render side-by-side comparisons of two recordings.

    Two files: one comparison image, to ``--output`` (an existing folder, or
    a path without a suffix that does not exist yet, gets
    ``comparison_<stem A>_vs_<stem B>.png`` inside it), by default
    ``comparison_<label A>_vs_<label B>.png`` in the working directory. Two
    folders: one ``NNNNNN_comparison.png`` per frame number both hold, after
    the frame filters, into ``--output`` -- by default a FOLDER of that same
    ``comparison_..._vs_....png`` name. ``--validation`` draws the timestamp
    validation panels instead.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of `dvs compare`.

    Returns
    -------
    None
        Nothing; the outcome is printed.

    Raises
    ------
    ValueError
        If ``--workers`` is above 1 (the comparison runs sequentially).
    """
    from rsforge.dvs.io import load_events
    from rsforge.dvs.io.batch import scan_folder
    from rsforge.dvs.core.statistics import compute_statistics
    from rsforge.dvs.visualizers import ColorConfig, ThemeConfig
    from rsforge.dvs.renderers.comparison import render_comparison, render_validation_comparison
    
    # compare renders sequentially; reject -w>1 loudly rather than silently
    # ignoring it (dvs#9, doctrine §7: sequential lane must reject -w>1).
    workers = getattr(args, 'workers', None)
    if workers is not None and workers > 1:
        raise ValueError(
            f"compare renders sequentially and does not support parallel workers "
            f"(--workers {workers}). Re-run without --workers (or with --workers 1)."
        )

    input_a = Path(args.input_a)
    input_b = Path(args.input_b)
    label_a, label_b = args.labels
    
    # Build theme config
    theme = ThemeConfig(
        dark_mode=not args.light,
        dpi=args.dpi,
    )
    colors = ColorConfig()
    
    # Resolve output
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path(f"comparison_{label_a}_vs_{label_b}.png")
    
    # Single file comparison
    if input_a.is_file() and input_b.is_file():
        # Get resolution
        width, height, _ = resolve_config_and_resolution(args, input_a)
        
        batch_a = load_events(input_a, width, height)
        batch_b = load_events(input_b, width, height)
        stats_a = compute_statistics(batch_a)
        stats_b = compute_statistics(batch_b)
        
        # Handle directory output
        if output_path.is_dir() or (not output_path.suffix and not output_path.exists()):
            output_path.mkdir(parents=True, exist_ok=True)
            out_file = output_path / f"comparison_{input_a.stem}_vs_{input_b.stem}.png"
        else:
            out_file = output_path
        
        if args.validation:
            render_validation_comparison(
                batch_a, batch_b, out_file, stats_a, stats_b,
                colors, theme, label_a, label_b
            )
        else:
            render_comparison(
                batch_a, batch_b, out_file, stats_a, stats_b,
                colors, theme, label_a, label_b
            )
        
        print(f"Saved comparison to {out_file}")
        print(f"  {label_a}: {stats_a.total_events:,} events")
        print(f"  {label_b}: {stats_b.total_events:,} events")
        return
    
    # Folder comparison (batch mode)
    # FIXME: a file beside a folder (or a path that does not exist) prints
    # "Error: ..." and returns, so `dvs compare` exits 0 on a usage error.
    if not (input_a.is_dir() and input_b.is_dir()):
        print("Error: For comparison, both inputs must be files or both must be folders")
        return
    
    files_a = scan_folder(input_a, args.pattern)
    files_b = scan_folder(input_b, args.pattern)
    
    # Apply frame filters to both
    files_a = apply_frame_filters(files_a, args)
    files_b = apply_frame_filters(files_b, args)
    
    if not files_a or not files_b:
        print("No matching files found")
        return
    
    # Match files by frame number
    frames_a = {f.frame_number: f for f in files_a}
    frames_b = {f.frame_number: f for f in files_b}
    common_frames = sorted(set(frames_a.keys()) & set(frames_b.keys()))
    
    if not common_frames:
        print("No matching frame numbers between the two folders")
        print(f"  {label_a} frames: {sorted(frames_a.keys())[:10]}...")
        print(f"  {label_b} frames: {sorted(frames_b.keys())[:10]}...")
        return
    
    print(f"Found {len(common_frames)} matching frames")
    
    # Get resolution
    width, height, _ = resolve_config_and_resolution(args, input_a)
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    import time
    start_time = time.perf_counter()
    
    print(f"Processing {len(common_frames)} frame pairs...")
    
    completed = 0
    for frame_num in common_frames:
        file_a = frames_a[frame_num]
        file_b = frames_b[frame_num]
        
        batch_a = load_events(file_a.path, width, height)
        batch_b = load_events(file_b.path, width, height)
        stats_a = compute_statistics(batch_a)
        stats_b = compute_statistics(batch_b)
        
        out_file = output_path / f"{frame_num:06d}_comparison.png"
        
        if args.validation:
            render_validation_comparison(
                batch_a, batch_b, out_file, stats_a, stats_b,
                colors, theme, label_a, label_b
            )
        else:
            render_comparison(
                batch_a, batch_b, out_file, stats_a, stats_b,
                colors, theme, label_a, label_b
            )
        
        completed += 1
        if completed % max(1, len(common_frames) // 10) == 0 or completed == len(common_frames):
            print(f"  [{completed}/{len(common_frames)}] Frame {frame_num}")
    
    elapsed = time.perf_counter() - start_time
    print()
    print(f"Done. Compared {len(common_frames)} frame pairs in {elapsed:.1f}s")
    print(f"Output saved to {output_path}")


def cmd_window(args: argparse.Namespace):
    """Run `dvs window` (`win`): split a continuous event stream into window files.

    Streams by default (memory bounded by one window), or with
    ``--in-memory`` loads and globally sorts the whole stream first. Windows
    are by ``--fps``, ``--time`` or ``--count``, 30 fps when none is given,
    with ``--overlap`` clamped to 0-0.5 and ``--min-events`` to at least 1.
    Each kept window is written, numbered from 1 in output order, as
    ``NNNNNN.csv`` and/or ``.dvs`` (``--format``); then a
    ``sensor_config.json`` holding the size and the windowing.

    Exits 2 when ``--in-memory`` meets an input estimated over
    ``--max-events``, or when the streamed input's timestamps go backwards
    (the windows written so far stay); an error raised here exits 1 through
    :func:`main`.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of `dvs window`.
    """
    from rsforge.dvs.io import load_continuous
    from rsforge.dvs.io.continuous import (
        BYTES_PER_EVENT_IN_MEMORY, SORT_PEAK_FACTOR,
        estimate_event_count, iter_event_chunks, resolve_continuous_files,
    )
    from rsforge.dvs.core.windowing import (
        NonMonotonicStreamError, WindowConfig, WindowMode, split_into_windows,
        stream_windows, estimate_window_count, detect_continuous_data
    )

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get resolution
    width, height, _ = resolve_config_and_resolution(args, input_path)
    
    # --- Choose the windowing path ------------------------------------
    # Streaming (default) reads the input in chunks and retains only the
    # events a not-yet-emitted window can still claim, so memory is bounded by
    # one window rather than by the length of the recording. It cannot sort,
    # though: a window is emitted once the reader has passed its end, and an
    # event arriving after that can no longer be placed. --in-memory keeps the
    # original path — load everything, sort globally, then split — which is
    # what an out-of-order input needs, and which is the path the --max-events
    # guard exists for.
    files_to_load = resolve_continuous_files(input_path)
    estimated = estimate_event_count(files_to_load)
    in_memory = getattr(args, 'in_memory', False)

    # Window config first: it depends only on the flags, not on the data, and
    # both paths need it before any events are read.
    config = WindowConfig()

    if args.fps:
        config = WindowConfig.from_fps(args.fps)
        print(f"  Windowing by FPS: {args.fps} fps ({config.window_time_us/1000:.2f} ms/window)")
    elif args.time:
        config = WindowConfig.from_time_ms(args.time)
        print(f"  Windowing by time: {args.time} ms/window")
    elif args.count:
        config = WindowConfig.from_count(args.count)
        print(f"  Windowing by count: {args.count} events/window")
    else:
        # Default: 30fps
        config = WindowConfig.from_fps(30.0)
        print(f"  Windowing by default: 30 fps ({config.window_time_us/1000:.2f} ms/window)")

    config.overlap_fraction = min(0.5, max(0.0, args.overlap))
    config.min_events = max(1, args.min_events)

    if config.overlap_fraction > 0:
        print(f"  Overlap: {config.overlap_fraction*100:.0f}%")

    total_windows = None   # known only on the in-memory path

    if in_memory:
        projected_gb = (estimated * BYTES_PER_EVENT_IN_MEMORY
                        * SORT_PEAK_FACTOR / 1e9)
        max_events = getattr(args, 'max_events', 0) or 0
        if max_events and estimated > max_events:
            print(f"error: {input_path} holds an estimated {estimated:,} events "
                  f"across {len(files_to_load)} file(s), over the "
                  f"--max-events limit of {max_events:,}.")
            print(f"  --in-memory loads the whole stream at once: "
                  f"~{projected_gb:.1f} GB peak.")
            print("  Drop --in-memory to stream it instead (no size limit), "
                  "raise the limit with --max-events N (0 disables), or "
                  "window a subset.")
            sys.exit(2)

        print(f"Loading continuous event data from {input_path}...")
        print(f"  ~{estimated:,} events estimated across {len(files_to_load)} "
              f"file(s) (~{projected_gb:.1f} GB peak)")
        events = load_continuous(input_path, width, height, sort_by_time=True)

        total_events = events.num_events
        duration_ms = (events.t.max() - events.t.min()) / 1e6 if total_events > 0 else 0
        print(f"  {total_events:,} events over {duration_ms:.1f} ms")

        if not detect_continuous_data(events) and total_events > 0:
            print("  Note: Data appears to be single-frame. Windowing may produce only 1 window.")

        est_count = estimate_window_count(events, config)
        print(f"  Estimated windows: ~{est_count}")

        print("Splitting into windows...")
        windows = split_into_windows(events, config)
        total_windows = len(windows)
        print(f"  Created {total_windows} windows")
        window_source = iter(windows)
    else:
        print(f"Streaming continuous event data from {input_path}...")
        print(f"  ~{estimated:,} events estimated across {len(files_to_load)} "
              f"file(s); memory bounded by one window")
        window_source = stream_windows(
            iter_event_chunks(input_path, width, height), config, width, height)

    # --- Write windows as they arrive ---------------------------------
    out_fmt = getattr(args, 'format', 'csv')
    print(f"Writing {out_fmt.upper()} to {output_path}...")

    ext = 'dvs' if out_fmt == 'dvs' else 'csv'
    report_every = max(1, total_windows // 10) if total_windows else 200
    total_written = 0
    n_windows = 0

    try:
        for window in window_source:
            n_windows += 1
            frame_num = n_windows
            window.frame_number = frame_num

            if out_fmt in ('dvs', 'both'):
                _write_window_dvs2(output_path, frame_num, window)
            if out_fmt in ('csv', 'both'):
                _write_window_csv(output_path, frame_num, window)

            total_written += window.num_events

            if n_windows % report_every == 0:
                of = f"/{total_windows}" if total_windows else ""
                print(f"  [{n_windows}{of}] {frame_num:06d}.{ext}: "
                      f"{window.num_events:,} events")
    except NonMonotonicStreamError as e:
        print(f"error: {e}")
        print(f"  Streaming windowing needs the input in time order. "
              f"{n_windows} window(s) were already written to {output_path} "
              f"and are incomplete.")
        print("  Re-run with --in-memory, which sorts the whole stream first.")
        sys.exit(2)

    print(f"  [{n_windows}] {n_windows:06d}.{ext} written")

    # Write sensor_config.json for the output folder
    config_path = output_path / "sensor_config.json"
    import json
    config_data = {
        "image_width": width,
        "image_height": height,
        "windowing": {
            "mode": config.mode.value,
            "window_time_us": config.window_time_us if config.mode == WindowMode.FIXED_TIME else None,
            "window_count": config.window_count if config.mode == WindowMode.FIXED_COUNT else None,
            "overlap_fraction": config.overlap_fraction,
            "source": str(input_path),
        }
    }
    with open(config_path, 'w') as f:
        json.dump(config_data, f, indent=2)

    print(f"\nDone. Wrote {n_windows} windows ({total_written:,} events) to {output_path}")
    print(f"Config saved to {config_path}")
    print(f"\nVisualize with: uv run dvs-analysis viz {output_path} -o {output_path}/viz/ --all-outputs")


def cmd_convert(args: argparse.Namespace):
    """Run `dvs convert` (`conv`): decode an external event file, window it, write frames.

    The codec is ``--codec`` or detected. The size is ``--width``/``--height``,
    else a RAW header's, else guessed from the first ~100k events; when it
    was not given, the guess is redone over all the (filtered) events and
    replaces the first one if it differs (see the FIXME at that step). A
    streaming codec's batches are merged and time-sorted (a whole-file load
    is not sorted); the events are then optionally noise-filtered (``--filter``,
    in order, with the BAF/refractory times given in microseconds), windowed
    as `dvs window` does, and written as ``NNNNNN.dvs`` or ``.csv`` numbered
    from 1, with a ``sensor_config.json``.

    Exits 1 when no codec matches or nothing is decoded; an error raised
    here exits 1 through :func:`main`.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of `dvs convert`.

    Returns
    -------
    None
        Nothing; the frames are written and a summary printed.
    """
    from rsforge.dvs.io.codecs import get_codec, detect_codec, list_codecs
    from rsforge.dvs.core.windowing import (
        WindowConfig, WindowMode, split_into_windows,
        estimate_window_count,
    )
    from rsforge.dvs.core.resolution import quick_scan_resolution, detect_resolution
    import numpy as np
    import json

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    # Resolve codec
    if args.codec:
        codec = get_codec(args.codec)
        print(f"Using codec: {codec.codec_info.name}")
    else:
        codec = detect_codec(input_path)
        if codec is None:
            available = ", ".join(list_codecs().keys())
            print(f"Error: Could not detect format for {input_path}")
            print(f"Specify with --codec. Available: {available}")
            sys.exit(1)
        print(f"Detected codec: {codec.codec_info.name}")

    # Resolve resolution: explicit args > file header > quick scan
    width = args.width or 0
    height = args.height or 0
    resolution_source = "user"

    if width <= 0 or height <= 0:
        print("Detecting resolution...")
        width, height = quick_scan_resolution(input_path, codec)
        resolution_source = "quick-scan"
        print(f"  Estimated resolution: {width}x{height} (from first ~100K events)")

    # Load events (streaming for large files)
    print(f"Decoding {input_path}...")
    if codec.codec_info.can_stream:
        batches = list(codec.load_file_streaming(input_path, width, height))
        if not batches:
            print("Error: No events decoded.")
            sys.exit(1)
        events = _merge_batches(batches, width, height)
    else:
        events = codec.load_file(input_path, width, height)

    total_events = events.num_events
    if total_events == 0:
        print("Error: No events decoded.")
        sys.exit(1)

    duration_ns = int(events.t.max() - events.t.min())
    duration_ms = duration_ns / 1e6
    duration_s = duration_ns / 1e9

    print(f"  {total_events:,} events over {duration_ms:.1f} ms ({duration_s:.2f} s)")
    print(f"  Resolution: {width}x{height}")

    # --- Noise filtering (optional) ---
    total_removed = 0
    if hasattr(args, 'filter') and args.filter:
        from rsforge.dvs.core.filters import apply_filters

        filter_params = {
            'baf_radius': args.baf_radius,
            'baf_dt_ns': int(args.baf_dt * 1000),  # μs → ns
            'baf_min_neighbors': args.baf_neighbors,
            'baf_polarity_aware': args.baf_polarity,
            'refractory_period_ns': int(args.refractory_period * 1000),  # μs → ns
            'hot_pixel_std': args.hot_pixel_std,
        }

        print(f"Applying filters: {', '.join(args.filter)}")
        for fn in args.filter:
            if fn == 'baf':
                print(f"  baf: radius={args.baf_radius} dt={args.baf_dt:.0f}μs "
                      f"neighbors={args.baf_neighbors} polarity={args.baf_polarity}")
            elif fn == 'refractory':
                print(f"  refractory: period={args.refractory_period:.0f}μs")
            elif fn == 'hot-pixel':
                print(f"  hot-pixel: std={args.hot_pixel_std}")
        events, filter_stats = apply_filters(events, args.filter, filter_params)

        total_removed = sum(s['removed'] for s in filter_stats.values())
        print(f"  Kept {events.num_events:,} / {total_events:,} events "
              f"({total_removed:,} removed, {100 * total_removed / max(total_events, 1):.1f}%)")
        for fname, fstats in filter_stats.items():
            detail = f"  {fname}: removed {fstats['removed']:,}"
            if 'hot_pixels' in fstats:
                detail += f" ({fstats['hot_pixels']} hot pixels masked)"
            print(detail)

        total_events = events.num_events  # update for downstream reporting
        
    # Check if full data suggests a different resolution than quick-scan
    resolution_changed = False
    final_w, final_h = width, height
    # FIXME: "quick-scan" also labels a size read from a RAW file's header,
    # and this step then replaces it with detect_resolution's guess from the
    # events: a RAW headed 1280x720 whose events stay inside 640x480 is
    # written out as 640x480 (re-run on a synthetic file: "Full data
    # suggests 640x480", sensor_config.json image_width 640).
    if resolution_source == "quick-scan":
        final_w, final_h = detect_resolution(events.x, events.y)
        resolution_changed = (final_w != width or final_h != height)
        if resolution_changed:
            print(f"  Note: Full data suggests {final_w}x{final_h} "
                  f"(quick-scan estimated {width}x{height})")

    # Build window config
    config = WindowConfig()

    if args.fps:
        config = WindowConfig.from_fps(args.fps)
        print(f"  Windowing: {args.fps} fps ({config.window_time_us/1000:.2f} ms/window)")
    elif args.time:
        config = WindowConfig.from_time_ms(args.time)
        print(f"  Windowing: {args.time} ms/window")
    elif args.count:
        config = WindowConfig.from_count(args.count)
        print(f"  Windowing: {args.count} events/window")
    else:
        config = WindowConfig.from_fps(30.0)
        print(f"  Windowing: 30 fps default ({config.window_time_us/1000:.2f} ms/window)")

    config.overlap_fraction = min(0.5, max(0.0, args.overlap))
    config.min_events = max(1, args.min_events)

    # Split into windows
    est_count = estimate_window_count(events, config)
    print(f"  Estimated windows: ~{est_count}")
    print("Splitting into windows...")
    windows = split_into_windows(events, config)
    print(f"  Created {len(windows)} windows")

    # Use best available resolution for output
    use_w, use_h = (final_w, final_h) if resolution_changed else (width, height)

    # Update EventBatch dimensions if resolution improved
    if resolution_changed:
        for window in windows:
            window.width = use_w
            window.height = use_h

    # Write output
    out_format = args.out_format
    print(f"Writing {out_format.upper()} files to {output_path}...")

    total_written = 0
    event_counts = []
    for i, window in enumerate(windows):
        frame_num = i + 1
        window.frame_number = frame_num

        if out_format == "dvs":
            _write_window_dvs2(output_path, frame_num, window)
        else:
            _write_window_csv(output_path, frame_num, window)

        total_written += window.num_events
        event_counts.append(window.num_events)

        if (i + 1) % max(1, len(windows) // 10) == 0 or i == len(windows) - 1:
            print(f"  [{i + 1}/{len(windows)}] {frame_num:06d}.{out_format}: "
                  f"{window.num_events:,} events")

    # Write sensor_config.json (always uses best resolution)
    config_data = {
        "image_width": use_w,
        "image_height": use_h,
        "source": {
            "file": str(input_path),
            "codec": codec.codec_info.name,
            "total_events": total_events,
            "duration_ms": round(duration_ms, 2),
        },
        "windowing": {
            "mode": config.mode.value,
            "window_time_us": config.window_time_us if config.mode == WindowMode.FIXED_TIME else None,
            "window_count": config.window_count if config.mode == WindowMode.FIXED_COUNT else None,
            "overlap_fraction": config.overlap_fraction,
        },
    }
    config_path = output_path / "sensor_config.json"
    with open(config_path, 'w') as f:
        json.dump(config_data, f, indent=2)

    # === Post-conversion summary ===
    counts = np.array(event_counts)

    if len(counts) == 0:
        print()
        print(f"{'─' * 50}")
        print("CONVERSION SUMMARY")
        print(f"{'─' * 50}")
        print(f"Source:        {input_path.name} ({codec.codec_info.name})")
        print(f"Resolution:    {use_w}x{use_h}")
        print(f"Duration:      {duration_s:.2f} s ({duration_ms:.1f} ms)")
        print(f"Total events:  {total_events:,}")
        print("Output:        0 frames")
        if hasattr(args, 'filter') and args.filter:
            orig_total = total_events + total_removed
            print(f"Filters:       {', '.join(args.filter)}")
            print(f"  Removed:     {total_removed:,} events "
                  f"({100 * total_removed / max(orig_total, 1):.1f}%)")
            print("  ⚠ All events were filtered out. Try relaxing filter parameters.")
        print(f"{'─' * 50}")
        return

    mean_events = float(counts.mean())
    std_events = float(counts.std())
    min_events = int(counts.min())
    max_events = int(counts.max())
    empty_frames = int(np.sum(counts < 10))

    print()
    print(f"{'─' * 50}")
    print("CONVERSION SUMMARY")
    print(f"{'─' * 50}")
    print(f"Source:        {input_path.name} ({codec.codec_info.name})")
    print(f"Resolution:    {use_w}x{use_h}")
    print(f"Duration:      {duration_s:.2f} s ({duration_ms:.1f} ms)")
    print(f"Total events:  {total_events:,}")
    print(f"Output:        {len(windows)} frames ({out_format.upper()})")
    print(f"Events/frame:  {mean_events:,.0f} ± {std_events:,.0f}")
    print(f"  Range:       {min_events:,} — {max_events:,}")
    if empty_frames > 0:
        print(f"  Near-empty:  {empty_frames} frames (<10 events)")
    print(f"Config:        {config_path}")
    if hasattr(args, 'filter') and args.filter:
        print(f"Filters:       {', '.join(args.filter)}")
        orig_total = total_events + total_removed
        print(f"  Removed:     {total_removed:,} events "
              f"({100 * total_removed / max(orig_total, 1):.1f}%)")
    print(f"{'─' * 50}")

    # Density warnings
    warnings = []

    if mean_events < 100:
        warnings.append(
            f"  ⚠ Sparse frames (avg {mean_events:.0f} events/frame). "
            f"Try lower FPS: --fps {max(1, int(30 * 100 / max(mean_events, 1)))}"
        )
    elif mean_events > 1_000_000:
        warnings.append(
            f"  ⚠ Very dense frames (avg {mean_events:,.0f} events/frame). "
            f"Try higher FPS: --fps {min(1000, int(30 * mean_events / 100_000))}"
        )

    if empty_frames > len(windows) * 0.1:
        warnings.append(
            f"  ⚠ {empty_frames}/{len(windows)} frames nearly empty. "
            f"Scene may have long static periods."
        )

    if resolution_changed and out_format == "dvs":
        warnings.append(
            f"  ⚠ Resolution refined from {width}x{height} → {use_w}x{use_h} after full scan.\n"
            f"    DVS2 headers already written with {use_w}x{use_h} (corrected)."
        )
    elif resolution_changed:
        warnings.append(
            f"  ℹ Resolution refined: {width}x{height} → {use_w}x{use_h} "
            f"(sensor_config.json updated)"
        )

    if warnings:
        print()
        for w in warnings:
            print(w)
        print()

    print(f"Visualize: uv run dvs-analysis viz {output_path} -o {output_path / 'viz'} --all-outputs")


def cmd_codecs(args: argparse.Namespace):
    """Run `dvs codecs`: print the registered codecs and what each can do.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of `dvs codecs`.
    """
    from rsforge.dvs.io.codecs import list_codecs

    codecs = list_codecs()
    print(f"Available codecs ({len(codecs)}):\n")
    print(f"  {'Name':<20} {'Extensions':<16} {'Encode':<8} {'Stream':<8}")
    print(f"  {'-'*20} {'-'*16} {'-'*8} {'-'*8}")
    for name, info in codecs.items():
        exts = ", ".join(info.extensions) if info.extensions else "(none)"
        enc = "yes" if info.can_encode else "no"
        stream = "yes" if info.can_stream else "no"
        print(f"  {name:<20} {exts:<16} {enc:<8} {stream:<8}")


def cmd_summary(args: argparse.Namespace):
    """Run `dvs summary` (`sum`): write a batch summary for a folder of event files.

    Streams the files (after ``--pattern`` and the frame filters), keeping
    each frame's statistics and folding its events into a density map, then
    writes ``_summary.json`` and ``_summary.png`` (and under ``summary/``
    six panel PNGs and ``statistics.json``) to ``--output``, default the
    input folder, and prints the
    key numbers. A file that fails to load is named and left out.

    Exits ``EXIT_DROPPED_FRAMES`` (1) when any file failed, after writing
    what it could; an error raised here exits 1 through :func:`main`.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments of `dvs summary`.

    Returns
    -------
    None
        Nothing; the outcome is printed.
    """
    from rsforge.dvs.io import load_events
    from rsforge.dvs.io.batch import scan_folder
    from rsforge.dvs.core.statistics import compute_statistics
    from rsforge.dvs.core.batch_summary import compute_batch_summary_from_frames
    from rsforge.dvs.renderers.summary_renderer import render_batch_summary
    from rsforge.dvs.visualizers import ColorConfig, ThemeConfig
    
    input_path = Path(args.folder)
    
    # FIXME: prints "Error: ..." and returns, so `dvs summary` on a path that
    # is not a directory exits 0.
    if not input_path.is_dir():
        print(f"Error: {input_path} is not a directory")
        return
    
    # Scan for files
    files = scan_folder(input_path, args.pattern)
    if not files:
        print(f"No DVS files found in {input_path}")
        return
    
    # Apply frame filters
    files = apply_frame_filters(files, args)
    if not files:
        print("No files remaining after frame filter")
        return
    
    print(f"Found {len(files)} files")
    
    # Get resolution
    width, height, _ = resolve_config_and_resolution(args, input_path)
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Build theme/colors
    theme = ThemeConfig(
        dark_mode=not getattr(args, 'light', False),
        dpi=getattr(args, 'dpi', 300),
    )
    colors = ColorConfig()
    
    # Stream the capture: keep this frame's FrameStatistics (flat scalars) and
    # fold its pixel indices into the cumulative density map, then drop the
    # EventBatch. Holding every batch made this command's memory
    # O(frames x events) — 13 bytes/event, so a 100k-frame capture at 150k
    # events/frame needed ~195 GB and died around frame 12,000. The same fold
    # already backs `viz --summary` (see process_batch_parallel's density_out);
    # compute_batch_summary_from_frames is pinned identical to the
    # batch-holding compute_batch_summary by
    # test_batch_summary_streaming_matches_batch_holding, and this call site by
    # test_cmd_summary_matches_batch_holding_reference.
    import numpy as np

    from rsforge.common.frame_drops import DropLedger, STAGE_READ
    from rsforge.dvs.io.batch import extract_frame_number

    print("Loading event data...")
    stats_list = []
    failed_loads = DropLedger()
    # Allocated from the FIRST batch's own dims, not the resolved width/height:
    # load_binary reads the resolution from the DVS2 header and ignores the
    # arguments, so those can differ — and the map must match the dims
    # _finalize_batch_summary reads back off stats_list[0].
    density_flat = None
    dens_w = dens_h = 0

    for i, file_info in enumerate(files):
        try:
            # Order matters: every step that can raise runs BEFORE the append,
            # so a frame is never in both stats_list and the ledger (which would
            # make num_frames + frames_dropped exceed the file count and let the
            # summary contradict its own drop list).
            batch = load_events(file_info.path, width, height)
            stats = compute_statistics(batch)

            if density_flat is None:
                dens_w, dens_h = batch.width, batch.height
                density_flat = np.zeros(dens_w * dens_h, dtype=np.int64)
            if batch.num_events > 0:
                flat = (batch.y.astype(np.int32) * np.int32(dens_w)
                        + batch.x.astype(np.int32))
                density_flat += np.bincount(flat, minlength=density_flat.size)

            stats_list.append(stats)
        except Exception as e:
            failed_loads.record(extract_frame_number(file_info.path.name),
                                file_info.path, STAGE_READ)
            print(f"  Warning: Failed to load {file_info.path.name}: {e}")
        else:
            # In the else clause, not the try: a failing progress print is a
            # stdout fault, not a lost frame, and must not be recorded as a drop.
            if (i + 1) % max(1, len(files) // 10) == 0 or i == len(files) - 1:
                print(f"  [{i + 1}/{len(files)}] {file_info.path.name}")

    if not stats_list:
        print("No valid batches found")
        # Every file failing is the loudest possible drop, not a quiet no-op:
        # report and fail here too, or the one case where nothing survived would
        # be the one case that exited 0.
        _report_and_exit_on_drops(failed_loads, len(files))
        return

    print(f"\nComputing summary for {len(stats_list)} frames...")

    # Compute summary
    summary = compute_batch_summary_from_frames(
        stats_list, density_flat.reshape(dens_h, dens_w))
    # Same field, same source as viz's: the frames this command's own loop
    # could not load. Doctrine §4.2 wants the key on every _summary.json, and
    # this command writes one too.
    summary.drops = failed_loads

    # Save JSON
    json_path = output_path / "_summary.json"
    summary.save_json(json_path)
    print(f"Saved statistics to {json_path}")
    
    # Render summary plot
    plot_path = output_path / "_summary.png"
    render_batch_summary(summary, plot_path, colors=colors, theme=theme)
    print(f"Saved summary plot to {plot_path}")
    
    # Print summary
    total_anomalies = summary.empty_frames + summary.event_spike_frames + summary.polarity_imbalanced_frames
    print(f"\n{'─' * 40}")
    print("BATCH SUMMARY")
    print(f"{'─' * 40}")
    print(f"Frames:        {summary.num_frames}")
    print(f"Total events:  {summary.total_events:,}")
    print(f"Events/frame:  {summary.events_mean:,.0f} ± {summary.events_std:,.0f}")
    print(f"Polarity:      {summary.polarity_ratio_mean:.1%} positive")
    print(f"Coverage:      {summary.coverage_mean:.2f}% ± {summary.coverage_std:.2f}%")
    print(f"{'─' * 40}")
    print(f"Anomalies:     {total_anomalies}")
    print(f"  Empty:       {summary.empty_frames}")
    print(f"  Spikes:      {summary.event_spike_frames}")
    print(f"  Polarity:    {summary.polarity_imbalanced_frames}")

    # Last, so the summary this run DID produce is on disk and on screen before
    # the command fails. §4.2: a lane that dropped frames must exit non-zero.
    _report_and_exit_on_drops(failed_loads, len(files))


def _report_and_exit_on_drops(dropped, total):
    """Print the DROPPED block and exit non-zero, or return if nothing dropped.

    `summary` writes a _summary.json exactly as `viz --summary` does, so it owes
    the same two obligations §4.2 attaches to the count it now records: name the
    frames on the console, and fail the lane. Before this, a frame that would
    not load printed one `Warning:` line and the command exited 0 — the summary
    would have asserted a drop the exit code denied.
    """
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    if not dropped:
        return
    dropped.report(total,
                   consequence="Absent from the summary's per-frame statistics "
                               "and from every aggregate computed over them "
                               "(event rate, polarity, coverage, density).")
    sys.exit(EXIT_DROPPED_FRAMES)


# ============================================================================
# Helpers
# ============================================================================

def _parse_color_arg(color_str, default):
    """Parse 'R,G,B' string to tuple, or return default."""
    if color_str is None:
        return default
    try:
        return tuple(int(c.strip()) for c in color_str.split(','))
    except (ValueError, AttributeError):
        return default


def _merge_batches(batches, width, height):
    """Merge list of EventBatch into one continuous batch, sorted by time."""
    import numpy as np
    from rsforge.dvs.core.events import EventBatch

    x = np.concatenate([b.x for b in batches])
    y = np.concatenate([b.y for b in batches])
    t = np.concatenate([b.t for b in batches])
    p = np.concatenate([b.p for b in batches])

    sort_idx = np.argsort(t)
    return EventBatch(
        x=x[sort_idx], y=y[sort_idx], t=t[sort_idx], p=p[sort_idx],
        width=width, height=height, frame_number=-1,
    )


def _write_window_dvs2(output_path, frame_num, window):
    """Write a window as DVS2 binary file."""
    from rsforge.dvs.io.codecs.dvs2_codec import DVS2Codec
    codec = DVS2Codec()
    filepath = output_path / f"{frame_num:06d}.dvs"
    window.capture_start_ns = int(window.t.min()) if window.num_events > 0 else 0
    window.capture_end_ns = int(window.t.max()) if window.num_events > 0 else 0
    codec.encode_file(filepath, window)


def _write_window_csv(output_path, frame_num, window):
    """Write a window as CSV file."""
    filepath = output_path / f"{frame_num:06d}.csv"
    with open(filepath, 'w') as f:
        f.write("x,y,t,p\n")
        for j in range(window.num_events):
            f.write(f"{window.x[j]},{window.y[j]},{window.t[j]},{window.p[j]}\n")


def add_resolution_args(parser: argparse.ArgumentParser):
    """Add ``--width``, ``--height`` and ``--config``/``-c`` to a subcommand.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The subcommand's parser.
    """
    parser.add_argument('--width', type=int, default=0,
                        help='Image width (0=from config)')
    parser.add_argument('--height', type=int, default=0,
                        help='Image height (0=from config)')
    parser.add_argument('--config', '-c', type=str, default=None,
                        help='Path to sensor_config.json')


def add_frame_filter_args(parser: argparse.ArgumentParser):
    """Add ``--start-frame``, ``--end-frame`` and ``--skip`` to a subcommand.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The subcommand's parser.
    """
    parser.add_argument('--start-frame', type=int, default=None,
                        help='First frame number to process (by filename, e.g., 10 for 000010.csv)')
    parser.add_argument('--end-frame', type=int, default=None,
                        help='Last frame number to process (by filename)')
    parser.add_argument('--skip', type=str, default=None,
                        help='Path to skip file listing frame numbers to exclude')


def apply_frame_filters(files: "list[FileInfo]", args: argparse.Namespace):
    """Filter files by the frame flags, printing what was loaded and dropped.

    A ``--skip`` file that does not exist prints a warning and is ignored.

    Parameters
    ----------
    files : "list[FileInfo]"
        Files from :func:`~rsforge.dvs.io.batch.scan_folder`.
    args : argparse.Namespace
        Parsed arguments with ``skip``, ``start_frame`` and ``end_frame``.

    Returns
    -------
    list
        The kept files (see :func:`~rsforge.dvs.io.batch.filter_frames`).
    """
    from rsforge.dvs.io import filter_frames, parse_skip_file
    
    skip_frames = None
    if args.skip:
        skip_path = Path(args.skip)
        if skip_path.exists():
            skip_frames = parse_skip_file(skip_path)
            print(f"Loaded {len(skip_frames)} frame numbers to skip from {skip_path}")
        else:
            # FIXME: a --skip file that does not exist only warns and the run
            # goes on with nothing skipped; a named input should fail loud.
            print(f"Warning: Skip file not found: {skip_path}")
    
    original_count = len(files)
    files = filter_frames(
        files,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        skip_frames=skip_frames,
    )
    
    if len(files) < original_count:
        print(f"Frame filter: {original_count} → {len(files)} files")
        if args.start_frame is not None or args.end_frame is not None:
            range_str = f"{args.start_frame or 'start'} to {args.end_frame or 'end'}"
            print(f"  Range: {range_str}")
    
    return files


def main():
    """Run the dvs CLI (``dvs-analysis``, ``rsforge dvs``, ``python -m rsforge.dvs``).

    Parses the subcommand and runs it. A flag error exits 2 (argparse); an
    exception from the subcommand prints ``Error: <message>`` to stderr and
    exits 1; a subcommand's own ``sys.exit`` passes through.
    """
    parser = argparse.ArgumentParser(
        description="DVS event data analysis and visualization",
    )
    
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # load command
    load_parser = subparsers.add_parser("load", help="Load and display info about a DVS file")
    load_parser.add_argument("file", help="Path to CSV or DVS file")
    add_resolution_args(load_parser)
    load_parser.set_defaults(func=cmd_load)
    
    # scan command
    scan_parser = subparsers.add_parser("scan", help="Scan folder for DVS files")
    scan_parser.add_argument("folder", help="Path to folder")
    scan_parser.add_argument("--pattern", "-p", help="Glob pattern (e.g., 'dvs_*.csv')")
    scan_parser.add_argument("--verbose", "-v", action="store_true", help="Show event counts")
    add_resolution_args(scan_parser)
    scan_parser.set_defaults(func=cmd_scan)
    
    # stats command
    stats_parser = subparsers.add_parser("stats", help="Compute batch statistics")
    stats_parser.add_argument("folder", help="Path to folder")
    stats_parser.add_argument("--pattern", "-p", help="Glob pattern")
    add_resolution_args(stats_parser)
    stats_parser.set_defaults(func=cmd_stats)
    
    # visualize command
    viz_parser = subparsers.add_parser("visualize", aliases=["viz"],
                                        help="Visualize DVS events")
    viz_parser.add_argument("input", help="Path to file or folder")
    viz_parser.add_argument("--output", "-o", help="Output path (file or folder)")
    viz_parser.add_argument("--pattern", "-p", help="Glob pattern for batch mode")
    add_resolution_args(viz_parser)
    add_frame_filter_args(viz_parser)
    
    # Output mode
    viz_parser.add_argument("--individual", "-i", action="store_true",
                            help="Save each visualization separately")
    viz_parser.add_argument("--raw", "-r", action="store_true",
                            help="Fast raw PNG export (no matplotlib)")
    viz_parser.add_argument("--workers", "-w", type=int, default=None,
                            help="Number of parallel workers (default: half the "
                                 "CPUs this process may use, capped by the "
                                 "number of frames)")
    viz_parser.add_argument("--preset", type=str, default=None,
                            help="Categories to render, comma-separated: "
                                 "spatial, temporal, summary, validation, ml. "
                                 "Also 'primary' (the default: spatial,summary,"
                                 "temporal) and 'all'")
    viz_parser.add_argument("--only", type=str, default=None,
                            help="Render exactly these visualizers "
                                 "(comma-separated names); overrides --preset")
    # NB: --exclude, not --skip. This lane's --skip already means "path to a
    # file listing frame numbers to exclude" (add_frame_filter_args), and the
    # Lane Doctrine requires a flag name to mean one thing.
    viz_parser.add_argument("--exclude", type=str, default=None,
                            help="Drop these visualizers (comma-separated names)")
    viz_parser.add_argument("--flat", action="store_true",
                            help="Use flat output (frame_vizname.png) instead of subfolders (vizname/frame.png)")
    viz_parser.add_argument("--summary", "-s", action="store_true",
                            help="Generate batch summary (JSON stats + summary plot) after processing")
    viz_parser.add_argument("--all-outputs", "-a", action="store_true",
                            help="Generate all outputs: every visualizer "
                                 "(--preset all), summary, and ghost trail")

    # Ghost trail
    viz_parser.add_argument("--ghost", action="store_true",
                            help="Generate ghost trail (multi-frame decay visualization)")
    viz_parser.add_argument("--ghost-decay", type=float, default=0.85,
                            help="Ghost trail decay factor per frame, 0.0-1.0 "
                                 "(default: 0.85 ≈ 15 frame trail). A longer "
                                 "trail needs a longer parallel warm-up (33 "
                                 "frames at 0.85, 265 at 0.98), so above ~0.95 "
                                 "the pass runs single-threaded on all but very "
                                 "long captures")
    viz_parser.add_argument("--ghost-color", type=str, default=None,
                            help="Ghost trail RGB color (default: '0,200,210' teal)")
    
    # Theme
    viz_parser.add_argument("--light", action="store_true",
                            help="Use light theme (default: dark)")
    viz_parser.add_argument("--dpi", type=int, default=150,
                            help="Output DPI (default: 150)")
    
    # Colors
    viz_parser.add_argument("--positive-color", type=str,
                            help="Positive event RGB (e.g., '0,0,255')")
    viz_parser.add_argument("--negative-color", type=str,
                            help="Negative event RGB (e.g., '255,0,0')")
    viz_parser.add_argument("--background-color", type=str,
                            help="Background RGB (e.g., '0,0,0')")
    viz_parser.add_argument("--ignore-config-colors", action="store_true",
                            help="Ignore colors from sensor_config.json")
    viz_parser.add_argument("--quiet", "-q", action="store_true",
                            help="Suppress progress output")

    viz_parser.set_defaults(func=cmd_visualize)
    
    # compare command
    cmp_parser = subparsers.add_parser("compare", aliases=["cmp"],
                                        help="Compare two DVS recordings")
    cmp_parser.add_argument("input_a", help="Path to first file or folder")
    cmp_parser.add_argument("input_b", help="Path to second file or folder")
    cmp_parser.add_argument("--output", "-o", help="Output path (file or folder)")
    cmp_parser.add_argument("--labels", nargs=2, metavar=("LABEL_A", "LABEL_B"),
                            default=["A", "B"], help="Labels for the two inputs")
    cmp_parser.add_argument("--pattern", "-p", help="Glob pattern for batch mode")
    cmp_parser.add_argument("--validation", action="store_true",
                            help="Use timestamp validation visualizers")
    cmp_parser.add_argument("--workers", "-w", type=int, default=None,
                            help="Number of parallel workers (default: half the "
                                 "CPUs this process may use, capped by the "
                                 "number of frames)")
    add_resolution_args(cmp_parser)
    add_frame_filter_args(cmp_parser)
    
    # Theme
    cmp_parser.add_argument("--light", action="store_true",
                            help="Use light theme (default: dark)")
    cmp_parser.add_argument("--dpi", type=int, default=150,
                            help="Output DPI (default: 150)")
    
    cmp_parser.set_defaults(func=cmd_compare)
    
    # summary command
    sum_parser = subparsers.add_parser("summary", aliases=["sum"],
                                        help="Generate batch summary statistics")
    sum_parser.add_argument("folder", help="Path to folder containing DVS files")
    sum_parser.add_argument("--output", "-o", help="Output path (default: same as input)")
    sum_parser.add_argument("--pattern", "-p", help="Glob pattern (e.g., 'dvs_*.csv')")
    add_resolution_args(sum_parser)
    add_frame_filter_args(sum_parser)
    
    # Theme
    sum_parser.add_argument("--light", action="store_true",
                            help="Use light theme (default: dark)")
    sum_parser.add_argument("--dpi", type=int, default=150,
                            help="Output DPI (default: 150)")
    
    sum_parser.set_defaults(func=cmd_summary)
    
    # window command
    win_parser = subparsers.add_parser("window", aliases=["win"],
                                        help="Split continuous event stream into windows")
    win_parser.add_argument("input", help="Path to continuous CSV file or folder to concatenate")
    win_parser.add_argument("--output", "-o", required=True,
                            help="Output folder for windowed CSV files")
    add_resolution_args(win_parser)
    
    # Windowing mode
    win_mode = win_parser.add_mutually_exclusive_group()
    win_mode.add_argument("--time", "-t", type=float, default=None,
                          help="Window duration in milliseconds (default: 33.3ms = 30fps)")
    win_mode.add_argument("--count", "-n", type=int, default=None,
                          help="Events per window (fixed count mode)")
    win_mode.add_argument("--fps", type=float, default=None,
                          help="Target frame rate (e.g., 30, 60)")
    
    win_parser.add_argument("--overlap", type=float, default=0.0,
                            help="Window overlap fraction (0.0-0.5, default: 0)")
    win_parser.add_argument("--min-events", type=int, default=1,
                            help="Minimum events per window (default: 1)")
    # FIXME: --pattern is parsed and never used: cmd_window reads every
    # .csv/.dvs/.evt2 file of a folder input (resolve_continuous_files takes
    # no pattern).
    win_parser.add_argument("--pattern", "-p", help="Glob pattern when input is folder")
    # Windowing loads the whole stream into one array and sorts it, so its
    # memory is unbounded in the input. 100M events is ~1.3 GB loaded and
    # ~3.9 GB peak — well past any real continuous recording, and far short of
    # a per-frame capture folder, which is the input that kills it.
    win_parser.add_argument("--max-events", type=int, default=100_000_000,
                            help="With --in-memory, refuse inputs estimated "
                                 "above this many events (default: 100000000; "
                                 "0 disables). Ignored when streaming.")
    # Streaming is the default: it holds one window, not the recording. The
    # in-memory path sorts the whole stream first, which is what an input whose
    # timestamps are not already in order requires.
    win_parser.add_argument("--in-memory", action="store_true",
                            help="Load and globally sort the whole stream "
                                 "before splitting, instead of streaming it. "
                                 "Needed only for inputs that are not already "
                                 "in time order; memory grows with the "
                                 "recording.")
    win_parser.add_argument("--format", choices=["csv", "dvs", "both"], default="csv",
                            help="Output format: csv, dvs (binary), or both (default: csv)")

    win_parser.set_defaults(func=cmd_window)
    
    # convert command
    conv_parser = subparsers.add_parser("convert", aliases=["conv"],
                                        help="Decode external event format, window, and save as DVS2/CSV frames")
    conv_parser.add_argument("input", help="Path to input file (e.g., data.raw, data.bin)")
    conv_parser.add_argument("--output", "-o", required=True,
                             help="Output folder for converted frames")
    conv_parser.add_argument("--codec", type=str, default=None,
                             help="Input codec name (auto-detected if omitted). "
                                  "Use 'codecs' command to list available.")
    conv_parser.add_argument("--width", type=int, default=0,
                             help="Image width (auto-detected if omitted)")
    conv_parser.add_argument("--height", type=int, default=0,
                             help="Image height (auto-detected if omitted)")

    conv_win_mode = conv_parser.add_mutually_exclusive_group()
    conv_win_mode.add_argument("--time", "-t", type=float, default=None,
                               help="Window duration in milliseconds")
    conv_win_mode.add_argument("--count", "-n", type=int, default=None,
                               help="Events per window (fixed count mode)")
    conv_win_mode.add_argument("--fps", type=float, default=None,
                               help="Target frame rate (e.g., 30, 60)")

    conv_parser.add_argument("--overlap", type=float, default=0.0,
                             help="Window overlap fraction (0.0-0.5)")
    conv_parser.add_argument("--min-events", type=int, default=1,
                             help="Minimum events per window")
    conv_parser.add_argument("--out-format", choices=["csv", "dvs"], default="dvs",
                             help="Output frame format (default: dvs)")

    # Noise filtering
    conv_parser.add_argument("--filter", action="append", default=None,
                             choices=["baf", "refractory", "hot-pixel"],
                             help="Apply noise filter (repeatable, applied in order)")
    conv_parser.add_argument("--baf-radius", type=int, default=1,
                             help="BAF spatial radius: 1=3x3, 2=5x5 (default: 1)")
    conv_parser.add_argument("--baf-dt", type=float, default=7000,
                             help="BAF time threshold in microseconds (default: 7000 = 7ms)")
    conv_parser.add_argument("--baf-neighbors", type=int, default=1,
                             help="BAF minimum supporting neighbors (default: 1)")
    conv_parser.add_argument("--baf-polarity", action="store_true", default=False,
                             help="BAF only counts same-polarity neighbors")
    conv_parser.add_argument("--refractory-period", type=float, default=1000,
                             help="Refractory period in microseconds (default: 1000 = 1ms)")
    conv_parser.add_argument("--hot-pixel-std", type=float, default=4.0,
                             help="Hot pixel threshold: mean + N*std (default: 4.0)")

    conv_parser.set_defaults(func=cmd_convert)
    
    # codecs command
    codecs_parser = subparsers.add_parser("codecs", help="List available format codecs")
    codecs_parser.set_defaults(func=cmd_codecs)
    
    args = parser.parse_args()
    
    try:
        args.func(args)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
