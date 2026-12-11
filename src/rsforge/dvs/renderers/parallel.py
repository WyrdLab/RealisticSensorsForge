"""Parallel batch processing for visualizations."""

from concurrent.futures import as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple
import time

from rsforge.common.parallel import process_pool, resolve_workers

if TYPE_CHECKING:
    import numpy as np


@dataclass
class BatchConfig:
    """Settings for one parallel visualization pass, shipped to every worker.

    Attributes
    ----------
    width : int
        Sensor width passed to the loaders (0 detects per file).
    height : int
        Sensor height, likewise.
    colors_rgb : Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]
        Positive, negative and background RGB.
    dark_mode : bool
        Dark theme. Default True.
    dpi : int
        Matplotlib DPI. Default 300 (the CLI passes its ``--dpi``).
    output_modes : Tuple[str, ...]
        ``raw`` and/or ``individual`` (any other value is treated as
        ``individual``), run in the tuple's order on one load. Default
        ``("individual",)``.
    flat_output : bool
        ``<stem>_<name>.png`` in the output folder instead of
        ``<name>/<stem>.png``. Default False.
    prefer_raw : bool
        In ``individual`` mode, use a visualizer's raw (PIL) render when it
        has one, matplotlib otherwise. Default True.
    viz_names : Tuple[str, ...]
        Which visualizers to render, already resolved by resolve_visualizers()
        in the parent so every mode and every worker agree on one list.
        Default empty.
    collect_summary : bool
        Carry each frame's summary payload back on BatchResult so the batch
        summary needs no second pass. Off by default: it costs a little
        pickling per frame, and only `--summary` consumes it. Default False.
    """

    width: int
    height: int
    colors_rgb: Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]  # pos, neg, bg
    dark_mode: bool = True
    dpi: int = 300
    output_modes: Tuple[str, ...] = ("individual",)  # any combo of: individual, raw
    flat_output: bool = False  # If False, use subfolders (vizname/frame.png)
    prefer_raw: bool = True  # Use PIL for visualizers that support render_raw
    # Which visualizers to render, already resolved by resolve_visualizers()
    # in the parent so every mode and every worker agree on one list.
    viz_names: Tuple[str, ...] = ()
    # Carry each frame's summary payload back on BatchResult so the batch
    # summary needs no second pass. Off by default: it costs a little pickling
    # per frame, and only `--summary` consumes it.
    collect_summary: bool = False


@dataclass 
class BatchResult:
    """One file's outcome from :func:`process_batch_parallel`.

    The worker already loads and stats every frame, so the batch summary can
    fold into this pass instead of re-loading the whole capture.

    ``stats`` is a flat scalar dataclass, so one per frame is cheap and is
    kept. ``density_flat`` is NOT: it is this frame's pixel indices, and
    process_batch_parallel accumulates it into the caller's density map the
    moment the result arrives and then sets it back to None. That matters
    because every BatchResult is retained for the whole run -- anything
    per-event left on this object would make parent memory grow with frame
    count, which is exactly what this change exists to stop.

    Attributes
    ----------
    input_path : str
        The event file.
    output_paths : List[str]
        The images written.
    num_events : int
        Events in the file; 0 on failure.
    success : bool
        Whether the file was loaded and rendered.
    error : Optional[str]
        The exception's message on failure. Default None.
    processing_time_ms : float
        Wall time in the worker. Default 0.0.
    stats : Optional[object]
        The frame's FrameStatistics, with ``collect_summary`` only. Default
        None.
    density_flat : Optional[object]
        The frame's int32 pixel indices ``y * width + x``, with
        ``collect_summary`` and events only; None once accumulated. Default
        None.
    """

    input_path: str
    output_paths: List[str]
    num_events: int
    success: bool
    error: Optional[str] = None
    processing_time_ms: float = 0.0
    # --- summary payload (populated only when config.collect_summary) ---
    # The worker already loads and stats every frame, so the batch summary can
    # fold into this pass instead of re-loading the whole capture.
    #
    # `stats` is a flat scalar dataclass, so one per frame is cheap and is kept.
    # `density_flat` is NOT: it is this frame's pixel indices, and
    # process_batch_parallel accumulates it into the caller's density map the
    # moment the result arrives and then sets it back to None. That matters
    # because every BatchResult is retained for the whole run — anything
    # per-event left on this object would make parent memory grow with frame
    # count, which is exactly what this change exists to stop.
    stats: Optional[object] = None                    # FrameStatistics
    density_flat: Optional[object] = None             # np.ndarray, y*width + x


def _render_individual(batch, stats, output_folder, frame_stem, config,
                       colors, theme, results=None):
    """Render the selected visualizers, using raw (PIL) when available.

    Renders exactly config.viz_names, which the parent resolved once via
    resolve_visualizers(). `results` is an optional {viz_name: VizResult} cache
    shared with the other output mode for this frame, so a visualizer wanted by
    both `raw` and `individual` is computed once.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from rsforge.dvs.visualizers import VISUALIZERS

    output_paths = []
    for name in config.viz_names:
        viz_cls = VISUALIZERS[name]
        if config.flat_output:
            out = output_folder / f"{frame_stem}_{name}.png"
        else:
            viz_folder = output_folder / name
            viz_folder.mkdir(parents=True, exist_ok=True)
            out = viz_folder / f"{frame_stem}.png"

        viz = viz_cls()
        result = None if results is None else results.get(name)
        if result is None:
            result = viz.compute(batch, stats)
            if results is not None:
                results[name] = result

        # Try fast PIL path first
        if config.prefer_raw:
            try:
                rgb = viz.render_raw(result, colors=colors)
                from PIL import Image
                if rgb.ndim == 2:
                    img = Image.fromarray(rgb, mode='L')
                else:
                    img = Image.fromarray(rgb, mode='RGB')
                out.parent.mkdir(parents=True, exist_ok=True)
                img.save(out)
                output_paths.append(str(out))
                continue
            except NotImplementedError:
                pass  # Fall through to matplotlib

        # Matplotlib path - reuse precomputed result
        fig, ax = plt.subplots(figsize=(8, 6), facecolor=theme.fig_facecolor)
        viz.render_matplotlib(result, ax, colors=colors, theme=theme)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=theme.dpi, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        output_paths.append(str(out))

    return output_paths


def _process_single_file(args: Tuple) -> BatchResult:
    """Worker function for parallel processing. Must be at module level for pickling."""
    input_path, output_folder, frame_num, config = args
    
    start_time = time.perf_counter()
    
    try:
        # Import inside worker to avoid pickling issues
        from rsforge.dvs.io import load_events
        from rsforge.dvs.core.statistics import compute_statistics
        from rsforge.dvs.visualizers import ColorConfig, ThemeConfig
        from rsforge.dvs.renderers.raw_image_renderer import save_all_raw
        
        input_path = Path(input_path)
        output_folder = Path(output_folder)
        
        # Single load + stats for all modes
        batch = load_events(input_path, config.width, config.height)
        stats = compute_statistics(batch)
        
        colors = ColorConfig(
            positive_rgb=config.colors_rgb[0],
            negative_rgb=config.colors_rgb[1],
            background_rgb=config.colors_rgb[2],
        )
        theme = ThemeConfig(dark_mode=config.dark_mode, dpi=config.dpi)
        
        frame_stem = f"{frame_num:06d}"
        output_paths = []
        # Per-frame cache of visualizer results, shared across output modes so
        # a visualizer wanted by two modes is computed once.
        viz_results = {}

        for mode in config.output_modes:
            if mode == "raw":
                saved = save_all_raw(batch, output_folder, stats, colors,
                                    frame_stem=frame_stem, flat=config.flat_output,
                                    results=viz_results, names=config.viz_names)
                output_paths.extend(str(p) for p in saved.values())

            else:  # individual
                paths = _render_individual(batch, stats, output_folder,
                                           frame_stem, config, colors, theme,
                                           results=viz_results)
                output_paths.extend(paths)

        elapsed = (time.perf_counter() - start_time) * 1000

        # Summary payload: this frame's pixel indices, not the batch itself.
        # int32 is enough for any real sensor (width*height << 2^31) and halves
        # what crosses the pickle boundary versus int64.
        density_flat = None
        if config.collect_summary and batch.num_events > 0:
            import numpy as np
            density_flat = (batch.y.astype(np.int32) * np.int32(batch.width)
                            + batch.x.astype(np.int32))

        return BatchResult(
            input_path=str(input_path),
            output_paths=output_paths,
            num_events=batch.num_events,
            success=True,
            processing_time_ms=elapsed,
            stats=stats if config.collect_summary else None,
            density_flat=density_flat,
        )
        
    except Exception as e:
        elapsed = (time.perf_counter() - start_time) * 1000
        return BatchResult(
            input_path=str(input_path),
            output_paths=[],
            num_events=0,
            success=False,
            error=str(e),
            processing_time_ms=elapsed,
        )


def process_batch_parallel(
    files: List[Path],
    output_folder: Path,
    config: BatchConfig,
    workers: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, BatchResult], None]] = None,
    density_out: Optional["np.ndarray"] = None,
) -> List[BatchResult]:
    """Load and render many DVS files in parallel processes, one file per task.

    Each file is loaded once and rendered in every ``config.output_modes``
    mode into ``output_folder``, named by its frame number (from the file
    name, else its position), 6 digits. A failing file becomes a BatchResult
    with ``success`` False rather than an exception.

    Parameters
    ----------
    files : List[Path]
        The input files.
    output_folder : Path
        The output directory, created if absent.
    config : BatchConfig
        The pass's settings.
    workers : Optional[int]
        Worker processes; None takes ``resolve_workers``' default (half the
        CPUs this process may use, capped by the file count). Default None.
    progress_callback : Optional[Callable[[int, int, BatchResult], None]]
        ``callback(completed, total, result)`` after each file, in completion
        order. Default None.
    density_out : Optional["np.ndarray"]
        Optional flat int64 array of length width*height. When given (with
        config.collect_summary), each frame's pixel indices are accumulated
        into it AS THE RESULT ARRIVES and then released, so the batch summary
        can be built without a second pass over the capture and without
        parent memory growing per frame. Default None.

    Returns
    -------
    List[BatchResult]
        One per file, sorted by input path STRING (not frame order).
    """
    if not files:
        return []
    
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Determine worker count
    workers = resolve_workers(len(files), workers)
    
    # Build work items
    from rsforge.dvs.io.batch import extract_frame_number
    work_items = []
    for i, f in enumerate(files):
        # Extract frame number (shared lane extractor); fall back to ordinal
        frame_num = extract_frame_number(f.name)
        if frame_num < 0:
            frame_num = i
        work_items.append((str(f), str(output_folder), frame_num, config))
    
    results = []
    completed = 0
    
    with process_pool(workers) as executor:
        futures = {executor.submit(_process_single_file, item): item for item in work_items}
        
        for future in as_completed(futures):
            result = future.result()
            # Fold this frame into the density map and drop its per-event data
            # before the result is retained (see BatchResult.density_flat).
            if density_out is not None and result.density_flat is not None:
                import numpy as np
                density_out += np.bincount(result.density_flat,
                                           minlength=density_out.size)
            result.density_flat = None
            results.append(result)
            completed += 1
            
            if progress_callback:
                progress_callback(completed, len(files), result)
    
    # Sort by input path to maintain order
    results.sort(key=lambda r: r.input_path)
    
    return results
