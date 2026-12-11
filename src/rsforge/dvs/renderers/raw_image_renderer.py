"""Fast raw image export using PIL."""

from pathlib import Path
from typing import Optional, Sequence

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics, compute_statistics
from rsforge.dvs.visualizers import get_visualizer, ColorConfig, DEFAULT_COLORS


def save_raw_image(
    batch: EventBatch,
    visualizer_name: str,
    output_path: str | Path,
    stats: FrameStatistics = None,
    colors: ColorConfig = None,
) -> Optional[Path]:
    """Save one visualizer's raw render as a PNG with PIL (no matplotlib).

    Parameters
    ----------
    batch : EventBatch
        The frame's events.
    visualizer_name : str
        The registered visualizer.
    output_path : str | Path
        The PNG to write; its parent is created.
    stats : FrameStatistics
        The frame's statistics; None computes them. Default None.
    colors : ColorConfig
        The event colours; None takes ``DEFAULT_COLORS``. Default None.

    Returns
    -------
    Optional[Path]
        ``output_path``, or None (nothing written) when the visualizer has no
        raw render.
    """
    from PIL import Image
    
    output_path = Path(output_path)
    stats = stats or compute_statistics(batch)
    colors = colors or DEFAULT_COLORS
    
    viz = get_visualizer(visualizer_name)
    result = viz.compute(batch, stats)
    
    try:
        rgb = viz.render_raw(result, colors=colors)
    except NotImplementedError:
        return None
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if rgb.ndim == 2:
        # Grayscale
        img = Image.fromarray(rgb, mode='L')
    else:
        img = Image.fromarray(rgb, mode='RGB')
    
    img.save(output_path)
    return output_path


def save_all_raw(
    batch: EventBatch,
    output_folder: str | Path,
    stats: FrameStatistics = None,
    colors: ColorConfig = None,
    frame_stem: str = "",
    flat: bool = False,
    results: dict = None,
    names: Optional[Sequence[str]] = None,
) -> dict:
    """Save the raw render of every selected visualizer that has one, as PNGs.

    Visualizers without a raw render are computed and skipped.

    Parameters
    ----------
    batch : EventBatch
        The frame's events.
    output_folder : str | Path
        The output directory, created if absent.
    stats : FrameStatistics
        The frame's statistics; None computes them. Default None.
    colors : ColorConfig
        The event colours; None takes ``DEFAULT_COLORS``. Default None.
    frame_stem : str
        Frame identifier in the file names (e.g. ``"000123"``). Default
        ``""``.
    flat : bool
        True: ``<folder>/<stem>_<name>.png``; False:
        ``<folder>/<name>/<stem>.png``. Default False.
    results : dict
        Optional ``{name: VisualizerResult}`` cache shared with the caller,
        so a visualizer computed here is not recomputed by another output
        mode for the same frame; filled in as results are computed. Default
        None.
    names : Optional[Sequence[str]]
        Visualizer names to consider; None (or empty) means every registered
        one. Pass the resolve_visualizers() result so --preset/--only/
        --exclude apply here too. Default None.

    Returns
    -------
    dict
        Visualizer name to the saved path, for those with a raw render.
    """
    from rsforge.dvs.visualizers import VISUALIZERS
    
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    stats = stats or compute_statistics(batch)
    colors = colors or DEFAULT_COLORS
    
    saved = {}
    
    for name in (names if names else list(VISUALIZERS)):
        viz_cls = VISUALIZERS[name]
        viz = viz_cls()
        result = None if results is None else results.get(name)
        if result is None:
            result = viz.compute(batch, stats)
            if results is not None:
                results[name] = result

        try:
            rgb = viz.render_raw(result, colors=colors)
            
            if flat:
                output_path = output_folder / f"{frame_stem}_{name}.png"
            else:
                viz_folder = output_folder / name
                viz_folder.mkdir(parents=True, exist_ok=True)
                output_path = viz_folder / f"{frame_stem}.png"
            
            from PIL import Image
            if rgb.ndim == 2:
                img = Image.fromarray(rgb, mode='L')
            else:
                img = Image.fromarray(rgb, mode='RGB')
            img.save(output_path)
            
            saved[name] = output_path
        except NotImplementedError:
            continue
    
    return saved
