"""DVS event visualizers."""

from typing import Optional, Sequence, Union

from rsforge.dvs.visualizers.base import (
    BaseVisualizer,
    VisualizerResult,
    VISUALIZERS,
    register,
    get_visualizer,
    list_visualizers,
)
from rsforge.dvs.visualizers.colors import (
    ColorConfig,
    ThemeConfig,
    make_diverging_colormap,
    DEFAULT_COLORS,
    DEFAULT_THEME,
)

# Import all visualizers to trigger registration
# Spatial
from rsforge.dvs.visualizers import polarity_frame  # noqa: F401 (imported to register)
from rsforge.dvs.visualizers import density_map  # noqa: F401 (imported to register)
from rsforge.dvs.visualizers import event_frame  # noqa: F401 (imported to register)

# Temporal
from rsforge.dvs.visualizers import time_surface  # noqa: F401 (imported to register)
from rsforge.dvs.visualizers import timestamp_histogram  # noqa: F401 (imported to register)

# Summary
from rsforge.dvs.visualizers import polarity_distribution  # noqa: F401 (imported to register)
from rsforge.dvs.visualizers import statistics_panel  # noqa: F401 (imported to register)

# Validation
from rsforge.dvs.visualizers import inter_event_interval  # noqa: F401 (imported to register)
from rsforge.dvs.visualizers import cumulative_timing  # noqa: F401 (imported to register)
from rsforge.dvs.visualizers import event_rate  # noqa: F401 (imported to register)

# ML
from rsforge.dvs.visualizers import spatiotemporal_slice  # noqa: F401 (imported to register)
from rsforge.dvs.visualizers import voxel_grid  # noqa: F401 (imported to register)
from rsforge.dvs.visualizers import event_tensor_preview  # noqa: F401 (imported to register)

# ---------------------------------------------------------------------------
# Which visualizers a run should render
# ---------------------------------------------------------------------------
# PRIMARY is the default set, and it is a list of NAMES rather than categories
# because the useful cut does not fall on category lines: density_map,
# event_frame and polarity_frame are all "spatial", but on this plugin's
# captures the first two are EXACTLY derivable from the third —
# density_map == |polarity_frame| and event_frame == (polarity_frame != 0),
# verified with np.array_equal, because a pixel emits only one polarity per
# frame (capture-input.md hazard 12). They stay registered and reachable via
# --preset spatial / --only, since on real event-camera hardware a pixel can
# brighten and darken inside one window and the three stop being redundant.
#
# What is left is one image per question: what changed and which way
# (polarity_frame, plus the ON-only / OFF-only split), when within the window
# (time_surface, timestamp_histogram), and is the frame sane
# (polarity_distribution, statistics_panel). The excluded categories are
# `validation` (a timestamp-mode diagnostic) and `ml` (tensor previews for
# model consumers) — neither is everyday inspection, and both were running
# over every frame of a multi-thousand-frame capture.
#
# Change this tuple to change the default set; nothing else needs to move.
PRIMARY_VISUALIZERS = (
    "polarity_frame",
    "polarity_frame_pos",
    "polarity_frame_neg",
    "time_surface",
    "timestamp_histogram",
    "polarity_distribution",
    "statistics_panel",
)

ALL_CATEGORIES = ("spatial", "temporal", "summary", "validation", "ml")


def resolve_visualizers(preset: Optional[Union[str, Sequence[str]]] = None,
                        only: Optional[Union[str, Sequence[str]]] = None,
                        exclude: Optional[Union[str, Sequence[str]]] = None):
    """Resolve which visualizer names to render, in registration order.

    One resolver for every mode (single-file, batch, raw) so a selection flag
    cannot mean different things in different modes -- it used to: `--preset
    validation` drew a 2x2 grid image for a single file but filtered
    individual charts in batch. Each argument is a comma-separated string or
    a sequence of names.

    Parameters
    ----------
    preset : Optional[Union[str, Sequence[str]]]
        None or ``primary``: :data:`PRIMARY_VISUALIZERS`; ``all``: every
        visualizer; otherwise categories (``spatial,summary``). Default None.
    only : Optional[Union[str, Sequence[str]]]
        Visualizer NAMES; when given, exactly these are rendered and
        ``preset`` is ignored. Default None.
    exclude : Optional[Union[str, Sequence[str]]]
        Visualizer NAMES dropped from the result. Default None.

    Returns
    -------
    list
        The visualizer names (possibly empty, when ``exclude`` drops all).

    Raises
    ------
    ValueError
        On an unknown category or visualizer name. Selection flags are
        explicit user intent, so a typo fails loudly rather than silently
        rendering the wrong set (doctrine: an explicitly named target is a
        contract).
    """
    def _split(v):
        if not v:
            return []
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return list(v)

    names = list(VISUALIZERS)

    only_names = _split(only)
    if only_names:
        unknown = [n for n in only_names if n not in VISUALIZERS]
        if unknown:
            raise ValueError(
                f"unknown visualizer(s) in --only: {', '.join(unknown)}. "
                f"Available: {', '.join(names)}")
        selected = [n for n in names if n in only_names]
    else:
        cats = _split(preset)
        if not cats or cats == ["primary"]:
            selected = [n for n in names if n in PRIMARY_VISUALIZERS]
        elif cats == ["all"]:
            selected = list(names)
        else:
            unknown = [c for c in cats if c not in ALL_CATEGORIES]
            if unknown:
                raise ValueError(
                    f"unknown categor(y/ies) in --preset: {', '.join(unknown)}. "
                    f"Available: {', '.join(ALL_CATEGORIES)}, plus 'primary' and "
                    f"'all'")
            selected = [n for n in names if VISUALIZERS[n].category in cats]

    exclude_names = _split(exclude)
    if exclude_names:
        unknown = [n for n in exclude_names if n not in VISUALIZERS]
        if unknown:
            raise ValueError(
                f"unknown visualizer(s) in --exclude: {', '.join(unknown)}. "
                f"Available: {', '.join(names)}")
        selected = [n for n in selected if n not in exclude_names]

    return selected


__all__ = [
    "BaseVisualizer",
    "VisualizerResult",
    "VISUALIZERS",
    "register",
    "get_visualizer",
    "list_visualizers",
    "ColorConfig",
    "ThemeConfig",
    "make_diverging_colormap",
    "DEFAULT_COLORS",
    "DEFAULT_THEME",
    "PRIMARY_VISUALIZERS",
    "ALL_CATEGORIES",
    "resolve_visualizers",
]
