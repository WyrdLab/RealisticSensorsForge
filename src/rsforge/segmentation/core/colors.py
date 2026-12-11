"""Theme configuration and color resolution for segmentation analysis."""
import colorsys
import cv2
import numpy as np
import os
from dataclasses import dataclass
from glob import glob
from typing import TYPE_CHECKING

from rsforge.common.capture_reader import read_image
from rsforge.common.frame_drops import FrameDecodeError
from rsforge.segmentation.core.data import decode_semantic

if TYPE_CHECKING:  # matplotlib.axes costs ~1 s to import; pyplot callers load it
    from matplotlib.axes import Axes


@dataclass
class ThemeConfig:
    """The plot theme: dark or light, and the resolution.

    Attributes
    ----------
    dark_mode : bool
        Dark theme (the default) or light.
    dpi : int
        Plot resolution. Default 150.
    """

    dark_mode: bool = True
    dpi: int = 150

    @property
    def fig_facecolor(self) -> str:
        """The figure background colour."""
        return '#1a1a1a' if self.dark_mode else '#ffffff'

    @property
    def ax_facecolor(self) -> str:
        """The axes background colour."""
        return '#1a1a1a' if self.dark_mode else '#ffffff'

    @property
    def text_color(self) -> str:
        """The title and text colour."""
        return 'white' if self.dark_mode else 'black'

    @property
    def label_color(self) -> str:
        """The axis label, tick and spine colour."""
        return 'gray' if self.dark_mode else '#333333'

    @property
    def grid_alpha(self) -> float:
        """The grid's opacity."""
        return 0.2 if self.dark_mode else 0.3

    @property
    def panel_facecolor(self) -> str:
        """The background of text panels and legends."""
        return '#252525' if self.dark_mode else '#f5f5f5'


def style_axes(ax: "Axes", theme: ThemeConfig):
    """Apply the theme's spine and grid styling to one axes.

    Parameters
    ----------
    ax : "Axes"
        The matplotlib axes.
    theme : ThemeConfig
        The theme.
    """
    ax.spines['bottom'].set_color(theme.label_color)
    ax.spines['left'].set_color(theme.label_color)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=theme.grid_alpha, color=theme.label_color)


# ── Color sources (priority order) ──────────────────────────────────────────

def colors_from_sensor_config(sensor_config: dict | None) -> dict[int, tuple[int, int, int]]:
    """Read the class colours from ``semantic_config.class_list``.

    Parameters
    ----------
    sensor_config : dict | None
        The parsed ``sensor_config.json``, or None.

    Returns
    -------
    dict[int, tuple[int, int, int]]
        ``{class_id: ``(r, g, b)``, 0-255}`` for entries with a 3-value ``color_rgb``;
        empty without a config.
    """
    if not sensor_config:
        return {}
    class_list = sensor_config.get("semantic_config", {}).get("class_list", [])
    colors = {}
    for entry in class_list:
        cid = entry.get("class_id")
        rgb = entry.get("color_rgb")
        if cid is not None and rgb and len(rgb) == 3:
            colors[cid] = tuple(int(v) for v in rgb)
    return colors


def names_from_sensor_config(sensor_config: dict | None) -> dict[int, str]:
    """Read the class names from ``semantic_config.class_list``.

    Parameters
    ----------
    sensor_config : dict | None
        The parsed ``sensor_config.json``, or None.

    Returns
    -------
    dict[int, str]
        ``{class_id: class_name}`` for entries with a non-empty name; empty
        without a config.
    """
    if not sensor_config:
        return {}
    class_list = sensor_config.get("semantic_config", {}).get("class_list", [])
    names = {}
    for entry in class_list:
        cid = entry.get("class_id")
        name = entry.get("class_name")
        if cid is not None and name:
            names[cid] = name
    return names


def colors_from_color_images(sensor_dir: str, color_dir: str, semantic_dir: str,
                             class_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    """Sample the class colours from a ``raw/`` and ``raw_colorized/`` pair.

    The first pair, by position in the two sorted file lists, that both
    decode is used: each class's colour is the colorized pixel at the first
    pixel (row-major) of that class. A pair that will not decode is skipped
    with a printed note.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    color_dir : str
        The colorized subfolder.
    semantic_dir : str
        The class-id subfolder.
    class_ids : list[int]
        The classes to look up.

    Returns
    -------
    dict[int, tuple[int, int, int]]
        ``{class_id: ``(r, g, b)``, 0-255}`` for the classes present in the sampled frame;
        empty when either folder is absent or empty.

    Raises
    ------
    FrameDecodeError
        If no pair decodes.
    """  # noqa: DOC503 -- `raise last_error` re-raises the last FrameDecodeError
    # FIXME: zip() pairs the two sorted file lists by POSITION, not by frame
    # number, so when raw/ and raw_colorized/ do not start at the same frame
    # the colours are sampled from a different frame's colorized image -- a
    # wrong palette nothing reports. Reproduced 2026-10-27: raw/ 000000-000001,
    # raw_colorized/ 000001 only, class 1 red in the colorized frame: the
    # palette gave class 1 (0, 0, 255), blue. Pair by frame number.
    sem_path = os.path.join(sensor_dir, semantic_dir)
    col_path = os.path.join(sensor_dir, color_dir)
    if not os.path.isdir(col_path) or not os.path.isdir(sem_path):
        return {}

    sem_files = sorted(glob(os.path.join(sem_path, "*.png")))
    col_files = sorted(glob(os.path.join(col_path, "*.png")))
    if not sem_files or not col_files:
        return {}

    # The palette is a PREREQUISITE of the whole lane, not per-frame work: every
    # overlay, mask and crop this lane draws is coloured from it, and a silently
    # different palette is indistinguishable from the right one in every output
    # the lane writes. But it is derived from a SAMPLE, and any frame will do --
    # so an undecodable sample is a reason to try the next pair, NAMED, not a
    # reason to kill a run that has already collected its per-frame drops and has
    # not yet written _summary.json (frame 000000 is both this sample and an
    # ordinary frame; raising here would abort on a file the ledger has already
    # recorded). Only "no pair decodes at all" is fatal. Before 2026-08-25 the
    # fall-through was `return {}` -> generated colours, saying nothing at all.
    sem_img = col_img = None
    last_error = None
    for sem_file, col_file in zip(sem_files, col_files):
        try:
            sem_img = read_image(sem_file, cv2.IMREAD_UNCHANGED)
            col_img = read_image(col_file, cv2.IMREAD_COLOR)
        except FrameDecodeError as exc:
            print(f"  palette sample skipped: {exc.path} ({exc})")
            last_error = exc
            continue
        break
    else:
        raise last_error

    class_map = decode_semantic(sem_img)
    palette = {}
    for cid in class_ids:
        mask = class_map == cid
        if not np.any(mask):
            continue
        y, x = np.where(mask)
        bgr = col_img[y[0], x[0]]
        palette[cid] = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
    return palette


def generate_class_colors(class_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    """Generate distinct class colours by golden-ratio HSV spacing.

    Parameters
    ----------
    class_ids : list[int]
        The classes.

    Returns
    -------
    dict[int, tuple[int, int, int]]
        ``{class_id: ``(r, g, b)``, 0-255}``; class 0 is always present and black. A
        colour depends on the class's rank among the given non-zero ids, so
        the same id can get a different colour in a different call.
    """
    colors = {0: (0, 0, 0)}
    for i, cid in enumerate(sorted(set(class_ids) - {0}), start=1):
        h = (i * 0.618033988749895) % 1.0
        s = 0.7 + (i % 3) * 0.1
        v = 0.8 + (i % 2) * 0.15
        r, g, b = colorsys.hsv_to_rgb(h, min(s, 1.0), min(v, 1.0))
        colors[cid] = (int(r * 255), int(g * 255), int(b * 255))
    return colors


def generate_instance_colors(instance_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    """Generate distinct instance colours, evenly spaced in hue.

    Parameters
    ----------
    instance_ids : list[int]
        The instances, in the order that sets their hue.

    Returns
    -------
    dict[int, tuple[int, int, int]]
        ``{instance_id: ``(r, g, b)``, 0-255}``.
    """
    colors = {}
    n = len(instance_ids)
    for idx, iid in enumerate(instance_ids):
        h = (idx / max(n, 1) + 0.33) % 1.0
        s = 0.85
        v = 0.65 + (idx % 3) * 0.12
        r, g, b = colorsys.hsv_to_rgb(h, s, min(v, 1.0))
        colors[iid] = (int(r * 255), int(g * 255), int(b * 255))
    return colors


def resolve_class_colors(sensor_dir: str, semantic_dir: str, color_dir: str,
                         class_ids: list[int],
                         sensor_config: dict | None) -> dict[int, tuple[int, int, int]]:
    """Resolve the class colours: sensor_config, else colorized images, else generated.

    The sampled colours are used when there are at least as many of them as
    there are non-zero classes. That compares COUNTS, and the sampled palette
    may include class 0, so a class it lacks can still pass; that class is then
    drawn in the renderers' grey fallback (see the FIXME in the body).

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    semantic_dir : str
        The class-id subfolder.
    color_dir : str
        The colorized subfolder.
    class_ids : list[int]
        The classes seen in the data.
    sensor_config : dict | None
        The parsed ``sensor_config.json``, or None.

    Returns
    -------
    dict[int, tuple[int, int, int]]
        ``{class_id: ``(r, g, b)``, 0-255}``.

    Raises
    ------
    FrameDecodeError
        If colours are sampled and no image pair decodes.
    """  # noqa: DOC502 -- propagates from colors_from_color_images
    # FIXME: a class the config's palette lacks gets generate_class_colors([cid]),
    # and with one id that is always rank 1, so EVERY missing class gets the
    # same colour (classes 7 and 9 both got (48, 105, 242), reproduced
    # 2026-10-27) and the overlays cannot tell them apart. Generate the
    # missing ids together.
    # 1. sensor_config.json
    palette = colors_from_sensor_config(sensor_config)
    if palette:
        # Fill any missing IDs
        for cid in class_ids:
            if cid not in palette:
                gen = generate_class_colors([cid])
                palette[cid] = gen.get(cid, (128, 128, 128))
        return palette

    # 2. Sample from colorized images
    palette = colors_from_color_images(sensor_dir, color_dir, semantic_dir, class_ids)
    # FIXME: this compares COUNTS, not coverage, and the sampled palette can
    # hold class 0. class_ids [0, 1, 2] with a sample frame showing only 0 and
    # 1 gives {0: (0, 0, 0), 1: (255, 0, 0)}: 2 >= 2 passes, class 2 is absent
    # and every renderer draws it grey (128, 128, 128) (reproduced 2026-10-27).
    # Use the sample only when every non-zero class id is a key, or generate
    # the missing ids into it.
    if len(palette) >= len([c for c in class_ids if c > 0]):
        palette.setdefault(0, (0, 0, 0))
        return palette

    # 3. Generate
    return generate_class_colors(class_ids)


def resolve_class_names(instance_map: dict,
                        sensor_config: dict | None) -> dict[int, str]:
    """Resolve the class names: instance_map's, overridden by sensor_config's.

    Parameters
    ----------
    instance_map : dict
        As :func:`~rsforge.segmentation.core.data.load_instance_map` returns
        it.
    sensor_config : dict | None
        The parsed ``sensor_config.json``, or None.

    Returns
    -------
    dict[int, str]
        ``{class_id: class_name}``.
    """
    names = {}

    # From instance_map entries
    for entry in instance_map.values():
        cid = entry.get("class_id")
        cname = entry.get("class_name")
        if cid is not None and cname:
            names[cid] = cname

    # Override/supplement with sensor_config (authoritative)
    config_names = names_from_sensor_config(sensor_config)
    names.update(config_names)

    return names
