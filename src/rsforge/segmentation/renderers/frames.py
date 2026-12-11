"""Per-frame overlay renderers (sampled frames)."""
import numpy as np
from pathlib import Path

from rsforge.common.instances import all_instance_extents
from rsforge.segmentation.core.data import load_frame, decode_semantic, decode_instance
from rsforge.segmentation.core.colors import ThemeConfig


#: The colour of an id the palette does not list (renderers' grey fallback).
NO_COLOUR = (128, 128, 128)

#: The most labels one instance or actor overlay carries. The rule: the objects
#: with the most pixels in the frame get a label (ties to the lower id, so every
#: run labels the same ones), and every object still gets its box. Why: at a few
#: hundred labels in a 640x480 picture none can be read, and each label is a text
#: artist matplotlib must measure and draw (owner, 2026-11-24). Not an option.
MAX_LABELS = 40

#: A label's outline: a thin dark stroke drawn under its letters (a matplotlib
#: path effect), width in points. Why: a label is drawn in its object's own
#: colour, so where it lies on that object's fill it cannot be seen. Measured on
#: 38 real frames at dpi 150, one label at a time against the picture without
#: labels, pixels changed by more than 48/255: plain labels inside their box,
#: median 27 and 8 of 50 with none; with this outline, the fewest any label
#: changes is 103 (339 inside a box). 0.25 also passed that count but reads
#: faint on its own colour; 0.5 is the thinnest that reads plainly (owner's
#: ruling, 2026-11-24: a thin dark outline, no background box).
LABEL_OUTLINE_WIDTH = 0.5
LABEL_OUTLINE_COLOUR = 'black'


def paint_ids(instance_ids: np.ndarray, colours: dict) -> np.ndarray:
    """Colour an id raster in one pass, through a lookup table.

    The same image the per-id loop ``rgb[instance_ids == iid] = colour`` gave,
    without its full-image comparison per id.

    Parameters
    ----------
    instance_ids : np.ndarray
        (H, W) integer id raster.
    colours : dict
        ``{id: (r, g, b)}``, 0-255. An id it does not list is black; callers
        leave out id 0, the background.

    Returns
    -------
    np.ndarray
        (H, W, 3) uint8 image.
    """
    size = int(instance_ids.max()) + 1 if instance_ids.size else 1
    lut = np.zeros((size, 3), dtype=np.uint8)
    for iid, colour in colours.items():
        if 0 <= iid < size:
            lut[iid] = colour
    return lut[instance_ids]


def box_collection(extents: list | np.ndarray, colours: list):
    """All of a frame's boxes as ONE matplotlib artist.

    Each box is the rectangle a ``plt.Rectangle((cmin, rmin), cmax - cmin,
    rmax - rmin, linewidth=1, facecolor='none')`` patch drew, edged in its own
    colour. One patch per object cost a draw call each.

    Parameters
    ----------
    extents : list | np.ndarray
        (N, 4) ``(cmin, rmin, cmax, rmax)`` per box, as
        :func:`~rsforge.common.instances.instance_extent` gives them.
    colours : list
        N edge colours, matplotlib RGB tuples (0-1).

    Returns
    -------
    matplotlib.collections.PatchCollection
        The boxes, in the order given (a later box draws over an earlier one).
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection

    rects = [plt.Rectangle((cmin, rmin), cmax - cmin, rmax - rmin)
             for cmin, rmin, cmax, rmax in np.asarray(extents).tolist()]
    # NOTE: joinstyle 'miter' is a Patch's default and not a collection's
    # ('round'); without it the corners differ from the per-patch boxes
    # (1620 of 1.08 M pixels on a 120-box test picture), with it none do.
    return PatchCollection(rects, facecolors='none', edgecolors=colours,
                           linewidths=1, joinstyle='miter')


def labelled_objects(keys: list | np.ndarray, pixels: list | np.ndarray,
                     limit: int = MAX_LABELS) -> np.ndarray:
    """Which objects of a frame get a label: the ``limit`` largest.

    Largest by pixel count; a tie goes to the lower key, so the choice is the
    same on every run. With ``limit`` objects or fewer, all are labelled.

    Parameters
    ----------
    keys : list | np.ndarray
        One id per object (an instance id; for an actor, its lowest
        member's instance id).
    pixels : list | np.ndarray
        Each object's pixel count in the frame.
    limit : int
        The most labels. Default :data:`MAX_LABELS`.

    Returns
    -------
    np.ndarray
        Boolean, aligned with ``keys``: True for an object that gets a label.
    """
    keys = np.asarray(keys, dtype=np.int64)
    pixels = np.asarray(pixels, dtype=np.int64)
    chosen = np.zeros(keys.size, dtype=bool)
    chosen[np.lexsort((keys, -pixels))[:limit]] = True
    return chosen


def _draw_label(ax, cmin: int, rmin: int, h: int, label: str, color) -> None:
    """Place one box's label above it, or inside when too near the top; outlined."""
    from matplotlib import patheffects

    outline = [patheffects.withStroke(linewidth=LABEL_OUTLINE_WIDTH,
                                      foreground=LABEL_OUTLINE_COLOUR)]
    if rmin > h * 0.05:
        ax.text(cmin, rmin - 2, label, fontsize=5, color=color,
                va='bottom', ha='left', clip_on=True, path_effects=outline)
    else:
        ax.text(cmin + 2, rmin + 2, label, fontsize=5, color=color,
                va='top', ha='left', clip_on=True, path_effects=outline)


def render_frame_class_overlay(sensor_dir: str, frame: int, output_path: Path,
                               class_colors: dict, class_names: dict,
                               semantic_dir: str, theme: ThemeConfig):
    """Write one frame's class image, coloured by class, with a legend.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    frame : int
        The frame number.
    output_path : Path
        The PNG to write.
    class_colors : dict
        ``{class_id: (r, g, b)}``, 0-255.
    class_names : dict
        ``{class_id: name}``.
    semantic_dir : str
        The class-id subfolder.
    theme : ThemeConfig
        The plot theme and resolution.

    Returns
    -------
    None
        Nothing; writes nothing when the frame's PNG is absent.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    img = load_frame(sensor_dir, frame, semantic_dir)
    if img is None:
        return
    class_ids = decode_semantic(img)
    h, w = class_ids.shape

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    present_classes = set()
    for cid in np.unique(class_ids):
        mask = class_ids == cid
        c = class_colors.get(int(cid), (128, 128, 128))
        rgb[mask] = c
        present_classes.add(int(cid))

    fig, ax = plt.subplots(figsize=(8, 6), facecolor=theme.fig_facecolor)
    ax.imshow(rgb)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title(f'Class Overlay — Frame {frame}', color=theme.text_color, fontsize=11)
    ax.axis('off')

    legend_items = []
    for cid in sorted(present_classes):
        c = class_colors.get(cid, (128, 128, 128))
        name = class_names.get(cid, f"class_{cid}")
        label = f"{name} ({cid})" if name else f"class_{cid}"
        legend_items.append(Patch(facecolor=tuple(v / 255.0 for v in c), label=label))
    if legend_items:
        ax.legend(handles=legend_items, fontsize=6, loc='lower right',
                  facecolor=theme.panel_facecolor, edgecolor=theme.label_color,
                  labelcolor=theme.text_color)

    plt.tight_layout()
    plt.savefig(output_path, dpi=theme.dpi, facecolor=fig.get_facecolor())
    plt.close(fig)


def instance_label(entry: dict, iid: int) -> str:
    """Label for one instance box.

    Schema 2 makes an instance a **component**, so an actor's parts would
    otherwise all carry the same ``actor_name`` — three boxes reading
    "BP_Fork_Lift_C_0" name nothing. Qualify with the component only when the
    actor actually has more than one; for a single-mesh actor the label is
    unchanged, which is why this is behaviour-preserving on a 1:1 capture.

    HOW MUCH IT CHANGES DEPENDS ENTIRELY ON THE CAPTURE, so each number names
    its own (all measured 2026-08-20; an earlier revision of this docstring said
    "796 of 808 in series0", which was the ``SeriesMultiComponent`` FIXTURE's
    ratio wearing series0's name — and it made the argument backwards, claiming
    a 12-actor change on a capture where 618 actors change):

    * SimpleScene capture / the SimpleScene fixtures — 8 actors, **0**
      multi-component. Every label unchanged; this is the 1:1 case.
    * ``SeriesMultiComponent`` fixture — 30 actors, **12** multi-component.
    * series0 (2026-08-20) — 808 actors, **618** multi-component, 190
      single-mesh. Three quarters of that capture's labels gain a component.

    Parameters
    ----------
    entry : dict
        The instance's map entry (may be empty).
    iid : int
        The instance id.

    Returns
    -------
    str
        ``actor_name`` (or ``inst_<iid>``), with ``/<component_name>`` when
        the actor has more than one component.
    """
    name = entry.get("actor_name") or f"inst_{iid}"
    siblings = (entry.get("actor") or {}).get("instance_ids") or []
    comp = entry.get("component_name")
    return f"{name}/{comp}" if comp and len(siblings) > 1 else name


def render_frame_instance_overlay(sensor_dir: str, frame: int, output_path: Path,
                                  instance_map: dict, instance_colors: dict,
                                  instance_dir: str, theme: ThemeConfig):
    """Instance masks with distinct colors, bounding boxes, and actor labels.

    One box per **component** under schema 2 (``instance_unit: "component"``).
    The actor-level view is ``render_frame_actor_overlay``.

    Every visible instance gets its box; only the :data:`MAX_LABELS` (40)
    largest by pixel count get a label (ties to the lower id), in the box's
    colour with a thin dark outline (:data:`LABEL_OUTLINE_WIDTH`), above the
    box (inside it when too near the top).
    The cost barely grows with the objects in view: one lookup-table paint,
    one sort for every extent, all the boxes drawn as one artist, at most 40
    labels.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    frame : int
        The frame number.
    output_path : Path
        The PNG to write.
    instance_map : dict
        The loaded instance map.
    instance_colors : dict
        ``{instance_id: (r, g, b)}``, 0-255.
    instance_dir : str
        The instance subfolder.
    theme : ThemeConfig
        The plot theme and resolution.

    Returns
    -------
    None
        Nothing; writes nothing when the frame's PNG is absent.
    """
    import matplotlib.pyplot as plt

    img = load_frame(sensor_dir, frame, instance_dir)
    if img is None:
        return
    _class_ids, instance_ids = decode_instance(img)
    h, w = instance_ids.shape

    ids, extents, pixels = all_instance_extents(instance_ids)
    visible = ids > 0
    ids, extents, pixels = ids[visible].tolist(), extents[visible], pixels[visible]
    colours = [instance_colors.get(iid, NO_COLOUR) for iid in ids]
    rgb = paint_ids(instance_ids, dict(zip(ids, colours)))

    fig, ax = plt.subplots(figsize=(8, 6), facecolor=theme.fig_facecolor)
    ax.imshow(rgb)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)

    colours01 = [tuple(v / 255.0 for v in c) for c in colours]
    if ids:
        ax.add_collection(box_collection(extents, colours01), autolim=False)
    chosen = labelled_objects(ids, pixels)
    for iid, (cmin, rmin, _cmax, _rmax), color, show in zip(
            ids, extents.tolist(), colours01, chosen):
        if show:
            _draw_label(ax, cmin, rmin, h,
                        instance_label(instance_map.get(iid, {}), iid), color)

    ax.set_title(f'Instance Overlay — Frame {frame}', color=theme.text_color, fontsize=11)
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=theme.dpi, facecolor=fig.get_facecolor())
    plt.close(fig)


def group_ids_by_actor(instance_ids: np.ndarray, instance_map: dict) -> dict:
    """``{group_key: [instance_id, ...]}`` for the ids visible in one raster.

    Group key is ``("actor", actor_id)`` for a mapped instance and
    ``("iid", instance_id)`` for an unmapped one — an id the map does not know
    is its own group, so it is still drawn and can never be folded into someone
    else's actor. Ids are returned ascending, which makes the caller's
    "lowest member's colour" rule deterministic.

    Parameters
    ----------
    instance_ids : np.ndarray
        One frame's instance-id raster.
    instance_map : dict
        The loaded instance map.

    Returns
    -------
    dict
        ``{group_key: [instance_id, ...]}`` over the non-zero ids present.
    """
    groups: dict = {}
    for iid in (int(x) for x in np.unique(instance_ids) if int(x) > 0):
        aid = instance_map.get(iid, {}).get("actor_id")
        key = ("actor", aid) if aid is not None else ("iid", iid)
        groups.setdefault(key, []).append(iid)
    return groups


def render_frame_actor_overlay(sensor_dir: str, frame: int, output_path: Path,
                               instance_map: dict, instance_colors: dict,
                               instance_dir: str, theme: ThemeConfig):
    """One mask + one box per **actor**, by grouping component masks on ``actor_id``.

    Schema 2's instance raster addresses components, so the actor-level view that
    the overlay used to give for free now has to be reassembled. It needs no new
    capture data — grouping the masks is enough (spec, "For the RSForge side").

    An instance with no map entry is its own group: an unmappable id is still
    drawn rather than silently dropped, and it cannot be merged into somebody
    else's actor.

    Every actor gets its box; only the :data:`MAX_LABELS` (40) largest actors
    by pixel count (all their visible parts) get a label; the tie key is the
    lowest instance id among the actor's visible parts. Labels are drawn as in
    the instance overlay.

    Parameters
    ----------
    sensor_dir : str
        The segmentation sensor folder.
    frame : int
        The frame number.
    output_path : Path
        The PNG to write.
    instance_map : dict
        The loaded instance map.
    instance_colors : dict
        ``{instance_id: (r, g, b)}``, 0-255.
    instance_dir : str
        The instance subfolder.
    theme : ThemeConfig
        The plot theme and resolution.

    Returns
    -------
    None
        Nothing; writes nothing when the frame's PNG is absent.
    """
    import matplotlib.pyplot as plt

    img = load_frame(sensor_dir, frame, instance_dir)
    if img is None:
        return
    _class_ids, instance_ids = decode_instance(img)
    h, w = instance_ids.shape

    groups = group_ids_by_actor(instance_ids, instance_map)
    ids, extents, pixels = all_instance_extents(instance_ids)
    row_of = {iid: k for k, iid in enumerate(ids.tolist())}

    colour_of_id = {}
    boxes = []
    sizes, keys = [], []
    for iids in groups.values():
        # Deterministic group colour: the lowest member's stable instance colour,
        # so an actor keeps one colour as its parts appear and disappear.
        color255 = instance_colors.get(min(iids), NO_COLOUR)
        for iid in iids:
            colour_of_id[iid] = color255
        # The extent of the members' union: the min/max of their extents.
        rows = [row_of[iid] for iid in iids]
        member = extents[rows]
        box = (int(member[:, 0].min()), int(member[:, 1].min()),
               int(member[:, 2].max()), int(member[:, 3].max()))
        sizes.append(int(pixels[rows].sum()))
        keys.append(min(iids))
        entry = instance_map.get(iids[0], {})
        label = entry.get("actor_name") or f"inst_{iids[0]}"
        if len(iids) > 1:
            label = f"{label} ({len(iids)} parts)"
        boxes.append((box, tuple(v / 255.0 for v in color255), label))
    rgb = paint_ids(instance_ids, colour_of_id)

    fig, ax = plt.subplots(figsize=(8, 6), facecolor=theme.fig_facecolor)
    ax.imshow(rgb)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)

    if boxes:
        ax.add_collection(box_collection([b for b, _, _ in boxes],
                                         [c for _, c, _ in boxes]), autolim=False)
    chosen = labelled_objects(keys, sizes)
    for ((cmin, rmin, _cmax, _rmax), color, label), show in zip(boxes, chosen):
        if show:
            _draw_label(ax, cmin, rmin, h, label, color)

    ax.set_title(f'Actor Overlay — Frame {frame}', color=theme.text_color, fontsize=11)
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=theme.dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
