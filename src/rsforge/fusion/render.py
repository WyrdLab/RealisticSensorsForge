"""Render the LiDAR-points-over-RGB overlay artifact (matplotlib)."""
from __future__ import annotations

from pathlib import Path
from typing import Union


def render_overlay(rgb_image_path: Union[str, Path], proj: dict,
                   out_path: Union[str, Path], color_by: str = "depth") -> None:
    """Scatter the in-frame projected LiDAR points over the RGB image and save.

    ``proj`` is the dict from ``geometry.project_world_to_rgb`` (``u, v, depth,
    in_frame`` arrays); for ``color_by='label'`` it must also carry a ``labels``
    array aligned to all points (populated by ``project.py``, multi-frame aware).

    The figure is the image's own size at 100 dpi; the parent folder of
    ``out_path`` is created.

    ``proj`` without ``u``, ``v`` or ``in_frame`` (or ``depth``, when
    colouring by depth) raises ``KeyError``.

    Parameters
    ----------
    rgb_image_path : Union[str, Path]
        The RGB frame drawn under the points.
    proj : dict
        The projection, as above; ``color_by='rgb'`` needs an (N, 3) ``rgb``
        array too.
    out_path : Union[str, Path]
        The PNG written.
    color_by : str
        ``depth`` (viridis_r), ``label`` (tab20) or ``rgb`` (each point's own
        colour). Default ``depth``.

    Raises
    ------
    ValueError
        If the image is not a file, ``color_by`` is unknown, or ``labels`` /
        ``rgb`` is missing for ``label`` / ``rgb``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb_image_path = Path(rgb_image_path)
    if not rgb_image_path.is_file():
        raise ValueError(f"RGB image not found: {rgb_image_path}")
    img = plt.imread(str(rgb_image_path))
    h, w = img.shape[:2]

    mask = proj["in_frame"]
    u = proj["u"][mask]
    v = proj["v"][mask]

    cmap = None
    if color_by == "label":
        if "labels" not in proj:
            raise ValueError("color_by='label' requires proj['labels']")
        c, cmap = proj["labels"][mask], "tab20"
    elif color_by == "depth":
        c, cmap = proj["depth"][mask], "viridis_r"
    elif color_by == "rgb":
        if "rgb" not in proj:
            raise ValueError("color_by='rgb' requires proj['rgb']")
        c = proj["rgb"][mask]  # per-point (N,3) source color, no colormap
    else:
        raise ValueError(f"unknown --color-by {color_by!r} (use 'depth', 'label', 'rgb')")

    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.scatter(u, v, c=c, cmap=cmap, s=10, alpha=0.9, linewidths=0)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=100)
    plt.close(fig)
