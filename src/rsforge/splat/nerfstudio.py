"""Write a Nerfstudio ``transforms.json`` (camera-to-world, OpenGL convention).

Reference: https://docs.nerf.studio/quickstart/data_conventions.html

``transform_matrix`` is a 4x4 camera-to-world matrix in the OpenGL convention
(camera +X right, +Y up, +Z back). When every frame shares intrinsics the focal
lengths / principal point / resolution are written once at the top level;
otherwise they are written per frame.
"""
from __future__ import annotations

import json
from pathlib import Path


def _intrinsics_block(cam: dict) -> dict:
    return {
        "fl_x": float(cam["fx"]), "fl_y": float(cam["fy"]),
        "cx": float(cam["cx"]), "cy": float(cam["cy"]),
        "w": int(cam["width"]), "h": int(cam["height"]),
    }


def write_transforms(path: Path, cameras_by_id: dict, frames: list[dict]) -> None:
    """Write a Nerfstudio ``transforms.json``.

    ``camera_model`` is ``OPENCV``, with no distortion terms. With exactly one
    camera its intrinsics (``fl_x``, ``fl_y``, ``cx``, ``cy``, ``w``, ``h``)
    are written once at the top level; otherwise per frame.

    Parameters
    ----------
    path : Path
        The file to write.
    cameras_by_id : dict
        ``{camera_id: camera}``, each with ``fx``, ``fy``, ``cx``, ``cy``,
        ``width`` and ``height``.
    frames : list[dict]
        ``{name, camera_id, c2w}`` per image: ``c2w`` a list-like 4x4
        camera-to-world matrix, OpenGL camera axes.
    """
    uniform = len(cameras_by_id) == 1
    doc: dict = {"camera_model": "OPENCV"}
    if uniform:
        doc.update(_intrinsics_block(next(iter(cameras_by_id.values()))))

    out_frames = []
    for fr in frames:
        entry = {
            "file_path": fr["name"],
            "transform_matrix": [[float(v) for v in row] for row in fr["c2w"]],
        }
        if not uniform:
            entry.update(_intrinsics_block(cameras_by_id[fr["camera_id"]]))
        out_frames.append(entry)
    doc["frames"] = out_frames

    path.write_text(json.dumps(doc, indent=2))
