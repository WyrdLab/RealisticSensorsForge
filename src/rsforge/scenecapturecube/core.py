"""Data loading, statistics, and discovery for scenecapturecube analysis."""
import errno
import os
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import cv2

from rsforge.common.discovery import frame_number_from_stem
from rsforge.common.capture_reader import read_image
from rsforge.common.cube_faces import direction_to_face
from rsforge.common.frame_drops import guarded_item


# ============================================================================
# Constants
# ============================================================================

# Standard face order matching the C++ sensor
from rsforge.scenecapturecube.api import FACE_NAMES, canvas_size, tile_origin
FACE_LABELS = {
    "PosX": "+X (Forward)", "NegX": "-X (Back)",
    "PosY": "+Y (Right)",   "NegY": "-Y (Left)",
    "PosZ": "+Z (Up)",      "NegZ": "-Z (Down)",
}


# ============================================================================
# Data Loading
# ============================================================================

def load_frame(path: Path) -> np.ndarray:
    """Load a single face image. BGR uint8. NEVER None.

    A face file that is present and will not decode raises ``FrameDecodeError``
    naming THAT FACE (after one page-cache-evicting retry); absence is decided by
    :func:`load_cubemap_frame`, which probes the extensions before calling here.
    The private one-attempt loader this lane used to keep -- which turned every
    failure into a printed warning nothing counted -- is deleted; the ledger
    names the file now.

    Parameters
    ----------
    path : Path
        The face image.

    Returns
    -------
    np.ndarray
        (H, W, 3) BGR uint8; an alpha channel is dropped.

    Raises
    ------
    FileNotFoundError
        If the file is absent.
    FrameDecodeError
        If it is present and will not decode.
    """  # noqa: DOC502 -- both propagate from read_image
    return read_image(path, cv2.IMREAD_COLOR)


def load_cubemap_frame(face_dirs: dict, frame_num: int) -> dict:
    """Read all 6 faces for a frame number. THE READ, and nothing else.

    Never returns None: a cube frame is six files, and any face this lane cannot
    put in the dict is a fault that names the file it is about --
    ``FileNotFoundError`` (carrying ``.filename``) when the face is ABSENT,
    ``FrameDecodeError`` (carrying ``.path``) when it is present and will not
    decode. Which of the six failed is the whole diagnosis, and it used to be the
    one thing this lane could not say: the drop was recorded against the sensor
    DIRECTORY.

    Absence is a fault HERE because both callers only ask for frames in the
    six-face intersection (``pipeline.run_pipeline``, ``cli.main``), so a face
    that is missing at this point went missing mid-run.

    Geometry validation is deliberately NOT here any more -- see
    :func:`read_faces_item` for what that separation buys.

    Parameters
    ----------
    face_dirs : dict
        ``{face_name: Path}`` for all six faces, from
        :func:`discover_face_dirs`.
    frame_num : int
        The frame number.

    Returns
    -------
    dict
        ``{face_name: (H, W, 3) BGR uint8}`` for the six faces; each is the
        first of ``<frame:06d>.png`` / ``.jpg`` / ``.bmp`` that exists.

    Raises
    ------
    FileNotFoundError
        If a face's directory is not in ``face_dirs`` or its file is absent.
    FrameDecodeError
        If a face file will not decode.
    """  # noqa: DOC503 -- FrameDecodeError propagates from load_frame
    faces = {}
    for name in FACE_NAMES:
        fdir = face_dirs.get(name)
        if fdir is None:
            raise FileNotFoundError(
                errno.ENOENT, f"no directory for cube face {name}", str(name))
        # Try common naming patterns
        found = None
        for ext in (".png", ".jpg", ".bmp"):
            candidate = fdir / f"{frame_num:06d}{ext}"
            if candidate.exists():
                found = candidate
                break
        if found is None:
            raise FileNotFoundError(
                errno.ENOENT, os.strerror(errno.ENOENT),
                str(fdir / f"{frame_num:06d}.png"))
        faces[name] = load_frame(found)
    return faces


def validate_face_geometry(faces: dict) -> None:
    """Assert all 6 faces are square and of equal resolution.

    Cubemap stacking/sampling (``compute_frame_stats``, ``cube_to_equirect``,
    cross/strip layouts) takes the face size from a single face
    (``faces["PosX"].shape[0]``) and assumes the others match. TECHNICAL.md
    states this as a contract; mismatched faces would silently mis-stack or
    mis-sample. Fail loudly instead (scenecapturecube#6).

    Parameters
    ----------
    faces : dict
        ``{face_name: image}`` for the six faces.

    Raises
    ------
    ValueError
        If any face is non-square or any two faces differ in size.
    """
    sizes = {}
    for name in FACE_NAMES:
        img = faces[name]
        h, w = img.shape[0], img.shape[1]
        if h != w:
            raise ValueError(
                f"Cubemap face '{name}' is not square: {w}x{h}. All six faces "
                f"must be square and equal resolution.")
        sizes[name] = h
    distinct = set(sizes.values())
    if len(distinct) > 1:
        raise ValueError(
            f"Cubemap faces have mismatched resolutions: {sizes}. All six "
            f"faces must be square and equal resolution.")


# ============================================================================
# Frame Statistics
# ============================================================================

@dataclass
class FrameStats:
    """One cube frame's statistics: per-face brightness and sharpness, seams.

    Attributes
    ----------
    frame_number : int
        The frame number.
    face_brightness : dict
        ``{face_name: mean luma}``, Rec. 601 weights on 8-bit BGR, 0-255.
    face_sharpness : dict
        ``{face_name: Laplacian variance}`` of the grayscale face, in squared
        8-bit units (not bounded by 255).
    seam_diffs : dict
        ``{"<face>_<edge>-<face>_<edge>": mean abs difference}`` (0-255) of
        the two faces' 2-px edge bands, for 12 adjacent edge pairs — see the
        FIXME at ``_SEAM_PAIRS``.
    face_size : int
        The PosX face's side, px.
    """

    frame_number: int
    face_brightness: dict   # {face_name: float}
    face_sharpness: dict    # {face_name: float}
    seam_diffs: dict        # {edge_label: float}
    face_size: int


def _luminance(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR to luminance float array."""
    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
    return (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float64)


def _sharpness(bgr: np.ndarray) -> float:
    """Laplacian variance sharpness measure."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# Adjacent face pairs and which edges to compare:
# (face_a, edge_a, face_b, edge_b)
# edges: 'top', 'bottom', 'left', 'right'
# FIXME: compute_frame_stats flattens both edge bands row-major and compares
# them pixel k to pixel k, so the four pairs that join a horizontal edge to a
# vertical one (PosY/NegY top/bottom to PosZ/NegZ left/right) compare pixels
# that are not across the seam from each other: two bands carrying the SAME
# 0..210 ramp along the seam scored 60.0, not 0 (reproduced 2026-10-27). No
# pair is ever reversed either, and whether each pair's orientation matches
# the UE capture is not verified. The seam numbers are a band-difference
# measure, not seam continuity, until each pair is aligned along its edge.
# The pairs are also named by face, so they assume each face looks along its
# name (RS ADR-0046). On a capture from RS 264a0685 to bca30147 (PosX looking
# along -X, PosY along -Y) the four PosX/NegX <-> PosY/NegY pairs still meet,
# and the eight involving PosZ or NegZ pair edges that do not. Aligning them
# should derive the pairs from the faces' rotations (common.cube_faces), as the
# panorama does.
_SEAM_PAIRS = [
    ("PosX", "right", "PosY", "left"),
    ("PosX", "left", "NegY", "right"),
    ("PosX", "top", "PosZ", "bottom"),
    ("PosX", "bottom", "NegZ", "top"),
    ("NegX", "left", "PosY", "right"),
    ("NegX", "right", "NegY", "left"),
    ("NegX", "top", "PosZ", "top"),
    ("NegX", "bottom", "NegZ", "bottom"),
    ("PosY", "top", "PosZ", "right"),
    ("PosY", "bottom", "NegZ", "right"),
    ("NegY", "top", "PosZ", "left"),
    ("NegY", "bottom", "NegZ", "left"),
]


def _get_edge_pixels(img: np.ndarray, edge: str, width: int = 2) -> np.ndarray:
    """Extract a strip of pixels along a face edge."""
    if edge == "top":
        return img[:width, :, :]
    elif edge == "bottom":
        return img[-width:, :, :]
    elif edge == "left":
        return img[:, :width, :]
    elif edge == "right":
        return img[:, -width:, :]
    return img[:width, :, :]


def compute_frame_stats(faces: dict, frame_number: int) -> FrameStats:
    """Compute one cube frame's per-face brightness and sharpness, and seams.

    Parameters
    ----------
    faces : dict
        ``{face_name: (S, S, 3) BGR uint8}`` for the six faces.
    frame_number : int
        The frame number.

    Returns
    -------
    FrameStats
        The statistics.
    """
    face_bright = {}
    face_sharp = {}
    for name in FACE_NAMES:
        img = faces[name]
        face_bright[name] = float(np.mean(_luminance(img)))
        face_sharp[name] = _sharpness(img)

    seam_diffs = {}
    for face_a, edge_a, face_b, edge_b in _SEAM_PAIRS:
        if face_a not in faces or face_b not in faces:
            continue
        strip_a = _get_edge_pixels(faces[face_a], edge_a).astype(np.float64)
        strip_b = _get_edge_pixels(faces[face_b], edge_b).astype(np.float64)
        # Both strips should have same length; compare mean absolute diff
        min_len = min(strip_a.shape[0] * strip_a.shape[1],
                      strip_b.shape[0] * strip_b.shape[1])
        if min_len > 0:
            a_flat = strip_a.reshape(-1, 3)[:min_len]
            b_flat = strip_b.reshape(-1, 3)[:min_len]
            diff = float(np.mean(np.abs(a_flat - b_flat)))
        else:
            diff = 0.0
        label = f"{face_a}_{edge_a}-{face_b}_{edge_b}"
        seam_diffs[label] = diff

    size = faces[FACE_NAMES[0]].shape[0]
    return FrameStats(frame_number=frame_number,
                      face_brightness=face_bright,
                      face_sharpness=face_sharp,
                      seam_diffs=seam_diffs,
                      face_size=size)


# ============================================================================
# Equirectangular Projection
# ============================================================================

def _build_equirect_maps(face_size: int, cube_faces: dict, out_width: int = None):
    """Precompute remap tables for cube-to-equirectangular conversion.

    Returns (face_index_map, map_x, map_y, out_width, out_height); the face
    index is into ``FACE_NAMES``.

    Coordinate system: UE5 (X=forward, Y=right, Z=up). Which face each
    panorama pixel samples, and where, follows each face's stored rotation
    (``common.cube_faces``), never its name: before RS ADR-0046 ``PosX``
    looked along -X.
    """
    if out_width is None:
        out_width = face_size * 4
    out_height = out_width // 2

    # Pixel centers in normalized coords
    u = (np.arange(out_width) + 0.5) / out_width    # 0..1
    v = (np.arange(out_height) + 0.5) / out_height   # 0..1

    # Spherical: theta=azimuth (0..2pi), phi=polar from top (0..pi)
    theta = u * 2 * np.pi   # 0=+X forward, pi/2=+Y right
    phi = v * np.pi          # 0=+Z up, pi=-Z down

    theta_g, phi_g = np.meshgrid(theta, phi)

    # 3D direction in UE coords
    dirs = np.stack([np.sin(phi_g) * np.cos(theta_g),    # X = forward
                     np.sin(phi_g) * np.sin(theta_g),    # Y = right
                     np.cos(phi_g)], axis=-1)            # Z = up

    face_idx, uf, vf = direction_to_face(dirs, [cube_faces[n] for n in FACE_NAMES])
    uf = uf.astype(np.float32)
    vf = vf.astype(np.float32)

    # Convert UV from [-1, 1] to pixel coords [0, face_size-1]
    map_x = ((uf + 1.0) * 0.5 * (face_size - 1)).astype(np.float32)
    map_y = ((vf + 1.0) * 0.5 * (face_size - 1)).astype(np.float32)

    return face_idx, map_x, map_y, out_width, out_height


# Module-level cache for remap tables (keyed by face size, width and faces)
_equirect_cache = {}


def cube_to_equirect(faces: dict, cube_faces: dict, out_width: int = None) -> np.ndarray:
    """Convert the six cube faces to an equirectangular panorama.

    UE axes (X forward, Y right, Z up): the panorama's left edge looks
    forward (+X) and azimuth grows toward +Y; the top row is +Z. Each output
    pixel is a bilinear sample of the face that sees its direction, by the
    faces' stored rotations. The remap tables are cached per process by
    ``(face size, out_width, cube_faces)``.

    Parameters
    ----------
    faces : dict
        ``{face_name: (S, S, 3) BGR uint8}`` for the six faces.
    cube_faces : dict
        ``{face_name: CubeFace}``, from
        :func:`~rsforge.common.cube_faces.load_cube_faces`.
    out_width : int
        Panorama width, px. Default None: 4 x the face size.

    Returns
    -------
    np.ndarray
        (out_width // 2, out_width, 3) BGR uint8.
    """
    face_size = faces[FACE_NAMES[0]].shape[0]
    cache_key = (face_size, out_width, tuple(cube_faces[n] for n in FACE_NAMES))

    if cache_key not in _equirect_cache:
        _equirect_cache[cache_key] = _build_equirect_maps(face_size, cube_faces,
                                                          out_width)
    face_idx, map_x, map_y, w, h = _equirect_cache[cache_key]

    # Stack faces in index order
    face_list = [faces[name] for name in FACE_NAMES]

    equirect = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(6):
        mask = face_idx == i
        if not mask.any():
            continue
        # Sample from face using remap coordinates
        rows, cols = np.where(mask)
        x_coords = map_x[mask]
        y_coords = map_y[mask]
        # Bilinear interpolation via manual sampling
        x0 = np.floor(x_coords).astype(np.int32)
        y0 = np.floor(y_coords).astype(np.int32)
        x1 = np.minimum(x0 + 1, face_size - 1)
        y1 = np.minimum(y0 + 1, face_size - 1)
        x0 = np.clip(x0, 0, face_size - 1)
        y0 = np.clip(y0, 0, face_size - 1)

        fx = (x_coords - x0).reshape(-1, 1)
        fy = (y_coords - y0).reshape(-1, 1)

        face = face_list[i].astype(np.float32)
        v00 = face[y0, x0]
        v01 = face[y0, x1]
        v10 = face[y1, x0]
        v11 = face[y1, x1]

        val = (v00 * (1 - fx) * (1 - fy) +
               v01 * fx * (1 - fy) +
               v10 * (1 - fx) * fy +
               v11 * fx * fy)

        equirect[rows, cols] = np.clip(val, 0, 255).astype(np.uint8)

    return equirect


# ============================================================================
# Layout Renders
# ============================================================================

def render_horizontal_cross(faces: dict) -> np.ndarray:
    """Arrange the six faces in the FROZEN horizontal-cross layout.

    The layout is ``api.py``'s — the lane's published contract; consumers
    translate boxes by the same table. Tiles no face covers are black.

    Parameters
    ----------
    faces : dict
        ``{face_name: (S, S, 3) BGR uint8}`` for the six faces.

    Returns
    -------
    np.ndarray
        (3S, 4S, 3) BGR uint8.
    """
    return _render_combined(faces, "cross")


def render_face_strip(faces: dict) -> np.ndarray:
    """Arrange the six faces in the FROZEN horizontal strip (``api.py``).

    Parameters
    ----------
    faces : dict
        ``{face_name: (S, S, 3) BGR uint8}`` for the six faces.

    Returns
    -------
    np.ndarray
        (S, 6S, 3) BGR uint8, faces in ``FACE_NAMES`` order.
    """
    return _render_combined(faces, "strip")


def _render_combined(faces: dict, layout: str) -> np.ndarray:
    s = faces[FACE_NAMES[0]].shape[0]
    w, h = canvas_size(s, layout)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    for name in FACE_NAMES:
        x0, y0 = tile_origin(name, s, layout)
        canvas[y0:y0 + s, x0:x0 + s] = faces[name]
    return canvas


# ============================================================================
# Workers
# ============================================================================

def _face_dirs_from_json(face_dirs_json: str) -> dict:
    """Rebuild the face-dir map a worker was handed across the process boundary."""
    import json
    return {k: Path(v) for k, v in json.loads(face_dirs_json).items()}


def _read_faces_payload(face_dirs: dict, frame_num: int) -> dict:
    """Read the six faces, in ``guarded_item``'s payload shape."""
    return {"faces": load_cubemap_frame(face_dirs, frame_num)}


def read_faces_item(face_dirs: dict, frame_num: int) -> dict:
    """Read the six faces, and ONLY the reads, under the per-item guard (ADR 0007).

    WHAT IS INSIDE THIS GUARD IS THE DECISION. A face that is absent or will not
    decode is a dropped FRAME: one ledger line, the run continues, the lane exits
    non-zero. A non-square face is a broken CONTRACT (scenecapturecube#6) and a
    failed ``imwrite`` is a render fault -- neither is a property of one frame's
    input, and filing either as a drop labelled ``read`` would bury a systematic
    fault inside a per-frame count and let the run continue over it.

    So :func:`validate_face_geometry` and :func:`_render_cubemap_views` run in
    the CALLERS, outside this guard. The geometry check raises exactly as it did
    before 2026-08-25; a failed ``imwrite`` raises nothing (see the FIXME at
    ``_render_cubemap_views``).

    Parameters
    ----------
    face_dirs : dict
        ``{face_name: Path}`` for all six faces, from
        :func:`discover_face_dirs`.
    frame_num : int
        The frame number.

    Returns
    -------
    dict
        ``{"frame": n, "faces": {...}}`` (no ``success`` key), or the
        failure dict (``frame``, ``success`` False, ``error``, ``error_path``).
    """
    return guarded_item(_read_faces_payload, face_dirs, frame_num,
                        identity={"frame": int(frame_num)})


def stats_item(face_dirs: dict, frame_num: int) -> dict:
    """One cube frame: guarded read, then validation and stats outside the guard.

    Called by BOTH the console path and the pipeline's equirect-width probe, so
    neither can drift from the other -- or from :func:`stats_render_worker`.

    Parameters
    ----------
    face_dirs : dict
        ``{face_name: Path}`` for all six faces, from
        :func:`discover_face_dirs`.
    frame_num : int
        The frame number.

    Returns
    -------
    dict
        ``{"frame": n, "stats": FrameStats}``, or :func:`read_faces_item`'s
        failure dict.

    Raises
    ------
    ValueError
        If the faces are not six squares of one size.
    """  # noqa: DOC502 -- raised by validate_face_geometry
    item = read_faces_item(face_dirs, frame_num)
    if not item.get("success", True):
        return item
    faces = item["faces"]
    validate_face_geometry(faces)
    return {"frame": item["frame"], "stats": compute_frame_stats(faces, frame_num)}


def stats_worker(args: tuple) -> dict:
    """Run :func:`stats_item` from a picklable work item; a worker.

    Parameters
    ----------
    args : tuple
        ``(face_dirs_json, frame_num)``: the face-dir map as JSON
        ``{face_name: str path}``.

    Returns
    -------
    dict
        As :func:`stats_item`.

    Raises
    ------
    ValueError
        If the faces are not six squares of one size.
    """  # noqa: DOC502 -- raised by validate_face_geometry
    face_dirs_json, frame_num = args
    return stats_item(_face_dirs_from_json(face_dirs_json), frame_num)


class RenderJob(NamedTuple):
    """One frame's work for :func:`stats_render_worker` (picklable, named).

    Attributes
    ----------
    face_dirs_json : str
        The face-dir map as JSON ``{face_name: str path}``.
    frame_num : int
        The frame number.
    equirect_dir : Optional[str]
        Where the panorama goes; None when it is not written (no
        ``cube_faces``).
    cross_dir : str
        Where the cross layout goes.
    strip_dir : str
        Where the strip goes.
    equirect_width : Optional[int]
        Panorama width, px; None means 4 x the face size.
    cube_faces : Optional[dict]
        ``{face_name: CubeFace}``
        (:func:`~rsforge.common.cube_faces.load_cube_faces`); None when the
        capture has no readable ``sensor_config.json``, and then no panorama.
    """

    face_dirs_json: str
    frame_num: int
    equirect_dir: Optional[str]
    cross_dir: str
    strip_dir: str
    equirect_width: Optional[int]
    cube_faces: Optional[dict]


def stats_render_worker(job: RenderJob) -> dict:
    """Load the six faces ONCE, then write the three views and compute stats.

    The decoded faces do NOT travel back across the process boundary.

    Until 2026-08-13 this lane ran :func:`stats_worker` and :func:`render_worker`
    as two parallel passes, so every frame's six faces were decoded TWICE. Both
    want the same decoded faces and nothing between them needs a reduction over
    all frames -- unlike depth and thermal, whose second pass colorizes against a
    global min/max that cannot be known until every frame has been statted. The
    one thing this lane DOES need up front is ``equirect_width``, which defaults
    to four times the face size; the caller resolves it with a single probe frame
    rather than a whole pass. See ADR 0004.

    A read failure is one drop at STAGE_READ, where the two-pass version recorded
    it in pass 1 and then skipped it in pass 2. STAGE_RENDER is consequently no
    longer reachable here: it was only ever produced by a frame that loaded in
    pass 1 and failed in pass 2, i.e. a transient read fault between two reads
    that no longer both happen. The render below is OUTSIDE the read guard, so a
    write that RAISES aborts the worker rather than being filed as a per-frame
    read drop; one that fails without raising is not seen (see the FIXME at
    ``_render_cubemap_views``).

    Parameters
    ----------
    job : RenderJob
        The frame's work, read by field name: a RenderJob cannot be built
        with a missing or an extra field (TypeError), where a bare tuple
        sliced by position dropped an extra item silently.

    Returns
    -------
    dict
        ``{"frame": n, "stats": FrameStats}``, or ``guarded_item``'s
        failure dict when a face would not read.

    Raises
    ------
    ValueError
        If the faces are not six squares of one size.
    """  # noqa: DOC502 -- raised by validate_face_geometry
    item = read_faces_item(_face_dirs_from_json(job.face_dirs_json), job.frame_num)
    if not item.get("success", True):
        return item
    faces = item["faces"]
    validate_face_geometry(faces)
    _render_cubemap_views(faces, job)
    return {"frame": item["frame"], "stats": compute_frame_stats(faces, job.frame_num)}


def _render_cubemap_views(faces, job: RenderJob) -> None:
    """Write the derived views from already-loaded faces (no panorama without faces)."""
    # FIXME: cv2.imwrite's result is ignored. A write that fails returns False
    # rather than raising (reproduced 2026-10-27: a missing output directory
    # gave False and no exception), so the worker reports success and the
    # missing PNG is recorded nowhere as a drop -- not the loud failure the
    # read_faces_item / stats_render_worker design intends. Check each result
    # and raise.
    fname = f"{job.frame_num:06d}.png"
    if job.cube_faces is not None:
        cv2.imwrite(str(Path(job.equirect_dir) / fname),
                    cube_to_equirect(faces, job.cube_faces, job.equirect_width))
    cv2.imwrite(str(Path(job.cross_dir) / fname), render_horizontal_cross(faces))
    cv2.imwrite(str(Path(job.strip_dir) / fname), render_face_strip(faces))


# ============================================================================
# Discovery
# ============================================================================

def discover_face_dirs(sensor_dir: Path) -> dict:
    """Find the six face subfolders by name suffix (``*_PosX`` … ``*_NegZ``).

    Returns ``{face_name: Path}`` for whichever faces are present. The
    cross-face intersection / all-six requirement is enforced by the callers
    (intentional VP — see ``list_frames_from_face``). ``metadata/`` and
    ``sensor_config.json`` are not discovered here: the pipeline reads the
    config's face rotations itself (``common.cube_faces.load_cube_faces``),
    and console mode loads the config directly when it needs it.

    Parameters
    ----------
    sensor_dir : Path
        The cube sensor folder.

    Returns
    -------
    dict
        ``{face_name: Path}`` for the faces found.
    """
    face_dirs = {}
    for subdir in sensor_dir.iterdir():
        if not subdir.is_dir():
            continue
        name = subdir.name
        # Match face directories: rgb_PosX, rgb_NegX, etc.
        for face_name in FACE_NAMES:
            if name.endswith(f"_{face_name}"):
                face_dirs[face_name] = subdir
                break
    return face_dirs


def list_frames_from_face(face_dir: Path,
                          extensions: tuple = (".png", ".jpg", ".bmp")) -> list:
    """List frame numbers available in a single face directory.

    Uses the canonical purely-numeric stem rule
    (``common/discovery.py:frame_number_from_stem``) so per-face discovery
    AGREES with ``load_cubemap_frame``, which probes the exact
    ``{frame:06d}.<ext>`` name (fixes scenecapturecube#3 — the prior
    digit-strip rule discovered e.g. ``frame_000010.png`` then silently
    failed to load it).

    NOTE: the cross-face frame-set INTERSECTION (a frame is processed only
    if all six faces have it) lives in the callers (``pipeline.py`` /
    ``cli.py``) and is an intentional variation point (Lane Doctrine §3): a
    cubemap is physically incomplete without all six faces, which the
    single-subfolder ``common/discovery.py:discover_frames`` helper cannot
    express. This per-face lister is the building block for that intersection.

    Parameters
    ----------
    face_dir : Path
        One face's folder.
    extensions : tuple
        The file suffixes to accept (compared lower-cased). Default
        ``(".png", ".jpg", ".bmp")``.

    Returns
    -------
    list
        The frame numbers, sorted.
    """
    frames = []
    for f in face_dir.iterdir():
        if f.suffix.lower() in extensions:
            n = frame_number_from_stem(f.stem)
            if n is not None:
                frames.append(n)
    frames.sort()
    return frames
