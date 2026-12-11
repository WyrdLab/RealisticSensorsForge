"""Standard-3DGS PLY read/write + the geometry fingerprint (spec §8).

The 3DGS ecosystem's PLY conventions are semantic, not cosmetic (arch review
2026-07-02): binary little-endian float32 vertices; colour stored as SH DC terms
``f_dc_i = (rgb01 - 0.5) / SH_C0``; opacity stored pre-sigmoid (logit); scales
stored as ``log(metres)``. Wrong encoding renders garbage in every viewer while
the file still "works". Positions are in the splat world frame — RH metres for
rsforge exports (``splat.geometry.ue_world_to_rh_meters``).

The fingerprint hashes PARSED position arrays in fixed order, never file bytes:
a foreign trainer/viewer resave reorders properties and comments, but the
geometry it describes — and therefore the sidecar index mapping — is unchanged.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Union

import numpy as np

SH_C0 = 0.28209479177387814

GAUSSIAN_PROPS = [
    "x", "y", "z", "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
]

_PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8",
              "uchar": "u1", "uint8": "u1", "char": "i1",
              "short": "<i2", "ushort": "<u2",
              "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4"}


def write_gaussian_ply(path: Union[str, Path], xyz_rh_m: np.ndarray, *,
                       rgb_uint8: Optional[np.ndarray] = None,
                       scale_m: float = 0.025, opacity: float = 0.9) -> None:
    """Write a minimal standard-3DGS PLY (no ``f_rest_*``; identity rotation).

    Every gaussian gets the same isotropic scale and opacity, stored as 3DGS
    stores them (``log`` of the scale in metres, the logit of the opacity),
    its colour as the SH DC term, and zero normals.

    Parameters
    ----------
    path : Union[str, Path]
        The ``.ply`` to write.
    xyz_rh_m : np.ndarray
        (N, 3) centres, RH metres.
    rgb_uint8 : Optional[np.ndarray]
        (N, 3) uint8 colours. Default None, grey (128).
    scale_m : float
        The gaussians' scale, metres. Default 0.025.
    opacity : float
        In (0, 1). Default 0.9.

    Raises
    ------
    ValueError
        If ``opacity`` is not in (0, 1) or ``scale_m`` is not positive.
    """
    xyz = np.asarray(xyz_rh_m, dtype=np.float32)
    n = len(xyz)
    if rgb_uint8 is None:
        rgb_uint8 = np.full((n, 3), 128, dtype=np.uint8)
    if not 0.0 < opacity < 1.0:
        raise ValueError(f"opacity must be in (0,1), got {opacity}")
    if scale_m <= 0.0:
        raise ValueError(f"scale_m must be > 0, got {scale_m}")

    rec = np.zeros(n, dtype=[(p, "<f4") for p in GAUSSIAN_PROPS])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    f_dc = (np.asarray(rgb_uint8, dtype=np.float32) / 255.0 - 0.5) / SH_C0
    rec["f_dc_0"], rec["f_dc_1"], rec["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    rec["opacity"] = np.log(opacity / (1.0 - opacity))
    for k in ("scale_0", "scale_1", "scale_2"):
        rec[k] = np.log(scale_m)
    rec["rot_0"] = 1.0

    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n"
              + "".join(f"property float {p}\n" for p in GAUSSIAN_PROPS)
              + "end_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)


def read_gaussian_ply(path: Union[str, Path]) -> dict:
    """Parse a binary-little-endian PLY with an x/y/z vertex element.

    Property set and order are free (trainers differ on ``f_rest_*``); fields
    are keyed by NAME. Elements declared before the vertex element are
    skipped by their row size; an element after it is refused.

    Parameters
    ----------
    path : Union[str, Path]
        The ``.ply`` file.

    Returns
    -------
    dict
        ``xyz`` ((N, 3) float32) and ``vertex`` (the structured vertex array).

    Raises
    ------
    ValueError
        If the file is not PLY, its header is unterminated or has a
        malformed ``format``, ``element`` or ``property`` line, it is not
        binary-little-endian, it has no vertex element, a negative element
        count, a list property (in the vertex element or one before it), an
        unsupported type, a repeated vertex property name or an element after
        the vertex element, it holds fewer vertices than declared, or it lacks
        x, y or z. Every message names the file.
    """
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        # Each element as [name, count, props]; a row's size is the sum of
        # its properties' sizes, so a list property makes it unknowable
        # without parsing every row. Only the vertex element is parsed, so
        # only its property names must be distinct.
        elements, fmt = [], None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"unterminated PLY header: {path}")
            parts = line.decode("ascii", "replace").split()
            if not parts:
                continue
            if parts[0] == "format":
                if len(parts) != 3:
                    raise ValueError(f"malformed PLY format line {' '.join(parts)!r}: {path}")
                fmt = parts[1]
            elif parts[0] == "element":
                if len(parts) != 3 or not parts[2].removeprefix("-").isdecimal():
                    raise ValueError(f"malformed PLY element line {' '.join(parts)!r}: {path}")
                if int(parts[2]) < 0:
                    raise ValueError(f"negative count for element {parts[1]!r}: {path}")
                if elements and elements[-1][0] == "vertex":
                    raise ValueError(
                        f"element {parts[1]!r} after the vertex element unsupported: {path}")
                elements.append([parts[1], int(parts[2]), []])
            elif parts[0] == "property" and elements:
                name = elements[-1][0]
                if len(parts) >= 2 and parts[1] == "list":
                    raise ValueError(
                        f"list properties unsupported (element {name!r}): {path}")
                if len(parts) != 3:
                    raise ValueError(f"malformed PLY property line {' '.join(parts)!r}: {path}")
                if parts[1] not in _PLY_TYPES:
                    raise ValueError(f"unsupported PLY type {parts[1]!r}: {path}")
                elements[-1][2].append((parts[2], _PLY_TYPES[parts[1]]))
            elif parts[0] == "end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"only binary_little_endian PLY supported, got {fmt}: {path}")
        if not elements or elements[-1][0] != "vertex" or not elements[-1][2]:
            raise ValueError(f"no vertex element in PLY header: {path}")
        for _, count, props in elements[:-1]:
            f.seek(count * sum(np.dtype(t).itemsize for _, t in props), 1)
        _, n, props = elements[-1]
        names = [p for p, _ in props]
        if len(set(names)) != len(names):
            raise ValueError(f"repeated vertex property name in {names}: {path}")
        vertex = np.fromfile(f, dtype=np.dtype(props), count=n)
    if len(vertex) != n:
        raise ValueError(f"PLY truncated: expected {n} vertices, got {len(vertex)}: {path}")
    for k in ("x", "y", "z"):
        if k not in vertex.dtype.names:
            raise ValueError(f"PLY lacks vertex property {k!r}: {path}")
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
    return {"xyz": xyz, "vertex": vertex}


def geometry_fingerprint(xyz: np.ndarray) -> dict:
    """Compute a gaussian set's content identity: count and sha256 of positions.

    Parameters
    ----------
    xyz : np.ndarray
        (N, 3) positions; hashed as C-ordered little-endian float32.

    Returns
    -------
    dict
        ``count`` (int) and ``sha256`` (hex str).
    """
    arr = np.ascontiguousarray(np.asarray(xyz, dtype="<f4"))
    return {"count": int(len(arr)), "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}


def check_fingerprint(xyz: np.ndarray, expected: dict) -> None:
    """Check positions against a sidecar's fingerprint; fail loud on mismatch.

    Spec §8: index-keyed sidecars are garbage against any other geometry —
    this must never be a warning.

    Parameters
    ----------
    xyz : np.ndarray
        (N, 3) positions of the PLY in hand.
    expected : dict
        The sidecar's ``count`` and ``sha256``.

    Raises
    ------
    ValueError
        If the count or the hash differs.
    """
    got = geometry_fingerprint(xyz)
    exp = {"count": expected.get("count"), "sha256": expected.get("sha256")}
    if got != exp:
        raise ValueError(
            f"geometry fingerprint mismatch: PLY is {got}, sidecar expects {exp}. "
            "The channel sidecars were built against different geometry."
        )
