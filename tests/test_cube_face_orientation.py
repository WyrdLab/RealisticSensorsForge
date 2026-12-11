"""Cube consumers read each face's stored ``rotation_offset``, never the face NAME.

RS wrote the cube's X and Y faces swapped from RS ``264a0685`` (2026-02-16)
until RS ``bca30147`` (RS ADR-0046): in those captures ``rgb_PosX`` looks along
sensor -X and ``rgb_PosY`` along -Y. The committed fixture is one of them, and
its ``sensor_config.json`` records each face's true rotation. LiDAR colorize
and the cube lane's equirectangular panorama assumed the name table instead;
these tests pin them to the stored rotation.

The instrument is a camera the code under test does not touch: the planar
``SceneCaptureSensor`` on the same rig, co-posed with the cube and the LiDAR
(asserted per frame from the three sensors' metadata, not assumed). What the
cube shows along a direction must correlate with what the planar camera shows
along it.

The fixed-table case is CONSTRUCTED, not captured: the fixture copied with
``rgb_PosX`` <-> ``rgb_NegX`` and ``rgb_PosY`` <-> ``rgb_NegY`` renamed and
each face's ``rotation_offset`` moved with its images, which is what RS
``bca30147`` writes for the same scene (PosX yaw 0, NegX 180, PosY 90,
NegY -90). The same pixels then sit under the other names, so every output
must be identical.

All three drive the lanes through their run entry points (``run_process``,
``run_pipeline``), so the call site is what is pinned.
"""
from __future__ import annotations

import json
import shutil
import types
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

RIG = (Path(__file__).parent / "fixtures" / "captures" / "SimpleScene"
       / "SensorSystem" / "BP_TestSensor")
FRAMES = (1, 2)            # the frames the cube, the LiDAR and the planar camera share
MIN_CORR = 0.9
SWAP = {"PosX": "NegX", "NegX": "PosX", "PosY": "NegY", "NegY": "PosY"}

pytestmark = pytest.mark.skipif(not (RIG / "SceneCaptureCubeSensor").is_dir(),
                                reason="cube fixture absent")


def _pose(sensor_dir: Path, frame: int):
    e = json.loads((sensor_dir / "metadata" / f"{frame:06d}.json").read_text())["extrinsics"]
    return np.asarray(e["position"], float), np.asarray(e["rotation_pyr"], float)


def _assert_co_posed(rig: Path, frame: int):
    """The precondition the comparison rests on, read from the capture."""
    ref = _pose(rig / "SceneCaptureSensor", frame)
    for s in ("SceneCaptureCubeSensor", "LiDARSensor"):
        p = _pose(rig / s, frame)
        assert np.allclose(p[0], ref[0]) and np.allclose(p[1], ref[1]), (
            f"frame {frame}: {s} is not co-posed with the planar camera")


def _planar(rig: Path, frame: int):
    """The planar camera's luma image and intrinsics."""
    sensor = rig / "SceneCaptureSensor"
    k = json.loads((sensor / "sensor_config.json").read_text())["intrinsics"]
    img = cv2.imread(str(sensor / "rgb" / f"{frame:06d}.png"), cv2.IMREAD_COLOR)
    assert img is not None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return gray, float(k["fx"]), float(k["fy"]), float(k["cx"]), float(k["cy"])


def _luma_rgb(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def _construct_fixed_table(rig: Path, dst: Path) -> Path:
    """Copy the rig with the face folders renamed per the RS fix (see module doc)."""
    for s in ("LiDARSensor", "SceneCaptureSensor"):
        shutil.copytree(rig / s, dst / s)
    src_cube, dst_cube = rig / "SceneCaptureCubeSensor", dst / "SceneCaptureCubeSensor"
    dst_cube.mkdir(parents=True)
    shutil.copytree(src_cube / "metadata", dst_cube / "metadata")
    for face in ("PosX", "NegX", "PosY", "NegY", "PosZ", "NegZ"):
        shutil.copytree(src_cube / f"rgb_{face}", dst_cube / f"rgb_{SWAP.get(face, face)}")
    cfg = json.loads((src_cube / "sensor_config.json").read_text())
    old = {f["name"]: f["rotation_offset"] for f in cfg["faces"]}
    for f in cfg["faces"]:
        f["rotation_offset"] = old[SWAP.get(f["name"], f["name"])]
    (dst_cube / "sensor_config.json").write_text(json.dumps(cfg, indent=1))
    table = {f["name"]: f["rotation_offset"]["yaw"] for f in cfg["faces"]}
    assert table == {"PosX": 0, "NegX": 180, "PosY": 90, "NegY": -90,
                     "PosZ": 0, "NegZ": 0}, table
    return dst


def _colorized(rig: Path, out: Path) -> dict:
    """Run the LiDAR process step with --colorize; ``{frame: npz columns}``."""
    from rsforge.common.frame_drops import DropLedger
    from rsforge.lidar.process import run_process

    args = types.SimpleNamespace(
        path=str(rig / "LiDARSensor"), output=str(out), colorize=True,
        cubemap_dir=None, world=False, per_sweep=False, workers=1,
        start_frame=None, end_frame=None, max_frames=None)
    dropped = DropLedger()
    run_process(args, dropped=dropped)
    assert not dropped
    res = {}
    for fn in FRAMES:
        with np.load(out / "processed" / f"{fn:06d}.npz") as f:
            res[fn] = {k: f[k] for k in ("x", "y", "z", "r", "g", "b")}
    return res


def _equirects(rig: Path, out: Path) -> dict:
    """Run the cube pipeline; ``{frame: panorama BGR}``."""
    from rsforge.scenecapturecube.pipeline import run_pipeline

    dropped = run_pipeline(rig / "SceneCaptureCubeSensor", out, light=True,
                           workers=1, quiet=True)
    assert dropped is not None and not dropped
    res = {}
    for fn in FRAMES:
        img = cv2.imread(str(out / "frames" / "equirectangular" / f"{fn:06d}.png"),
                         cv2.IMREAD_COLOR)
        assert img is not None
        res[fn] = img
    return res


def _colorize_corr(rig: Path, cols: dict, frame: int) -> float:
    """Luma correlation of the LiDAR colours with the planar camera, over its view."""
    gray, fx, fy, cx, cy = _planar(rig, frame)
    h, w = gray.shape
    x, y_ue, z = cols["x"], -cols["y"], cols["z"]          # CSV y is left; UE Y is right
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cx + fx * y_ue / x
        v = cy - fy * z / x
    m = (x > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    assert m.sum() > 1000, f"frame {frame}: only {m.sum()} points in the planar view"
    truth = gray[v[m].astype(int), u[m].astype(int)]
    got = _luma_rgb(np.column_stack([cols["r"], cols["g"], cols["b"]])[m])
    return float(np.corrcoef(got, truth)[0, 1])


def _equirect_corr(rig: Path, pano: np.ndarray, frame: int) -> float:
    """Luma correlation of the panorama with the planar camera, over its view.

    Each planar pixel's ray (UE axes: X forward, Y right, Z up) is looked up
    in the panorama by the convention ``cube_to_equirect`` states: column =
    azimuth from +X toward +Y over 2 pi, row = polar angle from +Z over pi.
    """
    gray, fx, fy, cx, cy = _planar(rig, frame)
    h, w = gray.shape
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dx, dy, dz = np.ones_like(uu), (uu - cx) / fx, -(vv - cy) / fy
    n = np.sqrt(dx * dx + dy * dy + dz * dz)
    theta = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    phi = np.arccos(dz / n)
    ph, pw = pano.shape[:2]
    mx = (theta / (2 * np.pi) * pw - 0.5).astype(np.float32)
    my = (phi / np.pi * ph - 0.5).astype(np.float32)
    samp = cv2.remap(cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY), mx, my,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float64)
    return float(np.corrcoef(samp.ravel(), gray.ravel())[0, 1])


def test_lidar_colorize_matches_the_co_posed_camera(tmp_path):
    cols = _colorized(RIG, tmp_path / "lidar")
    corrs = {}
    for fn in FRAMES:
        _assert_co_posed(RIG, fn)
        corrs[fn] = _colorize_corr(RIG, cols[fn], fn)
    assert min(corrs.values()) >= MIN_CORR, (
        f"LiDAR colours vs the co-posed planar camera, luma corr per frame: {corrs}")


def test_equirect_forward_matches_the_co_posed_camera(tmp_path):
    panos = _equirects(RIG, tmp_path / "cube")
    corrs = {}
    for fn in FRAMES:
        _assert_co_posed(RIG, fn)
        corrs[fn] = _equirect_corr(RIG, panos[fn], fn)
    assert min(corrs.values()) >= MIN_CORR, (
        f"panorama forward vs the co-posed planar camera, luma corr per frame: {corrs}")


def test_fixed_table_capture_gives_the_same_outputs(tmp_path):
    """The old fixture and its constructed fixed-table twin colour and project alike."""
    fixed = _construct_fixed_table(RIG, tmp_path / "fixed")

    old_cols = _colorized(RIG, tmp_path / "old_lidar")
    new_cols = _colorized(fixed, tmp_path / "fixed_lidar")
    old_pano = _equirects(RIG, tmp_path / "old_cube")
    new_pano = _equirects(fixed, tmp_path / "fixed_cube")
    for fn in FRAMES:
        for k in ("r", "g", "b"):
            assert np.array_equal(old_cols[fn][k], new_cols[fn][k]), (
                f"frame {fn}: colorize channel {k} differs between the old fixture "
                "and its fixed-table twin")
        assert np.array_equal(old_pano[fn], new_pano[fn]), (
            f"frame {fn}: the panorama differs between the old fixture and its "
            "fixed-table twin")


def _edge_agreement(cube: Path, frame: int, n: int = 200):
    """Each of the 12 shared cube edges, seen from both faces: ``{(a, b): (mad, mad_reversed)}``.

    The instrument is the images themselves. A point on the edge two faces
    share is ``fa + fb + lam * (fa x fb)`` (``d.fa == d.fb``); nudged toward
    face a by ``k * fa`` it lands 1.5 px inside a, and toward b inside b. Each
    nudged direction goes through ``direction_to_face`` -- the mapping the
    consumers use -- which must pick that face, and the face's image is sampled
    at the ``s``, ``t`` it returns. If each face's forward, right and up are
    right, both faces show the same pixels along the edge; the control is the
    same comparison with one side reversed.
    """
    from rsforge.common.cube_faces import direction_to_face, load_cube_faces

    faces = load_cube_faces(cube)
    names = list(faces)
    seq = [faces[name] for name in names]
    imgs = {name: cv2.cvtColor(cv2.imread(str(cube / f"rgb_{name}" / f"{frame:06d}.png")),
                               cv2.COLOR_BGR2GRAY)
            for name in names}
    size = next(iter(imgs.values())).shape[1]
    k = 1 / (1 - 1.5 / size) - 1          # s, t = +-1 / (1 + k): 1.5 px inside the edge
    lam = np.linspace(-0.98, 0.98, n)

    def sample(name, d):
        idx, s, t = direction_to_face(d, seq)
        assert set(idx.tolist()) == {names.index(name)}, f"{name}: picked {set(idx.tolist())}"
        h, w = imgs[name].shape
        mx = ((s + 1) / 2 * w - 0.5).astype(np.float32)[None]
        my = ((t + 1) / 2 * h - 0.5).astype(np.float32)[None]
        return cv2.remap(imgs[name], mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)[0].astype(np.float64)

    res = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            fa, fb = np.array(faces[a].forward), np.array(faces[b].forward)
            if abs(fa @ fb) > 0.5:                 # opposite faces share no edge
                continue
            d = fa + fb + lam[:, None] * np.cross(fa, fb)
            sa, sb = sample(a, d + k * fa), sample(b, d + k * fb)
            res[(a, b)] = (float(np.abs(sa - sb).mean()),
                           float(np.abs(sa - sb[::-1]).mean()))
    return res


@pytest.mark.parametrize("twin", [False, True], ids=["fixture", "fixed_table_twin"])
def test_every_shared_edge_agrees_from_both_faces(tmp_path, twin):
    """The faces' forward/right/up, read from the capture, put both sides of every edge on the same pixels."""
    rig = _construct_fixed_table(RIG, tmp_path / "fixed") if twin else RIG
    bad = {}
    for fn in (0, 1, 2):
        res = _edge_agreement(rig / "SceneCaptureCubeSensor", fn)
        assert len(res) == 12, sorted(res)
        bad.update({(fn, a, b): (round(m, 2), round(r, 2))
                    for (a, b), (m, r) in res.items() if not m < r})
    assert not bad, f"edges whose two sides disagree more than the reversed control: {bad}"
