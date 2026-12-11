"""Unit tests for splat verify (reprojection consistency check).

The check reprojects the exported model's ``points3D`` through each image's
world->camera pose + PINHOLE intrinsics and scores how well they land on the
photo. These tests pin: (1) the projection math, (2) the COLMAP-text round-trip,
and (3) that the ``frac_on_foreground`` heuristic actually flags a flipped pose —
a mirror keeps points *in frame* but throws them onto the dark background.
"""
import numpy as np
from PIL import Image

from rsforge.common import reproject_verify as RV
from rsforge.splat import verify as V

CAM = {"width": 100, "height": 100, "fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 50.0}
IDENTITY_Q = (1.0, 0.0, 0.0, 0.0)          # R = I
YAW180_Q = (0.0, 0.0, 1.0, 0.0)            # R = diag(-1, 1, -1): flips world X (and Z)


def _write_model(root, *, quat, t, points, image, name="frame_000000.png", cam=CAM):
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    (root / "images").mkdir(parents=True)
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {cam['width']} {cam['height']} "
        f"{cam['fx']} {cam['fy']} {cam['cx']} {cam['cy']}\n")
    qw, qx, qy, qz = quat
    tx, ty, tz = t
    # pose line + the exporter's empty 2D-points line
    (sparse / "images.txt").write_text(
        f"1 {qw} {qx} {qy} {qz} {tx} {ty} {tz} 1 {name}\n\n")
    lines = [f"{i + 1} {p[0]} {p[1]} {p[2]} 128 128 128 0" for i, p in enumerate(points)]
    (sparse / "points3D.txt").write_text("\n".join(lines) + "\n")
    Image.fromarray(image).save(root / "images" / name)
    return root


def test_project_in_front_and_in_frame():
    R = np.eye(3)
    t = np.array([0.0, 0.0, 5.0])
    pts = np.array([[0.0, 0.0, 0.0]])          # -> Xc = (0,0,5) -> centre pixel
    out = V.project(pts, R, t, CAM)
    assert out["in_front"][0] and out["in_frame"][0]
    assert np.isclose(out["u"][0], 50.0) and np.isclose(out["v"][0], 50.0)
    assert np.isclose(out["depth"][0], 5.0)


def test_project_behind_camera_culled():
    R = np.eye(3)
    t = np.array([0.0, 0.0, 5.0])
    pts = np.array([[0.0, 0.0, -10.0]])        # -> Xc_z = -5 -> behind
    out = V.project(pts, R, t, CAM)
    assert not out["in_front"][0] and not out["in_frame"][0]


def test_colmap_text_roundtrip(tmp_path):
    pts = np.array([[0.3, 0.0, 0.0], [0.31, 0.01, 0.0]])
    img = np.zeros((100, 100, 3), np.uint8)
    root = _write_model(tmp_path, quat=IDENTITY_Q, t=(0, 0, 5), points=pts, image=img)
    cams = V.read_cameras(root / "sparse" / "0" / "cameras.txt")
    images = V.read_images(root / "sparse" / "0" / "images.txt")
    pts_read = V.read_points3D(root / "sparse" / "0" / "points3D.txt")
    assert cams[1]["fx"] == 100.0 and cams[1]["width"] == 100
    assert len(images) == 1 and images[0]["name"] == "frame_000000.png"
    assert np.allclose(images[0]["R"], np.eye(3))
    assert np.allclose(pts_read, pts)


def test_reprojection_stats_foreground_heuristic():
    # right half white (foreground), left half black (background)
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, 50:] = 255
    u = np.array([60.0, 70.0])                  # both on the white half
    v = np.array([50.0, 50.0])
    depth = np.array([5.0, 5.0])
    mask = np.array([True, True])
    stats = RV.reprojection_stats(u, v, depth, mask, mask, image=Image.fromarray(img))
    assert stats["frac_on_foreground"] == 1.0
    # now land them on the black half
    u2 = np.array([10.0, 20.0])
    stats2 = RV.reprojection_stats(u2, v, depth, mask, mask, image=Image.fromarray(img))
    assert stats2["frac_on_foreground"] == 0.0


def test_run_verify_correct_pose(tmp_path):
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, 50:] = 255                           # bright right half
    pts = np.array([[0.30, 0.0, 0.0], [0.31, 0.0, 0.0],
                    [0.29, 0.01, 0.0], [0.30, -0.01, 0.0]])  # project to u~56 (white)
    root = _write_model(tmp_path, quat=IDENTITY_Q, t=(0, 0, 5), points=pts, image=img)
    results = V.run_verify(root, out_dir=tmp_path / "verify")
    assert len(results) == 1
    r = results[0]
    assert r["frac_in_frame"] > 0.9
    assert r["frac_on_foreground"] > 0.9
    assert (tmp_path / "verify" / "reproj_frame_000000.png").exists()


def test_run_verify_flags_flipped_pose(tmp_path):
    """A world-X flip keeps points in frame but on the dark side -> heuristic drops."""
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, 50:] = 255
    pts = np.array([[0.30, 0.0, 0.0], [0.31, 0.0, 0.0],
                    [0.29, 0.01, 0.0], [0.30, -0.01, 0.0]])
    good = _write_model(tmp_path / "good", quat=IDENTITY_Q, t=(0, 0, 5),
                        points=pts, image=img)
    bad = _write_model(tmp_path / "bad", quat=YAW180_Q, t=(0, 0, 5),
                       points=pts, image=img)
    r_good = V.run_verify(good, write_overlays=False)[0]
    r_bad = V.run_verify(bad, write_overlays=False)[0]
    # both still land in frame...
    assert r_good["frac_in_frame"] > 0.9 and r_bad["frac_in_frame"] > 0.9
    # ...but the flip lands on background, so the heuristic separates them
    assert r_good["frac_on_foreground"] > 0.9
    assert r_bad["frac_on_foreground"] < 0.1
