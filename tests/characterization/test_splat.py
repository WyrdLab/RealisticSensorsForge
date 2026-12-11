"""Characterization: pin the splat export on the SimpleScene fixture.

Regression pin of the real export pipeline — the emitted COLMAP model (cameras,
image poses, seed-cloud summary), the Nerfstudio ``transforms.json``, the
provenance record, and the artifact tree. The *correctness* of the pose
composition is proven separately by ``tests/test_splat_geometry.py`` (the
G3-equivalent guard, cross-checked against the validated fusion projection);
this test guards against silent drift in the assembled output.
"""
import json
from pathlib import Path

import numpy as np

from rsforge.splat import cli as splat_cli
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
GOLD = Path(__file__).parent / "golden"

# Absolute-path fields are non-portable across machines/checkouts — not pinned.
VOLATILE_RECORD_KEYS = {"session_dir", "rgb_lanes", "lidar_lanes"}


def _parse_cameras(text):
    cams = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        cams.append({"id": int(f[0]), "model": f[1], "w": int(f[2]), "h": int(f[3]),
                     "params": [float(x) for x in f[4:]]})
    return cams


def _parse_images(text):
    imgs = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        imgs.append({"id": int(f[0]),
                     "qvec": [float(x) for x in f[1:5]],
                     "tvec": [float(x) for x in f[5:8]],
                     "camera_id": int(f[8]), "name": f[9]})
    return imgs


def _cloud_summary(text):
    rows = [l.split() for l in text.splitlines() if l and not l.startswith("#")]
    xyz = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in rows])
    cols = np.array([[int(r[4]), int(r[5]), int(r[6])] for r in rows])
    return {"count": len(rows),
            "bbox_min": xyz.min(0).tolist(), "bbox_max": xyz.max(0).tolist(),
            "mean": xyz.mean(0).tolist(),
            "color_min": cols.min(0).tolist(), "color_max": cols.max(0).tolist()}


def test_splat_export_pins(tmp_path):
    harness.run_lane(
        splat_cli.main,
        ["splat-export", str(FIX / "SimpleScene"), "-o", str(tmp_path)],
    )

    record = json.loads((tmp_path / "splat_export.json").read_text())
    record = {k: v for k, v in record.items() if k not in VOLATILE_RECORD_KEYS}

    sparse = tmp_path / "sparse" / "0"
    transforms = json.loads((tmp_path / "transforms.json").read_text())

    tree = sorted(p.relative_to(tmp_path).as_posix()
                  for p in tmp_path.rglob("*") if p.is_file())

    fp = {
        "record": record,
        "tree": tree,
        "cameras": _parse_cameras((sparse / "cameras.txt").read_text()),
        "images": _parse_images((sparse / "images.txt").read_text()),
        "cloud": _cloud_summary((sparse / "points3D.txt").read_text()),
        "transforms": transforms,
    }
    harness.assert_fingerprint(fp, GOLD / "splat_export_ss.json")
