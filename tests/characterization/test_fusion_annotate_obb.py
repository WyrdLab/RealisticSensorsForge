"""Characterization: the v2 metadata-projection path on SimpleSceneOBB.

Frames {1,150,300} — the only committed frame set on which a frozen-scale
(0.6049/0.5034) or yaw-only (CubeA pitch -31.6/-39.7, roll -23.7/-29.8) bug is
visible (spec §9). Re-baseline only on a single, intended change.
"""
import json
from pathlib import Path

from rsforge.fusion import cli_annotate
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
GOLD = Path(__file__).parent / "golden"
OBB = FIX / "SimpleSceneOBB"
CUBE = "BP_TestSensor/SceneCaptureCubeSensor"

VOLATILE = {"session_dir", "source_dir", "target_dir"}


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in VOLATILE}


def _fingerprint(out: Path) -> dict:
    index = _strip(json.loads((out / "_index.json").read_text()))
    summaries = {
        p.parent.relative_to(out).as_posix(): _strip(json.loads(p.read_text()))
        for p in sorted(out.rglob("_summary.json"))
    }
    annotations = {
        p.relative_to(out).as_posix(): json.loads(p.read_text())
        # `_`-prefixed names are NOT frames (Lane Doctrine §8.0): each
        # annotations/<stream>/ also carries a `_frame_manifest.json`, pinned
        # by the `tree` entry below rather than as a per-frame record.
        for p in sorted(out.rglob("annotations/*/*.json"))
        if not p.name.startswith("_")
    }
    tree = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    fp = {"index": index, "summaries": summaries,
          "annotations": annotations, "tree": tree}
    # No _portable normalisation here, unlike test_fusion_annotate.py: every
    # target in this module is named explicitly, so none is ever SKIPPED and no
    # free-text `reason` (which embeds an absolute sensor dir) is produced. That
    # exemption expires the moment this module gains --all-targets — which is
    # why the check below is a real assertion and not a comment.
    harness.assert_portable(fp)
    return fp


def test_fusion_annotate_negx_metadata_pins(tmp_path, captures):
    """The v1-refused target: the cube's NegX face, boxes projected through the
    plugin-published face camera model."""
    harness.run_lane(
        cli_annotate.main,
        ["fuse-annotate", str(captures / "SimpleSceneOBB"), "-o", str(tmp_path),
         "--target-sensor", CUBE, "--target-stream", "rgb_NegX", "--no-image"],
    )
    rec = json.loads((tmp_path / "BP_TestSensor" / "SceneCaptureCubeSensor"
                      / "annotations" / "rgb_NegX" / "000150.json").read_text())
    assert rec["alignment"] == "misaligned"
    assert rec["tracked_frame"] == rec["frame"] == 150
    cube_a = next(a for a in rec["annotations"] if a["actor_name"] == "CubeA")
    # per-frame scale AND full orientation, pinned end to end on real data
    assert abs(cube_a["box_3d"]["extent"][0] - 30.245) < 0.05
    assert abs(cube_a["box_3d"]["rotation_pyr"][0] + 31.611) < 0.01
    assert abs(cube_a["box_3d"]["rotation_pyr"][2] + 23.708) < 0.01
    harness.assert_fingerprint(_fingerprint(tmp_path),
                               GOLD / "fusion_annotate_obb_negx.json")


def test_fusion_annotate_rgb_auto_pins(tmp_path, captures):
    """auto on the aligned camera: raster bbox_2d (modal ceiling) + metadata
    box_3d on every row — the schema's two-provenance shape."""
    harness.run_lane(
        cli_annotate.main,
        ["fuse-annotate", str(captures / "SimpleSceneOBB"), "-o", str(tmp_path),
         "--no-image"],
    )
    rec = json.loads((tmp_path / "BP_TestSensor" / "SceneCaptureSensor"
                      / "annotations" / "rgb" / "000300.json").read_text())
    assert rec["alignment"] == "identical"
    for a in rec["annotations"]:
        assert a["bbox_2d_source"] == "raster"
        assert a["box_3d_source"] == "metadata" and a["box_3d"] is not None
    harness.assert_fingerprint(_fingerprint(tmp_path),
                               GOLD / "fusion_annotate_obb_rgb.json")


# ── the cross-check: projected boxes land on the raster boxes (spec §9) ─────

def _iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


def _coverage(inner, outer) -> float:
    """Fraction of ``inner``'s area covered by ``outer``."""
    ix0, iy0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix1, iy1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    a = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return ((ix1 - ix0) * (iy1 - iy0)) / a if a > 0 else 0.0


# Amodal-vs-modal IoU floors measured on the owner capture (spec §6, frame 100:
# cubes 0.926-0.979, BP_ConfigTester 0.660, spheres 0.587-0.681). A cube's OBB
# IS its geometry; a sphere's OBB is a circumscribing cube; Plane is a
# scene-scale amodal backdrop (0.073) and proves nothing — excluded.
FLOORS = {"CubeA": 0.90, "CubeA2": 0.80, "CubeA3": 0.90, "CubeA4": 0.85,
          "BP_ConfigTester": 0.55, "SphereHot": 0.55, "SphereCold": 0.50}


def test_projected_boxes_land_on_raster_boxes(tmp_path):
    """--box-source metadata vs raster on the SAME aligned camera: the
    end-to-end statement that the projection lands on the object. Only runnable
    because --box-source exists."""
    for mode in ("raster", "metadata"):
        harness.run_lane(
            cli_annotate.main,
            ["fuse-annotate", str(OBB), "-o", str(tmp_path / mode), "--no-image",
             "--box-source", mode],
        )
    checked = strong = 0
    for frame in (1, 150, 300):
        recs = {}
        for mode in ("raster", "metadata"):
            p = (tmp_path / mode / "BP_TestSensor" / "SceneCaptureSensor"
                 / "annotations" / "rgb" / f"{frame:06d}.json")
            recs[mode] = {a["actor_name"]: a["bbox_2d"]
                          for a in json.loads(p.read_text())["annotations"]}
        for actor, floor in FLOORS.items():
            if actor not in recs["raster"] or actor not in recs["metadata"]:
                continue      # occluded (no raster row) or culled (off-screen)
            r, m = recs["raster"][actor], recs["metadata"][actor]
            got = _iou(r, m)
            if got >= floor:
                strong += 1
            else:
                # PARTIAL occlusion / image-edge truncation makes the modal
                # raster box a SUBSET of the amodal metadata box, so IoU
                # legitimately collapses while the projection is correct
                # (measured 2026-07-10 on this fixture: CubeA2@300 half-hidden
                # behind CubeA3, IoU 0.43; SphereCold@300 bisected by the image
                # edge, IoU 0.20 — overlays read and confirmed the boxes land
                # on the objects). A MISPROJECTION breaks containment too, so
                # the fallback still fails on the bug this test exists for.
                cover = _coverage(r, m)
                assert cover >= 0.90, (frame, actor, got, cover)
            checked += 1
    assert checked >= 8, f"only {checked} actor-frames overlapped — check culling"
    assert strong >= 12, f"only {strong} comparisons met their IoU floor outright"
