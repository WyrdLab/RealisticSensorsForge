"""Unit guards for fusion.obb — the v2 OBB math (spec §9 guard table).

Every fixture-driven pin reads the SimpleSceneOBB fixture (frames 1/150/300),
whose TrackedActors carry animated scale and pitch/roll — the frame set on which
a frozen-scale or yaw-only bug is actually visible.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rsforge.fusion import obb

FIX = Path(__file__).parent / "fixtures" / "captures" / "SimpleSceneOBB"
SENSORS = FIX / "SensorSystem" / "BP_TestSensor"
TA = FIX / "SensorSystem" / "TrackedActors"


def _ta(frame: int) -> dict:
    d = json.loads((TA / f"{frame:06d}.json").read_text())
    return {a["name"]: a for a in d["actors"]}


def _meta(sensor: str, frame: int) -> dict:
    return json.loads((SENSORS / sensor / "metadata" / f"{frame:06d}.json").read_text())


# ── rotation_matrix_ue: pinned against the capture's own matrices ────────────

def test_rotation_matrix_matches_capture_metadata():
    """R_ue(rotation_pyr) must equal the 3x3 block of the exported
    transform_matrix_4x4 — the plugin's own composition, not a hand-derived one."""
    for sensor in ("SceneCaptureSensor", "SceneCaptureCubeSensor"):
        m = _meta(sensor, 150)
        exported = np.array(m["extrinsics"]["transform_matrix_4x4"]).reshape(4, 4)
        got = obb.rotation_matrix_ue(m["extrinsics"]["rotation_pyr"])
        assert np.allclose(got, exported[:3, :3], atol=1e-9), sensor


def test_rotation_matrix_identity():
    assert np.allclose(obb.rotation_matrix_ue([0, 0, 0]), np.eye(3), atol=1e-12)


# ── OBB composition: reproduce the plugin's own exported world AABB ─────────

def _compose_aabb(actor: dict) -> tuple[np.ndarray, np.ndarray]:
    """(origin, extent) of the world AABB of an actor's composed OBB corners."""
    t, bbl = actor["transform"], actor["bounding_box_local"]
    corners = obb.obb_corners(bbl["center"], bbl["extent"], t["position"],
                              t["rotation_pyr"], t["scale"])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    return (lo + hi) / 2, (hi - lo) / 2


CINE_CAMERAS = {"CineCameraA", "CineCameraB"}


def test_obb_composition_matches_exported_aabb():
    """spec §9: any error in scale∘R∘T shows as a mismatch vs the plugin's own
    exported bounding_box. All ordinary TA actors, all three fixture frames."""
    for frame in (1, 150, 300):
        for name, actor in _ta(frame).items():
            if name in CINE_CAMERAS:
                continue
            origin, extent = _compose_aabb(actor)
            bb = actor["bounding_box"]
            assert np.allclose(origin, bb["origin"], atol=1e-6), (frame, name)
            assert np.allclose(extent, bb["extent"], atol=1e-6), (frame, name)


def test_obb_composition_non_uniform_scale():
    """Plane: scale (10,100,1) with pitch -90 (instance_map static route).
    Composed world AABB half-extent must equal the exported bounding_box_extent
    [0, 5000, 500] — the axes swap through the rotation."""
    imap = json.loads(
        (SENSORS / "SemanticSegmentationSensor" / "instance_map.json").read_text())
    # schema 2: actor identity + actor-level geometry live in actors[]; instances[]
    # is per-component and carries the component's own (different) local box.
    plane = next(e for e in imap["actors"] if e["actor_name"] == "Plane")
    it, bbl = plane["initial_transform"], plane["bounding_box_local"]
    corners = obb.obb_corners(bbl["center"], bbl["extent"], it["location"],
                              it["rotation"], it["scale"])
    half = (corners.max(axis=0) - corners.min(axis=0)) / 2
    assert np.allclose(half, plane["bounding_box_extent"], atol=1e-6), half


def test_cinecamera_outside_obb_contract():
    """Pins the KNOWN exception (spec §2.2): GetActorBounds on a CineCameraActor
    is rotation-invariant, so the composition must NOT reproduce it. Recorded so
    a later session does not rediscover this as a bug and 'fix' the math."""
    actor = _ta(150)["CineCameraA"]
    _origin, extent = _compose_aabb(actor)
    err = np.abs(extent - np.array(actor["bounding_box"]["extent"])).max()
    assert err > 100.0, f"CineCameraA unexpectedly matched (err={err} cm)"


def test_tracked_scale_is_per_frame():
    """spec §9: freezing scale at instance_map's frame-0 value fails HERE.
    CubeA's joined-frame extent at 150/300 is 50*0.6049 / 50*0.5034 cm —
    instance_map's bounding_box_extent would give ~50."""
    for frame, expected in ((150, 30.245), (300, 25.17)):
        a = _ta(frame)["CubeA"]
        ext = (np.array(a["bounding_box_local"]["extent"])
               * np.array(a["transform"]["scale"]))
        assert abs(ext[0] - expected) < 0.05, (frame, ext)
        corners = obb.obb_corners(a["bounding_box_local"]["center"],
                                  a["bounding_box_local"]["extent"],
                                  a["transform"]["position"],
                                  a["transform"]["rotation_pyr"],
                                  a["transform"]["scale"])
        # the frozen-scale bug, killed directly: composing with instance_map's
        # frame-0 scale (~1.0) instead of the joined frame's must move every
        # corner materially. (An AABB-diagonal bound is NOT valid here — the
        # world AABB of a rotated box exceeds 2*sqrt(3)*ext; plan corrected
        # 2026-07-10 after the bound failed against the plugin's own export.)
        frozen = obb.obb_corners(a["bounding_box_local"]["center"],
                                 a["bounding_box_local"]["extent"],
                                 a["transform"]["position"],
                                 a["transform"]["rotation_pyr"],
                                 [1.0, 1.0, 1.0])
        assert np.abs(corners - frozen).max() > 15.0, (frame, expected)


def test_orientation_survives_pitch_and_roll():
    """spec §9: a yaw-only box_3d fails HERE. CubeA at frame 300 is pitch -39.7,
    roll -29.8, yaw 0 — a yaw-only representation is the IDENTITY for it."""
    a = _ta(300)["CubeA"]
    t, bbl = a["transform"], a["bounding_box_local"]
    full = obb.obb_corners(bbl["center"], bbl["extent"], t["position"],
                           t["rotation_pyr"], t["scale"])
    yaw_only = obb.obb_corners(bbl["center"], bbl["extent"], t["position"],
                               [0.0, t["rotation_pyr"][1], 0.0], t["scale"])
    assert np.abs(full - yaw_only).max() > 10.0  # >10 cm of corner displacement


# ── projection: near-plane clip, parity with the validated projector ────────

_CAM = {"fx": 320.0, "fy": 320.0, "cx": 320.0, "cy": 240.0}


def test_near_plane_clipping():
    """spec §5c/§9: a corner at optical z <= 0 projects SIGN-FLIPPED. A box
    straddling the camera plane must clip to a finite on-screen extent, with
    corners_2d None (a straddling corner has no valid pixel)."""
    # Camera at origin looking +X (identity pose). Box centered 10 cm ahead,
    # half-extent 50 -> corners from x=-40 (behind) to x=+60 (in front).
    corners = obb.obb_corners([0, 0, 0], [50, 50, 50], [10, 0, 0], [0, 0, 0], [1, 1, 1])
    out = obb.project_obb(corners, np.eye(4), _CAM, 640, 480)
    assert out["status"] == "ok"
    assert out["corners_2d"] is None                      # straddles the near plane
    assert all(np.isfinite(out["bbox_2d_unclipped"]))     # clip kept it finite
    assert out["truncated"] > 0.0                         # runs past the image
    x0, y0, x1, y1 = out["bbox_2d"]
    assert 0 <= x0 < x1 <= 639 and 0 <= y0 < y1 <= 479


def test_truncated_is_the_exact_hand_computed_off_image_fraction():
    """The VALUE of ``truncated``, pinned against geometry computed by hand.

    Every other guard on this number compares one call of ``project_obb`` with
    another (the annotate raster/metadata parity guard is one implementation
    compared with itself, and stays green forever under a shared error). Now
    that ``in_frame_fraction`` publishes ``1 - truncated`` as a headline field,
    the arithmetic needs one pin that does not go through this projector.

    Camera at the world origin, identity pose, fx=fy=320, cx=320, cy=240, image
    640x480. The box is FLAT in UE x, so all 8 corners sit at optical depth
    exactly 1000 cm and the projection is a plain similar-triangles scale of
    320/1000 = 0.32 px/cm:

      ue (x=1000, y=625+-1250, z=0+-625)  ->  optical (x=y_ue, y=-z_ue, z=x_ue)
      u = 320*(625 +- 1250)/1000 + 320  ->  [120, 920]      (800 px wide)
      v = 320*(  0 +-  625)/1000 + 240  ->  [ 40, 440]      (400 px tall)

    Clipped to the image, x becomes [120, 640] (520 px) and y is untouched, so
    the visible area fraction is 520/800 * 400/400 = 0.65 and ``truncated`` is
    exactly 0.35. Asymmetric on purpose: only the RIGHT edge clips, so a
    min/max or left/right transposition changes the answer.
    """
    corners = obb.obb_corners([0, 0, 0], [0, 1250, 625],
                              [1000, 625, 0], [0, 0, 0], [1, 1, 1])
    out = obb.project_obb(corners, np.eye(4), _CAM, 640, 480)
    assert out["status"] == "ok"
    assert out["bbox_2d_unclipped"] == [120.0, 40.0, 920.0, 440.0]
    assert out["bbox_2d"] == [120, 40, 639, 440]
    assert out["truncated"] == 0.35


def test_project_obb_behind_is_culled():
    corners = obb.obb_corners([0, 0, 0], [10, 10, 10], [-100, 0, 0], [0, 0, 0], [1, 1, 1])
    out = obb.project_obb(corners, np.eye(4), _CAM, 640, 480)
    assert out["status"] == "behind" and out["bbox_2d"] is None


def test_project_obb_offscreen_is_culled():
    """In front of the camera but far outside the frustum -> offscreen, not a
    silently-emitted box (spec §6b: a false positive for any consumer)."""
    corners = obb.obb_corners([0, 0, 0], [10, 10, 10], [100, 10000, 0], [0, 0, 0], [1, 1, 1])
    out = obb.project_obb(corners, np.eye(4), _CAM, 640, 480)
    assert out["status"] == "offscreen"
    assert out["bbox_2d"] is None and out["truncated"] == 1.0


def test_projector_parity_with_project_world_to_rgb():
    """The Mind's rule: new coordinate math must reproduce the already-validated
    projector to machine precision. Real pose (planar camera, frame 150), real
    box (CubeA), fully in front -> project_obb's corners_2d == project_world_to_rgb."""
    from rsforge.common.geometry import project_world_to_rgb
    a = _ta(150)["CubeA"]
    t, bbl = a["transform"], a["bounding_box_local"]
    corners = obb.obb_corners(bbl["center"], bbl["extent"], t["position"],
                              t["rotation_pyr"], t["scale"])
    m = np.array(_meta("SceneCaptureSensor", 150)["extrinsics"]
                 ["transform_matrix_4x4"]).reshape(4, 4)
    out = obb.project_obb(corners, m, _CAM, 640, 480)
    assert out["corners_2d"] is not None, "CubeA unexpectedly straddles the near plane"
    ref = project_world_to_rgb(corners, m, _CAM, 640, 480)
    got = np.array(out["corners_2d"])
    assert np.allclose(got[:, 0], ref["u"], atol=1e-9)
    assert np.allclose(got[:, 1], ref["v"], atol=1e-9)


def test_clip_near_keeps_in_front_and_intersections():
    """A box centred on the plane: kept points are all at z >= near, and the
    edge/plane intersections are included (the clipped polytope's vertices)."""
    corners = obb.obb_corners([0, 0, 0], [10, 10, 10], [0, 0, 0], [0, 0, 0], [1, 1, 1])
    optical = corners[:, [1, 2, 0]] * np.array([1, -1, 1])  # optical z = ue x
    kept, straddles = obb.clip_near(optical, near=1.0)
    assert straddles
    assert len(kept) > 0 and (kept[:, 2] >= 1.0 - 1e-9).all()


# ── per-part (component) OBBs — the #2 composition ──────────────────────────

MULTI = Path(__file__).parent / "fixtures" / "captures" / "SeriesMultiComponent"
MULTI_SEG = MULTI / "SensorSystem" / "BP_EventSensor" / "SemanticSegmentationSensor"

IDENTITY_REL = {"location": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1]}


def test_identity_relative_reproduces_the_actor_box_exactly():
    """The composition's anchor. A component sitting at its actor's origin with
    no relative rotation or scale IS the actor's box — so the nested path must
    reproduce ``obb_corners`` to MACHINE PRECISION, not merely closely.

    This is why every fusion golden stayed green when per-part boxes landed:
    the SimpleScene fixtures are 1:1 with identity relative transforms, so both
    paths compute the identical number.
    """
    c, e = [1, 2, 3], [10, 20, 30]
    pos, pyr, scale = [100, -50, 7], [12, 34, -56], [1, 1, 1]
    a = obb.obb_corners(c, e, pos, pyr, scale)
    b = obb.nested_obb_corners(c, e, IDENTITY_REL, pos, pyr, scale)
    assert np.array_equal(a, b), np.abs(a - b).max()


def test_relative_rotation_composes_with_the_actor_rotation():
    """A component yawed 90 deg on an actor yawed 90 deg reads 180 deg in world.
    This is the real case: Vehicle_run1's SM_Fork carries a 90 deg relative yaw.
    """
    rel = {"location": [0, 0, 0], "rotation": [0, 90, 0], "scale": [1, 1, 1]}
    box = obb.nested_box_3d([0, 0, 0], [10, 5, 2], rel,
                            [0, 0, 0], [0, 90, 0], [1, 1, 1])
    assert box is not None
    assert np.allclose(box["rotation_pyr"], [0, 180, 0], atol=1e-6), box["rotation_pyr"]


def test_sheared_composition_refuses_to_emit_a_box():
    """UE applies scale in the PARENT frame, so a non-uniform actor scale under a
    rotated component shears the box into a parallelepiped that no
    {center, extent, rotation} triple describes. Emitting one anyway would be a
    silently wrong 3D label; the contract is to emit none.

    Not reachable on series0 (every streamed actor scale is uniform [1,1,1]),
    which is exactly why it is guarded rather than assumed away.
    """
    rot = {"location": [5, 0, 0], "rotation": [0, 90, 0], "scale": [1, 1, 1]}
    assert obb.nested_box_3d([1, 2, 3], [10, 20, 30], rot,
                             [0, 0, 0], [0, 30, 0], [1, 2, 3]) is None
    # ...but uniform actor scale with the same rotated component is fine
    assert obb.nested_box_3d([1, 2, 3], [10, 20, 30], rot,
                             [0, 0, 0], [0, 30, 0], [2, 2, 2]) is not None


def test_relative_rotation_key_accepted_under_both_names():
    """instance_map writes `rotation`; TrackedActors writes `rotation_pyr`. The
    split is deliberate upstream, so both must resolve to the same box."""
    a = obb.nested_obb_corners([0, 0, 0], [1, 2, 3],
                               {"location": [1, 0, 0], "rotation": [0, 45, 0],
                                "scale": [1, 1, 1]}, [0, 0, 0], [0, 0, 0], [1, 1, 1])
    b = obb.nested_obb_corners([0, 0, 0], [1, 2, 3],
                               {"location": [1, 0, 0], "rotation_pyr": [0, 45, 0],
                                "scale": [1, 1, 1]}, [0, 0, 0], [0, 0, 0], [1, 1, 1])
    assert np.array_equal(a, b)


def test_components_of_one_actor_get_DIFFERENT_boxes():
    """The defect #2 exists to fix: every component of an actor used to carry its
    ACTOR's box, so the forklift's forks and body reported one identical extent
    under three instance ids.

    Uses the real capture's geometry. The cylinder actors are the clearest case —
    a wooden block slab and the cylinder standing on it are different shapes at
    different heights, and their boxes must say so.
    """
    from rsforge.common.instance_map import read_instance_map

    m = read_instance_map(MULTI_SEG)
    multi = [a for a in m.actors.values() if len(a["instance_ids"]) > 1]
    assert multi, "fixture has no multi-component actor"

    checked = 0
    for a in multi:
        it = a["initial_transform"]
        boxes = []
        for p in m.instances_of(a["actor_id"]):
            b = obb.nested_box_3d(p["bounding_box_local"]["center"],
                                  p["bounding_box_local"]["extent"],
                                  p["relative_transform"],
                                  it["location"], it["rotation"], it["scale"])
            assert b is not None, (a["actor_name"], p["component_name"])
            boxes.append((p["component_name"], b))
        extents = {tuple(b["extent"]) for _n, b in boxes}
        assert len(extents) == len(boxes), (
            f"{a['actor_name']}: components share an extent — the actor box is "
            f"being reused per part: {boxes}")
        checked += 1
    assert checked >= 5, checked


def test_stacked_components_sit_at_the_right_heights():
    """Physical sanity the numbers must satisfy: a Block_Wood slab rests ON the
    ground (its box centre sits one half-extent up) and its Cylinder_30B stands
    ABOVE the block. Derived from the capture, not asserted from a document.
    """
    from rsforge.common.instance_map import read_instance_map

    m = read_instance_map(MULTI_SEG)
    a = next(x for x in m.actors.values()
             if len(x["instance_ids"]) > 1
             and {p["class_name"] for p in m.instances_of(x["actor_id"])}
             == {"Block_Wood", "Cylinder_30B"})
    it = a["initial_transform"]
    by = {}
    for p in m.instances_of(a["actor_id"]):
        by[p["class_name"]] = obb.nested_box_3d(
            p["bounding_box_local"]["center"], p["bounding_box_local"]["extent"],
            p["relative_transform"], it["location"], it["rotation"], it["scale"])
    blk, cyl = by["Block_Wood"], by["Cylinder_30B"]
    ground_z = it["location"][2]
    assert abs((blk["center"][2] - ground_z) - blk["extent"][2]) < 1.0, blk
    assert cyl["center"][2] > blk["center"][2] + blk["extent"][2] * 0.5, (blk, cyl)
