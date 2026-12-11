"""Annotation rows: the canonical row schema and the geometry that fills it.

That is the per-row fractions and range, the metadata (v2) projection path, and
combined-view translation.

Part of ``fuse-annotate`` (:mod:`rsforge.fusion.annotate` is the orchestrator).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from rsforge.common.geometry import rotation_matrix_ue, world_to_camera_local
from rsforge.fusion.actors import actor_present_at, resolve_box
from rsforge.fusion.annotate_filters import UNKNOWN_ACTOR
from rsforge.fusion.obb import (
    nested_box_3d, nested_obb_corners, obb_corners, project_obb)


# Canonical annotation-row key order (spec §6). Both paths emit ALL keys;
# what a path cannot know is null, never absent (bbox_2d_source tells modal
# raster rows from amodal metadata rows).
#
# ``occluded`` IS ALWAYS NULL IN SCHEMA 1, DELIBERATELY — do not "fix" it by
# guessing. Two independent reasons, each measured on a DIFFERENT capture; check
# the named one before concluding this comment is stale:
#   1. A zero-pixel object is indistinguishable from a never-rendered one.
#      Measured on the series0 captures (2026-08-05), anchored in
#      docs/contracts/capture-input.md ("Presence in the map does not imply
#      visibility"): 1389 of 1427 instances never appear in any raster, and
#      BP_Fork_Lift_C_0's PalletMesh sits on a VISIBLE actor yet renders in 0 of
#      447 frames. A pixel count of zero therefore says nothing about occlusion.
#      (The 2026-08-19 SimpleScene capture is 8 actors / 8 instances / 422
#      frames with no forklift — it does not carry this evidence, and finding
#      only 8 instances there is NOT a refutation.)
#   2. Partial occlusion needs an UNOCCLUDED silhouette reference, which no
#      capture carries. ``bbox_fill`` is not a substitute: measured on the owner
#      capture (2026-08-19), a completely unoccluded CubeA4 fills only 0.592 of
#      its own 2D box.
# The principled route, if this is ever wanted, is a depth z-test against the
# aligned depth sensor — new data, not a rearrangement of these fields.
_ROW_KEYS = ("instance_id", "actor_name", "component_name", "class_id",
             "class_name", "bbox_2d",
             "bbox_2d_unclipped", "truncated", "in_frame_fraction", "occluded",
             "pixels", "bbox_fill", "image_fraction", "distance_cm",
             "bbox_2d_source", "box_3d_source", "box_3d", "corners_2d")


def _in_frame_fraction(truncated):
    """``1 - truncated``, the fraction of the projected box inside the image.

    The identity ``in_frame_fraction + truncated == 1`` holds on BOTH row paths
    and is the ONLY supported way to obtain the fraction — see the modal/amodal
    warning at the raster-row site.
    """
    return None if truncated is None else round(1.0 - truncated, 6)


def _image_fraction(pixels, cam: dict):
    """Fraction of the IMAGE this object's visible pixels cover, or None.

    A different question from ``in_frame_fraction`` (how much of the OBJECT is
    on screen). Measured together on one raster row — owner capture 2026-08-19,
    SceneCaptureSensor/rgb frame 3, the backdrop wall ``Plane``:
    in_frame_fraction 0.109135 (its unclipped projection runs far past the
    image, arithmetically right and useless as a visibility gate) against
    image_fraction 0.410192 (it covers 41% of the pixels). Only the raster path
    counts pixels, so every metadata-path row is null here. Dimensions come from
    the row's OWN camera; a constant would be wrong the moment two targets
    differ in resolution.
    """
    if pixels is None:
        return None
    return round(float(pixels) / (int(cam["width"]) * int(cam["height"])), 6)


def _distance_cm(box_3d, m_cam):
    """Euclidean range, camera origin -> 3D box centre, in centimetres.

    NOT the depth lane's depth. Depth EXR is PLANAR optical-z (capture-input
    hazard); this is Euclidean range. They disagree for everything off the
    optical axis, by design — cross-checking them "finds" a discrepancy that is
    not there. ``world_to_camera_local`` inverts the extrinsic and fails loud on
    a degenerate pose; never hand-roll that inverse.
    """
    if box_3d is None or m_cam is None:
        return None
    centre = np.asarray(box_3d["center"], dtype=float).reshape(1, 3)
    return round(float(np.linalg.norm(world_to_camera_local(centre, m_cam))), 4)


# ── metadata boxes (the v2 path) ─────────────────────────────────────────────

def _project_actor_box(entry: dict, actor_name: str, tracking, joined_frame,
                       cam: dict, m_cam: np.ndarray) -> tuple[dict, dict]:
    """``(proj, box_3d)`` for one instance_map actor at one joined instant.

    ``box_3d`` is the lossless world-frame factoring (spec §6): the same box for
    every target camera — a camera-frame box would be stored eight different
    ways in one capture, each a fresh chance at the handedness/axis/cm-m bug.
    """
    # ACTOR pose ALWAYS comes from the actors[] block, which the reader nests
    # under "actor". The component's own bounding_box_local is a DIFFERENT box
    # under the same key on `entry` — indexing the wrong one silently yields a
    # part's extent where the actor's belongs.
    center, extent, position, pyr, scale = resolve_box(
        tracking, entry["actor"], actor_name, joined_frame)

    own, rel = _component_geometry(entry, tracking, joined_frame)
    if own is not None:
        # PER-PART box: actor world pose ∘ component relative ∘ component local.
        # Without this every component of an actor carried its ACTOR's box, so
        # the forklift's forks and body reported the same 3D extent — one box
        # wearing three instance ids.
        corners = nested_obb_corners(own["center"], own["extent"], rel,
                                     position, pyr, scale)
        box_3d = nested_box_3d(own["center"], own["extent"], rel,
                               position, pyr, scale)
    else:
        corners = obb_corners(center, extent, position, pyr, scale)
        c_world = ((np.asarray(center, dtype=float) * np.asarray(scale, dtype=float))
                   @ rotation_matrix_ue(pyr) + np.asarray(position, dtype=float))
        box_3d = {"frame": "world_ue_cm",
                  "center": [round(float(x), 6) for x in c_world],
                  "extent": [round(float(x), 6) for x in
                             np.asarray(extent, dtype=float) * np.asarray(scale, dtype=float)],
                  "rotation_pyr": [round(float(x), 6) for x in
                                   np.asarray(pyr, dtype=float)]}
    proj = project_obb(corners, m_cam, cam, cam["width"], cam["height"])
    return proj, box_3d


def _component_geometry(entry: dict, tracking, joined_frame):
    """``(local_box, relative_transform)`` for a component row, or ``(None, None)``.

    The relative pose is the one IN FORCE at this instant: TrackedActors carries
    it delta-compressed, so a component absent from the joined frame holds its
    last emitted value, and one never emitted sits at the ``instance_map``
    reference pose (capture-input §6a). That reference is the anchor which makes
    a truncated capture recoverable, so it is the fallback — never an identity
    guess.

    The local BOX is taken from the stream too when the capture provides it.
    ``instance_map``'s copy is written once at registration, so for an animated
    mesh it is a reference-pose box that the rendered silhouette can outgrow;
    the streamed copy is per-frame by construction. On the 2026-08-05 capture
    the plugin writes the same static value into both (verified byte-identical
    for all 1404 components), so this changes no output today — it reads the
    source that can improve without needing a second change here.

    ``(None, None)`` for captures whose instances carry no own box (the
    pre-schema-2 SimpleScene fixture), which routes to the actor-level box
    exactly as before.

    A part the stream REMOVED also has no record, and must not reach here:
    the reference pose would put it back. Both callers of
    :func:`_project_actor_box` skip it first
    (``SessionTracking.part_removed_at``).
    """
    own = entry.get("bounding_box_local")
    ref = entry.get("relative_transform")
    if not own or ref is None:
        return None, None
    rec = None
    if tracking is not None and joined_frame is not None:
        rec = tracking.component_record_at(entry["instance_id"], joined_frame)
    if rec is None:
        return own, ref
    # Box and pose are independent: a stream may carry the pose without the box
    # (pre-2026-08-05 captures), so each falls back on its own.
    return (rec.get("bounding_box_local") or own), rec["relative_transform"]


# FIXME: the return annotation names three items; the function returns four
# (rows, culled_behind, culled_offscreen, culled_absent), as its callers unpack.
def _metadata_rows(imap: dict, tracking, joined_frame, cam: dict,
                   m_cam: np.ndarray, keep) -> tuple[list, int, int]:
    """Amodal rows for every instance_map actor visible in this camera.

    The instance raster is NEVER read here (spec §4): class + universe come
    from instance_map, so frames without a seg raster still get labels.
    Returns ``(rows, culled_behind, culled_offscreen, culled_absent)`` — a
    silently-emitted off-screen box is a false positive for any consumer (spec
    §6b), and so is a box for an actor that has left the scene.

    ``culled_absent`` counts actors outside their lifetime at this instant
    (schema-2 ``periods`` / ``tracked_frames``), and actors or parts the
    stream lists as removed (capture-input §6a ``removed``). Without that test
    a destroyed actor would be projected from its ``initial_transform`` and
    emit a phantom box in every later frame. Zero on captures with neither.
    """
    rows, behind, offscreen, absent = [], 0, 0, 0
    for iid in sorted(imap):
        e = imap[iid]
        name = e.get("actor_name", "")
        # A part the stream removed, or a part of an actor it removed, gets no
        # box (capture-input §6a `removed`): with no record in force it would
        # otherwise fall back to the instance_map reference pose.
        if (not actor_present_at(e.get("actor") or {}, joined_frame)
                or (tracking is not None and joined_frame is not None
                    and tracking.part_removed_at(iid, name, joined_frame))):
            absent += 1
            continue
        proj, box_3d = _project_actor_box(e, name, tracking, joined_frame, cam, m_cam)
        if proj["status"] == "behind":
            behind += 1
            continue
        if proj["status"] == "offscreen":
            offscreen += 1
            continue
        row = {"instance_id": iid, "actor_name": name,
               "component_name": e.get("component_name"),
               "class_id": e.get("class_id"), "class_name": e.get("class_name", ""),
               "bbox_2d": proj["bbox_2d"],
               "bbox_2d_unclipped": proj["bbox_2d_unclipped"],
               "truncated": proj["truncated"],
               "in_frame_fraction": _in_frame_fraction(proj["truncated"]),
               "occluded": None,
               "pixels": None, "bbox_fill": None,
               "image_fraction": _image_fraction(None, cam),
               "distance_cm": _distance_cm(box_3d, m_cam),
               "bbox_2d_source": "metadata", "box_3d_source": "metadata",
               "box_3d": box_3d, "corners_2d": proj["corners_2d"]}
        if keep(row):
            rows.append(row)
    return rows, behind, offscreen, absent


def _translate_row(row: dict, dx: int, dy: int, face: str) -> dict:
    """Move a face row onto the combined canvas.

    box_3d/truncated/in_frame_fraction/distance_cm are face-frame facts and
    translate unchanged; only pixel fields shift. (image_fraction is null on
    every row that gets here — the combined path never counts pixels.)
    """
    r = dict(row)
    if r.get("bbox_2d") is not None:
        x0, y0, x1, y1 = r["bbox_2d"]
        r["bbox_2d"] = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
    if r.get("bbox_2d_unclipped") is not None:
        x0, y0, x1, y1 = r["bbox_2d_unclipped"]
        r["bbox_2d_unclipped"] = [round(x0 + dx, 4), round(y0 + dy, 4),
                                  round(x1 + dx, 4), round(y1 + dy, 4)]
    if r.get("corners_2d") is not None:
        r["corners_2d"] = [[round(u + dx, 4), round(v + dy, 4)]
                           for u, v in r["corners_2d"]]
    r["face"] = face
    return r


# ── raster rows (the v1 path) ──────────────────────────────────────────────

def _raster_annotations(boxes: list[dict], imap: dict, keep) -> list[dict]:
    """One decoded raster's boxes, joined to ``instance_map`` and filtered.

    Mutates each box in place (it adds the three name fields) and returns the
    ones ``keep`` accepts. The result is shared by every target paired to this
    source frame.
    """
    anns = []
    for b in boxes:
        entry = imap.get(b["instance_id"], {})
        b["actor_name"] = entry.get("actor_name", UNKNOWN_ACTOR)
        b["class_name"] = entry.get("class_name", "")
        # Null, never absent, for a raster id the map does not carry: the
        # class_id came from the raster but the component name can only come
        # from instance_map (_ROW_KEYS' own rule).
        b["component_name"] = entry.get("component_name")
        if not keep(b):
            continue
        anns.append(b)
    return anns


def _raster_row(b: dict, cam: dict, imap: dict, tracking, jf,
                m_cam: Optional[np.ndarray]) -> dict:
    """One raster-path row for one target camera, in ``_ROW_KEYS`` order."""
    # WRINKLE (plan 2026-08-19 §2.1): on a raster row the two boxes
    # answer different questions. ``bbox_2d`` is MODAL — drawn round
    # the pixels actually rendered — while ``bbox_2d_unclipped`` and
    # ``truncated`` are AMODAL, from the projected 3D box. So
    # area(bbox_2d) / area(bbox_2d_unclipped) is NOT
    # in_frame_fraction here; it mixes a pixel measurement with a
    # projection and lands near-but-not-equal, which reads as a bug
    # for a week. The identity in_frame_fraction == 1 - truncated
    # holds on BOTH paths and is the only supported route.
    row = {**{k: b.get(k) for k in ("instance_id", "actor_name",
                                    "component_name",
                                    "class_id", "class_name",
                                    "bbox_2d", "pixels", "bbox_fill")},
           "bbox_2d_unclipped": None, "truncated": None,
           "in_frame_fraction": None,
           "occluded": None,
           "image_fraction": _image_fraction(b.get("pixels"), cam),
           "distance_cm": None, "bbox_2d_source": "raster",
           "box_3d_source": None, "box_3d": None, "corners_2d": None}
    if (m_cam is not None and b["instance_id"] in imap
            and not (tracking is not None and jf is not None
                     and tracking.part_removed_at(b["instance_id"],
                                                  b["actor_name"], jf))):
        # No projection exists without a camera pose or an
        # instance_map entry, or for an actor or part the stream
        # removed; those rows keep the nulls above, because a
        # fabricated value is worse than a null. A removed part's row
        # stays with its pixel fields (bbox_2d, pixels, bbox_fill,
        # image_fraction), so --draw 2d still draws its pixel box.
        proj, box_3d = _project_actor_box(
            imap[b["instance_id"]], b["actor_name"], tracking, jf,
            cam, m_cam)
        row.update(box_3d=box_3d, box_3d_source="metadata",
                   corners_2d=proj["corners_2d"],
                   bbox_2d_unclipped=proj["bbox_2d_unclipped"],
                   truncated=proj["truncated"],
                   in_frame_fraction=_in_frame_fraction(proj["truncated"]),
                   distance_cm=_distance_cm(box_3d, m_cam))
    return {k: row[k] for k in _ROW_KEYS}
