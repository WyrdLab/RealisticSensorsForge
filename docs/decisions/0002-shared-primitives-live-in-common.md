# ADR 0002 — Shared pure primitives live in `common/`; §6.3 governs data, not code

Status: Accepted (2026-07-09)
Context: `docs/specs/2026-06-14-lane-doctrine.md` §6.3; the 2026-07-09 box-annotation v2 review;
prerequisite to `docs/specs/2026-07-09-bbox-annotation-v2-design.md`.
Correction 2026-11-02: the two specs named above, `2026-06-14-lane-doctrine.md` and `2026-07-09-bbox-annotation-v2-design.md`, are archived;
the doctrine's §6.3 is in ADR 0001's appendix.

## Problem

Lane Doctrine §6.3 lists what a fusion consumer may read:

> - **Published lane output** (manifest + files): OK.
> - **Capture input metadata** (pose, intrinsics, timestamps): OK.
> - **Another lane's in-memory objects / private derived state**: FORBIDDEN.

Its examples are all about *data* — "recompute world-space points from the
published points + capture pose, never read lidar's already-transformed
in-memory points." **Functions are not state.**

An earlier session read §6.3 as also forbidding reuse of a lane's *functions*.
`fusion/boxes.py` said so in its own docstring: *"never the lane's functions or
in-memory state (Lane Doctrine §6.3)."* The cost of that reading was four copies
of the same twenty lines:

| copy | file |
|---|---|
| `decode_instance` | `segmentation/core/data.py:60` |
| `decode_instance` | `fusion/boxes.py` |
| min/max extent | `segmentation/core/analysis.py:58` |
| min/max extent | `segmentation/renderers/frames.py:84` |
| min/max extent | `fusion/boxes.py` |

Meanwhile `splat/` — a lane — already imports `rsforge.fusion.geometry`, so pure
math was in fact already crossing the boundary, just sideways.

## Decision

1. **§6.3 is a data-flow rule.** It forbids consuming another lane's in-memory
   objects and private derived state. It does not forbid calling a pure,
   side-effect-free function. This ADR states that reading explicitly; the
   doctrine text is unchanged.

2. **Neither a lane nor fusion may import the other.** That arrow points
   sideways between peers: a lane refactor would break fusion, and fusion would
   inherit the lane's imports and config surface.

3. **Shared pure primitives are extracted downward into `common/`.** Lanes and
   fusion both depend on `common`; `common` depends on neither.

   ```
           common/          pure, side-effect-free
          /        \
    segmentation   fusion   both depend down; neither sideways
   ```

4. First instance: `common/instances.py` — `decode_instance`,
   `load_instance_raster`, `instance_extent`, `instance_records`. The seg lane's
   `data.py` keeps its `None`-passthrough wrapper; `fusion/boxes.py` keeps its
   path-in / `bbox_2d`-out adapter. Five call sites collapse to one implementation.

5. **`fusion/geometry.py` is misplaced** — it is a shared primitive, not a fusion
   product, which is why `splat/` reaches for it. Moving it to `common/geometry.py`
   is the natural next application of this ADR. **Not done here**, because it is a
   separate migration with its own goldens; recorded so the arrow is not mistaken
   for endorsement.

## Consequence: deduplication destroys cross-checks, and owes a replacement

`tests/test_fusion_annotate.py::test_bbox_parity_with_seg_lane` compared fusion's
box math against the seg lane's **independent** implementation. After the
extraction both call the same function, so it compares `f(x)` with `f(x)`. This
was verified, not assumed: perturbing `instance_extent` to return `cmax + 1` left
the parity test **green** while turning fusion's characterization goldens red.

This is not a flaw in the extraction — you cannot hold one implementation and two
independent implementations of it at once. But by the Mind's rule (*a guard that
cannot fail on its target is not a guard*) it obliges a replacement:

- **`tests/test_common_instances.py`** pins the shared math directly, including a
  real-data value pin on the committed frame-10 raster. Adversarially verified: the
  `cmax + 1` perturbation turns it **RED**.
- The parity test **remains**, with its docstring corrected to state what it now
  guards — *adapter* drift (fusion excludes background and emits `bbox_2d`; the seg
  lane includes background and emits `bbox`). Adversarially verified: forcing
  `include_background` turns it **RED**.

A related blind spot is recorded, not fixed: the seg lane **never persists** `bbox`
— it computes the box only to draw it and to print it (`segmentation/console.py:27`)
— so no seg golden contains a box value and the seg lane's characterization cannot
pin this math at all. That predates this ADR. The bbox-annotation product exists
partly to fix it (v1 spec §1: "boxes are data first").

## Verification

Behaviour-preserving migration, so by the Mind's discipline the goldens staying
GREEN *is* the no-regression proof:

- Full suite before: **190 passed**. After, with 8 new pins: **198 passed**.
- No golden re-baselined. No lane output changed.
- Both new guards adversarially confirmed to fail on their target (above).

## Scope this does not cover

Whether fusion may consume a *derived lane artifact* (the cube lane's
`cross/`, `strip/`, `equirectangular/` views) is a **data** question and remains
governed by §6.3. The v2 spec §11 sets that rule: a lane output becomes annotatable
only when the producing lane **publishes** the mapping from its pixels back to a
camera model. Hard-coding another lane's tiling in fusion would violate §6.3 —
importing a pure function from `common/` would not.
