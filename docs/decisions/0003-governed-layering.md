# ADR 0003 — Governed layering: fusion may import a lane's pinned `api` surface; `common/` has a two-door admission rule

Status: Accepted (2026-07-10)
Context: owner grill 2026-07-10 over
`docs/research/2026-07-10-shared-knowledge-audit.md` (§1 measured import graph,
§2 bounded prior-art digest); triggered by the cross/strip annotation question.
Amends ADR 0002 decision 2; executes ADR 0002 decision 5.
Correction 2026-11-02: the research note named above, `2026-07-10-shared-knowledge-audit.md`, is archived and is not
in the public repository.

## Problem

As fusion products (and composition layers above fusion) multiply, each new one
that needs lane-owned knowledge — the cube lane's cross/strip tile layout being
the first — has had one sanctioned mechanism: extract shared pure functions down
into `common/` (ADR 0002). The owner's concern: that default eventually moves
*everything* into `common/`, hollowing the lanes and producing the classic
junk-drawer shared package.

The audit measured the repo first: all internal imports already respect the
arrows (every lane → `common` only; fusion → `common` only; zero lane↔lane)
except the one recorded debt, `splat → fusion.geometry`. `common/` is 841
cohesive lines. The pressure is prospective — the right time to set the rule.

## Decisions

1. **Layers, and the legal arrows.** The system is layered: `common/` (bottom),
   lanes, fusion products, compositions above fusion. Dependency arrows point
   **downward only**. This *amends ADR 0002 decision 2*: fusion importing lane
   code is no longer categorically forbidden — it is legal **only** under
   decision 2 below. Lane→fusion and lane→lane imports remain forbidden.
   `common/` imports nothing above itself.

2. **The lane public surface.** A higher layer may import from a lane only via
   that lane's explicit **`api.py`** module. Everything else in a lane is
   private to it. Every symbol exposed in an `api.py`:
   - is pure (no I/O policy, no lane state);
   - carries **direct unit pins** of its own — lane goldens pin outputs, not
     signatures, so an api without pins can drift green;
   - is a deliberate contract: changing it is a consumer-visible break, made
     out loud.

3. **Artifacts outlive code — the in-band rule.** An imported api can only
   carry **invariants**. Any fact that can vary per run, per config, or per
   version (and that a consumer needs to interpret an artifact) must ride
   **in-band with the artifact** (sidecar / `_summary.json` / embedded block),
   because a later code version answers for the wrong vintage. Publishing via
   api therefore requires declaring the fact **frozen**; unfreezing it later
   means adding in-band publication at that moment.

4. **`common/` has exactly two doors.**
   - **Door 1 — capture contract & generic utility:** passes the razor *"would
     this code exist unchanged if every lane were deleted?"* (metadata/config
     readers, instance-PNG encoding, frame discovery, `parallel`). The razor is
     this project's own formulation (nearest named prior art: Cheney's
     provide-not-contain naming test; Nx's utility-type constraint; Rule of
     Three) — adopted on its merits, cited as project doctrine.
   - **Door 2 — doctrine-owned cross-lane contracts:** conventions ALL lanes
     share by decree with no single owner (the §5.3 frame-manifest schema in
     `common/manifest.py`).
   Anything failing both doors lives with its owner: lane conventions in the
   lane (api or in-band), fusion-product math in `fusion/`.

5. **Mechanical enforcement, not discipline.** The arrow rules become a test
   that can FAIL (prior art is unanimous that accretion is prevented
   mechanically): parse the import graph and assert — no lane→lane; no
   lane→fusion; `common/` imports nothing above itself; fusion imports lane
   code only from `<lane>.api`. After decision 6 executes, the test ships with
   **zero exemptions**.

6. **`fusion/geometry.py` moves to `common/`** (executes ADR 0002 decision 5).
   By door 1 it was always capture-contract math (UE row-vector application,
   the KITTI inversion from `LiDARSensor.h:48-54`, optical-frame transforms) —
   misfiled in `fusion/`, which is why `splat/` reached for it.
   `rotation_matrix_ue`/`_4x4` (UE FRotator convention, `fusion/obb.py`) are
   the same category and move with it. Behavior-preserving migration: existing
   pins move along (`tests/test_fusion_geometry.py`), all goldens stay green.
   `obb_corners` and the projection composition stay in `fusion/` — arguably
   door-1 material, but with one consumer today, extract-late applies (Rule of
   Three).

7. **First application: the cube lane's cross/strip tile layout.** Declared a
   **frozen invariant** of the lane. `scenecapturecube/api.py` exposes the
   face→tile-origin mapping (+ tile size) with direct pins; fusion imports it
   to annotate `cross/`/`strip/`. This refines the v2 spec §11 tier-2 gate:
   "the lane must publish its layout" is satisfied by a pinned, frozen api
   surface (this ADR) — in-band publication is required instead if the layout
   ever becomes variable (decision 3). Equirectangular remains gated: tier 3
   needs a published *and verified* camera model, and the direction convention
   is unverified for non-180-yaw rigs (a parked idea).

8. **Orchestration deferred.** Cross annotation is the first fusion product
   consuming a lane's *processed* output, creating a real ordering (cube lane
   before `fuse-annotate` cross). The `run-all` fusion phase stays unbuilt; the
   cross spec must document the ordering loudly. Build trigger: fusion products
   entering routine multi-product runs (pairs with the parked session
   report-card instrument, a parked idea).

## What the prior art says (digest: audit doc §2)

Convergent across DDD context mapping, Martin's package principles, data
mesh/data contracts, monorepo governance, and pipeline practice: prefer data
contracts at autonomy boundaries; shared code must be small/stable/invariant;
accretion is prevented mechanically; arrows point one way. Decision 2 adopts
the monorepo-governance shape (explicit public surface + enforcement) rather
than the strict data-only shape, per the owner's call — priced by decisions
2's pins, 3's in-band rule, and 5's test.

## Consequences

- ADR 0002's downward-extraction remains the rule for door-1/door-2 material;
  this ADR *narrows* what qualifies, so `common/` cannot become the default
  destination for lane knowledge.
- A lane api is a commitment: its pins are consumer-protection, and Hyrum's-law
  exposure grows with each symbol — keep surfaces minimal.
- Fusion becomes runtime-coupled to the Python existence of lanes whose api it
  imports (accepted; out-of-repo consumers, if they ever appear, get in-band
  data per decision 3).
- The seg lane's `instance_map.json` stays the model for run-level facts:
  published data, parsed by the consumer — nothing about this ADR requires
  converting data contracts into apis.

## Application order

1. Arrow-rules test (decision 5) — lands with this ADR, one exemption:
   `splat → fusion.geometry`.
2. Geometry migration (decision 6) — next commit; exemption removed; suite
   green is the no-regression proof.
3. `scenecapturecube/api.py` + cross/strip annotation (decision 7) — its own
   spec/plan, after 1–2.
