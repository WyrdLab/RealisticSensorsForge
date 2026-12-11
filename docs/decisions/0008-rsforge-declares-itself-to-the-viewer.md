# ADR 0008 — rsforge declares itself to the results viewer, from a file outside its own package

Status: Accepted (2026-08-24)
Context: the viewer's handoff to this repo
(`RealisticSensorsViewer/docs/2026-08-21-rsforge-handoff.md`, updated
2026-08-24) and its provider contract
(`RealisticSensorsViewer/docs/contracts/provider-declaration.md`, 2026-08-24
revision, the viewer's providers amendment). Sits against mind.md's dependency-arrow invariant and
ADR 0003/0005/0006. Reply: `docs/2026-08-24-reply-to-rsviewer-handoff.md`.
Correction 2026-11-02: `2026-08-21-rsforge-handoff.md`, `2026-08-24-reply-to-rsviewer-handoff.md` and mind.md are archived;
the first two are the handoff and the reply named above, the third an agent record, and none is in the public
repository; the provider contract is kept.

## Problem

Since the 2026-08-18 extraction rsforge's entire relationship
with the viewer has been one published surface, `common/sensor_discovery.py`.
The viewer, needing rsforge to work with no cross-repo coordination, ships a
bundled "rsforge shim" — about 166 of its `adapter.py`'s 625 lines — that
declares rsforge through the viewer's own public provider interface. Its
providers amendment records that the shim "deletes itself the day rsforge ships
its own declaration".

Two things changed the calculus between 2026-08-18 and 2026-08-24:

1. **A second producer arrived** (dvs-nav, real Prophesee hardware) and the
   viewer stopped naming any provider. A repo now brings itself by shipping
   `src/rsviewer_provider.py`. The declaration is the ONLY mechanism by which a
   producer's *derived* outputs become viewable: a discovery group's streams
   may name any path on disk, each with a role, a label and a filename rule.
   The shim declares captures only (`streams=None`, "scan my
   subdirectories"). Nobody but rsforge can declare rsforge's lane outputs
   under `analysis_output/`, and the viewer will not guess — recognition is by
   claim, never by content.
2. **The arrows-down invariant** says rsforge knows nothing about the viewer
   beyond the published surface. A file named for the viewer's convention is
   rsforge knowing something.

## Decision

**rsforge ships `src/rsviewer_provider.py` declaring `RSVIEWER_PROVIDER`.** At
first it reproduces the viewer's shim exactly — a behaviour-preserving move,
so the viewer can delete its copy with nothing changing for a user. It is the
platform on which lane outputs get declared later, once the viewer and rsforge
agree the role vocabulary for them (open in the reply, §Q1).

**The exception to arrows-down is scoped to this one file.** It is the only
place in the repo that knows the viewer exists beyond `sensor_discovery`. Its
imports point down (it imports rsforge); nothing in rsforge imports it.

**Placement is dictated by the viewer, not chosen here.** The viewer adds the
directory *containing* the file to `sys.path` and imports it by location, so in
a src-layout repo the file must sit in `src/` beside the package — at the root,
`import rsforge` would fail. Consequences, all deliberate:

- It is **not in the wheel** (`[tool.hatch.build.targets.wheel] packages =
  ["src/rsforge"]`). Resolution is by sibling checkout or `--provider-path`,
  which is how the owner runs both repos. An entry-point registration
  (`rsviewer.providers`) would need an in-package module; deferred until a
  pip-installed rsforge next to a viewer is a real case, not a hypothetical one.
- It is **not scanned by `tests/test_architecture.py`**, which walks
  `src/rsforge`. This ADR is the record that it lives outside on purpose.
- Both rsforge imports inside it are **lazy** (inside the two callables):
  the viewer imports this file at every startup, `rsforge.dvs.io` measured
  0.26 s to import on the viewer side, and an optional-dependency failure in
  the DVS stack must degrade decoding only, never the whole declaration.

**Guard:** `tests/test_rsviewer_provider.py` imports the file by location as
the viewer does and pins placement, the exact top-level keys, the extension
list, the discovery mapping 1:1 against `discover_sensors`, the
`analysis_output` exclusion (with a fixture that proves the excluded sensor is
otherwise discoverable), progress forwarding, decode's batch attributes, and
that the module top imports nothing from rsforge. It is a COPY of the viewer's
`providers.validate()` rules — rsforge must not import rsviewer to check them —
so it can drift; its failure messages say where to re-read.

## Consequences and hazards

- **This is a paired change, not a rsforge-only one.** The viewer's
  `_resolve()` registers its shim unconditionally whenever rsforge imports, its
  `Registry.add` appends without deduplicating by name, and its `discover()`
  asks every provider and concatenates. With both present, every sensor is
  listed twice in the viewer's sensors panel and discovery walks the capture
  twice (streams themselves are deduplicated by resolved path, so the rows do
  not double). Until the viewer deletes its shim, running `rsview` from a
  sibling checkout shows the duplicates. Named in the reply so the viewer
  session lands its half.
- **Version/commit reporting stays with the viewer.** Its validator silently
  drops unknown top-level keys, so a `"version"` entry here would be a false
  affordance; the tripwire pins the key set so nobody adds one expecting it to
  show.
- **`EventBatch.t` is int64 nanoseconds; the contract's batch says seconds.**
  Unchanged on purpose: the viewer's frame-per-file path reads only `x, y, p,
  width, height` (its `server/app.py`, read 2026-08-24), so the shim never
  converted and neither does this. The day rsforge declares a `continuous`
  class, the conversion belongs at this boundary. Reported in the reply.
- **What would make this wrong:** the viewer changing its convention (file
  name, dict shape, callable names). That surfaces in the viewer's Settings as
  "not loaded", not in this repo's suite — the tripwire pins OUR shape against
  the 2026-08-24 contract text, so a viewer-side change means re-reading it,
  not trusting the green here.

## Addendum 2026-08-24 (later the same day) — the pair closed, and the one piece that could not move, moved

- **The viewer deleted its shim** in rsviewer `b57f017`.
  The hazard above was verified by execution on their side before the
  deletion: with both declarations present, two of the viewer's own tests
  failed on `4 == 2` — every group doubled, exactly as predicted. The viewer
  then also made a repo reached through two roots (a configured path that is
  also a sibling) register once, and a second repo claiming an already-taken
  name report rather than double.
- **Version reporting is now generalised on the viewer side**: every
  path-resolved provider shows its git short commit in Settings, and a
  declaration MAY carry an optional top-level `"version": str`. This ADR said
  that piece could not move; it did. rsforge carries `version` read from
  `rsforge/__init__.py` by regex — the laziness rule still forbids importing
  the package at declaration time.
- **`t` in nanoseconds is now in the viewer's contract** as a stated property
  of the `frame_per_file` path ("reads `x, y, p, width, height` only; if that
  ever changes, the provider hears first").
- **Step 2 is unblocked**: the viewer chose default semantics for lane-output
  roles (no table lines; `raw_colorized` reused for `frames/colorized/` and
  `colorized_legend/`), so discovery now also returns lane-output groups — the
  commit that lands it is named in `docs/2026-08-24b-reply-to-rsviewer-lane-groups.md`.
- Correction 2026-11-02: `2026-08-24b-reply-to-rsviewer-lane-groups.md` is archived and is not in the public
  repository.
