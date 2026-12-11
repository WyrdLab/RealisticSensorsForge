# rsforge — restructure effort

**Mission.** Restructure this package so every sensor is a consistent **lane**
(same template, named variation points where sensors genuinely differ), paving
the path to data fusion across lanes, actors, and recording configurations.

**Read first:** Lane Doctrine — the appendix of
`docs/decisions/0001-lane-doctrine-acceptance.md` (Phase 2).

**Standing rules**

1. The Realistic Sensors C++ capture output is a **fixed input contract**
   (spec: `docs/contracts/capture-input.md`). Improvement ideas for the C++
   side are recorded as ideas, never taken into scope.
2. **Never analyze or test against capture data the owner has not explicitly
   provided.** When a phase needs captures, ask; Scott regenerates and points
   to them. Data found on disk is presumed stale.
3. **No lane migrates** until characterization tests pin its current behavior.
4. New or changed code conforms to the Lane Doctrine; any deviation gets an
   ADR in `docs/decisions/`.

**Packed recordings.** `rsforge pack`, `unpack`, `extract` and `pack-analysis` write and read a recording as one
MCAP file (`sensor_tools/pack.py`, `sensor_tools/pack_delete.py`). Their contract is
`docs/contracts/packed-recording.md`, where every promise names the test that holds it: a change to the commands
changes that page and its tests in the same commit. The reasons for the layout: ADR 0009. `pack --delete-source`
deletes the folder it packs: run it only on a copy in a scratch folder, in tests and by hand.

**Conventions.** `uv run rsforge ...` for CLIs, `uv run pytest` for
tests (see root `CLAUDE.md` for the full command table) — but from WSL, never
bare `uv run` in this repo: it rebuilds the Windows venv and DrvFs breaks it partway. Work is committed
to **`main`** (the default branch; `origin/HEAD` tracks it). The
results-viewer effort was **EXTRACTED 2026-08-17** into its own repo,
`RealisticSensorsViewer` (package `rsviewer`, CLI `rsview`) — viewer work
happens there, not here; it consumes rsforge as a dependency through ONE
adapter module — that is `common/sensor_discovery.py`, whose
`SensorInstance` / `discover_sensors` signature is a PUBLISHED surface with an
out-of-repo caller: changing it breaks rsviewer, and no test here will say so.
That import was the whole relationship until 2026-08-24; since ADR 0008 there
is a second, scoped seam — `src/rsviewer_provider.py`, rsforge's own viewer
declaration, OUTSIDE the package by the viewer's placement rule and guarded by
`tests/test_rsviewer_provider.py`. rsforge otherwise knows nothing about
rsviewer and does not track its state; inbound requests from it arrive as
dated files in ITS `docs/` — check there on resume. **On 2026-08-18 the viewer left
`main` too**: `main` had carried viewer v1 since 2026-08-13 — 27
modules, 13 test files, a `view` dispatcher entry, a `viewer` extra — which
this page previously and wrongly denied. The `render_viewer` branch was merged
to `main` first and then **deleted**; it is not the archive any more, `main`
is. The SHAs the records cite (`1df1fcb` last viewer code, `227a310` the
extraction note) are in the archived history, not in this repository, which
starts with a fresh first commit.

**Docstring gate, beside the suite (2.1i).** `scripts/docs_gate.sh` runs
ruff and pydoclint (config in `pyproject.toml`) on all of `src/` — the
package and `src/rsviewer_provider.py`, the viewer seam beside it (ADR
0008) — and exits 0 only when both report nothing. It was brought up one
subpackage at a time; dvs, the last, joined in batch 5, and the owner
brought the seam in on 2026-10-30. A change to the seam's hints or
docstrings is still a change to a published surface: run rsviewer's suite
against this checkout too. Run it with the prefix
`UV_PROJECT_ENVIRONMENT=<scratch venv> uv run --offline --locked --extra all
--with ruff==0.17.0 --with pydoclint==0.11.1`. The tools ride `--with`,
pinned: the offline cache cannot lock ruff, and an unpinned `--with` takes
the newest release. In `src/` every public name carries a
NumPy docstring; parameter types are copied textually from the signature's
hints, so a public function needs them, and Returns name their type in prose
(no return annotations are added for pydoclint).

## Bug Fixes & Code Structure

Fix the underlying issue, not the symptom. Before writing a patch, ask what the
bug reveals: a bad abstraction, a leaky boundary, duplicated logic, a missing
invariant, an unclear ownership of state. If the bug is a symptom of a
structural problem, fix the structure as part of the work rather than patching
around it.

**Prefer the fix that makes the next change easier.** A slightly larger change
that removes a class of bugs beats a one-line patch that leaves the trap in
place for the next person.

**Keep scope honest.** Structural improvement isn't a license for an unbounded
rewrite. Tie refactors to the code you're already touching, and separate them
into their own commits so the fix stays reviewable. If you spot a bigger problem
outside that boundary, call it out explicitly instead of silently expanding the
change.

### Per-bug checklist
1. What is the root cause, and where does it actually live?
2. Are there sibling call sites with the same latent bug?
3. Does the fix leave the code better structured than before, or just patched?
4. What can now be deleted?
5. Is there a test that would have caught this?
