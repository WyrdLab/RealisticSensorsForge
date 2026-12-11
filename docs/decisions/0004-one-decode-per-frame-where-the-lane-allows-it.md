# ADR 0004 — One decode per frame, where the lane allows it; two where a global reduction sits between the passes

Status: Accepted (2026-08-13)
Context: owner question "what is the temporal-difference analysis even for?"
(2026-08-13) opened a day of parallelization work; this ADR
is the tail of it. Reverses part of the "two-pass is intentional" note recorded
against four lanes in `docs/sensors/characterization-status.md`.
Correction 2026-11-02: the characterization-status page named above (`characterization-status.md`) is archived and is
not in the public repository.

## Problem

Four image lanes read every frame from disk **twice**:

| lane | passes | between them |
|---|---|---|
| scenecapture | stats, then temporal diff | nothing |
| scenecapturecube | stats, then equirect/cross/strip | `eq_width = all_stats[0].face_size * 4` |
| depth | stats, then colorize/edge/coverage | `min_d`/`max_d` reduced over EVERY frame |
| thermal | stats, then colorize, then legend | `min_t`/`max_t` reduced over EVERY frame |

Each lane's row in that characterization-status page calls its two-pass shape an
*intentional deviation*, with no recorded reason. The reason was assumed to be
habit. It is not, and the four lanes do not share one.

## Decision

**Fold the passes where nothing between them needs all frames; keep two passes
where something does.**

- **scenecapture — folded.** Its second pass had a backward dependency (a diff
  needs its predecessor) but no forward one, so the block worker that already
  existed simply computes `FrameStats` from the array it had already decoded.
  `N + (K-1)` decodes for K blocks, down from `2N + (K-1)`.
- **scenecapturecube — folded, with a probe.** `eq_width` defaults to four times
  the face size, known only after a frame is read. That is a dependency on the
  FIRST loadable frame, not on all of them, so one probe read replaces a whole
  pass. An explicit `--equirect-width` skips even that. `N + 1` decodes, or `N`.
- **depth and thermal — NOT folded.** Their second pass colorizes against a
  min/max reduced over every frame's stats. Frame 1 cannot be rendered until
  frame N has been read. This is a real data dependency, and the two-pass shape
  stays.

Both lanes also declare a config escape hatch (`depth_config.min_depth/max_depth`,
thermal's `temp_range`) that overrides the observed range and would make the fold
legal. **Not taken**: it makes the lane's pass structure depend on whether a
capture happens to declare a field, which is a worse property than one extra read.

## Consequences

- `scenecapture.stats_worker` and `scenecapturecube.render_worker` are deleted —
  no callers left. Precedent: scenecapture#3 deleted dead workers the same way.
- Cube's `STAGE_RENDER` becomes unreachable. It only ever came from a frame that
  loaded in pass 1 and failed in pass 2 — a transient fault *between two reads*,
  which no longer both happen. Failures are still surfaced, named, and still exit
  non-zero (scenecapturecube#7 intact).
- Both folds are **behaviour-preserving**: byte-identical output across 16 runs
  (4 captures × 4 worker counts, 116 files), verified before and after.

**What it actually buys, measured** (80-frame synthetic captures, before/after):

| lane | workers | before | after | saving |
|---|---|---|---|---|
| scenecapture | 1 | 8.54s | 7.31s | 14.4% |
| scenecapture | 4 | 2.63s | 2.50s | 4.9% |
| cube | 1 | 49.55s | 45.26s | 8.7% |
| cube | 4 | 14.66s | 13.59s | 7.3% |

Modest, and **less than the lanes that were excluded**: a prototype fold of
depth measured 23.3% at 4 workers, because depth's EXR decode is a larger share
of its work than PNG decode is of scenecapture's (encode-dominated) or of cube's
(equirect-remap-dominated). The saving is real but it is not the headline; the
better outcome is that each lane now reads each frame once and the reason any
lane does otherwise is written down.

## Guard

`tests/test_single_decode_per_frame.py` counts decodes per lane. This is not
covered by output comparison and that is the point: deleting the `break` from
cube's width probe re-reads the entire capture while changing **no output byte**
— measured, it passed all twelve correctness tests. Only a read count sees it.
The file also pins depth at `2N`, so that lane's exclusion fails loudly if the
global reduction is ever removed without revisiting this ADR.

Counting requires `workers=1`, where `run_parallel` runs in-process; at higher
worker counts the reads happen in child processes and are invisible to a patched
loader. The read-ahead cost is therefore pinned by calling `diff_block_worker`
directly instead of through the pipeline.
