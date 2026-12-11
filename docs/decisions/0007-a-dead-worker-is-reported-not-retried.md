# ADR 0007 — A worker that dies at OS level is salvaged and reported, never silently retried

Status: Accepted (2026-08-24)
Context: the 2026-08-13 segmentation-lane incident, reviewed 2026-08-24 (RSF-01
of that review). Extends the drop-reporting policy of
`rsforge.common.frame_drops` from the item level, where it already held, to the
pool level, where it did not.

## Problem

`run_parallel` submitted every item and read results with `future.result()`
inside an `as_completed` loop, with no guard. A `BrokenProcessPool` — what the
stdlib raises when a worker is *killed* rather than raising: an OOM kill, an
external signal, a segfault in a C extension — propagated straight out of the
lane.

Two things were lost, and the second is the worse one:

1. **Every result already computed**, discarded with the traceback.
2. **The identity of what was lost.** No caller could say which items finished
   and which never ran. `grep BrokenProcessPool src/` returned nothing: it was
   handled in exactly zero places.

The contrast is what makes this a hole rather than an oversight. A per-ITEM
failure is handled well one layer down — the worker catches `Exception`, the
caller records the item in a `DropLedger`, and the lane exits non-zero naming
what it lost. A worker dying at OS level bypasses all of it, because there is no
exception to catch *inside* the worker. The policy was already correct; it just
could not see this failure.

What it cost, once: on 2026-08-13 one worker died 30.8 s into the segmentation
lane for one series. The lane wrote nothing and named no frame. The `run-all`
containing it carried on, its other lanes succeeded, and three hours later
`grid-video` read the two empty directories and rendered them as black cells for
all 69,141 frames — exiting 0. The starved-cell guard that now catches the last
link (`find_starved_cells`, commit 0240d80) landed hours after that video was
written.

## Decision

**Catch it at the only place that can see both the completed results and the
gaps, hand both to the caller, and do not retry.**

`run_parallel` raises `WorkerPoolDied`, carrying the partial results
(positionally aligned with `work_items`, `None` where nothing returned), the
missing indices, and a completed count.

**It deliberately does not change what any existing call site DOES.** There are
20 of them. An uncaught `WorkerPoolDied` still aborts the lane, exactly as
`BrokenProcessPool` did. What changes is that the abort names the loss, and that
a caller which knows how to degrade can now choose to.

`segmentation.parallel.collect_sequence_parallel` is the first to choose it,
because it is the lane that failed: it keeps every frame that finished and turns
the rest into the same `{"frame", "error"}` shape a frame failing *inside* its
worker already produces, so `merge_frame_results` routes them to `frame_errors`
and the lane reports and exits non-zero through the path that already exists.
No new reporting mechanism was invented — that was the point.

### Why no automatic retry

A retry policy was considered and rejected (owner call, 2026-08-24). **The root
cause of the 2026-08-13 death is unknown and may stay that way.** The lane
completed the identical call on the identical data during the review, so it is
not a poison frame and not a malformed capture; memory during collection was
modest (1.71–2.38 GB across the pool); no kernel log from that day survives to
confirm an OOM kill or an external signal.

Against an undiagnosed host-level fault, a retry is as likely to burn another
hour hitting the same wall as to recover — and it would do so *quietly*, which
is the property this whole ADR exists to remove. A run that says "I lost frames
4,102–4,187" is more useful than one that silently took twice as long and may
still be wrong.

This is a decision, not a permanent verdict. If a cause is ever established and
is genuinely transient, resubmitting the outstanding items once on a fresh pool
before falling back to this policy is the natural extension, and
`WorkerPoolDied` already carries exactly the list such a retry would need.

## Consequences

- A lane can now end knowing which items it never saw. That was the ask.
- Salvage is **opt-in per caller.** Nineteen call sites still abort; they simply
  abort informatively now. Adding salvage to a lane is a deliberate act, because
  what a partial result *means* differs per lane and must not be assumed.
- `filled` tracks arrival rather than testing `results[i] is None`, because
  `None` is a legitimate return value for several workers here. Absence of a
  result and a result of `None` are different facts and conflating them would
  reintroduce the unattributable failure this replaces.
- The submission-order guarantee (`results[i]` belongs to `work_items[i]`) now
  has to hold on the failure path too. It is pinned there, not just on the happy
  path — a salvaged result that cannot be attributed to its input is not salvage.

## Pins

`tests/test_common_parallel.py` — five tests, all asserting *through*
`run_parallel` rather than around it, per this repo's rule that a pin on a helper
stays green when the call site stops calling it:

- the named error is raised, not a bare pool break;
- the salvage stays positionally aligned;
- every index is either a result or named missing (the ledger must be total);
- the message names the counts without dumping every index;
- **a healthy run is unaffected** — the control, which must pass both before and
  after, so the guard cannot be credited for work it did not do.

Red was shown behaviourally before the green: with the class present and only
the guard reverted, four of the five fail with `BrokenProcessPool` and the
control stays green.

## Related

- ADR 0002 — shared primitives live in `common/`. `run_parallel` is one, which
  is why the blast radius mattered enough to constrain the change to "same
  behaviour, better message" for every caller that did not opt in.
- `rsforge.common.frame_drops` — the item-level policy this extends.
- Commit 0240d80 — `grid-video --check` refuses a starved cell. The last link in
  the 2026-08-13 chain, and already closed; this ADR closes the first.
