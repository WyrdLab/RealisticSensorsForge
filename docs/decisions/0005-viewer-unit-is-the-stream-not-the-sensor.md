# ADR 0005 — The results viewer's unit is the stream, not the sensor

Status: Accepted (2026-08-13) · **Moved 2026-08-18** — the viewer was extracted to
RealisticSensorsViewer and its code deleted from this repo. This ADR
stays here: it is a numbered decision in rsforge's sequence, and mind.md's
dependency-arrow invariant cites it. The decision now governs the rsviewer repo.
Context: results-viewer rebuild grilling session (owner + assistant,
2026-08-13), Round 1 Q1/Q2/Q5. Supersedes the sensor-first framing in the
original idea (`ideas.md` 2026-07-10 entry: "discover streams kind-based via
`common.sensor_discovery`" as step 2 of the tool itself). No code exists yet;
this ADR fixes the model the design is built on.
Correction 2026-11-02: mind.md and ideas.md are agent records, archived and not in the public repository.

## Problem

The old `scripts/results_viewer/` is hardcoded to one sensor. The obvious
rebuild — and the one the recorded idea implied — is sensor-first: the viewer
loads "a sensor," a registry maps each of the nine kinds to its streams and
display rules, and anything that is not a recognized sensor is invisible.

Sensor-first has a hidden cost: every viewable thing must pass through sensor
identification. Lane and fusion outputs (`analysis_output/`, annotated
frames), ad-hoc renders, and captures with a missing or malformed
`sensor_config.json` would all need special cases or would simply not load.
The multi-sensor stretch goal would also need its own "same control system"
concept to define what may share a session.

## Decision

**The loadable unit is the stream** — any folder of per-frame files. A viewer
session is N streams on a shared scrubber, synced by filename stem or
`timestamp_ns` where metadata provides it, with explicit gap handling (blank
cell by default, snap-to-nearest as a toggle).

A **sensor folder** (contains `sensor_config.json`, contract §4a) is autoload
sugar on top: pointing at one discovers its streams together (via
`common.sensor_discovery`) and attaches kind-specific display knowledge —
colormaps, unit semantics, NaN handling, headline metadata fields. Kind
knowledge decorates streams; it is never required for a stream to load.

Rejected alternative: sensor-first with a special "bare folder" fallback mode.
That inverts the dependency — the general case (a folder of frames) would sit
behind the special case (a recognized sensor) — and every future source of
viewable frames would have to negotiate with the registry.

## Consequences

- Lane/fusion outputs, and any folder of numbered frames, are first-class
  viewables with zero registry knowledge. Fusion overlay viewing needs no
  feature: point the viewer at the annotated output folder.
- The multi-sensor "stretch goal" stops being a feature: it is the core model
  with N > 1. The "same control system" concept is dropped entirely.
- Per-stream soft-fail is structural: a stream whose decoder or dependency is
  unavailable degrades alone; the session stays useful.
- Sync cannot assume shared session invariants (aligned starts, shared frame
  base — contract §1 says these do not hold even within one capture), so gap
  handling is core-model behavior, not an edge case.
- Non-frame data (DVS event files, IMU CSV) enters later as a **processor** —
  a registered step that renders non-frame input into a viewable stream. None
  are built in v1; the extension point is the model's, not bolted on.
- The owner may extract the viewer to its own repo after v1; a stream-first
  core with kind knowledge at the edge keeps that split mechanical.

## Guard

No code yet. When the skeleton lands: an architecture-level test in the spirit
of `tests/test_architecture.py` asserting the viewer core imports no kind
profile (profiles register into the core, never the reverse), and a
characterization case where a bare frame folder with no `sensor_config.json`
loads and scrubs. Breaking either is revisiting this ADR.
