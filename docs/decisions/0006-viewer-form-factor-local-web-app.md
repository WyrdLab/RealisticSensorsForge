# ADR 0006 — Viewer form factor: local web app, logic in the server, thin UI

Status: Accepted (2026-08-13) · **Moved 2026-08-18** — the viewer was extracted to
RealisticSensorsViewer and its code deleted from this repo. This ADR
stays here: it is a numbered decision in rsforge's sequence, and mind.md's
dependency-arrow invariant cites it. The decision now governs the rsviewer repo.
Context: results-viewer rebuild grilling session (owner + assistant,
2026-08-13), Round 2 Q13. The owner explicitly declined to inherit the old
matplotlib design by default and asked for a reasoned form-factor choice.
Correction 2026-11-02: mind.md is an agent record, archived and not in the public repository.

## Problem

The rebuilt viewer needs a delivery form. Three candidates: a Python desktop
GUI (PySide6 + pyqtgraph), a local web app (small Python server + browser UI),
or a modernized rebuild of the existing matplotlib player. The tool must run
on whatever machine holds the data (WSL or Windows here; captures also live on
NFS — one real capture is 27,900 frames on an NFS mount), must soft-fail per
stream when a dependency is missing, and must open huge captures progressively
rather than prescan-then-show.

## Decision

**Local web app.** A small Python server owns everything that thinks:
discovery, decode, caching, stats/normalization, the float-query API for pixel
interrogation, and exports. The browser frontend is deliberately thin and
no-build (vanilla JS, no node toolchain) and holds only view state.

Why it beat desktop Qt, against this environment specifically:

- **The WSL/Windows seam vanishes.** The server runs on either side; the
  browser runs where the human is. Qt needs WSLg or a second, Windows-side
  Python environment — and this repo has a recorded venv-destruction hazard
  that makes dual-side environments genuinely costly.
- **Remote/NFS is free.** Run the server near the data, browse from anywhere.
  The Qt equivalent is X-forwarding.
- **Soft-fail is per-panel.** Qt is one all-or-nothing dependency for the
  whole UI; a browser panel that cannot render degrades alone.
- **Progressive loading fits.** Server decodes and caches; the UI shows what
  is ready — the model Q4 requires for 27k frames.

What Qt would have won, conceded knowingly: in-process numpy means instant
pixel probes and trivial float display. In the web app, scrub latency must be
engineered (server-side proxy frames + prefetch) and pixel interrogation is an
API call (~ms on localhost). These are engineering costs, not blockers.

The matplotlib rebuild was rejected outright: the existing 848-line player is
already at that medium's ceiling (widget soup, prescan-bound startup, no path
to heterogeneous panels).

## Consequences

- The owner treats this as provable-and-portable: if the web form ever fails
  us, the learnings — and the server core — transfer. Hence the load-bearing
  clause: **no logic in the frontend.** All decode, stats, sync resolution,
  and kind knowledge live server-side; swapping the UI must strand nothing.
- Frontend stays no-build. Introducing a bundler/toolchain is revisiting this
  ADR, not a routine dependency bump.
- Viewer dependencies (server framework, image codecs) live in an optional
  extra so the lanes stay light; absence of an extra degrades the affected
  stream, never the tool (Round 1 Q3).
- The viewer stays interactive-off-the-default-path: `rsforge view` is its own
  entry point, never reachable from a lane CLI or run-all (standing rule).
- The later look-and-feel pass can work directly in the delivery medium.

## Guard

No code yet. When the skeleton lands: the architecture test asserts the
frontend directory contains no Python and the server package imports nothing
from it; a smoke test drives the server API headless (load a folder, fetch a
frame, query a pixel) proving the UI is optional. Breaking either is
revisiting this ADR.
