"""rsforge's provider declaration for RealisticSensorsViewer (`rsviewer`).

The viewer discovers a repo's capabilities by adding the directory CONTAINING
this file to ``sys.path``, importing it by location
(``importlib.util.spec_from_file_location``), and reading the module-level
``RSVIEWER_PROVIDER`` dict. It looks in ``<root>/src`` first, then ``<root>``.

**Placement is load-bearing.** This module lives in ``src/`` beside the
``rsforge`` package, not at the repo root: the viewer puts this file's own
directory on ``sys.path`` (appended, never inserted), and only from ``src/``
does ``import rsforge`` then resolve in a src-layout repo — unless an rsforge
already installed in the viewer's environment shadows it, in which case the
package comes from there and this file from the checkout; the shim had the
same precedence. Being outside the package is deliberate and has
two consequences worth knowing — it is NOT shipped in the wheel, and it is NOT
scanned by ``tests/test_architecture.py`` (which walks ``src/rsforge`` only).
Its guard is ``tests/test_rsviewer_provider.py``.

This file reproduces, behaviour-for-behaviour, the "rsforge shim" that the
viewer has been carrying in its own ``rsviewer/adapter.py`` (its providers amendment: the
shim deletes itself once this declaration exists). See
``docs/decisions/0008-rsforge-declares-itself-to-the-viewer.md``.

**Lane-output groups are step 2 of that ADR.** The shim declared captures only
(``streams=None``, "scan my subdirectories"); ADR 0008 named lane outputs as
"the platform on which lane outputs get declared later, once the viewer and
rsforge agree the role vocabulary". That agreement landed 2026-08-24, so
``discover()`` now returns the capture's sensors FIRST (unchanged, still a 1:1
re-shaping of ``discover_sensors``) and then one group per lane output found
under ``<path>/analysis_output``, each with EXPLICIT streams. Nobody but
rsforge can declare these — the viewer recognises by claim, never by content.

Five rules the lane scan obeys, each for a reason:

- **The directory-name → kind mapping is derived from the SENSORS table at
  call time**, never copied here: a lane's output directory is not always its
  kind (the ``flow`` lane writes ``optical_flow/``), and a copy would drift
  silently the day a lane is renamed. ``run_all_analysis`` imports only stdlib
  plus ``rsforge.common.parallel`` / ``rsforge.common.sensor_discovery``, so it
  is cheap enough to import lazily inside the call.
- **``fusion/`` is skipped.** Fusion outputs live at
  ``analysis_output/fusion/<tool>/<Actor>/<Sensor>/<stream>/`` (lane-output
  contract §1/§3) — a different shape from a lane's, needing a different
  walk. Deliberately not declared yet; an unrecognised name at that level is
  treated as an ACTOR directory, and treating ``fusion`` as one would emit
  garbage groups.
- **``frames/`` is a stream OR a parent of streams, never both.** The camera
  lanes write ``frames/<stream>/``, but ``lidar-analysis`` without
  ``--per-sweep`` writes ``frames/000123.png`` DIRECTLY (``lidar/analyze.py``:
  the items subdir is ``frames`` or ``sweeps`` depending on the unit). It is
  therefore tested as a stream first, and only listed for subdirectories when
  it is not one — which is also what keeps a 69k-file ``frames/`` from being
  enumerated for directories that are not there.
- **No directory is ever listed in full.** Two caps, both deliberate:
  ``_STREAM_SCAN_CAP`` (64) entries to decide whether a directory IS a frame
  stream, and ``_DIR_SCAN_CAP`` (256) entries when listing a directory for its
  subdirectories. Beyond a cap, nothing is examined — bounded beats complete
  here. A real lane root holds fewer than 30 entries, while ``dvs --flat``
  writes ~900k files into one and must not be walked; this runs at viewer
  startup over a DrvFs mount where every per-item syscall is a flat tax.
- **A lane directory with no frame streams yields no group** — ``imu`` writes
  plots and ``_summary.*`` only, and an empty group would be a row the viewer
  cannot open.

**Failure is contained to the lane half.** The viewer drops ALL of a provider's
groups when discovery raises, so an exception while scanning ``analysis_output``
would delete the nine sensor records too. ``discover()`` therefore warns and
returns the sensors — a named target is a contract, discovery skips and
REPORTS.

**Pairing hazard.** The viewer registers its bundled shim unconditionally and
does not deduplicate providers. Until the viewer's side of that amendment lands and
the shim is deleted, running a viewer that still has the shim against an
rsforge that has this file means BOTH declarations register and every sensor
appears TWICE in the viewer's sensors panel. That is the expected symptom of a
half-landed pair, not a discovery bug here.
"""
from __future__ import annotations

import itertools
import os
import re
import warnings
from pathlib import Path
from typing import Callable

# No rsforge imports at module level, on purpose. The viewer imports this file
# at startup for EVERY session, so the cost and the failure modes of anything
# imported here are paid by the whole viewer. `rsforge.dvs.io` alone measures
# ~0.26 s to import, and an optional-dependency failure inside it would kill
# the entire declaration (discovery included) rather than just decoding. Every
# rsforge import is therefore lazy, inside the callable that needs it.

# Image extensions a lane renders frames as (lane-output contract §2, G5:
# "rendered, not raw"). Compared against a LOWERCASED suffix.
_FRAME_SUFFIXES = {".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff"}

# Entries examined before giving up on recognising a directory as a frame
# stream. A frame stream's frames are the bulk of its contents, so a real one
# answers within a handful; the cap only bounds the pathological case.
_STREAM_SCAN_CAP = 64

# Entries examined when listing a directory for its SUBDIRECTORIES. Higher than
# the stream cap because a lane root legitimately mixes files and directories,
# but still a cap: `dvs --flat` writes ~900k files into a lane root and this
# must not turn into a walk of it. Past the cap, subdirectories are not seen —
# the declaration is bounded, not complete.
_DIR_SCAN_CAP = 256

# The one place the viewer's role vocabulary is reused across lanes: both of
# these directories hold the lane's headline colorized render, so both take the
# viewer's `raw_colorized` semantics (agreed with the viewer 2026-08-24). Every
# other stream keeps its directory name as its role and gets the viewer's
# default semantics — a role it does not know is displayed, not dropped.
_STREAM_ROLES = {"colorized": "raw_colorized", "colorized_legend": "raw_colorized"}


def _subdirs(d: Path) -> list[Path]:
    """Immediate subdirectories of ``d``, ``_``-prefixed ones skipped.

    The ONE place a leading-underscore DIRECTORY is skipped, for every level of
    the lane scan: ``analysis_output/_old/``, an actor's ``_*/``, and a lane's
    ``_scratch/`` are all excluded here. Kept as one rule rather than three
    copies — copies only drift, and a single definition means one sabotage
    reddens every level that depends on it (dedupe the RULE).

    At most ``_DIR_SCAN_CAP`` entries are examined; a subdirectory that sorts
    past the cap in scandir order is not seen. An unreadable directory is [].
    """
    try:
        with os.scandir(d) as it:
            return [Path(e.path) for e in itertools.islice(it, _DIR_SCAN_CAP)
                    if not e.name.startswith("_") and e.is_dir()]
    except OSError:
        return []


def _is_frame_stream(d: Path) -> bool:
    """Tell whether ``d`` directly holds at least one frame file.

    A frame file is a REGULAR file whose lowercased suffix is an image
    extension and whose stem is purely numeric per the one shared parser
    (lane-output contract G1, Lane Doctrine §8.0). G2's leading-underscore rule
    needs no separate test here: ``_frame_manifest`` is not a numeric stem, so
    the stem rule already rejects every ``_*`` name.

    Subdirectories do not count, which is what excludes ``segmentation/
    instances/`` (it holds only per-instance-id subdirectories). Returns at the
    FIRST hit and examines at most ``_STREAM_SCAN_CAP`` entries — never list a
    whole frame directory.
    """
    from rsforge.common.discovery import frame_number_from_stem

    try:
        with os.scandir(d) as it:
            for entry in itertools.islice(it, _STREAM_SCAN_CAP):
                stem, _, ext = entry.name.rpartition(".")
                if not stem or f".{ext.lower()}" not in _FRAME_SUFFIXES:
                    continue
                if frame_number_from_stem(stem) is not None and entry.is_file():
                    return True
    except OSError:
        return False
    return False


def _lane_dirs(ao: Path, dir_to_kind) -> list[tuple[Path, str | None]]:
    """Locate lane output directories under ``analysis_output``.

    Two layouts, both written by ``run_all_analysis``: ``<ao>/<lane>/`` for a
    single-actor capture and ``<ao>/<Actor>/<lane>/`` for a multi-actor one
    (lane-output contract §1). A name that is not a known lane directory is
    therefore assumed to be an actor and scanned one level deeper — except
    ``fusion``, whose tree has a different shape (see the module docstring).
    Anything else (``run_manifest.json``, ``grid_video.mp4``, ``_*``) is
    ignored. Sorted by path so the declaration is deterministic.

    **Known limit, recorded rather than resolved:** the two layouts are told
    apart by NAME, so an actor directory named exactly like a lane output dir
    (``depth``, ``dvs``, ``optical_flow``, …) is read as a root-level lane and
    the lanes beneath it are never found. UE actor directories are the actor's
    label — ``BP_*`` in every capture seen — so the collision is unlikely; it
    would need the capture-input side to change before it were worth a
    disambiguating probe (does it contain lane dirs? does it contain frames?).
    """
    found: list[tuple[Path, str | None]] = []
    for entry in _subdirs(ao):
        if entry.name in dir_to_kind:
            found.append((entry, None))
        elif entry.name == "fusion":
            continue
        else:
            found += [(sub, entry.name) for sub in _subdirs(entry)
                      if sub.name in dir_to_kind]
    found.sort(key=lambda pair: pair[0])
    return found


def _lane_streams(lane_dir: Path) -> list[dict]:
    """Return the frame streams of one lane directory, in the viewer's stream shape.

    ``frames/`` is resolved FIRST and exactly once — it is either a stream in
    its own right (lidar without ``--per-sweep`` writes ``frames/000123.png``
    directly) or a parent of streams (every camera lane), never both, so it is
    tested with ``_is_frame_stream`` and only listed for subdirectories when
    that comes back False. It is then excluded from the lane-root listing
    because it has already been decided, not because ``frames`` is a name to
    ignore — excluding it by name was the bug this ordering fixes.

    The rest of the candidates are the lane root's own subdirectories: dvs
    writes one directory per visualizer there, lidar writes ``sweeps/``.
    ``order`` puts the headline colorized render first; the rest sort by name
    after it. ``stems`` is stated explicitly rather than left to the viewer's
    default because it is a guarantee we make (contract G1) and the viewer
    validates the value at declaration time.
    """
    frames_dir = lane_dir / "frames"
    if _is_frame_stream(frames_dir):
        candidates = [frames_dir]
    else:
        candidates = _subdirs(frames_dir)
    candidates += [d for d in _subdirs(lane_dir) if d.name != "frames"]

    streams = []
    for d in candidates:
        if d != frames_dir and not _is_frame_stream(d):
            continue
        role = _STREAM_ROLES.get(d.name, d.name)
        streams.append({"path": str(d), "role": role, "label": d.name,
                        "order": 0 if role == "raw_colorized" else 1,
                        "stems": "numeric"})
    streams.sort(key=lambda s: (s["order"], s["label"]))
    return streams


def _lane_groups(root: Path) -> list[dict]:
    """One viewer group per lane output under ``<root>/analysis_output``.

    The directory-name → kind mapping is derived from ``run_all_analysis``'s
    SENSORS table at call time — the table is the only authority for it, and a
    lane's output directory is not always its kind (``flow`` writes
    ``optical_flow/``).
    """
    ao = root / "analysis_output"
    if not ao.is_dir():
        return []

    from rsforge.run_all_analysis import SENSORS

    dir_to_kind = {spec["output"]: kind for kind, spec in SENSORS.items()}

    groups = []
    for lane_dir, actor in _lane_dirs(ao, dir_to_kind):
        streams = _lane_streams(lane_dir)
        if not streams:          # imu: plots only, nothing a viewer can open
            continue
        groups.append({
            "path": str(lane_dir),
            "label": f"{actor} · {lane_dir.name}" if actor else lane_dir.name,
            "kind": dir_to_kind[lane_dir.name],
            "note": None,
            "streams": streams,
        })
    return groups


def discover(path: str | Path,
             progress: Callable[[int, int], None] | None = None):
    """Enumerate the sensors AND the lane outputs under ``path``.

    The capture's sensors come first, one record each, mapping
    ``discover_sensors`` 1:1 with ``streams=None`` ("scan my subdirectories").
    The lane-output groups follow, each declaring its streams EXPLICITLY.

    **The lane half cannot take the sensors down with it.** The viewer discards
    a provider's whole result when discovery raises, so anything unexpected
    under ``analysis_output`` — a permission error, a decoding surprise, a bug
    here — would cost the user the nine sensor records that were already in
    hand. It is caught and warned about instead: the sensors always return.

    ``progress`` is the viewer's optional ``callable(scanned, found)``; it is
    forwarded straight through to ``discover_sensors``' ``on_progress``, which
    has the same signature (``None`` stays ``None``). It is NOT extended to the
    lane scan: that walk is bounded (two levels of directories, at most 64
    entries to recognise a stream and 256 to list a directory for
    subdirectories), so it has nothing to report.

    ``analysis_output`` under the opened path is excluded from the SENSOR walk:
    it is rsforge's own run-all output directory, it sits INSIDE the capture
    tree, and nothing beneath it is a sensor. It is where the lane groups come
    from instead.

    Parameters
    ----------
    path : str | Path
        The folder the user opened (rsviewer's ``adapter.discover`` passes
        its own ``str | Path`` argument through).
    progress : Callable[[int, int], None] | None
        ``callable(scanned, found)``, or None. Default None.

    Returns
    -------
    list[dict]
        The sensor records, then the lane-output groups (each a dict with
        ``path``, ``label``, ``kind``, ``note`` and ``streams``).
    """
    from rsforge.common.sensor_discovery import discover_sensors

    root = Path(path)
    sensors = [{"path": str(inst.path),
                "label": inst.actor,
                "kind": inst.kind,
                "streams": None,
                "note": None}
               for inst in discover_sensors(path, warn=True,
                                            exclude=[root / "analysis_output"],
                                            on_progress=progress)]
    try:
        lanes = _lane_groups(root)
    except Exception as e:       # noqa: BLE001 - see the docstring: the
        # sensors are worth more than the lane groups, and the viewer would
        # drop both.
        warnings.warn(
            f"rsviewer_provider: lane-output discovery failed under {root}: "
            f"{e}; declaring the capture's sensors only", stacklevel=2)
        lanes = []
    return sensors + lanes


def decode(path: str | Path, **kw: int):
    """Decode one event file into an ``EventBatch`` (the viewer's batch shape).

    The batch exposes ``x, y, t, p, width, height``. NOTE: ``t`` is int64
    NANOSECONDS, while the viewer's contract nominally says seconds. No
    conversion happens here, deliberately: the viewer's ``frame_per_file``
    rendering reads only ``x, y, p, width, height`` (verified 2026-08-24), so
    converting would be an unobservable change to a value the renderer ignores
    — and it would silently disagree with every other rsforge consumer of the
    same batch. A future ``continuous`` stream class, which does read ``t``, is
    where that conversion belongs.

    One deliberate delta from the shim: if ``rsforge.dvs.io`` fails to import,
    the raw ``ImportError`` propagates (and is retried on the next call). The
    shim cached that failure once and raised its own ``DiscoveryUnavailable``
    with a fixed message. The viewer wraps decoding in ``except Exception``
    and reports ``f"{path.name}: {e}"`` on the stream row either way, so the
    user-visible difference is the reason text — do not "fix" it to match a
    shim that no longer exists.

    Parameters
    ----------
    path : str | Path
        The event file (``.csv``, ``.dvs`` or ``.evt2``).
    **kw : int
        Passed to ``rsforge.dvs.io.load_events``, whose only keywords are
        ``width`` and ``height`` (0 detects); rsviewer passes none today.

    Returns
    -------
    EventBatch
        The decoded events.
    """
    from rsforge.dvs.io import load_events

    return load_events(path, **kw)


def _rsforge_version():
    """Return rsforge's ``__version__``, read as TEXT rather than imported.

    The viewer's contract (2026-08-24 later revision) allows an optional
    top-level ``version`` string, shown in its Settings panel. The laziness
    rule above forbids importing the package to get it — this declaration is
    built at import time, and importing rsforge here would undo exactly what
    the lazy callables buy. The version string is the one fact worth carrying
    without an import, and a regex over ``rsforge/__init__.py`` is what that
    costs. Returns ``None`` if the file or the assignment is missing; the
    caller then OMITS the key, because a placeholder version shown in Settings
    is worse than no version at all.

    **What it reports is the CHECKOUT's version, not necessarily the running
    one.** This file is resolved from the checkout while ``import rsforge``
    inside the callables can resolve to an rsforge already installed in the
    viewer's environment (the placement note at the top of this module). When
    those two differ, Settings shows the checkout's number and the code doing
    the work is the installed package's. Reading the text is what makes the
    import lazy, so this is the cost of the rule, not an oversight — the
    guard for the normal case is
    ``test_declaration_shape``'s equality against ``rsforge.__version__``.
    """
    init = Path(__file__).parent / "rsforge" / "__init__.py"
    try:
        text = init.read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    return m.group(1) if m else None


RSVIEWER_PROVIDER = {
    "name": "rsforge",
    "capabilities": {"discovery": discover},
    "classes": {"frame_per_file": {"extensions": [".csv", ".dvs", ".evt2"],
                                   "decode": decode}},
}

_VERSION = _rsforge_version()
if _VERSION is not None:
    RSVIEWER_PROVIDER["version"] = _VERSION
