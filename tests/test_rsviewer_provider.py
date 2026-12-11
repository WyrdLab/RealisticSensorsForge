"""Tripwire for ``src/rsviewer_provider.py`` — rsforge's declaration to the viewer.

The assertions below are a COPY of RealisticSensorsViewer's ``providers.validate()``
rules and of its provider contract (``docs/contracts/provider-declaration.md``,
2026-08-24 revision). They are a copy because they have to be: rsforge must
never import rsviewer — the dependency arrows point DOWN only (a recorded
invariant; ADR 0003) — so there is no way to check the declaration against the
real validator from here.

A copy can DRIFT. If one of these fails, the first question is not "what did I
break" but "which side moved": re-read
``RealisticSensorsViewer/docs/contracts/provider-declaration.md`` and compare.
That guidance is appended to every assertion message below via
``_VIEWER_WARNING`` — the same shape as ``_RSVIEWER_WARNING`` in
``tests/test_sensor_discovery.py``, which guards the other half of this
cross-repo pair (the ``discover_sensors`` surface the declaration calls).

The module under test is imported the way the VIEWER imports it — by file
location, via ``importlib.util.spec_from_file_location`` — and not as
``import rsviewer_provider``, because the file deliberately lives outside the
``rsforge`` package and is not on the normal import path.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROVIDER = ROOT / "src" / "rsviewer_provider.py"

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
SIMPLE = FIX / "SimpleScene"
DVS_SENSOR = SIMPLE / "SensorSystem" / "BP_TestSensor" / "DVSSensor"

_VIEWER_WARNING = (
    "These assertions are a COPY of rsviewer's providers.validate() rules and "
    "of its provider contract (RealisticSensorsViewer/docs/contracts/"
    "provider-declaration.md, 2026-08-24 revision). rsforge must never import "
    "rsviewer (dependency arrows point down -- ADR 0003), so the copy "
    "can drift from the original without anything here noticing. On failure, "
    "re-read that contract document and establish which side moved before "
    "changing either. Coordinate the fix across both repos."
)


def _load_provider():
    """Import the declaration exactly as the viewer does: by file location."""
    spec = importlib.util.spec_from_file_location(
        "rsforge_rsviewer_provider_under_test", PROVIDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_placement_is_src_beside_package():
    """The viewer puts the file's OWN directory on sys.path, then imports it by
    location. Only from ``src/`` (beside the package) does ``import rsforge``
    resolve afterwards; at the repo root it would not, and inside the package
    the viewer would never look."""
    assert PROVIDER.is_file(), (
        f"expected the declaration at {PROVIDER}. {_VIEWER_WARNING}")
    assert not (ROOT / "rsviewer_provider.py").exists(), (
        "a second declaration at the repo root would be IGNORED by the viewer "
        "(it probes <root>/src first, then <root>) and would send a reader to "
        f"edit the wrong file. One declaration, in src/. {_VIEWER_WARNING}")
    assert not (ROOT / "src" / "rsforge" / "rsviewer_provider.py").exists(), (
        "the declaration must NOT live inside the rsforge package -- the "
        f"viewer only looks at <root>/src and <root>. {_VIEWER_WARNING}")


def test_declaration_shape():
    """The dict the viewer's validator reads. Unknown top-level keys are
    silently DROPPED by that validator, so the key set is pinned exactly: an
    extra key here would be a false affordance, not a feature."""
    decl = _load_provider().RSVIEWER_PROVIDER
    assert isinstance(decl, dict), (
        f"RSVIEWER_PROVIDER must be a dict, got {type(decl)}. {_VIEWER_WARNING}")
    assert set(decl) == {"name", "classes", "capabilities", "version"}, (
        f"top-level keys are {sorted(decl)}. {_VIEWER_WARNING}")
    assert decl["name"] == "rsforge", (
        f"provider name is {decl['name']!r}. {_VIEWER_WARNING}")

    # `version` is optional in the contract (2026-08-24 later revision) and is
    # shown in the viewer's Settings. It is read out of rsforge/__init__.py as
    # TEXT, never by importing rsforge -- so this equality is the guard that
    # the regex still finds the real value rather than silently omitting the
    # key or carrying a stale literal.
    import rsforge
    assert decl["version"] == rsforge.__version__, (
        f"declared version {decl['version']!r} != rsforge.__version__ "
        f"{rsforge.__version__!r}. {_VIEWER_WARNING}")

    classes = decl["classes"]
    assert set(classes) == {"frame_per_file"}, (
        f"stream classes are {sorted(classes)}. {_VIEWER_WARNING}")
    fpf = classes["frame_per_file"]
    assert set(fpf) == {"extensions", "decode"}, (
        f"frame_per_file keys are {sorted(fpf)}. {_VIEWER_WARNING}")
    # List equality: ORDER and CASE are both pinned. The contract requires
    # lowercase extensions with a leading dot.
    assert fpf["extensions"] == [".csv", ".dvs", ".evt2"], (
        f"extensions are {fpf['extensions']!r}. {_VIEWER_WARNING}")
    assert callable(fpf["decode"]), (
        f"frame_per_file.decode is not callable. {_VIEWER_WARNING}")

    caps = decl["capabilities"]
    assert set(caps) == {"discovery"}, (
        f"capabilities are {sorted(caps)}. {_VIEWER_WARNING}")
    assert callable(caps["discovery"]), (
        f"capabilities.discovery is not callable. {_VIEWER_WARNING}")


def test_module_top_imports_nothing_from_rsforge():
    """Importing the declaration must not drag in ``rsforge.dvs.io``.

    The viewer imports this file at startup for every session; a top-level
    ``rsforge.dvs.io`` costs ~0.26 s there and turns an optional-dependency
    failure into a dead declaration instead of merely dead decoding.

    Run in a SUBPROCESS: within this pytest session another test may already
    have imported ``rsforge.dvs.io``, which would make an in-process
    ``sys.modules`` check silently unable to fail.
    """
    script = textwrap.dedent(f"""
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("p", {str(PROVIDER)!r})
        mod = importlib.util.module_from_spec(spec)
        before = set(sys.modules)
        spec.loader.exec_module(mod)
        gained = sorted(set(sys.modules) - before)
        import json; print(json.dumps(gained))
    """)
    proc = subprocess.run([sys.executable, "-c", script],
                          capture_output=True, text=True, cwd=str(ROOT))
    assert proc.returncode == 0, (
        f"importing the declaration failed:\n{proc.stderr}\n{_VIEWER_WARNING}")
    gained = json.loads(proc.stdout)
    offenders = [m for m in gained if m == "rsforge" or m.startswith("rsforge.")]
    assert not offenders, (
        f"importing rsviewer_provider pulled in {offenders} at module level; "
        "BOTH rsforge imports must be lazy, inside discover()/decode(). "
        f"{_VIEWER_WARNING}")
    # requires-python >= 3.12, so sys.stdlib_module_names exists: nothing the
    # viewer pays for at every startup may come from outside the stdlib.
    foreign = [m for m in gained if m.split(".")[0] not in sys.stdlib_module_names]
    assert not foreign, (
        f"module-level import of non-stdlib modules {foreign}; the viewer "
        f"imports this file at every startup. {_VIEWER_WARNING}")


def test_discovery_maps_discover_sensors_one_to_one():
    """The SENSOR half of discover() is a pure re-shaping of
    discover_sensors(): same instances, same order, one record each, with
    exactly the contract's five keys.

    SimpleScene carries no ``analysis_output``, so the equality is EXACT -- it
    also pins that no lane group is invented when there is nothing to declare.
    """
    from rsforge.common.sensor_discovery import discover_sensors

    assert not (SIMPLE / "analysis_output").exists(), (
        "the fixture grew an analysis_output; this test asserts the exact "
        f"9-record mapping and would now be asserting lane groups too.")

    got = _load_provider().discover(SIMPLE)
    expected = [{"path": str(i.path), "label": i.actor, "kind": i.kind,
                 "streams": None, "note": None}
                for i in discover_sensors(SIMPLE)]
    assert got == expected, (
        f"discover() diverged from discover_sensors(). {_VIEWER_WARNING}")
    assert len(got) == 9, (
        f"SimpleScene has 9 sensors, discover() returned {len(got)}. "
        f"{_VIEWER_WARNING}")
    for rec in got:
        assert set(rec) == {"path", "label", "kind", "streams", "note"}, (
            f"record keys are {sorted(rec)}. {_VIEWER_WARNING}")


def test_discovery_excludes_analysis_output_under_the_opened_path(tmp_path):
    """``analysis_output`` is rsforge's own run-all output, it sits INSIDE the
    capture tree, and nothing under it is a sensor.

    The first assertion is the sabotage target: it proves the excluded copy IS
    discoverable when nothing excludes it, so the second assertion can fail."""
    from rsforge.common.sensor_discovery import discover_sensors

    cap = tmp_path / "cap"
    shutil.copytree(DVS_SENSOR, cap / "BP_A" / "DVSSensor")
    shutil.copytree(DVS_SENSOR, cap / "analysis_output" / "BP_B" / "DVSSensor")

    assert len(discover_sensors(cap)) == 2, (
        "the fixture is wrong: both copies must be discoverable when nothing "
        f"is excluded, or this test cannot fail. {_VIEWER_WARNING}")

    got = _load_provider().discover(cap)
    assert len(got) == 1, (
        f"discover() returned {[r['path'] for r in got]}; the copy under "
        f"analysis_output must be excluded. {_VIEWER_WARNING}")
    assert got[0]["label"] == "BP_A", (
        f"surviving record is {got[0]!r}. {_VIEWER_WARNING}")


def test_discovery_forwards_progress():
    """``progress`` reaches ``discover_sensors``' ``on_progress``.

    ``on_progress`` fires every PROGRESS_INTERVAL (1000) directories AND once
    unconditionally when the walk finishes, so even the small SimpleScene
    fixture produces exactly one call — no special arrangement needed.
    """
    calls = []
    _load_provider().discover(SIMPLE, progress=lambda s, f: calls.append((s, f)))
    # Exactly what the walk emits for SimpleScene: 12 directories scanned, 9
    # sensors found, once. Pinned as a value so a local `progress(0, 0)` that
    # never reaches discover_sensors, or swapped arguments, cannot pass.
    assert calls == [(12, 9)], (
        f"progress saw {calls!r}, expected [(12, 9)] forwarded from "
        f"discover_sensors(on_progress=...). {_VIEWER_WARNING}")


def test_discovery_passes_the_shim_kwargs_and_wraps_str_paths(monkeypatch):
    """The exact call the viewer's shim made, pinned by recording it:
    ``warn=True``, ``exclude=[Path(path) / "analysis_output"]``, and the SAME
    ``progress`` object as ``on_progress``. Called with a ``str`` path, because
    ``Path(path)`` wrapping is what makes the exclude correct for either form.
    Works because discover() resolves ``discover_sensors`` lazily against the
    module attribute at call time."""
    import rsforge.common.sensor_discovery as sd
    seen = {}

    def recorder(path, **kw):
        seen["path"] = path
        seen.update(kw)
        return []

    monkeypatch.setattr(sd, "discover_sensors", recorder)
    progress = lambda s, f: None
    out = _load_provider().discover(str(SIMPLE), progress=progress)
    assert out == [], _VIEWER_WARNING
    assert seen.get("warn") is True, (
        f"discover_sensors called with warn={seen.get('warn')!r}, the shim "
        f"passed warn=True. {_VIEWER_WARNING}")
    assert seen.get("exclude") == [SIMPLE / "analysis_output"], (
        f"exclude was {seen.get('exclude')!r}; the shim excluded "
        f"<path>/analysis_output, one level under the opened path. "
        f"{_VIEWER_WARNING}")
    assert seen.get("on_progress") is progress, (
        f"on_progress was {seen.get('on_progress')!r}, not the caller's "
        f"progress object. {_VIEWER_WARNING}")


def test_decode_returns_a_contract_batch():
    """A frame_per_file decode yields a batch carrying x, y, t, p, width,
    height. width/height are auto-detected by load_events at its width=0
    default; for this fixture that resolves to 640x480."""
    batch = _load_provider().decode(DVS_SENSOR / "raw" / "000002.csv")
    for attr in ("x", "y", "t", "p", "width", "height"):
        assert hasattr(batch, attr), (
            f"decoded batch has no {attr!r}. {_VIEWER_WARNING}")
    assert (batch.width, batch.height) == (640, 480), (
        f"fixture decodes to {batch.width}x{batch.height}, expected 640x480 "
        f"(auto-detected at load_events' width=0 default). {_VIEWER_WARNING}")
    assert len(batch.x) == 47680, (
        f"fixture holds {len(batch.x)} events, expected 47680. "
        f"{_VIEWER_WARNING}")
    assert batch.width > 0 and batch.height > 0, (
        f"batch dimensions are {batch.width}x{batch.height}; the viewer needs "
        f"both non-zero to place events. {_VIEWER_WARNING}")


# ---------------------------------------------------------------------------
# Lane-output groups (ADR 0008 step 2)
# ---------------------------------------------------------------------------

def _lane_groups(records):
    """The lane-output groups of a discover() result: everything after the
    sensor records, which are exactly the ones with ``streams is None``."""
    return [r for r in records if r["streams"] is not None]


def _sensor_records(path):
    """What the sensor half of discover() must return for ``path``."""
    from rsforge.common.sensor_discovery import discover_sensors

    return [{"path": str(i.path), "label": i.actor, "kind": i.kind,
             "streams": None, "note": None}
            for i in discover_sensors(path, exclude=[Path(path) / "analysis_output"])]


def test_lane_groups_from_a_real_lane_run(tmp_path):
    """The rule, pinned against the REAL writer rather than a hand-made tree.

    A hand-fabricated ``analysis_output`` proves only that the scanner agrees
    with the fixture the same author wrote. This test runs the actual depth
    lane into ``<cap>/analysis_output/depth`` the way
    ``tests/characterization/test_depth.py`` invokes it (in-process ``main()``
    via the characterization harness, ``--light``), then declares the result.
    If the depth lane's ``frames/*`` set ever changes, this reddens -- which is
    the point: the declaration describes what the lane writes.
    """
    from rsforge.depth import cli as depth_cli
    from tests.characterization import harness

    cap = tmp_path / "cap"
    shutil.copytree(SIMPLE, cap)
    out = cap / "analysis_output" / "depth"
    harness.run_lane(depth_cli.main,
                     ["depth-analysis",
                      str(cap / "SensorSystem" / "BP_TestSensor" / "DepthSensor"),
                      "-o", str(out), "--light"])

    got = _load_provider().discover(cap)
    sensors = _sensor_records(cap)
    assert len(sensors) == 9, (
        f"the copied capture yielded {len(sensors)} sensors, expected 9; the "
        f"fixture or the exclusion moved. {_VIEWER_WARNING}")
    assert got[:9] == sensors, (
        "the sensor records must come FIRST and be unchanged by the lane "
        f"scan. {_VIEWER_WARNING}")

    frames = out / "frames"
    expected = [{
        "path": str(out),
        "label": "depth",
        "kind": "depth",
        "note": None,
        "streams": [
            {"path": str(frames / "colorized"), "role": "raw_colorized",
             "label": "colorized", "order": 0, "stems": "numeric"},
            {"path": str(frames / "coverage"), "role": "coverage",
             "label": "coverage", "order": 1, "stems": "numeric"},
            {"path": str(frames / "edges"), "role": "edges",
             "label": "edges", "order": 1, "stems": "numeric"},
        ],
    }]
    assert _lane_groups(got) == expected, (
        f"lane groups for a real depth run were {_lane_groups(got)!r}. "
        f"{_VIEWER_WARNING}")


def _touch(path: Path):
    """One 1-byte file, parents created. Content is irrelevant: the scanner
    classifies by NAME (G1 numeric stem, G2 leading underscore) and never
    opens a frame."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def test_lane_groups_mapping_exclusions_and_actors(tmp_path):
    """Every branch of the lane scan on one fabricated tree.

    Covered here and nowhere else: the directory-name -> kind mapping is the
    SENSORS table's (``optical_flow/`` is kind ``flow``), lane dirs are found
    both at the ``analysis_output`` root and one actor level down, ``fusion/``
    is skipped, non-lane files at the root are ignored, a lane whose only
    output is plots (imu) yields NO group, a directory that holds no
    directly-contained numeric-stemmed image is not a stream (``sequence/``,
    ``instances/``, ``processed/``), ``frames/`` is itself the stream when a
    lane writes frames directly into it (lidar without ``--per-sweep``), and a
    ``_``-prefixed DIRECTORY is skipped at every level -- as an actor
    (``_old/``) and as a stream (``dvs/_scratch/``).
    """
    from rsforge.common.sensor_discovery import discover_sensors

    cap = tmp_path / "cap"
    ao = cap / "analysis_output"
    cap.mkdir()
    # Premise of the equality below: a root with no sensor_config.json anywhere
    # returns [], it does not raise. If that ever changes, this test's "the
    # whole result is lane groups" shortcut is what breaks first.
    assert discover_sensors(cap) == [], (
        "discover_sensors on a sensor-less root must return [], not raise; "
        f"this test's expected result assumes zero sensor records. {_VIEWER_WARNING}")

    for rel in [
        # dir name is NOT the kind: the flow lane writes optical_flow/
        "optical_flow/frames/colorized/000002.png",
        # dvs writes one dir per visualizer at the LANE ROOT, not under frames/
        "dvs/polarity_frame/000002.png",
        "dvs/polarity_frame/_frame_manifest.json",
        "dvs/time_surface/000002.png",
        "dvs/_summary.png",
        "dvs/_summary.json",
        # sequence/ holds plots (non-numeric stems), not frames
        "depth/frames/colorized/000002.png",
        "depth/sequence/depth_stats.png",
        # instances/ holds only per-id SUBDIRS -- no directly-contained frame
        "segmentation/instances/mask/000001/000002.png",
        "segmentation/frames/class/000002.png",
        # processed/ is .npz: a frame stream, but not one a viewer can render
        "lidar/sweeps/000001.png",
        "lidar/processed/000001.npz",
        # lidar WITHOUT --per-sweep writes frames/000123.png DIRECTLY, so
        # frames/ is the stream itself here rather than a parent of streams
        "lidar/frames/000001.png",
        # a `_` DIRECTORY is not a stream (it is scratch beside the streams)
        "dvs/_scratch/000002.png",
        # imu writes plots only -> no group at all
        "imu/imu_summary.png",
        # fusion's tree has a different shape and is deliberately not declared
        # (the real tool dir is `annotate`, per common/output_paths.py)
        "fusion/annotate/BP_A/DepthSensor/rgb_2d/000002.png",
        # THE COLLISION the skip exists for: a fusion tool dir that shares a
        # LANE's output name. No tool is named `depth` today — output_paths.py
        # anticipates exactly this clash — so this entry pins the RULE
        # ("fusion/ is never scanned"), not a layout the writer produces.
        # Without the skip it would surface as a bogus group "fusion · depth".
        "fusion/depth/frames/colorized/000002.png",
        # run-all's own artefacts at the analysis_output root
        "run_manifest.json",
        "grid_video.mp4",
        # a `_` DIRECTORY at the analysis_output root is not an actor
        "_old/depth/frames/colorized/000002.png",
        # multi-actor layout: <ao>/<Actor>/<lane>/
        "BP_B/thermal/frames/colorized/000002.png",
        "BP_B/thermal/frames/colorized_legend/000002.png",
    ]:
        _touch(ao / rel)

    got = _load_provider().discover(cap)

    def stream(d, role, order):
        return {"path": str(d), "role": role, "label": d.name,
                "order": order, "stems": "numeric"}

    thermal = ao / "BP_B" / "thermal" / "frames"
    expected = [
        # Actor-level lanes sort first ("BP_B" < "depth"): lane dirs are
        # ordered by PATH so the declaration is deterministic.
        {"path": str(ao / "BP_B" / "thermal"), "label": "BP_B · thermal",
         "kind": "thermal", "note": None,
         "streams": [stream(thermal / "colorized", "raw_colorized", 0),
                     stream(thermal / "colorized_legend", "raw_colorized", 0)]},
        {"path": str(ao / "depth"), "label": "depth", "kind": "depth",
         "note": None,
         "streams": [stream(ao / "depth" / "frames" / "colorized",
                            "raw_colorized", 0)]},
        {"path": str(ao / "dvs"), "label": "dvs", "kind": "dvs", "note": None,
         "streams": [stream(ao / "dvs" / "polarity_frame", "polarity_frame", 1),
                     stream(ao / "dvs" / "time_surface", "time_surface", 1)]},
        {"path": str(ao / "lidar"), "label": "lidar", "kind": "lidar",
         "note": None,
         # frames/ IS the stream, not a parent of streams; both order 1, so
         # they sort by name.
         "streams": [stream(ao / "lidar" / "frames", "frames", 1),
                     stream(ao / "lidar" / "sweeps", "sweeps", 1)]},
        {"path": str(ao / "optical_flow"), "label": "optical_flow",
         "kind": "flow", "note": None,
         "streams": [stream(ao / "optical_flow" / "frames" / "colorized",
                            "raw_colorized", 0)]},
        {"path": str(ao / "segmentation"), "label": "segmentation",
         "kind": "segmentation", "note": None,
         "streams": [stream(ao / "segmentation" / "frames" / "class",
                            "class", 1)]},
    ]
    # One equality over the WHOLE list, so a missing or extra group shows in
    # the diff rather than slipping past a per-group loop.
    assert got == expected, (
        f"lane groups were {got!r}. {_VIEWER_WARNING}")


def test_frame_stream_classification_rules(tmp_path):
    """What counts as a frame stream, one spelling per rule.

    (Named for classification, not for the scan cap: the caps are proved
    separately below, by counting, because a directory's scandir ORDER is not
    controllable and a mixed directory could be classified either way.)
    """
    mod = _load_provider()

    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "_frame_manifest.json").write_bytes(b"{}")
    (meta / "notes.txt").write_bytes(b"x")
    assert mod._is_frame_stream(meta) is False, (
        "a dir holding no image with a numeric stem is not a stream. (This "
        "pins the SUFFIX rule -- neither name is an image. G2's leading "
        "underscore needs no separate test: `_frame_manifest` is not a "
        f"numeric stem, so the stem rule already rejects it.) {_VIEWER_WARNING}")

    upper = tmp_path / "upper"
    upper.mkdir()
    (upper / "000001.PNG").write_bytes(b"x")
    assert mod._is_frame_stream(upper) is True, (
        "the suffix test is case-insensitive: 000001.PNG is a frame. "
        f"{_VIEWER_WARNING}")

    prefixed = tmp_path / "prefixed"
    prefixed.mkdir()
    (prefixed / "frame_000001.png").write_bytes(b"x")
    assert mod._is_frame_stream(prefixed) is False, (
        "contract G1: a frame file's stem is PURELY numeric, so "
        f"frame_000001.png is not a frame. {_VIEWER_WARNING}")


class _CountingOs:
    """Stand-in for the provider module's ``os``, tallying scandir entries.

    Installed with ``mod.os = counter`` -- safe without cleanup because
    ``_load_provider()`` builds a fresh module object per call. Records one
    tally PER ``scandir`` call in ``self.calls``, so a test can assert the cap
    on a single listing and not merely on the total.
    """

    def __init__(self):
        self.calls = []

    def scandir(self, path):
        outer = self
        tally = [0]
        outer.calls.append(tally)

        class _It:
            def __enter__(inner):
                inner.it = os.scandir(path)
                return inner

            def __exit__(inner, *exc):
                inner.it.close()

            def __iter__(inner):
                for entry in inner.it:
                    tally[0] += 1
                    yield entry

        return _It()

    @property
    def tallies(self):
        return [n for (n,) in self.calls]


def test_frame_stream_scan_stops_early(tmp_path):
    """Recognising a frame stream examines at most 64 directory entries.

    This runs at viewer startup, over a DrvFs mount where every per-item
    syscall is a flat tax, against directories that can hold tens of thousands
    of files. Counted by wrapping the module's ``os`` with a proxy that tallies
    entries pulled from ``scandir`` -- 300 non-frame files must cost 64.
    """
    mod = _load_provider()
    d = tmp_path / "big"
    d.mkdir()
    for i in range(300):
        (d / f"x{i:03d}.txt").write_bytes(b"x")

    counter = _CountingOs()
    mod.os = counter
    assert mod._is_frame_stream(d) is False, (
        f"a dir of .txt files is not a frame stream. {_VIEWER_WARNING}")
    assert counter.tallies == [64], (
        f"the scan pulled {counter.tallies} entries from a 300-file directory; "
        "it must stop at 64. A whole-directory listing here is a startup cost "
        f"paid over every lane output on a network mount. {_VIEWER_WARNING}")


def test_directory_listings_are_capped(tmp_path):
    """Listing a directory for its SUBDIRECTORIES stops at 256 entries.

    The cap is not the same one as above: recognising a stream reads 64
    entries, walking for subdirectories reads 256. It matters because
    ``dvs --flat`` writes ~900k files into a LANE ROOT (contract §4), which is
    a directory this scan lists. Bounded beats complete: past the cap a
    subdirectory is simply not seen.

    The fixture is a lane root of 300 non-frame files plus ``frames/``. What
    this asserts is the BOUND -- no single listing over 256, and one listing
    that actually hits 256, so removing the cap reddens it. It deliberately
    does NOT assert which streams came back: scandir order is arbitrary, so
    which of a lane root's own subdirectories fall inside the cap is not
    determined. (``frames/`` is exempt from that uncertainty -- it is resolved
    by name, never by listing the lane root.)
    """
    mod = _load_provider()
    lane = tmp_path / "cap" / "analysis_output" / "thermal"
    (lane / "frames" / "colorized").mkdir(parents=True)
    (lane / "frames" / "colorized" / "000002.png").write_bytes(b"x")
    for i in range(300):
        (lane / f"flat_{i:06d}_x.png").write_bytes(b"x")

    counter = _CountingOs()
    mod.os = counter
    mod._lane_groups(tmp_path / "cap")      # must terminate

    assert counter.tallies, (
        f"the proxy recorded no scandir at all. {_VIEWER_WARNING}")
    assert max(counter.tallies) <= 256, (
        f"a single listing pulled {max(counter.tallies)} entries; every "
        "directory listing is capped at _DIR_SCAN_CAP=256. "
        f"tallies={counter.tallies}. {_VIEWER_WARNING}")
    assert 256 in counter.tallies, (
        "no listing reached the cap, so this fixture is not exercising it -- "
        "the 301-entry lane root must be the one that hits 256, or the test "
        f"cannot fail. tallies={counter.tallies}. {_VIEWER_WARNING}")


def test_a_broken_lane_scan_does_not_take_the_sensors_down(tmp_path):
    """An exception in the lane half costs the lane groups, never the sensors.

    The viewer discards ALL of a provider's groups when its discovery callable
    raises, so an unhandled error under ``analysis_output`` would delete the
    nine sensor records that were already in hand. discover() catches, warns,
    and returns the sensors -- the project's failure rule: discovery skips and
    REPORTS.
    """
    mod = _load_provider()

    def boom(root):
        raise RuntimeError("scan exploded")

    mod._lane_groups = boom
    with pytest.warns(UserWarning, match="lane-output discovery failed"):
        got = mod.discover(SIMPLE)
    assert got == _sensor_records(SIMPLE), (
        f"discover() returned {len(got)} records after a lane-scan failure; "
        "the 9 sensor records must survive it unchanged. "
        f"{_VIEWER_WARNING}")
