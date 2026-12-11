"""Unit/regression tests for run-all's per-lane flag table.

The SENSORS table decides what every lane is ASKED to produce, which is what
a run's cost actually is — and nothing pinned it before. A wrong entry here
ships silently: the lanes still pass their own goldens, they are just invoked
with the wrong flags.
"""
import json
import os

import pytest

from rsforge.run_all_analysis import SENSORS, build_cmd


def _cmd(kind, outputs):
    return build_cmd(SENSORS[kind], "/src", "/out", "8", "150", False, True, outputs)


def test_dvs_primary_drops_the_expensive_categories():
    # primary must not ask for --all-outputs; that is the full profile.
    primary = _cmd("dvs", "primary")
    assert "--all-outputs" not in primary
    assert "--individual" in primary and "--summary" in primary and "--ghost" in primary
    assert "--all-outputs" in _cmd("dvs", "full")


def test_lidar_primary_drops_animate_only():
    primary, full = _cmd("lidar", "primary"), _cmd("lidar", "full")
    assert "--animate" in full and "--animate" not in primary
    # Everything else lidar does is cheap and must survive.
    for flag in ("--colorize", "--world", "--per-sweep", "--report"):
        assert flag in primary, flag


def test_segmentation_primary_skips_the_per_instance_stage():
    """The lane's dominant cost, and until 2026-08-24 no profile could avoid it.

    Segmentation declared no extra_primary, so `primary` and `full` were the
    same run for it and the per-instance stage (two PNGs per instance-frame —
    4.3M files on one measured capture, and the run's memory peak) always ran.
    Every run-all caller takes `primary` by default, so they were all asking for
    the cheap profile and paying for the expensive one. Since 2026-08-25 the
    stage is opt-in AT THE LANE, so `full` is the profile that must opt in —
    and `primary` gets an empty extra_primary, which is what keeps build_cmd
    from falling through to `extra`.
    """
    primary, full = _cmd("segmentation", "primary"), _cmd("segmentation", "full")
    assert "--instance-outputs" not in primary
    # full must still render them: primary means "less", and the amodal
    # per-instance crops are the reason the stage exists at all.
    assert "--instance-outputs" in full


def test_lanes_without_a_primary_set_are_unaffected():
    # Most lanes emit one fixed set — for them the two profiles MUST be the
    # same run, or --outputs silently changes behaviour nobody asked to change.
    for kind, lane in SENSORS.items():
        if "extra_primary" in lane:
            continue
        assert _cmd(kind, "primary") == _cmd(kind, "full"), kind


def test_primary_never_asks_for_an_everything_shorthand():
    # primary means "less", never "different". A literal subset check does NOT
    # hold here: --all-outputs is an alias that EXPANDS to the same flags
    # primary passes explicitly, so the difference lives in the visualizer
    # selection, not the flag strings.
    for kind, lane in SENSORS.items():
        if "extra_primary" not in lane:
            continue
        assert "--all-outputs" not in lane["extra_primary"], kind


def test_dvs_primary_and_full_differ_only_in_chart_selection():
    from rsforge.dvs.visualizers import resolve_visualizers

    primary, full = _cmd("dvs", "primary"), _cmd("dvs", "full")
    # Same output modes on both sides...
    assert {"--individual", "--summary", "--ghost"} <= set(primary)
    assert "--all-outputs" in full          # which expands to exactly those three
    # ...so the only real difference is which charts get drawn, and primary is
    # strictly fewer.
    assert set(resolve_visualizers()) < set(resolve_visualizers(preset="all"))


def _sensor_dir(tmp_path, config, frames=(), raw=None):
    """A sensor dir with sensor_config.json (``config`` dict, raw text ``raw``, or none)
    and metadata/NNNNNN.json for each of ``frames``."""
    d = tmp_path / "Actor" / "Sensor"
    d.mkdir(parents=True)
    if raw is not None:
        (d / "sensor_config.json").write_text(raw, encoding="utf-8")
    elif config is not None:
        (d / "sensor_config.json").write_text(json.dumps(config), encoding="utf-8")
    if frames:
        (d / "metadata").mkdir()
        for n in frames:
            (d / "metadata" / f"{n:06d}.json").write_text("{}", encoding="utf-8")
    return d


def _start_frame(cmd):
    return int(cmd[cmd.index("--start-frame") + 1]) if "--start-frame" in cmd else None


def _scenecapture_start(d):
    return _start_frame(build_cmd(SENSORS["scenecapture"], str(d), "/out", "8", "150", False, True))


def test_camera_lanes_start_at_the_sensors_declared_warmup(tmp_path):
    """RS ADR-0034 "Coverage": each camera lane starts at ITS sensor's first frame
    plus its `warmup_frames`, not a uniform frame 2 (which read readback latency as
    if it were unsettled data)."""
    d = _sensor_dir(tmp_path, {"sensor_type": "ESensorType::ThermalCamera",
                               "warmup_frames": 1,
                               "warmup_channels": {"material_type": 1}},
                    frames=range(0, 5))
    for kind in ("thermal", "dvs", "segmentation", "scenecapture", "depth",
                 "flow", "scenecapturecube"):
        cmd = build_cmd(SENSORS[kind], str(d), "/out", "8", "150", False, True)
        assert _start_frame(cmd) == 1, kind
    # DVS reads its declaration from the sensor dir, not the raw/ it analyses.
    dvs = build_cmd(SENSORS["dvs"], str(d), "/out", "8", "150", False, True)
    assert str(d / "raw") in dvs


def test_the_declaration_counts_from_the_sessions_first_frame(tmp_path):
    # warmup_frames is a COUNT, not a frame number: a session started at frame 40
    # (start_recording(start_frame_number=40)) with warmup 1 starts analysis at 41.
    d = _sensor_dir(tmp_path, {"warmup_frames": 1}, frames=range(40, 45))
    assert _scenecapture_start(d) == 41


def test_the_first_frame_falls_back_to_a_channel_folder(tmp_path):
    # No metadata/ (frame metadata export off): the lowest numeric stem in any
    # subfolder is the first frame.
    d = _sensor_dir(tmp_path, {"warmup_frames": 2})
    (d / "rgb").mkdir()
    for n in (7, 8, 9):
        (d / "rgb" / f"{n:06d}.png").write_bytes(b"")
    assert _scenecapture_start(d) == 9


def test_a_capture_without_the_key_starts_at_its_first_frame(tmp_path):
    # Old data (no warmup_frames) and an unreadable config are read as "no warm-up
    # declared" — the first frame on disk — never as the old uniform 2.
    old = _sensor_dir(tmp_path / "old", {"sensor_type": "ESensorType::RGBCamera",
                                         "async_warmup_frames": 3}, frames=(1, 2, 3))
    none = _sensor_dir(tmp_path / "none", None, frames=(0, 1))
    assert _scenecapture_start(old) == 1
    assert _scenecapture_start(none) == 0


@pytest.mark.parametrize("value", [True, 1.0, "1", -1, None], ids=["bool", "float", "str", "negative", "null"])
def test_a_non_int_declaration_reads_as_zero(tmp_path, value):
    # `true` is a Python bool, which isinstance(…, int) accepts; type() does not.
    d = _sensor_dir(tmp_path, {"warmup_frames": value}, frames=(0, 1))
    assert _scenecapture_start(d) == 0


@pytest.mark.parametrize("raw", ["[1, 2]", "\"text\"", "3", "null"], ids=["list", "string", "number", "null"])
def test_a_non_object_config_reads_as_zero(tmp_path, raw):
    # Valid JSON that is not an object has no .get — read as "no declaration".
    d = _sensor_dir(tmp_path, None, frames=(0, 1), raw=raw)
    assert _scenecapture_start(d) == 0


def test_lanes_without_a_warmup_take_no_start_frame(tmp_path):
    d = _sensor_dir(tmp_path, {"warmup_frames": 3})
    for kind in ("imu", "lidar"):
        assert _start_frame(build_cmd(SENSORS[kind], str(d), "/out", "8", "150",
                                      False, True)) is None, kind


# ===========================================================================
# main() — discovery observability and the bounded tree walk
# ===========================================================================
#
# Everything above pins build_cmd and the SENSORS table. main(), run_cmd, the
# logging and the lane loop were entirely unpinned, which is the recorded
# call-site failure verbatim. These tests live at the main() level.

import json
import sys

import pytest

from rsforge.common import sensor_discovery as sd


def _sensor(dir_path, sensor_type="ESensorType::DVSCamera"):
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "sensor_config.json").write_text(json.dumps({
        "sensor_type": sensor_type, "image_width": 64, "image_height": 48}))
    return dir_path


def _capture_with_frame_dirs(root, n_sensors=2, n_frames=40):
    """A capture shaped like a real one: sensors whose subtrees hold the files.

    Discovery only needs sensor_config.json; the frame files exist so a walk
    that descends into them is measurably doing more work than one that does not.
    """
    base = root / "Session" / "SensorSystem" / "BP_Rig"
    for i in range(n_sensors):
        s = _sensor(base / f"Sensor{i:02d}")
        for stream in ("raw", "metadata"):
            d = s / stream
            d.mkdir()
            for f in range(n_frames):
                (d / f"{f:06d}.bin").write_bytes(b"")
    return root


class _FakeProc:
    """Stand-in for subprocess.Popen — no lane actually runs."""
    returncode = 0

    def __init__(self, *a, **kw):
        self.stdout = iter(["lane ok\n"])

    def wait(self):
        return 0


def _run_main(monkeypatch, capsys, capture, *extra):
    from rsforge import run_all_analysis
    monkeypatch.setattr(run_all_analysis.subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(sys, "argv",
                        ["run-all", str(capture), "-q", *extra])
    try:
        run_all_analysis.main()
    except SystemExit as e:
        if e.code:
            raise AssertionError(f"main() exited {e.code}")
    return capsys.readouterr().out


def test_discovery_emits_progress_before_the_sensor_list(tmp_path, monkeypatch,
                                                         capsys):
    # discover_sensors walks the whole tree and stats every frame file. On a
    # real capture that is a long stretch with an EMPTY stdout, which reads as a
    # hang — the plausible reason a 95%-complete run got killed. Something must
    # be emitted between the Workers: line and the Sensors: line.
    capture = _capture_with_frame_dirs(tmp_path / "cap")
    out = _run_main(monkeypatch, capsys, capture)

    lines = out.splitlines()
    w = next(i for i, l in enumerate(lines) if l.startswith("Workers:"))
    s = next(i for i, l in enumerate(lines) if l.startswith("Sensors:"))
    between = [l for l in lines[w + 1:s] if l.strip()]
    assert between, (
        "nothing is printed while discovery walks the tree — a long scan is "
        f"indistinguishable from a hang. Lines were: {lines[w:s + 1]}")


def test_entry_at_controller_group_level(tmp_path):
    # The four supported entry levels are session root / controller-group /
    # actor / single sensor (module docstring). Three were pinned;
    # controller-group was NOT. Pin it before changing the walk, or a
    # regression there would ship green.
    root = tmp_path / "cap"
    base = root / "Session" / "SensorSystem"
    _sensor(base / "BP_RigA" / "DVSSensor")
    _sensor(base / "BP_RigB" / "IMUSensor", "ESensorType::IMU")

    inst = sd.discover_sensors(base)
    assert {i.kind for i in inst} == {"dvs", "imu"}
    assert {i.actor for i in inst} == {"BP_RigA", "BP_RigB"}


def test_discovery_does_not_descend_below_a_sensor_dir(tmp_path):
    # A sensor dir's children are its OUTPUT STREAMS (contract: the export path
    # is <base>/<Actor>/<Sensor>), so nothing below one is another sensor.
    # Discovery already applies exactly this rule at depth 0 — if the entry path
    # is itself a sensor dir it returns [root] and never looks deeper. Applying
    # it at every depth is that same rule made uniform, and it is what bounds
    # the walk: without it every frame directory is stat'd.
    root = tmp_path / "cap"
    sensor = _sensor(root / "Session" / "BP_Rig" / "DVSSensor")
    # Something sensor-config-shaped buried in an output stream. Malformed data,
    # but the walk must not go looking for it.
    _sensor(sensor / "raw" / "nested", "ESensorType::IMU")

    inst = sd.discover_sensors(root, warn=False)
    assert [i.kind for i in inst] == ["dvs"], (
        "discovery descended into a sensor dir's own subtree")


def test_discovery_can_exclude_the_output_tree(tmp_path):
    # run-all's output defaults to <capture>/analysis_output — INSIDE the tree
    # it scans. On a re-run that directory holds every frame the previous run
    # rendered, so discovery would enumerate all of them before starting. That
    # is the scenario the slow scan was actually observed in.
    #
    # No red-on-unmodified is possible here (the parameter is new), so this is a
    # direct A/B on the same tree.
    root = tmp_path / "cap"
    _sensor(root / "Session" / "BP_Rig" / "DVSSensor")
    out = root / "analysis_output"
    for viz in ("polarity_frame", "time_surface", "ghost_trail"):
        (out / "dvs" / viz).mkdir(parents=True)

    def count(**kw):
        seen = {"dirs": 0}
        inst = sd.discover_sensors(
            root, on_progress=lambda d, f: seen.__setitem__("dirs", d), **kw)
        return seen["dirs"], inst

    without, inst_a = count()
    within, inst_b = count(exclude=[out])

    assert [i.kind for i in inst_a] == [i.kind for i in inst_b] == ["dvs"], (
        "excluding the output tree must not change WHICH sensors are found")
    assert within < without, (
        f"exclusion did not bound the walk: {within} dirs vs {without}")


def test_run_all_excludes_its_own_output_from_discovery(tmp_path, monkeypatch,
                                                        capsys):
    # The call-site half: run-all must actually pass its output dir through.
    capture = _capture_with_frame_dirs(tmp_path / "cap", n_sensors=1, n_frames=5)
    prior = capture / "analysis_output" / "dvs" / "polarity_frame"
    prior.mkdir(parents=True)
    for i in range(30):
        (prior / f"{i:06d}.png").write_bytes(b"")

    out = _run_main(monkeypatch, capsys, capture)
    scanned = next(l for l in out.splitlines() if l.startswith("Scanned:"))
    n = int(scanned.split()[1].replace(",", ""))
    # capture root + Session + SensorSystem + BP_Rig + the one sensor = 5.
    # Without the exclusion the three analysis_output dirs are walked too.
    assert n <= 6, f"run-all walked its own output tree: {scanned!r}"


# --- the run manifest survives a run that does not finish -------------------
#
# The module docstring promises a "durable run record ... per-lane OK/FAIL +
# timings". It was written once, after the last lane, so it existed only when
# the run completed — the opposite of when it is wanted. The log survives an
# interrupt (tee flushes every line) and shows WHICH lane died, but per-lane
# ok/seconds for the lanes that DID finish are assembled only in the closing
# summary and were lost with it.

class _FailAtLane:
    """Popen stand-in that raises on the Nth lane, as a kill would."""
    returncode = 0

    def __init__(self, n, exc=KeyboardInterrupt):
        self.n, self.exc, self.calls = n, exc, 0

    def __call__(self, *a, **kw):
        self.calls += 1
        if self.calls == self.n:
            raise self.exc
        return _FakeProc()


def _interrupted_run(tmp_path, monkeypatch, at_lane=2):
    from rsforge import run_all_analysis

    capture = tmp_path / "cap"
    base = capture / "Session" / "BP_Rig"
    for name, t in [("DVSSensor", "DVSCamera"), ("IMUSensor", "IMU"),
                    ("ThermalSensor", "ThermalCamera")]:
        _sensor(base / name, f"ESensorType::{t}")

    out = tmp_path / "out"
    monkeypatch.setattr(run_all_analysis.subprocess, "Popen",
                        _FailAtLane(at_lane))
    monkeypatch.setattr(sys, "argv",
                        ["run-all", str(capture), "-q", "-o", str(out)])
    with pytest.raises(KeyboardInterrupt):
        run_all_analysis.main()
    return out


def test_manifest_exists_after_an_interrupted_run(tmp_path, monkeypatch):
    out = _interrupted_run(tmp_path, monkeypatch, at_lane=2)
    mf = out / "run_manifest.json"
    assert mf.exists(), "an interrupted run left no machine-readable record"

    data = json.loads(mf.read_text())
    assert data["status"] == "running", "a run that did not finish must not read as complete"
    assert data["success"] is False, "a partial run must never report success"
    assert data["lanes_planned"] == 3
    # The lane that DID finish is recorded, with its timing.
    assert [l["kind"] for l in data["lanes"]] == ["dvs"]
    assert data["lanes"][0]["ok"] is True
    assert "seconds" in data["lanes"][0]


def test_manifest_marks_a_completed_run(tmp_path, monkeypatch, capsys):
    capture = _capture_with_frame_dirs(tmp_path / "cap", n_sensors=1, n_frames=2)
    _run_main(monkeypatch, capsys, capture, "-o", str(tmp_path / "out"))

    data = json.loads((tmp_path / "out" / "run_manifest.json").read_text())
    assert data["status"] == "complete"
    assert data["success"] is True
    assert data["lanes_planned"] == len(data["lanes"]) == 1


def test_manifest_write_leaves_the_previous_one_intact_on_failure(tmp_path,
                                                                  monkeypatch):
    # A run can be killed DURING the write. A half-written JSON is worse than
    # none: unparseable AND it has replaced the last good record. The temp-file
    # + os.replace pattern is what prevents that.
    from rsforge import run_all_analysis as ra

    mf = tmp_path / "run_manifest.json"
    ra.write_run_manifest(str(mf), {"status": "complete", "lanes": ["first"]})
    good = mf.read_text()

    real_dump = ra.json.dump

    def explode(obj, fp, **kw):
        fp.write('{"status": "running", "lan')   # partial, then die
        raise KeyboardInterrupt

    monkeypatch.setattr(ra.json, "dump", explode)
    with pytest.raises(KeyboardInterrupt):
        ra.write_run_manifest(str(mf), {"status": "running", "lanes": []})
    monkeypatch.setattr(ra.json, "dump", real_dump)

    assert mf.read_text() == good, "a failed write clobbered the previous manifest"
    assert json.loads(mf.read_text())["lanes"] == ["first"]


# ===========================================================================
# A lane that drops frames must not read as a successful run
# ===========================================================================
#
# The 2026-08-10 incident ended with run_manifest.json recording "ok": true for
# a lane that had silently lost a frame. Lanes now exit non-zero when they drop
# one; this pins the OTHER half — that run-all actually carries a non-zero lane
# exit into the manifest rather than treating it as cosmetic.

class _FailingProc(_FakeProc):
    """A lane that ran, produced output, and exited non-zero (frames dropped)."""
    returncode = 1

    def __init__(self, *a, **kw):
        self.stdout = iter(["  DROPPED 1 of 27913 frames (1 unreadable):\n"])

    def wait(self):
        return 1


def test_a_lane_exiting_nonzero_makes_the_manifest_say_not_ok(tmp_path,
                                                              monkeypatch, capsys):
    from rsforge import run_all_analysis

    capture = _capture_with_frame_dirs(tmp_path / "cap", n_sensors=1, n_frames=2)
    monkeypatch.setattr(run_all_analysis.subprocess, "Popen", _FailingProc)
    monkeypatch.setattr(sys, "argv",
                        ["run-all", str(capture), "-q", "-o", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as exc:
        run_all_analysis.main()
    assert exc.value.code != 0, "a run whose lane dropped frames must not exit 0"

    data = json.loads((tmp_path / "out" / "run_manifest.json").read_text())
    assert data["status"] == "complete"
    assert data["success"] is False, "a lane that dropped frames reported success"
    assert all(lane["ok"] is False for lane in data["lanes"])
def _run_main_with(monkeypatch, capture, *extra):
    """`_run_main`, but hands back BOTH streams: the note is an advisory and
    goes to stderr, while the run record it explains is on stdout."""
    from rsforge import run_all_analysis

    monkeypatch.setattr(run_all_analysis.subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(sys, "argv", ["run-all", str(capture), "-q", *extra])
    try:
        run_all_analysis.main()
    except SystemExit as e:
        if e.code:
            raise AssertionError(f"main() exited {e.code}")


def test_run_all_says_so_when_it_caps_an_explicit_worker_count(tmp_path,
                                                               monkeypatch,
                                                               capsys):
    """Every lane HONOURS a `-w` above the allocation (it warns and obeys);
    run-all is the one place that LOWERS it, to leave a core for the machine
    while several lanes run. Done silently, the two behaviours read as one bug:
    a `-w 999` that comes back as 7 with nothing printed looks like the flag
    being ignored. The cap stays; it just says so."""
    from rsforge import run_all_analysis

    capture = _capture_with_frame_dirs(tmp_path / "cap", n_sensors=1, n_frames=2)
    cap_at = run_all_analysis.MAX_WORKERS

    _run_main_with(monkeypatch, capture, "-o", str(tmp_path / "out"), "-w", "999")
    streams = capsys.readouterr()      # ONE call: it drains both streams
    assert f"-w 999 capped to {cap_at}" in streams.err, streams.err
    # ...and the run record shows the effective number, not the asked-for one.
    assert f"Workers:  {cap_at}" in streams.out, streams.out

    # And silent when the cap does not bind — which is every default run.
    _run_main_with(monkeypatch, capture, "-o", str(tmp_path / "out2"), "-w", "1")
    assert "capped" not in capsys.readouterr().err


# ===========================================================================
# Defaults are unchanged by --skip-lanes / --keep (2026-11-20)
# ===========================================================================
#
# Snapshot of every lane's command under both profiles, taken from build_cmd
# BEFORE the two switches existed. A run-all that names neither switch must
# build exactly these, flag for flag.

_DEFAULT_COMMANDS = {
    "dvs": (["--start-frame", "0", "-w", "8", "--dpi", "150", "--quiet",
             "--individual", "--summary", "--ghost"],
            ["--start-frame", "0", "-w", "8", "--dpi", "150", "--quiet",
             "--all-outputs"]),
    "flow": (["--start-frame", "0", "-w", "8", "--dpi", "150", "--quiet"],) * 2,
    "imu": (["--dpi", "150", "--quiet"],) * 2,
    "segmentation": (["--start-frame", "0", "-w", "8", "--dpi", "150", "--quiet"],
                     ["--start-frame", "0", "-w", "8", "--dpi", "150", "--quiet",
                      "--instance-outputs"]),
    "lidar": (["-w", "8", "--dpi", "150", "--quiet",
               "--colorize", "--world", "--per-sweep", "--report"],
              ["-w", "8", "--dpi", "150", "--quiet",
               "--colorize", "--world", "--per-sweep", "--report", "--animate"]),
    "thermal": (["--start-frame", "0", "-w", "8", "--dpi", "150", "--quiet"],) * 2,
    "depth": (["--start-frame", "0", "-w", "8", "--dpi", "150", "--quiet"],) * 2,
    "scenecapture": (["--start-frame", "0", "-w", "8", "--dpi", "150",
                      "--quiet"],) * 2,
    "scenecapturecube": (["--start-frame", "0", "-w", "8", "--dpi", "150",
                          "--quiet"],) * 2,
}
_HEADS = {
    "dvs": ["dvs-analysis", "viz", os.path.join("/src", "raw")],
    "lidar": ["lidar-analysis", "run", "/src"],
}


@pytest.mark.parametrize("outputs", ["primary", "full"])
@pytest.mark.parametrize("kind", list(_DEFAULT_COMMANDS))
def test_default_commands_are_unchanged(kind, outputs):
    head = _HEADS.get(kind, [SENSORS[kind]["command"], "/src"])
    tail = _DEFAULT_COMMANDS[kind][0 if outputs == "primary" else 1]
    assert _cmd(kind, outputs) == head + ["-o", "/out"] + tail


def test_the_snapshot_covers_every_lane():
    assert set(_DEFAULT_COMMANDS) == set(SENSORS)


# ===========================================================================
# --skip-lanes and --keep (a downstream request, 2026-11-20)
# ===========================================================================

class _RecordingPopen:
    """Popen stand-in that records every command it is asked to start."""

    def __init__(self):
        self.cmds = []

    def __call__(self, cmd, *a, **kw):
        self.cmds.append(list(cmd))
        return _FakeProc()


def _rig(root, sensors=(("DVSSensor", "DVSCamera"), ("IMUSensor", "IMU"),
                        ("SegSensor", "SemanticCamera"),
                        ("ThermalSensor", "ThermalCamera"))):
    base = root / "Session" / "BP_Rig"
    for name, t in sensors:
        _sensor(base / name, f"ESensorType::{t}")
    return root


def _run_recorded(monkeypatch, capsys, capture, *extra):
    """Run main() with a recording Popen; return (popen, stdout, stderr, code)."""
    from rsforge import run_all_analysis
    popen = _RecordingPopen()
    monkeypatch.setattr(run_all_analysis.subprocess, "Popen", popen)
    monkeypatch.setattr(sys, "argv", ["run-all", str(capture), "-q", *extra])
    code = 0
    try:
        run_all_analysis.main()
    except SystemExit as e:
        code = e.code or 0
    streams = capsys.readouterr()
    return popen, streams.out, streams.err, code


def test_a_default_manifest_writes_the_new_keys_empty(tmp_path, monkeypatch,
                                                      capsys):
    # Code that writes never leaves a field out: a run naming neither switch
    # still records both, empty.
    capture = _rig(tmp_path / "cap")
    _, _, _, code = _run_recorded(monkeypatch, capsys, capture,
                                  "-o", str(tmp_path / "out"))
    assert code == 0
    data = json.loads((tmp_path / "out" / "run_manifest.json").read_text())
    assert data["skip_lanes"] == []
    assert data["lanes_skipped"] == []
    assert data["keep"] == {}


def test_skip_lanes_records_a_skip_by_request_and_completes(tmp_path,
                                                            monkeypatch, capsys):
    capture = _rig(tmp_path / "cap")
    out = tmp_path / "out"
    popen, stdout, _, code = _run_recorded(monkeypatch, capsys, capture,
                                           "-o", str(out), "--skip-lanes", "imu")
    assert code == 0
    # The skipped lane never started, and no folder was made for it.
    assert [c[0] for c in popen.cmds] == ["dvs-analysis", "segmentation-analysis",
                                          "thermal-analysis"]
    assert not (out / "imu").exists()

    data = json.loads((out / "run_manifest.json").read_text())
    assert data["status"] == "complete"
    assert data["success"] is True
    # A skipped lane is not an unfinished one.
    assert data["lanes_planned"] == len(data["lanes"]) == 3
    assert data["skip_lanes"] == ["imu"]
    assert data["lanes_skipped"] == [
        {"actor": "BP_Rig", "kind": "imu", "label": "IMU", "reason": "by request"}]
    assert "imu" not in [lane["kind"] for lane in data["lanes"]]

    summary = stdout[stdout.index("SUMMARY"):]
    assert "[ SKIP ] IMU" in summary and "(skipped by request)" in summary
    assert "IMU (not present)" not in summary
    # A kind truly absent still reads "not present", not "by request".
    assert "[ SKIP ] LiDAR (not present)" in summary


def test_skip_lanes_of_an_absent_kind_reads_not_present(tmp_path, monkeypatch,
                                                        capsys):
    capture = _rig(tmp_path / "cap")
    out = tmp_path / "out"
    _, stdout, _, code = _run_recorded(monkeypatch, capsys, capture,
                                       "-o", str(out), "--skip-lanes", "lidar")
    assert code == 0
    data = json.loads((out / "run_manifest.json").read_text())
    assert data["skip_lanes"] == ["lidar"]
    assert data["lanes_skipped"] == []
    assert data["lanes_planned"] == 4
    assert "[ SKIP ] LiDAR (not present)" in stdout


def test_skip_lanes_refuses_an_unknown_kind_before_any_lane(tmp_path,
                                                            monkeypatch, capsys):
    capture = _rig(tmp_path / "cap")
    popen, _, err, code = _run_recorded(monkeypatch, capsys, capture,
                                        "-o", str(tmp_path / "out"),
                                        "--skip-lanes", "rgb")
    assert code == 2
    assert popen.cmds == []
    assert not (tmp_path / "out").exists()
    assert "rgb" in err
    for kind in SENSORS:
        assert kind in err, (kind, err)


def _keep_names():
    from rsforge.run_all_analysis import keep_choices
    return keep_choices()


@pytest.mark.parametrize("keep, needle, lists", [
    (["dvs"], "names no output", None),
    (["dvs/"], "names no output", None),
    (["radar/x"], "unknown lane 'radar'", "lanes"),
    (["flow/frames"], "lane 'flow' has no output selection", "lanes"),
    (["dvs/polarity_frame", "dvs/ghost_trail"], "unknown dvs output 'ghost_trail'",
     "dvs"),
    (["segmentation/instances"], "unknown segmentation output 'instances'",
     "segmentation"),
])
def test_keep_refuses_a_bad_selection_before_any_lane(tmp_path, monkeypatch,
                                                      capsys, keep, needle, lists):
    capture = _rig(tmp_path / "cap")
    popen, _, err, code = _run_recorded(monkeypatch, capsys, capture,
                                        "-o", str(tmp_path / "out"),
                                        "--keep", *keep)
    assert code == 2
    assert popen.cmds == []
    assert not (tmp_path / "out").exists()
    assert needle in err, err
    # The refusal names what IS valid: the lanes with a selection, or the
    # lane's own outputs.
    if lists == "lanes":
        assert "dvs, segmentation" in err, err
    elif lists:
        valid = [n.split("/", 1)[1] for n in _keep_names()
                 if n.startswith(lists + "/")]
        assert valid and all(v in err for v in valid), err


def test_keep_refuses_a_lane_both_kept_and_skipped(tmp_path, monkeypatch, capsys):
    capture = _rig(tmp_path / "cap")
    popen, _, err, code = _run_recorded(monkeypatch, capsys, capture,
                                        "-o", str(tmp_path / "out"),
                                        "--keep", "dvs/polarity_frame",
                                        "--skip-lanes", "dvs")
    assert code == 2
    assert popen.cmds == []
    assert "dvs" in err and "--skip-lanes" in err and "--keep" in err, err


@pytest.mark.parametrize("outputs", ["primary", "full"])
def test_keep_replaces_the_kept_lanes_flags_only(tmp_path, monkeypatch, capsys,
                                                 outputs):
    capture = _rig(tmp_path / "cap")
    out = tmp_path / "out"
    popen, _, _, code = _run_recorded(
        monkeypatch, capsys, capture, "-o", str(out), "--outputs", outputs,
        "--keep", "segmentation/frames/instance", "dvs/polarity_frame",
        "segmentation/frames/class", "dvs/polarity_frame")
    assert code == 0
    by_cmd = {c[0]: c for c in popen.cmds}

    dvs = by_cmd["dvs-analysis"]
    assert dvs[-3:] == ["--individual", "--only", "polarity_frame"]
    for flag in ("--summary", "--ghost", "--all-outputs"):
        assert flag not in dvs, flag
    seg = by_cmd["segmentation-analysis"]
    # The lane's own order, whatever order --keep was typed in.
    assert seg[-2:] == ["--only", "frames/class,frames/instance"]
    assert "--instance-outputs" not in seg
    # The common flags are kept.
    for c in (dvs, seg):
        assert "-w" in c and "--quiet" in c and "--start-frame" in c

    # Lanes not named run exactly as without --keep.
    from rsforge.run_all_analysis import build_cmd as bc
    thermal_dir = str(capture / "Session" / "BP_Rig" / "ThermalSensor")
    w = by_cmd["thermal-analysis"][by_cmd["thermal-analysis"].index("-w") + 1]
    assert by_cmd["thermal-analysis"] == bc(SENSORS["thermal"], thermal_dir,
                                            str(out / "thermal"), w, "150",
                                            False, True, outputs)

    data = json.loads((out / "run_manifest.json").read_text())
    assert data["keep"] == {"dvs": ["polarity_frame"],
                            "segmentation": ["frames/class", "frames/instance"]}


def test_a_repeated_skip_lanes_adds_up(tmp_path, monkeypatch, capsys):
    # `--skip-lanes imu --skip-lanes dvs` is both, never just the last one.
    capture = _rig(tmp_path / "cap")
    out = tmp_path / "out"
    popen, _, _, code = _run_recorded(monkeypatch, capsys, capture, "-o", str(out),
                                      "--skip-lanes", "imu", "--skip-lanes", "dvs")
    assert code == 0
    assert [c[0] for c in popen.cmds] == ["segmentation-analysis",
                                          "thermal-analysis"]
    data = json.loads((out / "run_manifest.json").read_text())
    assert data["skip_lanes"] == ["dvs", "imu"]
    assert sorted(e["kind"] for e in data["lanes_skipped"]) == ["dvs", "imu"]
    assert data["lanes_planned"] == 2


def test_a_repeated_keep_adds_up(tmp_path, monkeypatch, capsys):
    capture = _rig(tmp_path / "cap")
    out = tmp_path / "out"
    popen, _, _, code = _run_recorded(monkeypatch, capsys, capture, "-o", str(out),
                                      "--keep", "segmentation/frames/class",
                                      "--keep", "segmentation/sequence")
    assert code == 0
    seg = next(c for c in popen.cmds if c[0] == "segmentation-analysis")
    assert seg[-2:] == ["--only", "frames/class,sequence"]
    data = json.loads((out / "run_manifest.json").read_text())
    assert data["keep"] == {"segmentation": ["frames/class", "sequence"]}


def test_importing_run_all_imports_no_lane():
    """rsviewer_provider imports this module on every discover() and promises it
    costs only stdlib + rsforge.common; the keep tables load their lane's names
    when a keep is first asked for, not at import."""
    import subprocess
    probe = ("import sys, rsforge.run_all_analysis; "
             "print(sorted(m for m in sys.modules if m.startswith("
             "('rsforge.dvs', 'rsforge.segmentation'))))")
    got = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                         text=True, check=True).stdout.strip()
    assert got == "[]", f"importing run_all_analysis loaded lane modules: {got}"


def test_both_switches_list_their_values_in_help(monkeypatch, capsys):
    from rsforge import run_all_analysis
    monkeypatch.setattr(sys, "argv", ["run-all", "--help"])
    with pytest.raises(SystemExit):
        run_all_analysis.main()
    text = " ".join(capsys.readouterr().out.split())
    assert "--skip-lanes" in text and "--keep" in text
    for kind in SENSORS:
        assert kind in text, kind
    names = _keep_names()
    assert "dvs/polarity_frame" in names
    assert "segmentation/frames/class" in names
    assert "segmentation/_summary.png" in names
    for name in names:
        assert name in text, name


# ---------------------------------------------------------------------------
# The byte proof: --keep renders the kept outputs exactly as a default run
# ---------------------------------------------------------------------------
#
# Real lanes, real subprocesses, on committed fixtures copied into tmp: DVS and
# the planar camera from SimpleScene, and SeriesMultiComponent's segmentation
# sensor (the one fixture with an actor of several components, so frames/actor
# exists in the default run and its ABSENCE under --keep means something).

from pathlib import Path

_FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
_BYTE_SENSORS = {
    "DVSSensor": _FIX / "SimpleScene/SensorSystem/BP_TestSensor/DVSSensor",
    "SceneCaptureSensor":
        _FIX / "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureSensor",
    "SemanticSegmentationSensor":
        _FIX / ("SeriesMultiComponent/SensorSystem/BP_EventSensor/"
                "SemanticSegmentationSensor"),
}


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _sub(tree, prefix):
    return {k: v for k, v in tree.items() if k.startswith(prefix + "/")}


@pytest.fixture(scope="module")
def keep_runs(tmp_path_factory):
    import shutil
    from rsforge import run_all_analysis

    root = tmp_path_factory.mktemp("keep_bytes")
    rig = root / "cap" / "SensorSystem" / "BP_TestSensor"
    for name, src in _BYTE_SENSORS.items():
        shutil.copytree(src, rig / name)

    # The lanes are console scripts beside this interpreter.
    env_path = os.pathsep.join([str(Path(sys.executable).parent),
                                os.environ.get("PATH", "")])
    runs = {}
    for tag, extra in (("A", []),
                       ("B", ["--keep", "dvs/polarity_frame",
                              "segmentation/frames/class",
                              "segmentation/frames/instance",
                              "--skip-lanes", "scenecapture"])):
        out = root / tag
        mp = pytest.MonkeyPatch()
        mp.setenv("PATH", env_path)
        mp.setattr(sys, "argv", ["run-all", str(root / "cap"), "-q", "-w", "2",
                                 "-o", str(out), *extra])
        try:
            run_all_analysis.main()
        except SystemExit as e:
            assert not e.code, f"run {tag} exited {e.code}"
        finally:
            mp.undo()
        runs[tag] = out
    return runs


def test_keep_bytes_the_fixture_can_express_the_difference(keep_runs):
    a = _tree(keep_runs["A"])
    # Everything asserted absent in B is present in A.
    for prefix in ("dvs/polarity_frame", "dvs/time_surface", "dvs/ghost_trail",
                   "dvs/summary", "segmentation/frames/class",
                   "segmentation/frames/instance", "segmentation/frames/actor",
                   "segmentation/sequence", "scenecapture"):
        assert _sub(a, prefix), prefix
    for f in ("dvs/_summary.json", "dvs/_summary.png",
              "segmentation/_summary.png", "segmentation/_summary.json"):
        assert f in a, f


def test_keep_writes_the_kept_outputs_byte_identical(keep_runs):
    a, b = _tree(keep_runs["A"]), _tree(keep_runs["B"])
    for prefix in ("dvs/polarity_frame", "segmentation/frames/class",
                   "segmentation/frames/instance"):
        ka, kb = _sub(a, prefix), _sub(b, prefix)
        assert ka.keys() == kb.keys(), prefix
        assert "_frame_manifest.json" in {k.rsplit("/", 1)[1] for k in kb}, prefix
        differ = [k for k in ka if ka[k] != kb[k]]
        assert not differ, f"kept files differ from the default run: {differ}"


def test_keep_drops_everything_it_did_not_name(keep_runs):
    b = _tree(keep_runs["B"])
    lane_files = {k for k in b if "/" in k}
    allowed = (set(_sub(b, "dvs/polarity_frame"))
               | set(_sub(b, "segmentation/frames/class"))
               | set(_sub(b, "segmentation/frames/instance"))
               | {"segmentation/_summary.json"})
    assert lane_files == allowed, sorted(lane_files - allowed)
    assert "segmentation/_summary.json" in b
    assert not (keep_runs["B"] / "scenecapture").exists()
    top = sorted(p.name for p in keep_runs["B"].iterdir())
    assert top == ["dvs", "run_log.txt", "run_manifest.json", "segmentation"], top


def test_keep_run_manifest(keep_runs):
    data = json.loads((keep_runs["B"] / "run_manifest.json").read_text())
    assert data["status"] == "complete" and data["success"] is True
    assert data["lanes_planned"] == len(data["lanes"]) == 2
    assert data["lanes_skipped"] == [
        {"actor": "BP_TestSensor", "kind": "scenecapture",
         "label": "SceneCapture", "reason": "by request"}]
    assert data["keep"] == {"dvs": ["polarity_frame"],
                            "segmentation": ["frames/class", "frames/instance"]}
