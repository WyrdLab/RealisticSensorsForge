#!/usr/bin/env python3
"""
Run all sensor analysis pipelines for a RealisticSensors capture.

Usage:
    uv run rsforge run-all <capture_dir>
    uv run rsforge run-all <capture_dir> -o results/
    uv run rsforge run-all <capture_dir> -w 8 --light
    uv run rsforge run-all <capture_dir> -q
    uv run rsforge run-all <capture_dir> --skip-lanes scenecapture
    uv run rsforge run-all <capture_dir> --keep dvs/polarity_frame segmentation/frames/class

Writes a durable run record into the output directory alongside the lane
outputs: run_log.txt (the full console output, teed) and run_manifest.json
(what was run — commands, effective flags, per-lane OK/FAIL + timings, the
lanes skipped by request and the outputs kept).

``--skip-lanes KIND ...`` leaves every discovered sensor of those kinds unrun;
the manifest lists each under ``lanes_skipped`` with ``"reason": "by request"``,
and it neither counts as planned nor fails the run. ``--keep LANE/OUTPUT ...``
makes a named lane render ONLY the named outputs, each named by its path under
the lane's output folder (``dvs/polarity_frame``, ``segmentation/frames/class``);
the valid names are each lane's ``keep`` entry in ``SENSORS``.
"""

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from typing import TextIO

from rsforge.common.parallel import available_cpus, resolve_workers
from rsforge.common.sensor_discovery import actor_names, discover_sensors

#: Leave one of the process's OWN CPUs for the machine — the allocation, not the
#: machine's core count (see :func:`~rsforge.common.parallel.available_cpus`).
MAX_WORKERS = max(available_cpus() - 1, 1)


def _default_workers() -> int:
    """Return the shared heuristic, capped so run-all leaves a core for the machine.

    Derived from :func:`~rsforge.common.parallel.resolve_workers` rather than
    restating it: this file used to carry its own ``cpu_count // 4``, so the
    2026-08-13 bump to ``// 2`` had to be made in two places and either could
    have been missed. ``MAX_WORKERS`` is the only thing run-all adds, and it is
    passed as the item-count bound — the real item count (sensor instances) is
    not known at argument-parse time, and no run needs more workers than that
    cap allows anyway.
    """
    return resolve_workers(MAX_WORKERS)

# Directories between "still scanning" lines during sensor discovery. High
# enough that an ordinary capture never emits one.
SCAN_HEARTBEAT_EVERY = 5000

# ============================================================================
# Per-sensor configuration
# ============================================================================
# One entry per canonical sensor KIND (as classified by
# common.sensor_discovery from each sensor_config.json's sensor_type — NOT by
# folder name). Sensors are located by structure (a dir with sensor_config.json)
# at any depth, so run-all works whether pointed at a session root, a
# controller/group folder, an actor dir, or a single sensor dir.
#
#   name        Display name for summary output
#   command     Console entry point command name
#   output      Output subdirectory name
#   subcommand  Optional subcommand after command (e.g. "viz", "run")
#   src_subdir  Optional subdirectory appended to source path
#   warmup_start  True: pass --start-frame = the sensor's first frame number on
#               disk + its declared `warmup_frames` (see warmup_start_frame).
#               Absent: no flag.
#   extra       Additional CLI flags specific to this sensor (the "full" set)
#   extra_primary  Optional cheaper flag set used by --outputs primary.
#               Omit it when a lane has nothing expensive to gate — most lanes
#               emit one fixed set, so primary and full are the same run.
#               Present and EMPTY when the lane's expensive stage is opt-in and
#               only `full` should turn it on (segmentation) — build_cmd
#               branches on the KEY, so omitting it would send `extra`.
#   keep        Optional: the lane can render a named subset of its outputs
#               (run-all --keep LANE/OUTPUT). `outputs` is a cached loader
#               returning a map from each selectable output, named by its path
#               under the lane's output folder exactly as written on disk, to
#               the value the lane's own flag takes for it. It is a loader,
#               not the map, so importing this module never imports a lane:
#               rsviewer_provider imports it on every discover() and states
#               that it pulls in only stdlib and rsforge.common. `flags` builds
#               the lane's flags from those
#               values (in `outputs` order). Under --keep these flags REPLACE
#               the profile's extra/extra_primary for that lane — the profile
#               flags turn on outputs the keep did not name — so for a kept
#               lane --keep wins over --outputs full. The common flags and
#               --start-frame are sent as usual.
#
# --outputs primary (the default) exists because the cost of a run is decided
# almost entirely by how much each lane is asked to RENDER, not by how much
# data it reads. Profiled on a 640x480 DVS capture at ~83k events/frame, the 13
# visualizers cost ~2630 ms/frame; the validation (~549 ms) and ml (~708 ms)
# categories are a timestamp diagnostic and ML tensor previews respectively —
# neither is everyday inspection, and both were running over every frame of a
# multi-thousand-frame capture. --outputs full restores everything.
#
# Common flags (-w, --dpi, --light, --quiet) are passed to all sensors.
#
# Start frame rationale (RS ADR-0034 "Coverage", 2026-09-25): a camera sensor
# writes every session frame, first to last, and declares in its
# sensor_config.json how many leading frames are written but may be unsettled or
# missing a channel (`warmup_frames`; which channel in `warmup_channels`). The
# declaration is a COUNT from the session's first frame, so each camera lane
# starts at ITS sensor's first frame on disk plus that count: thermal (Material)
# and flow skip their first frame, RGB and DVS keep it. A capture older than the
# key declares nothing and starts at its first frame (old data is read, never
# special-cased). This replaced a uniform start at frame 2, which read RS's
# `async_warmup_frames` — readback latency, not absent or unsettled frames.
# imu and lidar take no --start-frame here.

@functools.cache
def _dvs_keep_outputs():
    """Return ``{viz folder: --only value}`` from the DVS visualizer registry."""
    from rsforge.dvs.visualizers import VISUALIZERS
    return {name: name for name in VISUALIZERS}


@functools.cache
def _segmentation_keep_outputs():
    """Return ``{output path: --only value}`` from the segmentation lane."""
    from rsforge.segmentation.pipeline import SELECTABLE_OUTPUTS
    return {path: path for path in SELECTABLE_OUTPUTS}


SENSORS = {
    # Kept DVS outputs are visualizer folders (<vizname>/ under --individual
    # and the default non-flat layout); --only renders exactly those, and
    # leaving out --summary and --ghost drops the summary files and the ghost
    # trail. The lane writes a frame manifest into every folder it made.
    "dvs": dict(name="DVS",
                command="dvs-analysis", output="dvs",
                subcommand="viz", src_subdir="raw",
                warmup_start=True, extra=["--all-outputs"],
                extra_primary=["--individual", "--summary", "--ghost"],
                keep=dict(outputs=_dvs_keep_outputs,
                          flags=lambda names: ["--individual", "--only",
                                               ",".join(names)])),

    "flow": dict(name="Optical Flow",
                 command="flow-analysis", output="optical_flow",
                 warmup_start=True),

    # imu is a sequential time-series lane: it rejects -w>1 (and has no
    # per-frame start_frame), so gate the shared -w flag off for it.
    "imu": dict(name="IMU",
                command="imu-analysis", output="imu", workers=False),

    # The per-instance stage (millions of PNGs, the run's memory peak) is
    # OPT-IN at the lane since 2026-08-25, so `full` is what opts in and
    # `primary` gets an EMPTY extra_primary — present, not omitted, because
    # build_cmd branches on the key's presence: omitting it would send `extra`
    # (and the expensive stage) under both profiles, which is the 2026-08-24
    # defect this lane already had once. See segmentation/pipeline.py's gate
    # for the measured cost.
    #
    # The lane's --only names its outputs by the same on-disk paths, so its
    # keep map is the identity; _summary.json is written on every run and the
    # per-instance stage is not passed under --keep.
    "segmentation": dict(name="Segmentation",
                         extra=["--instance-outputs"], extra_primary=[],
                         command="segmentation-analysis", output="segmentation",
                         warmup_start=True,
                         keep=dict(outputs=_segmentation_keep_outputs,
                                   flags=lambda names: ["--only",
                                                        ",".join(names)])),

    # --animate is lidar's expensive output; the rest are cheap.
    "lidar": dict(name="LiDAR",
                  command="lidar-analysis", output="lidar",
                  subcommand="run",
                  extra=["--colorize", "--world", "--per-sweep",
                         "--report", "--animate"],
                  extra_primary=["--colorize", "--world", "--per-sweep",
                                 "--report"]),

    "thermal": dict(name="Thermal",
                    command="thermal-analysis", output="thermal",
                    warmup_start=True),

    "depth": dict(name="Depth",
                  command="depth-analysis", output="depth",
                  warmup_start=True),

    "scenecapture": dict(name="SceneCapture",
                         command="scenecapture-analysis", output="scenecapture",
                         warmup_start=True),

    "scenecapturecube": dict(name="SceneCaptureCube",
                             command="scenecapturecube-analysis",
                             output="scenecapturecube", warmup_start=True),
}


# ============================================================================
# Helpers
# ============================================================================

def tee(log: TextIO, msg: str = ""):
    """Print to the console and append to the run log.

    Parameters
    ----------
    log : TextIO
        The open run log; flushed after the write.
    msg : str
        The line. Default ``""``.
    """
    print(msg)
    log.write(msg + "\n")
    log.flush()


def run_cmd(label: str, cmd: list[str], env: dict[str, str], log: TextIO):
    """Run a subprocess, tee its output to the run log, return (ok, seconds).

    stderr is merged into stdout and streamed line by line. A command that
    cannot start (``OSError``) is logged as FAILED, not raised.

    Parameters
    ----------
    label : str
        The lane's display name, in the banner.
    cmd : list[str]
        The command.
    env : dict[str, str]
        The child's environment.
    log : TextIO
        The open run log.

    Returns
    -------
    tuple
        ``(ok, seconds)``: True for exit status 0, and the wall time.
    """
    tee(log, f"\n{'='*60}\n  {label}\n  {' '.join(cmd)}\n{'='*60}\n")
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                text=True, errors="replace")
    # OSError, not just FileNotFoundError: a missing command surfaces as
    # PermissionError under WSL when Windows-mounted PATH entries are probed.
    except OSError as e:
        tee(log, f"  FAILED: {e}")
        return False, time.time() - t0
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
        log.flush()
    ok = proc.wait() == 0
    if not ok:
        tee(log, f"  FAILED: exit code {proc.returncode}")
    return ok, time.time() - t0


def write_run_manifest(manifest_path: str, payload: dict):
    """Write ``run_manifest.json`` atomically (temp file + ``os.replace``).

    Called after every lane rather than once at the end, so a run that does not
    finish still leaves a machine-readable record of which lanes did. The module
    docstring already promised a *durable* run record; before this it existed
    only when the run completed, which is the opposite of when it is wanted.

    Atomic because the run can be killed DURING the write, and a half-written
    JSON file is worse than none — it is unparseable and it has replaced the
    previous good one. ``os.replace`` is atomic on POSIX and on Windows.

    Note there is deliberately no "interrupted" status: a run reaped by SIGKILL
    (or SIGTERM, whose default handler skips ``finally`` blocks) gets no chance
    to write one. Terminal status is therefore recorded by its ABSENCE — a
    manifest still saying ``running`` is a run that did not finish.

    Parameters
    ----------
    manifest_path : str
        The manifest's path; ``<path>.tmp`` is the temp file.
    payload : dict
        The manifest, written as indented JSON.
    """
    tmp = f"{manifest_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, manifest_path)


def declared_warmup_frames(sensor_dir: str):
    """Read the sensor's declared `warmup_frames` (RS ADR-0034 "Coverage").

    It is a COUNT of leading session frames, not a frame number. 0 when the
    config predates the key, cannot be read, is not a JSON object, or the value
    is not an int >= 0 — never a guess.

    Parameters
    ----------
    sensor_dir : str
        The sensor directory (holds ``sensor_config.json``).

    Returns
    -------
    int
        The declared count, or 0.
    """
    try:
        with open(os.path.join(sensor_dir, "sensor_config.json"),
                  encoding="utf-8-sig") as f:
            value = json.load(f).get("warmup_frames", 0)
    except (OSError, ValueError, AttributeError, TypeError):
        return 0
    # type(), not isinstance: a JSON `true` is a Python bool, which isinstance counts as int.
    return value if type(value) is int and value >= 0 else 0


def lowest_frame_on_disk(sensor_dir: str):
    """Find the sensor's first frame NUMBER.

    That is the lowest `metadata/NNNNNN.json` stem, else the lowest numeric
    file stem in any of its subfolders; 0 when it has none. A sensor's first
    frame need not be 0: a sensor that joins a running recording starts at the
    recording's frame number of that moment, and OLD recordings may start at
    another number altogether (RS had `start_recording(start_frame_number=k)`;
    it no longer has it, so a new recording starts numbering at 0).

    Parameters
    ----------
    sensor_dir : str
        The sensor directory.

    Returns
    -------
    int
        The lowest frame number found, or 0.
    """
    def stems(folder):
        try:
            with os.scandir(folder) as it:
                return [int(e.name.split(".", 1)[0]) for e in it
                        if e.is_file() and e.name.split(".", 1)[0].isdigit()]
        except OSError:
            return []

    found = stems(os.path.join(sensor_dir, "metadata"))
    if not found:
        try:
            with os.scandir(sensor_dir) as it:
                subdirs = [e.path for e in it if e.is_dir()]
        except OSError:
            subdirs = []
        for d in subdirs:
            found.extend(stems(d))
    return min(found) if found else 0


def warmup_start_frame(sensor_dir: str):
    """Compute the first frame number a camera lane should analyse.

    That is the sensor's first frame on disk plus its declared warm-up count.

    Parameters
    ----------
    sensor_dir : str
        The sensor directory.

    Returns
    -------
    int
        :func:`lowest_frame_on_disk` + :func:`declared_warmup_frames`.
    """
    return lowest_frame_on_disk(sensor_dir) + declared_warmup_frames(sensor_dir)


def keep_choices():
    """List every ``--keep`` value run-all accepts, in ``SENSORS`` order.

    Returns
    -------
    list[str]
        ``LANE/OUTPUT`` for each lane with a ``keep`` entry and each output in
        it, e.g. ``dvs/polarity_frame``, ``segmentation/frames/class``.
    """
    return [f"{kind}/{output}" for kind, lane in SENSORS.items()
            if "keep" in lane for output in lane["keep"]["outputs"]()]


def parse_keep(values: list[str], skip: list[str]):
    """Validate ``--keep`` and group it by lane.

    Run before any lane starts, so a bad selection refuses the whole run rather
    than failing one lane after the others have spent their time.

    Parameters
    ----------
    values : list[str]
        The ``--keep`` values, each ``LANE/OUTPUT`` where LANE is a ``SENSORS``
        kind and OUTPUT a path under that lane's output folder. A repeated
        value counts once.
    skip : list[str]
        The ``--skip-lanes`` kinds; a lane both kept and skipped is refused.

    Returns
    -------
    dict[str, list[str]]
        ``{kind: [output, ...]}``, lanes and outputs in ``SENSORS`` order;
        empty when ``values`` is.

    Raises
    ------
    ValueError
        For a value that names no output, an unknown lane, a lane with no
        output selection, an output the lane cannot select (the message lists
        the ones it can), or a lane that is also in ``skip``.
    """
    selectable = [kind for kind, lane in SENSORS.items() if "keep" in lane]
    named: dict[str, set[str]] = {}
    for value in values:
        kind, _, output = value.partition("/")
        if not kind or not output:
            raise ValueError(f"--keep {value!r} names no output: write it as "
                             f"LANE/OUTPUT, e.g. {keep_choices()[0]}")
        if kind not in SENSORS:
            raise ValueError(f"--keep {value!r}: unknown lane {kind!r}. Lanes "
                             f"with an output selection: {', '.join(selectable)}")
        if kind not in selectable:
            raise ValueError(f"--keep {value!r}: lane {kind!r} has no output "
                             f"selection. Lanes with one: {', '.join(selectable)}")
        valid = SENSORS[kind]["keep"]["outputs"]()
        if output not in valid:
            raise ValueError(f"--keep {value!r}: unknown {kind} output "
                             f"{output!r}. Valid: {', '.join(valid)}")
        named.setdefault(kind, set()).add(output)
    both = [kind for kind in named if kind in skip]
    if both:
        raise ValueError(f"lane(s) {', '.join(both)} both kept (--keep) and "
                         "skipped (--skip-lanes); name each lane in one")
    return {kind: [o for o in SENSORS[kind]["keep"]["outputs"]() if o in named[kind]]
            for kind in SENSORS if kind in named}


def build_cmd(sensor: dict, src: str, out: str, workers: str, dpi: str,
              light: bool, quiet: bool, outputs: str = "primary",
              keep: list[str] | None = None):
    """Build the subprocess command list from sensor config + global flags.

    ``src`` is the sensor's own directory (the one holding sensor_config.json).
    Each common flag is left out when the lane's entry sets its key
    (``workers``, ``dpi``, ``light``, ``quiet``) to False.

    Parameters
    ----------
    sensor : dict
        The lane's ``SENSORS`` entry.
    src : str
        The sensor directory; the lane's ``src_subdir`` is appended to it.
    out : str
        The lane's output directory (``-o``).
    workers : str
        ``-w``, sent unless empty.
    dpi : str
        ``--dpi``, sent unless empty.
    light : bool
        Send ``--light``.
    quiet : bool
        Send ``--quiet``.
    outputs : str
        ``primary`` sends the lane's ``extra_primary`` when it has the key,
        anything else its ``extra``. Default ``primary``.
    keep : list[str] | None
        The lane's kept outputs (paths under its output folder, from
        :func:`parse_keep`). When given, the lane's ``keep`` flags replace
        the profile's extra flags, so ``outputs`` is not read. Default None.

    Returns
    -------
    list[str]
        The command: lane command, subcommand, source, ``-o``, an optional
        ``--start-frame``, the common flags, the extra flags.
    """
    cmd = [sensor["command"]]

    if sensor.get("subcommand"):
        cmd.append(sensor["subcommand"])

    # Source path (optionally with subdir appended)
    src_path = src
    if sensor.get("src_subdir"):
        src_path = os.path.join(src, sensor["src_subdir"])
    cmd.append(src_path)

    cmd.extend(["-o", out])

    # Per-sensor start frame: the sensor's first frame plus its own warm-up declaration.
    if sensor.get("warmup_start"):
        cmd.extend(["--start-frame", str(warmup_start_frame(src))])

    # Common flags (each gated by per-sensor config, default True)
    if sensor.get("workers", True) and workers:
        cmd.extend(["-w", workers])
    if sensor.get("dpi", True) and dpi:
        cmd.extend(["--dpi", dpi])
    if sensor.get("light", True) and light:
        cmd.append("--light")
    if sensor.get("quiet", True) and quiet:
        cmd.append("--quiet")

    # Sensor-specific extra flags, per the requested output profile. A lane
    # with no extra_primary has nothing expensive to gate, so both profiles
    # give it the same run. A kept lane takes its keep flags INSTEAD: the
    # profile's flags would turn on outputs the keep did not name.
    if keep:
        table = sensor["keep"]
        values = table["outputs"]()
        cmd.extend(table["flags"]([values[o] for o in keep]))
    elif outputs == "primary" and "extra_primary" in sensor:
        cmd.extend(sensor["extra_primary"])
    else:
        cmd.extend(sensor.get("extra", []))

    return cmd


# ============================================================================
# Main
# ============================================================================

def main():
    """Run ``rsforge run-all``: every discovered sensor through its analysis lane.

    Sensors are found by structure under ``capture_dir`` (the output folder
    excluded), and each kind with a lane runs as a subprocess. The console
    output is teed to ``run_log.txt`` and ``run_manifest.json`` is rewritten
    after every lane. Exits 1 when no sensor is found or any lane fails, and
    2, before any lane starts, when ``--skip-lanes`` or ``--keep`` is refused
    (an unknown kind, lane or output, or a lane both kept and skipped). Both
    switches may be repeated; their values add up.
    """
    parser = argparse.ArgumentParser(
        description="Run all RealisticSensors analysis pipelines.")
    parser.add_argument("capture_dir",
                        help="Top-level capture output directory")
    parser.add_argument("-o", "--output",
                        help="Output directory (default: <capture_dir>/analysis_output)")
    parser.add_argument("-w", "--workers", type=int, default=_default_workers(),
                        help="Workers passed to each lane (default: half the "
                             "CPUs this process may use; capped at CPUs-1, and "
                             "a note says so when the cap binds).")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--light", action="store_true")
    parser.add_argument("--quiet", "-q", action="store_true")
    parser.add_argument("--outputs", choices=["primary", "full"],
                        default="primary",
                        help="How much each lane renders. 'primary' (default) "
                             "is the everyday set; 'full' is every output the "
                             "lane can produce. A lane named in --keep ignores "
                             "it.")
    parser.add_argument("--skip-lanes", nargs="+", action="extend", default=[],
                        metavar="KIND",
                        choices=list(SENSORS),
                        help="Do not run the sensors of these kinds. "
                             f"Kinds: {', '.join(SENSORS)}. run_manifest.json "
                             "lists each skipped sensor under lanes_skipped "
                             "(reason 'by request'); a skipped lane is neither "
                             "planned nor failed.")
    parser.add_argument("--keep", nargs="+", action="extend", default=[],
                        metavar="LANE/OUTPUT",
                        help="Make a lane render ONLY these outputs, each "
                             "named by its path under the lane's output "
                             f"folder. Valid: {', '.join(keep_choices())}. "
                             "For a kept lane these replace the --outputs "
                             "profile's flags (so --keep wins over --outputs "
                             "full): dvs gets --individual --only NAMES (no "
                             "summary, no ghost trail); segmentation gets "
                             "--only NAMES (its _summary.json is always "
                             "written; no --instance-outputs). Lanes not "
                             "named run as usual. A lane may not be both "
                             "kept and skipped.")
    args = parser.parse_args()
    skip = [kind for kind in SENSORS if kind in args.skip_lanes]
    try:
        keep = parse_keep(args.keep, skip)
    except ValueError as e:
        parser.error(str(e))

    # The cap is run-all's own: it leaves one of the process's CPUs for the
    # machine while several lanes run. Every LANE, by contrast, honours a -w
    # above the allocation and only warns — so clamping silently here made the
    # two behaviours read as one bug: a -w that comes back lower with nothing
    # printed looks like the flag being ignored. Not gated on --quiet: it is
    # about a flag the operator typed, and it is decided before the log opens
    # (so it goes to stderr; the teed "Workers:" line carries the effective
    # number into run_log.txt).
    if args.workers > MAX_WORKERS:
        print(f"  note: -w {args.workers} capped to {MAX_WORKERS} (CPUs this "
              f"process may use, minus one)", file=sys.stderr)
    args.workers = min(args.workers, MAX_WORKERS)
    capture = os.path.abspath(args.capture_dir)
    output = (os.path.abspath(args.output) if args.output
              else os.path.join(capture, "analysis_output"))
    os.makedirs(output, exist_ok=True)

    env = os.environ.copy()
    # run_cmd() gives each lane a PIPE for stdout, so the child sees a non-tty and
    # CPython switches from line- to block-buffering (~8 KB). Lane progress lines
    # then sit in that buffer and the run looks hung on long lanes (e.g. DVS
    # --all-outputs: ~5k figures, minutes of silence). Force the child to flush.
    env["PYTHONUNBUFFERED"] = "1"
    w = str(args.workers)
    dpi = str(args.dpi)
    light = args.light
    quiet = args.quiet

    log_path = os.path.join(output, "run_log.txt")
    manifest_path = os.path.join(output, "run_manifest.json")

    with open(log_path, "w", encoding="utf-8") as log:
        tee(log, f"Capture:  {capture}")
        tee(log, f"Output:   {output}")
        tee(log, f"Workers:  {args.workers}  DPI: {args.dpi}"
                 f"  Outputs: {args.outputs}"
                 f"{'  Light' if light else ''}{'  Quiet' if quiet else ''}")
        if skip:
            tee(log, f"Skip:     {', '.join(skip)} (by request)")
        if keep:
            tee(log, "Keep:     " + "  ".join(f"{kind}/{o}" for kind, outs
                                              in keep.items() for o in outs))

        # --- Discover sensors by structure (any entry level; classified by
        #     sensor_type, not folder name). Unclassifiable dirs warn + are skipped. ---
        #
        # Announce the scan and report it. Discovery walks the capture tree, and
        # before this there was nothing on stdout between the Workers: line and
        # Sensors: — on a large capture over a network share that is a long
        # stretch of silence which reads as a hang, and a run killed on that
        # belief is indistinguishable from one that crashed.
        tee(log, f"Scanning: {capture}")
        t_scan = time.time()
        scan = {"dirs": 0, "announced": 0}

        def scan_progress(dirs_scanned, found):
            scan["dirs"] = dirs_scanned
            # Heartbeat only once a tree is big enough to be worth reporting;
            # a small capture gets the completion line and nothing else.
            if dirs_scanned - scan["announced"] >= SCAN_HEARTBEAT_EVERY:
                scan["announced"] = dirs_scanned
                tee(log, f"  ...{dirs_scanned:,} directories, "
                         f"{found} sensor(s) so far")

        # Exclude our own output dir: it defaults to <capture>/analysis_output,
        # so it is INSIDE the tree being scanned, and on a re-run it holds every
        # frame the previous run rendered.
        instances = discover_sensors(capture, on_progress=scan_progress,
                                     exclude=[output])
        tee(log, f"Scanned:  {scan['dirs']:,} directories in "
                 f"{time.time() - t_scan:.1f}s")
        if not instances:
            tee(log, "\n  No sensors found (no sensor_config.json under the path).")
            tee(log, "  Point at a capture root, controller/group, actor, or sensor dir.")
            sys.exit(1)

        multi_actor = len(actor_names(instances)) > 1
        tee(log, f"Sensors:  {len(instances)} across {len(actor_names(instances))} actor(s)"
                 f"{' — output namespaced per actor' if multi_actor else ''}")

        def label_of(inst, lane):
            return f"{lane['name']} ({inst.actor})" if multi_actor else lane["name"]

        # --- Run each discovered sensor through its lane ---
        results = []   # (actor, kind, label, cmd, ok, seconds)
        # Skipped by request: known before any lane runs, so even a manifest
        # left at "running" says what was never going to run. Not planned, so
        # a run whose every other lane passed is complete and successful.
        skipped = [{"actor": i.actor, "kind": i.kind,
                    "label": label_of(i, SENSORS[i.kind]), "reason": "by request"}
                   for i in instances if i.kind in skip]
        planned = sum(1 for i in instances
                      if i.kind in SENSORS and i.kind not in skip)

        def save_manifest(status: str):
            """Rewrite the manifest with what is known so far.

            Parameters
            ----------
            status : str
                ``running``, or ``complete`` once every lane has run.
            """
            write_run_manifest(manifest_path, {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": status,          # "running" until the run completes
                "argv": sys.argv,
                "capture": capture,
                "output": output,
                "workers": args.workers,
                "outputs": args.outputs,
                "dpi": args.dpi,
                "light": light,
                "quiet": quiet,
                # Always written, empty when unused: the request, de-duplicated
                # and in SENSORS order (keep's outputs in each lane's order)...
                "skip_lanes": skip,
                "keep": keep,
                "lanes_planned": planned,
                "lanes": [
                    {"actor": actor, "kind": kind, "label": label,
                     "command": cmd, "ok": ok, "seconds": round(t, 1)}
                    for actor, kind, label, cmd, ok, t in results
                ],
                # ...and the sensors it left unrun. Distinct from a kind the
                # capture does not hold (absent here and from `lanes`) and
                # from a failed lane (in `lanes`, ok false).
                "lanes_skipped": skipped,
                # Guarded on status so a partial manifest can never read as a
                # successful run just because every lane that finished was OK.
                "success": (status == "complete"
                            and all(ok for _, _, _, _, ok, _ in results)),
            })

        # A record exists from before the first lane starts, so a run that dies
        # during lane 1 is still distinguishable from one that never began.
        save_manifest("running")

        for inst in instances:
            lane = SENSORS.get(inst.kind)
            if lane is None:
                tee(log, f"  [  --  ] {inst.kind} @ {inst.actor} "
                         "(no run-all lane for this kind, skipped)")
                continue
            if inst.kind in skip:
                tee(log, f"  [ SKIP ] {inst.kind} @ {inst.actor} "
                         "(skipped by request)")
                continue
            # FIXME: the output dir is keyed by kind (and actor, when there are
            # several) only, so two sensors of one kind on one actor (two depth
            # cameras, say) get the same -o: both lanes write into one folder,
            # the second over the first's files, and their manifest labels are
            # identical too ("Depth", "Depth").
            out = (os.path.join(output, inst.actor, lane["output"]) if multi_actor
                   else os.path.join(output, lane["output"]))
            os.makedirs(out, exist_ok=True)
            cmd = build_cmd(lane, str(inst.path), out, w, dpi, light,
                            quiet, args.outputs, keep.get(inst.kind))
            label = label_of(inst, lane)
            ok, t = run_cmd(label, cmd, env, log)
            results.append((inst.actor, inst.kind, label, cmd, ok, t))
            save_manifest("running")

        # --- Summary ---
        tee(log, f"\n{'='*60}\n  SUMMARY\n{'='*60}")
        for actor, kind, label, cmd, ok, t in results:
            tee(log, f"  [{'  OK  ' if ok else 'FAIL '}] {label:<32} {t:.1f}s")
        for entry in skipped:
            tee(log, f"  [ SKIP ] {entry['label']:<32} (skipped by request)")
        found_kinds = ({kind for _, kind, _, _, _, _ in results}
                       | {entry["kind"] for entry in skipped})
        for kind, lane in SENSORS.items():
            if kind not in found_kinds:
                tee(log, f"  [ SKIP ] {lane['name']} (not present)")

        save_manifest("complete")

        tee(log, f"\n  Output:   {output}")
        tee(log, f"  Log:      {log_path}")
        tee(log, f"  Manifest: {manifest_path}")

    if any(not ok for _, _, _, _, ok, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
