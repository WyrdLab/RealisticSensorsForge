"""Write a capture tree in the RS ADR-0034 capture-time form.

The committed fixtures (tests/fixtures/captures, 524 metadata/TrackedActors
files) were recorded before ADR-0034: per-frame records carry ``timestamp_ns``
/ ``world_time`` / ``delta_time``. They stay committed as they are — they are
the proof that ``common.capture_reader.capture_window`` still reads an old
capture. This module derives the NEW form of the same capture, so every lane
test can also run on a capture no old field survives in:

* sensor metadata: ``capture_start_ns`` / ``capture_end_ns`` (exact ints);
  instant sensors end == start == the frame's render instant; DVS and IMU a
  WINDOW previous render -> this render: ``end`` = this frame's render instant
  and ``start`` = the previous frame's, both taken from the INSTANT peers of
  the same capture (plan §1 3b: ``capture_end_ns`` is the join key, identical
  for every sensor of one frame);
* ``TrackedActors/``: ``capture_start_ns == capture_end_ns`` == the same
  frame's render instant;
* ``imu_data.csv``: columns ``capture_start_ns,capture_end_ns,accel_x..``;
* ``timestamp_ns``, ``world_time``, ``delta_time`` are REMOVED everywhere.

The arithmetic is written out here, independently of the shim, on purpose: a
converter that called ``capture_window`` would make "the new form reads the
same as the old" true by construction. Old writer (RS ``SensorTimingTypes.h``
``FromWorldTime`` at cd1fff2): sensor ``timestamp_ns = start + int(dt*1e9)``,
TrackedActors ``timestamp_ns = start``.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

OLD_KEYS = ("timestamp_ns", "world_time", "delta_time")
WINDOW_TYPES = {"ESensorType::DVSCamera", "ESensorType::IMU"}


def _step_ns(delta_time: float) -> int:
    return int(float(delta_time) * 1e9)


def _sensor_type(sensor_dir: Path) -> str:
    cfg = sensor_dir / "sensor_config.json"
    if not cfg.is_file():
        return ""
    return json.loads(cfg.read_text()).get("sensor_type", "")


def _strip_old(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in OLD_KEYS}


def _instant(rec: dict) -> int:
    """An old sensor record's render instant, by the old writer's rule."""
    return int(rec["timestamp_ns"]) - _step_ns(rec["delta_time"])


def _new_sensor_record(rec: dict, frame: int, windowed: bool,
                       peers: dict) -> dict:
    """``peers`` maps frame -> render instant from the capture's INSTANT
    sensors. A window's end is this frame's instant and its start the previous
    frame's — NOT its own old stamp minus its own delta_time: the committed
    SimpleScene DVS fixture carries delta_time 0.049999997 against its peers'
    0.050000001, which puts its own conversion 3 ns off the frame's instant."""
    own = _instant(rec)
    if not windowed:
        start = end = own
    else:
        end = peers.get(frame, own)
        start = peers.get(frame - 1, end - _step_ns(rec["delta_time"]))
    out = {"frame": rec.get("frame"), "capture_start_ns": start,
           "capture_end_ns": end}
    out.update(_strip_old(rec))
    return out


def _new_tracked_record(rec: dict) -> dict:
    t = int(rec["timestamp_ns"])
    out = {"frame": rec.get("frame"), "capture_start_ns": t, "capture_end_ns": t}
    out.update(_strip_old(rec))
    return out


def _convert_imu_csv(sensor_dir: Path) -> None:
    path = sensor_dir / "imu_data.csv"
    metas = sorted((sensor_dir / "metadata").glob("*.json"))
    step = _step_ns(json.loads(metas[0].read_text())["delta_time"])
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    assert header[0] == "timestamp_ns", header
    out = [["capture_start_ns", "capture_end_ns", *header[1:]]]
    prev = None
    for r in body:
        this = int(r[0]) - step
        # a window previous sample -> this one (the first has no previous
        # sample in the file: one nominal step back)
        start = this - step if prev is None else prev
        out.append([str(start), str(this), *r[1:]])
        prev = this
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(out)


def convert_tree(src: Path, dst: Path) -> Path:
    """Copy ``src`` to ``dst`` and rewrite every per-frame record in it to the
    ADR-0034 form. Returns ``dst``. Asserts no old key survives."""
    src, dst = Path(src), Path(dst)
    shutil.copytree(src, dst)
    meta_dirs = [d for d in sorted(dst.rglob("metadata")) if d.is_dir()]

    # Pass 1: each capture's render instant per frame, from its INSTANT
    # sensors (a capture = the dir holding the actor dirs, beside TrackedActors).
    peers: dict = {}
    for meta_dir in meta_dirs:
        sensor_dir = meta_dir.parent
        if _sensor_type(sensor_dir) in WINDOW_TYPES:
            continue
        cap = peers.setdefault(sensor_dir.parent.parent, {})
        for f in meta_dir.glob("*.json"):
            t = _instant(json.loads(f.read_text()))
            assert cap.setdefault(int(f.stem), t) == t, \
                f"instant sensors disagree on frame {f.stem}: {f}"

    for meta_dir in meta_dirs:
        sensor_dir = meta_dir.parent
        windowed = _sensor_type(sensor_dir) in WINDOW_TYPES
        cap = peers.get(sensor_dir.parent.parent, {})
        if (sensor_dir / "imu_data.csv").is_file():
            _convert_imu_csv(sensor_dir)      # reads delta_time: before metadata
        for f in meta_dir.glob("*.json"):
            rec = json.loads(f.read_text())
            f.write_text(json.dumps(
                _new_sensor_record(rec, int(f.stem), windowed, cap), indent=2))
    for ta_dir in dst.rglob("TrackedActors"):
        for f in ta_dir.glob("*.json"):
            rec = json.loads(f.read_text())
            f.write_text(json.dumps(_new_tracked_record(rec), indent=2))
    leftovers = [str(f) for f in dst.rglob("*.json")
                 if f.parent.name in ("metadata", "TrackedActors")
                 and any(k in json.loads(f.read_text()) for k in OLD_KEYS)]
    assert not leftovers, leftovers[:5]
    return dst
