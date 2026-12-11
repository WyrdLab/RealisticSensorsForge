"""One-shot: copy a tiny, offset-preserving slice of the owner captures into
tests/fixtures/captures/. Re-runnable; only ever READS the capture (rule 1).

Usage: python scripts/extract_fixtures.py <MultiCamera_root> <SimpleScene_root>
"""
import shutil
import sys
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "captures"

# (relative-instance-path, method-subfolders, frame numbers, loose files)
CAMERA_FRAMES = [1, 2, 3]
ALIGNED_FRAMES = [1, 2, 3]   # SimpleSceneAligned: same frames on seg AND rgb
OBB_FRAMES = [1, 150, 300]  # SimpleSceneOBB: see the block comment in SPEC
SPEC = {
    # MultiCamera: both actors, 3 shared lanes
    "MultiCamera/BP_TestSensor_XAxis/DepthSensor":
        (["rgb", "raw", "raw_colorized", "metadata"], CAMERA_FRAMES, ["sensor_config.json"]),
    "MultiCamera/BP_TestSensor_XAxis/SceneCaptureSensor":
        (["rgb", "metadata"], CAMERA_FRAMES, ["sensor_config.json"]),
    "MultiCamera/BP_TestSensor_XAxis/SemanticSegmentationSensor":
        (["raw", "raw_colorized", "raw_instance", "metadata"], [10, 11, 12],
         ["sensor_config.json", "instance_map.json"]),
    "MultiCamera/BP_TestSensor_YAxis/DepthSensor":
        (["rgb", "raw", "raw_colorized", "metadata"], CAMERA_FRAMES, ["sensor_config.json"]),
    "MultiCamera/BP_TestSensor_YAxis/SceneCaptureSensor":
        (["rgb", "metadata"], CAMERA_FRAMES, ["sensor_config.json"]),
    "MultiCamera/BP_TestSensor_YAxis/SemanticSegmentationSensor":
        (["raw", "raw_colorized", "raw_instance", "metadata"], [10, 11, 12],
         ["sensor_config.json", "instance_map.json"]),
    # SimpleScene: all 8 in-scope lanes
    "SimpleScene/SensorSystem/BP_TestSensor/DepthSensor":
        (["rgb", "raw", "raw_colorized", "metadata"], CAMERA_FRAMES, ["sensor_config.json"]),
    "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureSensor":
        (["rgb", "metadata"], CAMERA_FRAMES, ["sensor_config.json"]),
    "SimpleScene/SensorSystem/BP_TestSensor/SemanticSegmentationSensor":
        (["raw", "raw_colorized", "raw_instance", "metadata"], [10, 11, 12],
         ["sensor_config.json", "instance_map.json"]),
    "SimpleScene/SensorSystem/BP_TestSensor/ThermalSensor":
        (["raw", "raw_colorized", "metadata"], [2, 3, 4], ["sensor_config.json"]),
    "SimpleScene/SensorSystem/BP_TestSensor/OpticalFlowSensor":
        (["raw", "raw_colorized", "metadata"], [1, 2, 3, 4], ["sensor_config.json"]),
    "SimpleScene/SensorSystem/BP_TestSensor/SceneCaptureCubeSensor":
        (["rgb_PosX", "rgb_NegX", "rgb_PosY", "rgb_NegY", "rgb_PosZ", "rgb_NegZ",
          "metadata"], [0, 1, 2], ["sensor_config.json"]),
    "SimpleScene/SensorSystem/BP_TestSensor/DVSSensor":
        (["raw", "rgb", "raw_colorized", "metadata"], [1, 2, 3, 4], ["sensor_config.json"]),
    # LiDAR: 4 frames = 2 complete sweeps (sweep_id 0 = frames 0,1; 1 = frames 2,3)
    # so --per-sweep exercises the 2-frames-to-1-sweep merge. CSV-only capture
    # (no .bin), plus SemanticKITTI .label files in raw_labeled/.
    "SimpleScene/SensorSystem/BP_TestSensor/LiDARSensor":
        (["raw", "raw_labeled", "metadata"], [0, 1, 2, 3], ["sensor_config.json"]),

    # ── SimpleSceneAligned: seg + rgb on the SAME frame numbers ───────────────
    # The main SimpleScene slice above deliberately gives each sensor its own
    # frame list (rgb 1-3, seg 10-12), which is fine for single-lane goldens but
    # means its seg and rgb streams never share a timestamp. `fuse-annotate` is
    # the first consumer that JOINS them, so it needs a slice where both sensors
    # cover the same instants. Sourced from the SimpleScene root; kept separate so
    # no existing lane golden moves.
    "SimpleSceneAligned/SensorSystem/BP_TestSensor/SemanticSegmentationSensor":
        (["raw_instance", "metadata"], ALIGNED_FRAMES,
         ["sensor_config.json", "instance_map.json"]),
    "SimpleSceneAligned/SensorSystem/BP_TestSensor/SceneCaptureSensor":
        (["rgb", "metadata"], ALIGNED_FRAMES, ["sensor_config.json"]),
    # Thermal proves the NON-rgb target path: frame set from raw/*.exr, overlay drawn
    # on raw_colorized/*.png. Cheap: ~20K + ~8K per frame.
    "SimpleSceneAligned/SensorSystem/BP_TestSensor/ThermalSensor":
        (["raw", "raw_colorized", "metadata"], ALIGNED_FRAMES, ["sensor_config.json"]),

    # ── SimpleSceneOBB: the v2 (metadata-projection) substrate ────────────────
    # Frames {1,150,300}, NOT 1-3: over frames 1-3 CubeA's scale moves only
    # 0.9990->0.9977 and its pitch/roll stay under 0.2 deg, so a frozen-scale or
    # yaw-only implementation would PASS. At 150/300 scale is 0.6049/0.5034 and
    # pitch/roll reach -39.7/-29.8 deg — the two worst v2 bug classes are visible.
    # Carries the cube's rgb_NegX face: a genuine v1-refused (misaligned) target
    # whose camera model the plugin publishes (face_intrinsics + rotation_offset).
    "SimpleSceneOBB/SensorSystem/BP_TestSensor/SemanticSegmentationSensor":
        (["raw_instance", "metadata"], OBB_FRAMES,
         ["sensor_config.json", "instance_map.json"]),
    "SimpleSceneOBB/SensorSystem/BP_TestSensor/SceneCaptureSensor":
        (["rgb", "metadata"], OBB_FRAMES, ["sensor_config.json"]),
    "SimpleSceneOBB/SensorSystem/BP_TestSensor/SceneCaptureCubeSensor":
        (["rgb_PosX", "rgb_NegX", "rgb_PosY", "rgb_NegY", "rgb_PosZ", "rgb_NegZ",
          "metadata"], OBB_FRAMES, ["sensor_config.json"]),
}
# IMU: whole imu_data.csv + 3 metadata jsons (no method frame folder)
IMU = "SimpleScene/SensorSystem/BP_TestSensor/IMUSensor"

# Session-level frame directories (not under an <Actor>/<Sensor>): rel path -> frames.
# TrackedActors lives at the sensors' BASE level, next to the actor dirs
# (capture contract: SensorWorldSubsystem exports it once per session).
SESSION_DIRS = {
    "SimpleSceneOBB/SensorSystem/TrackedActors": [1, 150, 300],
}


def _roots(argv):
    mc, ss = Path(argv[1]), Path(argv[2])
    return {"MultiCamera": mc, "SimpleScene": ss.parents[1] if ss.name != "SimpleScene" else ss}


def _src(roots, rel):
    top = rel.split("/", 1)[0]
    return roots[top].parent / rel  # roots[top] points at the capture root itself


def copy_frame_files(src_dir, dst_dir, frames, exts=None):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if not f.is_file():
            continue
        stem = f.stem
        if stem.isdigit() and int(stem) in frames:
            shutil.copy2(f, dst_dir / f.name)


def main(argv):
    """`extract_fixtures.py <MultiCamera_root> <SimpleScene_root> [--only=<Capture>]`

    ``--only`` restricts extraction to one top-level fixture capture. Use it when
    adding/refreshing a single slice: a full re-run would re-extract EVERY fixture
    from the current captures and silently move every lane golden at once (a wide
    diff hides real regressions). With ``--only``, the MultiCamera root may be
    omitted if that capture is not selected.
    """
    only = None
    positional = []
    for a in argv[1:]:
        if a.startswith("--only="):
            only = a.split("=", 1)[1]
        else:
            positional.append(a)
    if only and len(positional) == 1:
        positional = ["<unused>"] + positional   # MultiCamera root not needed
    mc, ss = Path(positional[0]), Path(positional[1])
    base = {"MultiCamera": mc, "SimpleScene": ss, "SimpleSceneAligned": ss,
            "SimpleSceneOBB": ss}
    if only and only not in base:
        raise SystemExit(f"--only={only!r} is not a known capture: {sorted(base)}")

    for rel, (subs, frames, loose) in SPEC.items():
        top, tail = rel.split("/", 1)
        if only and top != only:
            continue
        src_inst = base[top] / tail
        dst_inst = DEST / rel
        for sub in subs:
            copy_frame_files(src_inst / sub, dst_inst / sub, set(frames))
        for lf in loose:
            if (src_inst / lf).exists():
                dst_inst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_inst / lf, dst_inst / lf)
    for rel, frames in SESSION_DIRS.items():
        top, tail = rel.split("/", 1)
        if only and top != only:
            continue
        copy_frame_files(base[top] / tail, DEST / rel, set(frames))
    # IMU: whole csv + sensor_config + metadata 0,1,2
    if only in (None, "SimpleScene"):
        si = base["SimpleScene"] / "SensorSystem/BP_TestSensor/IMUSensor"
        di = DEST / IMU
        di.mkdir(parents=True, exist_ok=True)
        for lf in ("imu_data.csv", "sensor_config.json"):
            if (si / lf).exists():
                shutil.copy2(si / lf, di / lf)
        copy_frame_files(si / "metadata", di / "metadata", {0, 1, 2})
    print("fixtures written under", DEST, f"(only={only})" if only else "(all)")


if __name__ == "__main__":
    main(sys.argv)
