"""Characterization: cross-view annotation end-to-end — the cube LANE renders
the combined views from the SimpleSceneOBB fixture in-process, then
fuse-annotate consumes them via --lane-output (the first lane->fusion pipeline
dependency; the lane MUST run first — ADR 0003 d.8 defers run-all ordering).
Re-baseline only on a single, intended change."""
import json
from pathlib import Path

from rsforge.fusion import cli_annotate
from rsforge.scenecapturecube import cli as cube_cli
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
GOLD = Path(__file__).parent / "golden"
OBB = FIX / "SimpleSceneOBB"
CUBE_DIR = OBB / "SensorSystem" / "BP_TestSensor" / "SceneCaptureCubeSensor"
CUBE = "BP_TestSensor/SceneCaptureCubeSensor"

VOLATILE = {"session_dir", "source_dir", "target_dir"}


def _strip(d):
    return {k: v for k, v in d.items() if k not in VOLATILE}


def _fingerprint(out: Path) -> dict:
    index = _strip(json.loads((out / "_index.json").read_text()))
    summaries = {p.parent.relative_to(out).as_posix(): _strip(json.loads(p.read_text()))
                 for p in sorted(out.rglob("_summary.json"))}
    # `_`-prefixed names are NOT frames (Lane Doctrine §8.0): each
    # annotations/<stream>/ also carries a `_frame_manifest.json`, pinned by
    # the `tree` entry below rather than as a per-frame record.
    annotations = {p.relative_to(out).as_posix(): json.loads(p.read_text())
                   for p in sorted(out.rglob("annotations/*/*.json"))
                   if not p.name.startswith("_")}
    tree = sorted(p.relative_to(out).as_posix()
                  for p in out.rglob("*") if p.is_file())
    fp = {"index": index, "summaries": summaries,
          "annotations": annotations, "tree": tree}
    # No _portable normalisation here, unlike test_fusion_annotate.py: this
    # module names its target explicitly, so it is never SKIPPED and produces no
    # free-text `reason` embedding an absolute sensor dir. The exemption expires
    # if this module ever gains --all-targets, so the check is an assertion.
    harness.assert_portable(fp)
    return fp


def test_fusion_annotate_cross_pins(tmp_path, captures):
    obb = captures / "SimpleSceneOBB"
    lane_out = tmp_path / "lane"
    harness.run_lane(cube_cli.main,
                     ["scenecapturecube-analysis",
                      str(obb / CUBE_DIR.relative_to(OBB)),
                      "-o", str(lane_out), "--light"])
    assert (lane_out / "frames" / "cross" / "000150.png").is_file(), \
        "cube lane did not render the fixture's cross frames"
    out = tmp_path / "annot"
    harness.run_lane(
        cli_annotate.main,
        ["fuse-annotate", str(obb), "-o", str(out),
         "--target-sensor", CUBE, "--target-stream", "cross",
         "--lane-output", str(lane_out)],
    )
    rec = json.loads((out / "BP_TestSensor" / "SceneCaptureCubeSensor"
                      / "annotations" / "cross" / "000150.json").read_text())
    assert rec["camera"] is None and rec["layout"]["name"] == "cross"
    assert rec["tracked_frame"] == 150
    faces_present = {a["face"] for a in rec["annotations"]}
    assert "NegX" in faces_present            # the validated face is on the canvas
    png = (out / "BP_TestSensor" / "SceneCaptureCubeSensor"
           / "cross_2d" / "000150.png")
    assert png.is_file(), "cross overlay missing at the suffixed path"
    harness.assert_fingerprint(_fingerprint(out),
                               GOLD / "fusion_annotate_obb_cross.json")
