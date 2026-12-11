"""Characterization: pin current segmentation-lane output."""
import json
from pathlib import Path

import pytest

from rsforge.segmentation import cli as seg_cli
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
GOLD = Path(__file__).parent / "golden"
INSTANCES = {
    "mcx": "MultiCamera/BP_TestSensor_XAxis/SemanticSegmentationSensor",
    "mcy": "MultiCamera/BP_TestSensor_YAxis/SemanticSegmentationSensor",
    "ss": "SimpleScene/SensorSystem/BP_TestSensor/SemanticSegmentationSensor",
}


@pytest.mark.parametrize("key", list(INSTANCES))
def test_segmentation_pins(key, tmp_path, captures):
    inst = captures / INSTANCES[key]
    harness.run_lane(seg_cli.main,
                     ["segmentation-analysis", str(inst), "-o", str(tmp_path),
                      "--start-frame", "10", "--end-frame", "12", "--light"])
    fp = harness.fingerprint(tmp_path)
    harness.assert_fingerprint(fp, GOLD / f"seg_{key}.json")


def test_instance_outputs_is_opt_in_and_changes_nothing_else(tmp_path):
    """The flag run-all's `full` profile passes, pinned at the LANE.

    The SENSORS table naming a flag proves only that run-all sends it; a flag
    the lane rejects or ignores fails at runtime, or worse succeeds while still
    rendering millions of files. This runs the real lane both ways. Since
    2026-08-25 the per-instance stage is OPT-IN, so the default is the cheap
    run and `--instance-outputs` is the one that costs.
    """
    inst = FIX / INSTANCES["ss"]
    common = ["segmentation-analysis", str(inst),
              "--start-frame", "10", "--end-frame", "12", "--light"]

    without = tmp_path / "without"
    harness.run_lane(seg_cli.main, common[:2] + ["-o", str(without)] + common[2:])
    with_inst = tmp_path / "with"
    harness.run_lane(seg_cli.main,
                     common[:2] + ["-o", str(with_inst), "--instance-outputs"]
                     + common[2:])

    assert not (without / "instances").exists(), \
        "control: the default must NOT render the per-instance stage"
    assert (with_inst / "instances" / "mask").is_dir(), \
        "--instance-outputs must render instances/mask/"
    assert (with_inst / "instances" / "crop").is_dir(), \
        "--instance-outputs must render instances/crop/"

    # WHICH iid, WHICH frame -- the pin the goldens used to carry.
    #
    # Until 2026-08-25 the three seg goldens listed every instances/ row; the
    # opt-in re-baseline took them out of the default tree with the stage, and
    # is_dir() alone stays GREEN for a run that wrote masks for one instance
    # only, or wrote them a frame off. So the rows are pinned here instead --
    # against the run's OWN summary, because a literal expected set would need
    # editing every time the fixture changed, which is how a pin quietly stops
    # matching what it claims to check.
    summary = json.loads((with_inst / "_summary.json").read_text())
    rows = [r for r in harness.fingerprint(with_inst)["tree"]
            if r.startswith("instances/")]
    assert rows, "instances/ is a directory but holds no files"

    seen = {"mask": {}, "crop": {}}
    for r in rows:
        parts = r.split("/")            # instances/<kind>/<iid>/<frame>.png
        assert len(parts) == 4 and parts[1] in seen, f"unexpected row: {r}"
        seen[parts[1]].setdefault(parts[2], set()).add(int(Path(r).stem))

    want_iids = {f"{int(i):06d}" for i in summary["instances"]}
    assert set(seen["mask"]) == want_iids, "mask/ must cover every summarised instance"
    assert set(seen["crop"]) == want_iids, "crop/ likewise (this capture has semantics)"

    for iid, info in summary["instances"].items():
        iid_str = f"{int(iid):06d}"
        first, last = info["frame_range"]
        for kind in ("mask", "crop"):
            frames = seen[kind][iid_str]
            where = (kind, iid_str, sorted(frames))
            assert len(frames) == info["frames_visible"], where
            assert (min(frames), max(frames)) == (first, last), where
            # Visible in every frame of its range => the set is fully
            # determined and gets pinned exactly. A gappy instance (none in
            # these fixtures) is still held to its count and its endpoints.
            if last - first + 1 == info["frames_visible"]:
                assert frames == set(range(first, last + 1)), where

    # The flag adds one stage; it does not make a different run. Everything
    # outside instances/ — every file, every manifest, the whole summary —
    # must be identical, or the "opt-in" is really a second behaviour.
    def outside_instances(out):
        fp = harness.fingerprint(out)
        fp["tree"] = [r for r in fp["tree"] if not r.startswith("instances/")]
        return fp

    assert outside_instances(without) == outside_instances(with_inst)
    # and the cheap run really did produce the outputs the lane is FOR.
    for kept in ("frames/class", "frames/instance", "_summary.json"):
        assert (without / kept).exists(), kept
