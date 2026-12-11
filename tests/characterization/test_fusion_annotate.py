"""Characterization: pin the segmentation -> camera box annotation (`fuse-annotate`).

Runs on the **SimpleSceneAligned** fixture: a slice where the segmentation, RGB and
thermal sensors cover the SAME frame numbers, so their timestamps match exactly and
the seg<->target join has an instant to land on. (The main SimpleScene fixture gives
each sensor its own frame list — rgb 1-3, seg 10-12 — which is fine for single-lane
goldens but leaves the streams ~300 ms apart; `fuse-annotate` is the first consumer
that joins them. See scripts/extract_fixtures.py.)

Output mirrors the capture: `<out>/<Actor>/<Sensor>/{annotations/, <overlay_stream>/}`
plus a per-sensor `_summary.json` and a run-level `_index.json`.

Box values are additionally pinned against the segmentation lane's own computation in
``tests/test_fusion_annotate.py::test_bbox_parity_with_seg_lane``; the alignment
guard's ability to FAIL is pinned there too.

Re-baseline only on a single, intended change (same policy as the lanes).
"""
import json
from pathlib import Path

import cv2

from rsforge.fusion import cli_annotate
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
GOLD = Path(__file__).parent / "golden"
ALIGNED = FIX / "SimpleSceneAligned"   # tests that are not golden pins

# Absolute-path fields are non-portable — not pinned.
VOLATILE = {"session_dir", "source_dir", "target_dir"}


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in VOLATILE}


def _portable(obj, root=FIX):
    """Replace the machine-specific fixture root wherever it appears in a VALUE.

    ``VOLATILE`` only drops whole top-level keys. A skipped/errored target
    carries its ``reason`` — free text that embeds the absolute sensor path — so
    the exclusion missed it entirely. Since task 7 the seg sensor IS an
    --all-targets candidate and is skipped on this trimmed fixture, which would
    have frozen ``/mnt/d/...`` into the committed golden; all six goldens
    currently hold zero absolute paths and must keep holding zero.

    The reason TEXT stays pinned (a change in why a target is skipped is real
    behaviour) — only the path prefix is normalised.
    """
    if isinstance(obj, str):
        return obj.replace(str(root), "<fixtures>")
    if isinstance(obj, dict):
        return {k: _portable(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_portable(v, root) for v in obj]
    return obj


def _fingerprint(out: Path, root: Path = FIX) -> dict:
    index = _portable(_strip(json.loads((out / "_index.json").read_text())), root)
    summaries = {
        p.parent.relative_to(out).as_posix():
            _portable(_strip(json.loads(p.read_text())), root)
        for p in sorted(out.rglob("_summary.json"))
    }
    annotations = {
        p.relative_to(out).as_posix(): json.loads(p.read_text())
        # `_`-prefixed names are NOT frames (Lane Doctrine §8.0): each
        # annotations/<stream>/ also carries a `_frame_manifest.json`, pinned
        # by the `tree` entry below rather than as a per-frame record.
        for p in sorted(out.rglob("annotations/*/*.json"))
        if not p.name.startswith("_")
    }
    tree = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    fp = {"index": index, "summaries": summaries,
          "annotations": annotations, "tree": tree}
    # The requirement _portable exists to meet, ENFORCED rather than asserted in
    # prose: _portable normalises the fixtures root, but nothing stopped an
    # output-dir path (tmp_path varies per run too) reaching a golden.
    harness.assert_portable(fp)
    return fp


def test_fusion_annotate_pins(tmp_path, captures):
    """Default selection (the one RGB camera). Annotation data + layout are stable."""
    harness.run_lane(
        cli_annotate.main,
        ["fuse-annotate", str(captures / "SimpleSceneAligned"), "-o", str(tmp_path),
         "--no-image"],
    )
    index = json.loads((tmp_path / "_index.json").read_text())
    assert index["selection"] == "default-rgb"
    assert index["totals"]["targets_ok"] == 1
    harness.assert_fingerprint(_fingerprint(tmp_path, captures),
                               GOLD / "fusion_annotate_ssa.json")


def test_fusion_annotate_thermal_pins(tmp_path, captures):
    """Non-rgb target: frame set from raw/*.exr, overlay drawn on raw_colorized/*.png.

    Pins the config-resolved stream path — subfolder names and file types come from
    ThermalSensor's sensor_config (`outputs[]`), the role split from its `kind`.
    """
    harness.run_lane(
        cli_annotate.main,
        ["fuse-annotate", str(captures / "SimpleSceneAligned"), "-o", str(tmp_path),
         "--target-sensor", "ThermalSensor"],
    )
    s = json.loads((tmp_path / "BP_TestSensor" / "ThermalSensor" / "_summary.json").read_text())
    assert s["kind"] == "thermal"
    assert list(s["streams"]) == ["raw"]            # data stream is the key (v2 layout)
    st = s["streams"]["raw"]
    assert st["overlay_stream"] == "raw_colorized"  # viewable rendering
    # the overlay folder is the source stream's name plus the --draw mode
    assert (tmp_path / "BP_TestSensor" / "ThermalSensor"
            / "raw_colorized_2d" / "000001.png").is_file()
    harness.assert_fingerprint(_fingerprint(tmp_path, captures),
                               GOLD / "fusion_annotate_ssa_thermal.json")


def test_fusion_annotate_all_targets_pins(tmp_path, captures):
    """--all-targets annotates every aligned camera, the seg sensor included.

    Since 2026-08-19 (plan task 7) the source segmentation sensor is a candidate.
    On THIS fixture its ``raw/`` folder was not extracted, so discovery skips it
    and reports — the asymmetric failure semantics, working as specified. That
    SKIP is asserted here, path-free, rather than only through the fingerprint:
    the reason text embeds an absolute path, and pinning the fact separately is
    what lets ``_portable`` normalise the path without losing the behaviour.
    """
    harness.run_lane(
        cli_annotate.main,
        ["fuse-annotate", str(captures / "SimpleSceneAligned"), "-o", str(tmp_path),
         "--all-targets",
         "--no-image", "--exclude-actors", "Plane"],
    )
    index = json.loads((tmp_path / "_index.json").read_text())
    assert index["selection"] == "all-targets"
    got = {t["target"]: t["status"] for t in index["targets"]}
    assert got == {"BP_TestSensor/SceneCaptureSensor": "ok",
                   "BP_TestSensor/SemanticSegmentationSensor": "skipped",
                   "BP_TestSensor/ThermalSensor": "ok"}, got
    seg = next(t for t in index["targets"]
               if t["target"] == "BP_TestSensor/SemanticSegmentationSensor")
    assert "cannot determine file type of stream 'raw'" in seg["reason"]
    assert "the folder does not exist" in seg["reason"]
    harness.assert_fingerprint(_fingerprint(tmp_path, captures),
                               GOLD / "fusion_annotate_ssa_all.json")


def test_fusion_annotate_overlay_renders(tmp_path):
    """The overlay renderer runs headless and emits a target-resolution PNG."""
    harness.run_lane(
        cli_annotate.main,
        ["fuse-annotate", str(ALIGNED), "-o", str(tmp_path), "--limit", "1"],
    )
    png = (tmp_path / "BP_TestSensor" / "SceneCaptureSensor"
           / "rgb_2d" / "000001.png")
    assert png.is_file(), "overlay PNG was not written at the suffixed path"
    img = cv2.imread(str(png))
    assert img is not None and img.shape[:2] == (480, 640)


def test_fusion_annotate_exclude_actor_drops_it(tmp_path):
    """`--exclude-actors Plane` removes the ground plane from JSON and summary."""
    harness.run_lane(
        cli_annotate.main,
        ["fuse-annotate", str(ALIGNED), "-o", str(tmp_path), "--no-image",
         "--exclude-actors", "Plane"],
    )
    base = tmp_path / "BP_TestSensor" / "SceneCaptureSensor"
    summary = json.loads((base / "_summary.json").read_text())
    actors = {v["actor_name"] for v in summary["streams"]["rgb"]["instances"].values()}
    assert "Plane" not in actors and actors, actors
    files = sorted(p for p in (base / "annotations" / "rgb").glob("*.json")
                   if not p.name.startswith("_"))   # not the frame manifest
    assert files, "annotations/rgb/ is empty — the layout moved again?"
    for p in files:
        names = {a["actor_name"] for a in json.loads(p.read_text())["annotations"]}
        assert "Plane" not in names
