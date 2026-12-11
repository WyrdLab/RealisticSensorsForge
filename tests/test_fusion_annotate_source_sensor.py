"""``fuse-annotate --source-sensor``: naming the segmentation sensor behind the boxes.

A capture can carry two or more identical sensor sets: actors under one
``SensorSystem/``, each with its own segmentation sensor, and one
``TrackedActors/`` beside them. Without a way to name the source the run
refused such a capture, and pointing it at one actor's folder lost
TrackedActors (every ``box_3d`` and the fields derived from it).

The two-set capture here is built from the one-set SimpleSceneOBB fixture
(seg + planar rgb + cube, TrackedActors) by copying its actor folder under a
second name. Set A is the fixture's own data, so its output can be compared
with the one-set run. Set B's segmentation sensor is made to DIFFER: its class
names carry a ``_B`` suffix (palette and instance map) and its instance
pictures are mirrored left to right. A set's assertions therefore hold only
when THAT set's segmentation sensor was read -- a run that read the other one
while reporting the named one would pass a byte-copy fixture.
"""
from __future__ import annotations

import filecmp
import json
import shutil
from pathlib import Path

import cv2
import pytest

from rsforge.common.sensor_discovery import discover_sensors
from rsforge.fusion import annotate, annotate_listing, annotate_targets, cli_annotate

OBB = Path(__file__).parent / "fixtures" / "captures" / "SimpleSceneOBB"
A, B = "BP_TestSensor", "BP_TestSensor_Offset"
SEG = "SemanticSegmentationSensor"
RGB = "SceneCaptureSensor"
CUBE = "SceneCaptureCubeSensor"
# The fields a run derives from TrackedActors (the downstream request lists them).
TRACKED_FIELDS = ("box_3d", "box_3d_source", "distance_cm", "truncated",
                  "in_frame_fraction", "bbox_2d_unclipped", "corners_2d")


SUFFIX = "_B"           # set B's class names
WIDTH = 640             # the fixture's segmentation picture width


def _make_set_b_differ(seg: Path) -> None:
    """Give set B's segmentation sensor its own palette names, map and pictures."""
    imap = json.loads((seg / "instance_map.json").read_text())
    for inst in imap["instances"]:
        inst["class_name"] += SUFFIX
    (seg / "instance_map.json").write_text(json.dumps(imap, indent=2))
    cfg = json.loads((seg / "sensor_config.json").read_text())
    for c in cfg["semantic_config"]["class_list"]:
        c["class_name"] += SUFFIX
    (seg / "sensor_config.json").write_text(json.dumps(cfg, indent=2))
    for png in sorted((seg / "raw_instance").glob("*.png")):
        img = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        assert img.shape[1] == WIDTH
        assert cv2.imwrite(str(png), img[:, ::-1].copy())


def _two_set_capture(tmp_path_factory, name: str) -> Path:
    root = tmp_path_factory.mktemp(name) / "SimpleSceneOBB"
    shutil.copytree(OBB, root)
    system = root / "SensorSystem"
    shutil.copytree(system / A, system / B)
    _make_set_b_differ(system / B / SEG)
    return system


@pytest.fixture(scope="module")
def two_sets(tmp_path_factory) -> Path:
    """The SensorSystem folder of a two-set capture: A, B (differing), TrackedActors."""
    return _two_set_capture(tmp_path_factory, "two_sets")


@pytest.fixture(scope="module")
def two_sets_b_clock_late(tmp_path_factory) -> Path:
    """As ``two_sets``, but set B's segmentation clock runs 1000 s late.

    ``--list-targets`` probes alignment on the segmentation sensor's capture
    times, so only a listing that read B's segmentation sensor finds no
    overlap with B's camera.
    """
    system = _two_set_capture(tmp_path_factory, "two_sets_late")
    for meta in sorted((system / B / SEG / "metadata").glob("*.json")):
        rec = json.loads(meta.read_text())
        shifted = [k for k in ("timestamp_ns", "capture_start_ns", "capture_end_ns")
                   if k in rec]
        assert shifted, meta
        for k in shifted:
            rec[k] += 10**12
        meta.write_text(json.dumps(rec, indent=2))
    return system


def _records(out: Path) -> dict:
    """Every per-frame annotation record under ``out``, keyed by its path below the actor."""
    recs = {}
    for p in sorted(out.rglob("annotations/*/*.json")):
        if p.name.startswith("_"):
            continue
        actor_rel = p.relative_to(out)
        recs[Path(*actor_rel.parts[1:])] = json.loads(p.read_text())
    return recs


def _run_cli(monkeypatch, *argv) -> None:
    monkeypatch.setattr("sys.argv", ["fuse-annotate", *map(str, argv)])
    cli_annotate.main()


# ── resolution: the --target-sensor rule, and segmentation only ─────────────

def test_a_qualified_name_picks_that_actors_segmentation_sensor(two_sets):
    got = annotate_targets._find_segmentation_dir(two_sets,
                                                  source_sensor=f"{B}/{SEG}")
    assert got == two_sets / B / SEG


def test_a_bare_name_resolves_when_it_names_one_sensor():
    assert (annotate_targets._find_segmentation_dir(OBB, source_sensor=SEG)
            == annotate_targets._find_segmentation_dir(OBB))


def test_a_bare_name_on_two_actors_is_ambiguous_never_a_pick(two_sets):
    with pytest.raises(ValueError, match="ambiguous across actors") as exc:
        annotate_targets._find_segmentation_dir(two_sets, source_sensor=SEG)
    assert str(exc.value).startswith("--source-sensor: ")
    assert f"{A}/{SEG}" in str(exc.value) and f"{B}/{SEG}" in str(exc.value)


def test_a_name_that_matches_nothing_is_refused(two_sets):
    with pytest.raises(ValueError, match=r"--source-sensor: no sensor 'Nope'"):
        annotate_targets._find_segmentation_dir(two_sets, source_sensor="Nope")


def test_a_sensor_that_is_not_segmentation_is_refused_by_name(two_sets):
    with pytest.raises(ValueError, match="not a segmentation sensor") as exc:
        annotate_targets._find_segmentation_dir(two_sets,
                                                source_sensor=f"{A}/{RGB}")
    msg = str(exc.value)
    assert f"{A}/{RGB}" in msg and "scenecapture" in msg
    assert f"{A}/{SEG}" in msg and f"{B}/{SEG}" in msg     # the ones it could be


def test_several_segmentation_sensors_without_the_option_name_the_way_out(two_sets):
    with pytest.raises(ValueError) as exc:
        annotate_targets._find_segmentation_dir(two_sets)
    msg = str(exc.value)
    assert msg.startswith(f"multiple segmentation sensors under {two_sets}: ")
    assert msg.endswith("; name one with --source-sensor <Actor>/<Sensor>: "
                        f"['{A}/{SEG}', '{B}/{SEG}']")


# ── target rules: the source's actor bounds the selection ──────────────────

def _select(session, source, **kw):
    seg = annotate_targets._find_segmentation_dir(session, source_sensor=source)
    return annotate_targets.select_targets(session, seg, source_sensor=source, **kw)


def test_all_targets_are_the_source_actors_cameras_only(two_sets):
    targets, explicit = _select(two_sets, f"{B}/{SEG}", all_targets=True)
    assert {t.actor for t in targets} == {B}
    assert sorted(t.path.name for t in targets) == [CUBE, RGB, SEG]
    assert explicit is False


def test_the_default_is_the_rgb_camera_of_the_source_actor(two_sets):
    # Without the option the two-set capture has no single RGB camera at all.
    seg = two_sets / A / SEG
    with pytest.raises(ValueError, match="two RGB cameras"):
        annotate_targets.select_targets(two_sets, seg)
    targets, explicit = _select(two_sets, f"{B}/{SEG}")
    assert [annotate_targets._qualified(t) for t in targets] == [f"{B}/{RGB}"]
    assert explicit is True


def test_a_named_target_on_another_actor_is_refused_naming_both(two_sets):
    with pytest.raises(ValueError, match="another actor's camera") as exc:
        _select(two_sets, f"{B}/{SEG}", target_sensors=[f"{A}/{RGB}"])
    msg = str(exc.value)
    assert f"'{A}'" in msg and f"'{B}'" in msg


def test_a_named_target_on_the_source_actor_is_accepted(two_sets):
    targets, explicit = _select(two_sets, f"{B}/{SEG}",
                                target_sensors=[f"{B}/{RGB}"])
    assert [annotate_targets._qualified(t) for t in targets] == [f"{B}/{RGB}"]
    assert explicit is True


def test_without_the_option_selection_spans_every_actor(two_sets):
    """The scope is the option's alone: no source named, no actor bound."""
    seg = two_sets / A / SEG
    targets, _ = annotate_targets.select_targets(two_sets, seg, all_targets=True)
    assert {t.actor for t in targets} == {A, B}


def test_a_seg_dir_discovery_did_not_spell_is_a_clear_error(two_sets, tmp_path):
    """A library caller's relative or symlinked seg_dir names the folder, not StopIteration."""
    link = tmp_path / "seg_link"
    link.symlink_to(two_sets / B / SEG, target_is_directory=True)
    with pytest.raises(ValueError, match="is not one of the discovered sensors") as exc:
        annotate_targets.select_targets(two_sets, link, all_targets=True,
                                        source_sensor=f"{B}/{SEG}")
    assert str(link) in str(exc.value)


def test_the_default_notice_names_only_the_source_actors_candidates(two_sets,
                                                                    tmp_path,
                                                                    capsys):
    annotate.run_annotate(two_sets, tmp_path, source_sensor=f"{B}/{SEG}",
                          write_image=False)
    out = capsys.readouterr().out
    assert "Targets: 1 of 3 candidates — the one planar RGB camera (default)." in out
    assert f"Not selected: {B}/{CUBE}, {B}/{SEG}" in out
    assert "Use --all-targets for all 3," in out
    assert f"{A}/" not in out


# ── whole runs on the two-set capture ───────────────────────────────────────

@pytest.fixture(scope="module")
def one_set_run(tmp_path_factory) -> Path:
    """The one-set run of the same data: the reference each set is held to."""
    out = tmp_path_factory.mktemp("one_set")
    annotate.run_annotate(OBB, out, all_targets=True, write_image=False,
                          quiet=True)
    return out


def _as_set_b(rec: dict) -> dict:
    """What a record of set A's data becomes when set B's segmentation is read.

    Every class name gains the suffix; a raster box (pixels of B's mirrored
    instance picture) is mirrored; everything from TrackedActors and the camera
    is unchanged.
    """
    rows = []
    for row in rec["annotations"]:
        row = {**row, "class_name": row["class_name"] + SUFFIX}
        if row["bbox_2d_source"] == "raster":
            x0, y0, x1, y1 = row["bbox_2d"]
            row["bbox_2d"] = [WIDTH - 1 - x1, y0, WIDTH - 1 - x0, y1]
        rows.append(row)
    return {**rec, "target_actor": B,
            "annotations": sorted(rows, key=lambda r: r["instance_id"])}


def _by_instance(rec: dict) -> dict:
    return {**rec, "annotations": sorted(rec["annotations"],
                                         key=lambda r: r["instance_id"])}


@pytest.mark.parametrize("actor", [A, B])
def test_one_run_per_set_reads_that_sets_segmentation_and_tracked_actors(
        two_sets, one_set_run, tmp_path, actor):
    idx = annotate.run_annotate(two_sets, tmp_path, all_targets=True,
                                source_sensor=f"{actor}/{SEG}",
                                write_image=False, quiet=True)
    assert idx["source_sensor"] == SEG                    # the same form as today
    assert idx["source_dir"] == str(two_sets / actor / SEG)
    assert {t["actor"] for t in idx["targets"]} == {actor}
    assert idx["totals"]["targets_error"] == 0
    assert idx["totals"]["targets_ok"] >= 2               # rgb + cube faces
    assert {p.name for p in tmp_path.iterdir()} == {"_index.json", actor}
    # The palette published in the index is the named sensor's own.
    names = {c["class_name"] for c in idx["class_list"]}
    assert all(n.endswith(SUFFIX) for n in names) == (actor == B)

    ref = _records(one_set_run)
    got = _records(tmp_path)
    assert got.keys() == ref.keys() and ref
    # The reference really carries the TrackedActors fields, so the equality
    # below is a claim about them and not about rows that never had them.
    ref_rows = [a for r in ref.values() for a in r["annotations"]]
    for field in TRACKED_FIELDS:
        assert any(a.get(field) is not None for a in ref_rows), field
    # ... and raster rows, whose boxes come from the instance pictures.
    assert any(a["bbox_2d_source"] == "raster" for a in ref_rows)
    for key, rec in got.items():
        assert rec["tracked_frame"] is not None
        if actor == A:
            # Set A is the fixture's data: only the actor's name may differ.
            assert rec == {**ref[key], "target_actor": actor}, key
        else:
            assert _by_instance(rec) == _as_set_b(ref[key]), key


def test_each_set_checks_complete(two_sets, tmp_path, monkeypatch, capsys):
    for actor in (A, B):
        out = tmp_path / actor
        _run_cli(monkeypatch, two_sets, "-o", out, "--all-targets", "--no-image",
                 "-q", "--source-sensor", f"{actor}/{SEG}")
        capsys.readouterr()
        with pytest.raises(SystemExit) as exc:
            _run_cli(monkeypatch, "--check", out, "--source-sensor",
                     f"{actor}/{SEG}")
        assert exc.value.code == 0
        assert capsys.readouterr().out.splitlines()[-1] == "complete"


# ── the write-nothing modes take the option the same way ───────────────────

def test_list_targets_lists_the_source_actors_sensors_only(two_sets):
    rows = annotate_listing.list_targets(two_sets, source_sensor=f"{B}/{SEG}")
    assert rows and {r["target"].split("/")[0] for r in rows} == {B}
    statuses = {r["target"]: r["status"] for r in rows}
    assert statuses[f"{B}/{RGB}"] == "aligned (sampled)"


def test_list_targets_probes_against_the_named_sensors_clock(two_sets_b_clock_late):
    """B's segmentation clock is late, A's is not: each listing says which it read."""
    def status(actor):
        rows = annotate_listing.list_targets(two_sets_b_clock_late,
                                             source_sensor=f"{actor}/{SEG}")
        return {r["target"]: r["status"] for r in rows}[f"{actor}/{RGB}"]
    assert status(A) == "aligned (sampled)"
    assert status(B) == "no timestamp overlap"


def test_cli_list_targets_with_and_without_the_option(two_sets, monkeypatch,
                                                      capsys):
    _run_cli(monkeypatch, two_sets, "--list-targets",
             "--source-sensor", f"{A}/{SEG}")
    out = capsys.readouterr().out
    assert f"{A}/{RGB}" in out and f"{B}/" not in out
    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, two_sets, "--list-targets")
    assert exc.value.code == 1
    assert "--source-sensor <Actor>/<Sensor>" in capsys.readouterr().err


@pytest.mark.parametrize("actor", [A, B])
def test_cli_dry_run_and_list_classes_read_the_named_sensor(two_sets, monkeypatch,
                                                            capsys, actor):
    own, other = ("Car", "Car" + SUFFIX)[::1 if actor == A else -1]
    for flag in ("--dry-run", "--list-classes"):
        _run_cli(monkeypatch, two_sets, flag, "--source-sensor", f"{actor}/{SEG}")
        out = capsys.readouterr().out
        assert out.startswith(f"Source: {SEG}")
        listed = {line.split()[1] for line in out.splitlines()
                  if line[:6].strip().isdigit()}
        assert own in listed and other not in listed, (flag, sorted(listed))
        with pytest.raises(SystemExit) as exc:
            _run_cli(monkeypatch, two_sets, flag)
        assert exc.value.code == 1
        assert "multiple segmentation sensors" in capsys.readouterr().err
    # A class filter is validated against the named sensor's palette.
    _run_cli(monkeypatch, two_sets, "--dry-run", "--source-sensor",
             f"{actor}/{SEG}", "--classes", own)
    assert "Classes selected: 1 of" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, two_sets, "--dry-run", "--source-sensor",
                 f"{actor}/{SEG}", "--classes", other)
    assert exc.value.code == 1
    assert other in capsys.readouterr().err


@pytest.mark.parametrize("actor", [A, B])
def test_dry_run_and_list_filterable_take_the_option(two_sets, actor):
    for fn in (annotate_listing.dry_run_filters, annotate_listing.list_filterable):
        info = fn(two_sets, source_sensor=f"{actor}/{SEG}")
        assert info["source_sensor"] == SEG
        names = {c["class_name"] for c in info["classes"]}
        assert names and all(n.endswith(SUFFIX) for n in names) == (actor == B)
        with pytest.raises(ValueError, match="ambiguous across actors"):
            fn(two_sets, source_sensor=SEG)


def test_the_cli_refuses_a_cross_actor_target(two_sets, tmp_path, monkeypatch,
                                              capsys):
    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, two_sets, "-o", tmp_path, "--no-image",
                 "--source-sensor", f"{B}/{SEG}", "--target-sensor", f"{A}/{RGB}")
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert f"'{A}'" in err and f"'{B}'" in err
    assert not (tmp_path / "_index.json").exists()


# ── the downstream check: the option changes nothing on a one-set capture ──

def _tree(root: Path) -> list[Path]:
    return sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())


@pytest.mark.parametrize("extra", [["--all-targets"], []],
                         ids=["all-targets", "default"])
@pytest.mark.parametrize("name", [f"{A}/{SEG}", SEG])
def test_naming_the_only_source_gives_byte_identical_output(tmp_path, monkeypatch,
                                                            capsys, extra, name):
    without, with_ = tmp_path / "without", tmp_path / "with"
    _run_cli(monkeypatch, OBB, "-o", without, "-w", "1", *extra)
    printed_without = capsys.readouterr().out
    _run_cli(monkeypatch, OBB, "-o", with_, "-w", "1", *extra,
             "--source-sensor", name)
    printed_with = capsys.readouterr().out
    files = _tree(without)
    assert files == _tree(with_) and (Path("_index.json") in files)
    assert any(p.suffix == ".png" for p in files)         # overlays compared too
    _, mismatch, errors = filecmp.cmpfiles(without, with_, files, shallow=False)
    assert mismatch == [] and errors == []
    # What the run prints is the same too, but for the -o path it names.
    assert printed_with.replace(str(with_), str(without)) == printed_without
