"""Segmentation's ``--only``: render a named subset of the lane's outputs.

A consumer (run-all ``--keep``) asks for just the per-frame pictures it reads.
The selection must be EXACT in both directions: what is named is written with
the same bytes as a default run, and what is not named is not written at all.
``_summary.json`` is not selectable: it carries the counts and the dropped-frame
ledger, so it is written on every run.
"""
import json
from pathlib import Path

import pytest

from tests.characterization import harness
from tests.test_lane_drop_reporting import break_idat_crc, copy_capture

FIX = Path(__file__).resolve().parent / "fixtures" / "captures"
SEG_SENSOR = FIX / "SimpleScene/SensorSystem/BP_TestSensor/SemanticSegmentationSensor"
# The one committed capture with an actor of several components, so the only
# one where frames/actor/ is written at all.
MULTI_SENSOR = (FIX / "SeriesMultiComponent/SensorSystem/BP_EventSensor"
                / "SemanticSegmentationSensor")


def _run(sensor, out, *extra):
    from rsforge.segmentation import cli as seg_cli
    harness.run_lane(seg_cli.main, ["segmentation-analysis", str(sensor),
                                    "-o", str(out), "-w", "1", "-q", *extra])


def _tree(root: Path) -> dict:
    """``{relative path: bytes}`` for every file under ``root``."""
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def default_run(tmp_path_factory):
    """One default (no ``--only``) run of the multi-component capture."""
    out = tmp_path_factory.mktemp("seg_default")
    _run(MULTI_SENSOR, out)
    return out


def test_the_capture_writes_every_selectable_output_by_default(default_run):
    # Guard against a blind fixture: every absence asserted below must be an
    # output the default run DOES write, or "absent" proves nothing.
    from rsforge.segmentation.pipeline import SELECTABLE_OUTPUTS
    for name in SELECTABLE_OUTPUTS:
        assert (default_run / name).exists(), name
    assert any((default_run / "sequence").iterdir())


@pytest.mark.parametrize("only", [
    ["frames/class"],
    ["frames/instance", "frames/actor"],
    ["sequence"],
    ["_summary.png"],
])
def test_only_writes_exactly_the_named_outputs(default_run, tmp_path, only):
    from rsforge.segmentation.pipeline import SELECTABLE_OUTPUTS

    out = tmp_path / "out"
    _run(MULTI_SENSOR, out, "--only", ",".join(only))
    full, kept = _tree(default_run), _tree(out)

    for name in SELECTABLE_OUTPUTS:
        a = {k: v for k, v in full.items() if k == name or k.startswith(name + "/")}
        b = {k: v for k, v in kept.items() if k == name or k.startswith(name + "/")}
        if name in only:
            # Same file set, same bytes: frame manifests included.
            assert b.keys() == a.keys(), name
            assert all(b[k] == a[k] for k in a), f"{name} differs from a default run"
        else:
            assert not b, f"{name} was written though --only did not name it"
    # _summary.json is always written, and is the default run's.
    assert kept["_summary.json"] == full["_summary.json"]
    # Nothing outside the selection and the summary.
    stray = [k for k in kept if k != "_summary.json"
             and not any(k == n or k.startswith(n + "/") for n in only)]
    assert not stray, stray


@pytest.mark.parametrize("value, needle", [
    ("frames/bogus", "frames/bogus"),
    ("frames/class,instances", "instances"),
    ("", "names no output"),
    (" , ", "names no output"),
])
def test_only_refuses_an_unknown_or_empty_selection(tmp_path, capsys, value, needle):
    with pytest.raises(SystemExit) as exc:
        _run(SEG_SENSOR, tmp_path / "out", "--only", value)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert needle in err, err
    if "names no output" not in needle:
        # The refusal lists what IS valid.
        from rsforge.segmentation.pipeline import SELECTABLE_OUTPUTS
        assert all(n in err for n in SELECTABLE_OUTPUTS), err
    assert not (tmp_path / "out").exists(), "a refused run wrote output"


def test_only_lists_its_names_in_help(capsys):
    from rsforge.segmentation import cli as seg_cli
    from rsforge.segmentation.pipeline import SELECTABLE_OUTPUTS
    # run_lane swallows the clean exit --help makes.
    harness.run_lane(seg_cli.main, ["segmentation-analysis", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--only" in help_text
    for name in SELECTABLE_OUTPUTS:
        assert name in help_text, name


def test_a_dropped_frame_is_still_reported_when_no_frames_are_rendered(
        tmp_path, capsys):
    """The ledger is built at collection, not by a render stage: skipping every
    render stage must not make a dropped frame disappear."""
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(SEG_SENSOR, tmp_path / "capture")
    victim = sorted((capture / "raw").glob("*.png"))[0]
    break_idat_crc(victim)

    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        _run(capture, out, "--only", "_summary.png")
    assert exc.value.code == EXIT_DROPPED_FRAMES
    assert "DROPPED" in capsys.readouterr().out
    summary = json.loads((out / "_summary.json").read_text())
    assert int(victim.stem) in [d["frame"] for d in summary["dropped_frames"]]
    assert not (out / "frames").exists()


def _break_metadata(capture: Path) -> list[int]:
    """Make frame 11's metadata undecodable and give frame 12 start > end."""
    meta = capture / "metadata"
    (meta / "000011.json").write_text('{"frame": 11, "capture_end_ns": ')
    doc = json.loads((meta / "000012.json").read_text())
    doc["capture_start_ns"], doc["capture_end_ns"] = 900, 100
    (meta / "000012.json").write_text(json.dumps(doc))
    return [11, 12]


def test_a_metadata_drop_is_reported_whatever_only_keeps(tmp_path, capsys):
    """Collection reads every frame's metadata inside its guard, so a broken
    metadata file is a READ drop before any render stage: leaving out the
    frames folders (and with them the manifest join's second read) must not
    hide it, nor change the summary."""
    from rsforge.common.frame_drops import EXIT_DROPPED_FRAMES

    capture = copy_capture(SEG_SENSOR, tmp_path / "capture")
    victims = _break_metadata(capture)

    summaries = {}
    for only in (None, "_summary.png", "sequence", "frames/class"):
        out = tmp_path / f"out_{(only or 'default').replace('/', '_')}"
        with pytest.raises(SystemExit) as exc:
            _run(capture, out, *([] if only is None else ["--only", only]))
        assert exc.value.code == EXIT_DROPPED_FRAMES, only
        assert "DROPPED" in capsys.readouterr().out, only
        raw = (out / "_summary.json").read_bytes()
        summary = json.loads(raw)
        assert sorted(d["frame"] for d in summary["dropped_frames"]) == victims, only
        assert all(d["stage"] == "read" for d in summary["dropped_frames"]), only
        summaries[only] = raw
    assert len(set(summaries.values())) == 1, "the summary depends on --only"
