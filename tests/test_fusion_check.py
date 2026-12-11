"""``fuse-annotate --check`` reads an output tree and says whether it finished.

Plan 2026-08-25 §7 (D4-B). Five failed runs on the owner's cluster produced
~380,000 PNGs and no summary at all: the only signal that a run died was the
ABSENCE of files nobody was looking for, and "a completion state detectable
solely by absence is a state that gets missed" (an annotation-report review).

No new marker file: ``_index.json`` is written LAST by ``run_annotate``, so it
already IS the completion marker. ``--check`` is how a caller asks about it, and
it writes nothing (the ``--list-targets``/``--dry-run`` precedent).

A completed run that NAMED its drops is complete -- it already exited non-zero
when it ran, and the drop line here is information, not a second verdict. Only a
tree that cannot account for itself is INCOMPLETE.
"""
import json
import shutil
from pathlib import Path

import pytest

from rsforge.fusion import annotate, cli_annotate
from tests.characterization import harness
from tests.test_fusion_drop_reporting import ALIGNED, RGB_FRAME_2, TARGET
from tests.test_lane_drop_reporting import break_idat_crc


def _annotate(capture, out):
    """A real run, overlays included -- the tree under test must be a real tree."""
    harness.run_lane(
        cli_annotate.main,
        ["fuse-annotate", str(capture), "-o", str(out), "-w", "1", "-q"])


def _check(out, capsys):
    """``--check`` in-process; returns (exit code, stdout lines)."""
    code = 0
    try:
        harness.run_lane(cli_annotate.main, ["fuse-annotate", "--check", str(out)])
    except SystemExit as exc:                      # harness re-raises non-zero
        code = exc.code
    return code, capsys.readouterr().out.splitlines()


@pytest.fixture(scope="module")
def control_tree(tmp_path_factory):
    """One complete run, shared: the mutating tests copy it rather than re-run it."""
    out = tmp_path_factory.mktemp("control") / "out"
    _annotate(ALIGNED, out)
    return out


def _copy(control_tree, tmp_path):
    dst = tmp_path / "out"
    shutil.copytree(control_tree, dst)
    return dst


def test_a_complete_tree_checks_out(control_tree, capsys):
    code, lines = _check(control_tree, capsys)
    assert code == 0, lines
    assert lines[-1] == "complete", lines


def test_a_missing_index_is_the_unfinished_run(control_tree, tmp_path, capsys):
    """The index is the marker, so its absence is the whole finding."""
    out = _copy(control_tree, tmp_path)
    (out / "_index.json").unlink()

    code, lines = _check(out, capsys)
    assert code == 1
    assert "incomplete: no _index.json" in lines[0], lines
    assert lines[-1] == "INCOMPLETE", lines


def test_a_short_annotations_dir_is_named_with_its_count(control_tree, tmp_path,
                                                         capsys):
    """An index that says 3 over a directory holding 2 is exactly the lie the
    check exists to catch -- and the message must say WHICH target and HOW short,
    or the operator is back to counting files by hand."""
    out = _copy(control_tree, tmp_path)
    # A FRAME record by name, not `sorted(...)[-1]`: `_` sorts after `9`, so the
    # last entry is `_frame_manifest.json` and the guard would delete a sidecar
    # the count never looks at -- passing green against the unsabotaged code.
    victim = (out / "BP_TestSensor" / "SceneCaptureSensor" / "annotations"
              / "rgb" / "000003.json")
    assert victim.is_file(), "the frame this guard removes is not there"
    victim.unlink()

    code, lines = _check(out, capsys)
    assert code == 1
    assert any(f"{TARGET}: annotations/rgb holds 2 of 3 records" in ln
               for ln in lines), lines
    assert lines[-1] == "INCOMPLETE", lines


def test_a_completed_run_with_named_drops_is_complete_and_says_so(tmp_path, capsys):
    """The drop line is INFORMATION, not a failure.

    A run that dropped a frame already exited ``EXIT_DROPPED_FRAMES`` when it
    ran; the tree it left behind is complete -- every file the index promises is
    on disk. Making the drop a second failure here would mean no tree from a
    lossy host could ever check out, and the operator would learn to ignore the
    check.
    """
    capture = tmp_path / "capture"
    shutil.copytree(ALIGNED, capture)
    break_idat_crc(capture / RGB_FRAME_2)
    out = tmp_path / "out"
    try:
        _annotate(capture, out)                    # exits non-zero: it dropped one
    except SystemExit:
        pass
    capsys.readouterr()                            # discard the run's own output
    assert json.loads((out / "_index.json").read_text())["totals"]["frames_dropped"] == 1

    code, lines = _check(out, capsys)
    assert code == 0, lines
    assert any(f"{TARGET}: 1 frame(s) dropped" in ln for ln in lines), lines
    assert lines[-1] == "complete", lines


def test_a_partial_index_is_not_complete(control_tree, tmp_path, capsys):
    """The reader side of ``--start-frame``.

    ``run_annotate`` now writes exactly this shape on every run (commit 8;
    ``tests/test_fusion_slice.py`` pins the writer end to end). This test keeps
    injecting it rather than producing it, so the READER stays pinned on the
    literal index shape even if the writer changes how it decides to set it.
    """
    out = _copy(control_tree, tmp_path)
    index = json.loads((out / "_index.json").read_text())
    index["partial"] = True
    index["frame_range"] = [2, 3]
    (out / "_index.json").write_text(json.dumps(index, indent=2, sort_keys=True))

    code, lines = _check(out, capsys)
    assert code == 1
    assert any("partial: covers 2–3" in ln for ln in lines), lines
    assert lines[-1] == "INCOMPLETE", lines


def test_check_writes_nothing(control_tree, tmp_path, capsys):
    """The --list-targets precedent: a read-only mode that touches no byte."""
    out = _copy(control_tree, tmp_path)
    before = {p: p.stat().st_mtime_ns for p in sorted(out.rglob("*")) if p.is_file()}

    _check(out, capsys)

    after = {p: p.stat().st_mtime_ns for p in sorted(out.rglob("*")) if p.is_file()}
    assert after == before


def test_check_output_is_pure(control_tree):
    """The unit seam the CLI is a printer for."""
    ok, lines = annotate.check_output(control_tree)
    assert ok is True and lines == [], lines


def test_a_path_that_is_not_a_tree_says_so_instead(control_tree, tmp_path):
    """A typo in OUT_DIR must not read as "your run died".

    The two are different problems with different fixes, and the operator acts
    on the message: "the run did not finish" sends someone to the cluster logs
    for a run that was never pointed at this path at all.
    """
    missing = Path(control_tree) / "nope"
    ok, lines = annotate.check_output(missing)
    assert ok is False
    assert lines == [f"not a directory: {missing}"]

    a_file = tmp_path / "not-a-dir.txt"
    a_file.write_text("")
    ok, lines = annotate.check_output(a_file)
    assert ok is False and lines == [f"not a directory: {a_file}"]


def test_a_real_directory_with_no_index_is_still_the_unfinished_run(tmp_path):
    """The other side of the same fork: the directory EXISTS and holds no index."""
    empty = tmp_path / "out"
    empty.mkdir()
    ok, lines = annotate.check_output(empty)
    assert ok is False
    assert lines == ["incomplete: no _index.json (the run did not finish)"]


def test_a_truncated_index_is_a_finding_not_a_traceback(control_tree, tmp_path,
                                                        capsys):
    """The index write is not atomic, so a kill lands here.

    ``run_annotate`` writes ``_index.json`` with a plain ``write_text``: a run
    killed mid-write leaves a file that EXISTS and does not parse -- exactly the
    state this command is for. A JSONDecodeError escaping would take the verdict
    line with it, and the verdict line is the whole promise (always last).
    """
    out = _copy(control_tree, tmp_path)
    (out / "_index.json").write_text('{"targets": [')

    code, lines = _check(out, capsys)
    assert code == 1
    assert lines[0] == "incomplete: _index.json unreadable (truncated write?)", lines
    assert lines[-1] == "INCOMPLETE", lines


def test_an_error_target_is_named_and_does_not_fail_the_check(control_tree,
                                                              tmp_path, capsys):
    """A NAMED target that failed wrote nothing -- and that is accounted for.

    Silence here was the bug: the index says ``targets_error: 1`` and the check
    printed a bare ``complete``, which is the "looks populated" failure in a
    smaller costume. It is INFORMATION, not a verdict: the index names the
    failure and the run already exited 1 when it ran, so the tree is an accurate
    record of what happened. A SKIPPED target stays silent -- discovery
    reporting a target it cannot use is routine, not a run event.
    """
    out = _copy(control_tree, tmp_path)
    index = json.loads((out / "_index.json").read_text())
    index["targets"].append({
        "target": "BP_TestSensor/DepthSensor", "actor": "BP_TestSensor",
        "sensor": "DepthSensor", "kind": "depth", "target_stream": "raw",
        "status": "error", "reason": "no camera model published"})
    index["targets"].append({
        "target": "BP_TestSensor/FlowSensor", "actor": "BP_TestSensor",
        "sensor": "FlowSensor", "kind": "flow", "target_stream": "raw",
        "status": "skipped", "reason": "the folder does not exist"})
    index["totals"]["targets_error"] = 1
    index["totals"]["targets_skipped"] = 1
    (out / "_index.json").write_text(json.dumps(index, indent=2, sort_keys=True))

    code, lines = _check(out, capsys)
    assert code == 0, lines
    assert ("BP_TestSensor/DepthSensor: error — no camera model published"
            in lines), lines
    assert not any("FlowSensor" in ln for ln in lines), lines
    assert lines[-1] == "complete", lines


def test_an_index_written_before_the_drop_ledger_still_checks_out(control_tree,
                                                                  tmp_path, capsys):
    """``--check`` is a READER of past trees, and the past is on the cluster.

    ``frames_dropped`` reached the index record in ``1d2d28c`` (2026-08-25,
    commit 1 of this same plan). Every ``_index.json`` written before it lacks
    the key on both the target records and ``totals`` -- series0/1 completed on
    21 Aug are exactly that shape, and they are the trees someone points this
    command at. A reader tolerates a key that did not exist yet; the WRITER
    never omits it, which is why the drop test above still pins it.

    The shape here is taken from a real pre-fix tree (the plan's own §6
    reproduction control), not invented: `frames_processed` IS present, only the
    ledger fields are missing.
    """
    out = _copy(control_tree, tmp_path)
    index = json.loads((out / "_index.json").read_text())
    for rec in index["targets"]:
        del rec["frames_dropped"]
        assert "frames_processed" in rec       # the pre-fix shape kept this one
    del index["totals"]["frames_dropped"]
    (out / "_index.json").write_text(json.dumps(index, indent=2, sort_keys=True))

    code, lines = _check(out, capsys)
    assert code == 0, lines
    assert not any("dropped" in ln for ln in lines), lines
    assert lines[-1] == "complete", lines


def test_a_mode_that_needs_a_capture_says_so_without_one(capsys):
    """``session_dir`` went optional for --check; every other mode still needs it.

    argparse cannot express "required unless --check", so the guard is hand-
    written -- and a hand-written usage error is one nothing else pins.
    """
    with pytest.raises(SystemExit) as exc:
        harness.run_lane(cli_annotate.main, ["fuse-annotate", "--list-targets"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "session_dir is required (or pass --check OUT_DIR)" in err, err
