"""Unit pins for the drop ledger, the retry, and the page-cache evict.

Companion to ``tests/test_lane_drop_reporting.py``, which drives a real lane over
a deliberately corrupted PNG. These pin the mechanism; that one pins that the
lane actually uses it.
"""
import json
import struct
import zlib
from pathlib import Path

import pytest

from rsforge.common.frame_drops import (
    DropLedger, EXIT_DROPPED_FRAMES, FrameDecodeError, STAGE_READ, STAGE_RENDER,
    drop_page_cache, read_with_retry,
)


# ── the ledger ──────────────────────────────────────────────────────────────

def test_empty_ledger_is_falsey_and_reports_nothing(capsys):
    ledger = DropLedger()
    assert not ledger
    assert ledger.count == 0
    ledger.report(100)
    assert capsys.readouterr().out == ""


def test_empty_ledger_still_states_the_count_in_the_summary():
    # The whole point: "nothing dropped" must be ASSERTABLE, not inferred from
    # a missing key. A run that cannot say it dropped zero frames is the run
    # that lost 011849.
    assert DropLedger().as_summary() == {"frames_dropped": 0}


def test_summary_lists_every_drop_with_frame_stage_and_path():
    ledger = DropLedger()
    ledger.record(11849, "/cap/rgb/011849.png", STAGE_READ)
    ledger.record(7, "/cap/rgb/000007.png", STAGE_RENDER)

    summary = ledger.as_summary()
    assert summary["frames_dropped"] == 2
    assert summary["dropped_frames"] == [
        {"frame": 7, "stage": STAGE_RENDER, "path": "/cap/rgb/000007.png"},
        {"frame": 11849, "stage": STAGE_READ, "path": "/cap/rgb/011849.png"},
    ]
    # It has to survive the trip into _summary.json.
    assert json.loads(json.dumps(summary)) == summary


def test_report_names_the_frame_and_its_path(capsys):
    ledger = DropLedger()
    ledger.record(11849, "/cap/rgb/011849.png", STAGE_READ)
    ledger.report(27913, consequence="Absent from frame_statistics.csv.")

    out = capsys.readouterr().out
    assert "DROPPED 1 of 27913 frames" in out
    assert "1 unreadable" in out
    assert "011849" in out and "/cap/rgb/011849.png" in out
    assert "Absent from frame_statistics.csv." in out


def test_report_caps_the_console_list_but_the_json_keeps_all():
    ledger = DropLedger()
    for f in range(50):
        ledger.record(f, f"/cap/{f:06d}.png", STAGE_READ)
    assert len(ledger.as_summary()["dropped_frames"]) == 50

    lines = []
    ledger.report(50, printer=lines.append)
    listed = [ln for ln in lines if ln.strip().startswith("frame ")]
    assert len(listed) == 20
    assert any("and 30 more" in ln for ln in lines)


def test_record_none_results_pairs_a_failure_with_its_frame():
    work = [("/cap/000001.png", 1), ("/cap/000002.png", 2), ("/cap/000003.png", 3)]
    results = ["ok", None, "ok"]

    ledger = DropLedger()
    ledger.record_none_results(work, results, STAGE_READ)

    assert ledger.frames == [2]
    assert ledger.as_summary()["dropped_frames"][0]["path"] == "/cap/000002.png"


def test_record_none_results_treats_a_false_render_as_a_drop():
    # Render workers signal failure with False, not None.
    ledger = DropLedger()
    ledger.record_none_results([("/cap/000004.png", 4)], [False], STAGE_RENDER)
    assert ledger.count == 1
    assert ledger.count_at(STAGE_RENDER) == 1


def test_record_none_results_refuses_a_length_mismatch():
    # Positional pairing is only sound if the lists line up; silently zipping
    # the short one would mis-attribute every failure after the first gap.
    with pytest.raises(ValueError, match="submission order"):
        DropLedger().record_none_results([("/a.png", 1), ("/b.png", 2)], [None])


# ── the retry ───────────────────────────────────────────────────────────────

def test_read_with_retry_recovers_a_loader_that_fails_once(tmp_path, capsys):
    target = tmp_path / "000001.png"
    target.write_bytes(b"x")
    calls = []

    def flaky(path):
        calls.append(path)
        return None if len(calls) == 1 else "pixels"

    assert read_with_retry(flaky, target) == "pixels"
    assert len(calls) == 2
    # A recovery is never silent -- it is the evidence that the HOST is faulty.
    assert "RECOVERED" in capsys.readouterr().out


def test_read_with_retry_gives_up_and_returns_none(tmp_path):
    target = tmp_path / "000001.png"
    target.write_bytes(b"x")
    calls = []

    def always_fails(path):
        calls.append(path)
        return None

    assert read_with_retry(always_fails, target, retries=2) is None
    assert len(calls) == 3  # first attempt + 2 retries


def test_read_with_retry_does_not_retry_a_success(tmp_path):
    calls = []

    def ok(path):
        calls.append(path)
        return "pixels"

    read_with_retry(ok, tmp_path / "missing.png")
    assert len(calls) == 1


def test_drop_page_cache_is_best_effort_never_raising(tmp_path):
    target = tmp_path / "f.bin"
    target.write_bytes(b"0" * 8192)
    assert drop_page_cache(target) in (True, False)
    # A file that is not there is not an error -- eviction is an optimization.
    assert drop_page_cache(tmp_path / "nope.bin") is False


# ── the exception ───────────────────────────────────────────────────────────

def test_frame_decode_error_carries_its_path():
    err = FrameDecodeError("undecodable", "/cap/000003.png")
    assert err.path == "/cap/000003.png"
    assert isinstance(err, RuntimeError)


def test_exit_code_is_nonzero():
    # run-all reads only zero/non-zero; a lane that drops frames must not look
    # successful to it.
    assert EXIT_DROPPED_FRAMES != 0


# ── record_unique / merge (2026-08-13) ──────────────────────────────────────
#
# Three call sites carried their own `already = set(ledger.frames)` loop before
# this landed. The rule they each implemented: a frame is counted ONCE however
# many readers report it — which is not an edge case but the normal state of a
# blocked pass, where the look-back frame is always read twice.

def test_record_unique_counts_a_frame_once_however_often_it_is_reported():
    from rsforge.common.frame_drops import DropLedger, STAGE_READ

    led = DropLedger()
    assert led.record_unique(7, "/a/000007.png", STAGE_READ) is True
    assert led.record_unique(7, "/a/000007.png", STAGE_READ) is False
    assert led.record_unique(8, "/a/000008.png", STAGE_READ) is True
    assert led.count == 2
    assert led.frames == [7, 8]


def test_record_unique_keeps_the_FIRST_report_not_the_last():
    """Results arrive in submission order, so first-wins is block order — the
    same path and stage the sequential pass would have written."""
    from rsforge.common.frame_drops import DropLedger, STAGE_READ, STAGE_RENDER

    led = DropLedger()
    led.record_unique(3, "/owner/000003.png", STAGE_READ)
    led.record_unique(3, "/readahead/000003.png", STAGE_RENDER)
    assert led.drops == [(3, STAGE_READ, "/owner/000003.png")]


def test_record_unique_sees_drops_recorded_the_plain_way():
    """A lane's pass 1 uses record()/record_none_results; pass 2 dedups against
    it. If record() did not maintain the set, pass 2 would double-count."""
    from rsforge.common.frame_drops import DropLedger, STAGE_READ

    led = DropLedger()
    led.record(4, "/a/000004.png", STAGE_READ)
    assert led.record_unique(4, "/a/000004.png", STAGE_READ) is False
    assert led.count == 1


def test_record_unique_survives_a_ledger_built_from_existing_drops():
    """The set is derived state; a dataclass-constructed ledger must rebuild it."""
    from rsforge.common.frame_drops import DropLedger, STAGE_READ

    led = DropLedger(drops=[(9, STAGE_READ, "/a/000009.png")])
    assert led.record_unique(9, "/a/000009.png", STAGE_READ) is False
    assert led.count == 1


def test_merge_folds_a_second_pass_ledger_in_once_per_frame():
    """dvs: the batch pass and the ghost pass each read every file, so a frame
    that fails in both is one dropped frame, not two."""
    from rsforge.common.frame_drops import DropLedger, STAGE_READ

    batch = DropLedger()
    batch.record(2, "/a/000002.csv", STAGE_READ)
    ghost = DropLedger()
    ghost.record(2, "/a/000002.csv", STAGE_READ)   # same frame, second reader
    ghost.record(5, "/a/000005.csv", STAGE_READ)   # only the ghost pass saw it

    assert batch.merge(ghost) == 1
    assert batch.frames == [2, 5]
    assert batch.count == 2


def test_merge_of_an_empty_ledger_changes_nothing():
    from rsforge.common.frame_drops import DropLedger, STAGE_READ

    led = DropLedger()
    led.record(1, "/a/000001.png", STAGE_READ)
    before = list(led.drops)
    assert led.merge(DropLedger()) == 0
    assert led.drops == before


def test_the_derived_set_does_not_leak_into_equality_or_the_summary():
    """`_seen` is bookkeeping. If it reached __eq__ or as_summary, every golden
    carrying frames_dropped would churn."""
    from rsforge.common.frame_drops import DropLedger, STAGE_READ

    a, b = DropLedger(), DropLedger()
    a.record_unique(1, "/a/000001.png", STAGE_READ)
    b.record(1, "/a/000001.png", STAGE_READ)
    assert a == b
    assert set(a.as_summary()) <= {"frames_dropped", "dropped_frames"}


# ── the per-item guard (ADR 0007's policy, in one place) ────────────────────

def test_guarded_item_adds_no_key_to_a_successful_payload():
    """A payload whose keys already cover its identity comes back with exactly
    its own content ON PURPOSE: flow writes each frame's dict straight into
    _summary.json, so an added key would move its golden. (The returned dict is
    a new object -- what is preserved is the content, not the identity of the
    object.)"""
    from rsforge.common.frame_drops import guarded_item

    payload = {"frame": 3, "mean_magnitude": 1.5}
    out = guarded_item(lambda: payload, identity={"frame": 3})
    assert out == payload
    assert list(out) == list(payload)


def test_guarded_item_carries_a_decode_errors_path():
    from rsforge.common.frame_drops import guarded_item

    def boom():
        raise FrameDecodeError("could not read PNG: /x/000007.png", "/x/000007.png")

    out = guarded_item(boom, identity={"frame": 7})
    assert out["frame"] == 7
    assert out["success"] is False
    assert out["error_path"] == "/x/000007.png"


def test_guarded_item_turns_any_other_exception_into_a_frame_error():
    """ADR 0007: the item is reported, not retried, and never aborts the run."""
    from rsforge.common.frame_drops import guarded_item

    def boom():
        raise ValueError("nope")

    out = guarded_item(boom, identity={"iid": 4, "frame": 7})
    assert out == {"iid": 4, "frame": 7, "success": False,
                   "error": "nope", "error_path": ""}


def test_record_item_failures_names_each_frame_once_with_its_path():
    results = [
        {"frame": 1, "success": True},
        {"frame": 2, "success": False, "error": "decode",
         "error_path": "/cap/raw_instance/000002.png"},
        {"frame": 3, "success": False, "error": "savefig blew up",
         "error_path": "", "output_path": "/out/frames/class/000003.png"},
        {"frame": 3, "success": False, "error": "and again", "error_path": "",
         "output_path": "/out/frames/instance/000003.png"},
    ]
    dropped = DropLedger()
    assert dropped.record_item_failures(results) == 2
    assert dropped.frames == [2, 3]

    by_frame = {f: (s, p) for f, s, p in dropped.drops}
    assert by_frame[2] == (STAGE_RENDER, "/cap/raw_instance/000002.png")
    assert by_frame[3] == (STAGE_RENDER, "/out/frames/class/000003.png")


def test_record_item_failures_leaves_an_earlier_read_drop_at_read():
    """A frame whose raster will not decode fails its render too. Named ONCE, at
    read -- where the fault actually is."""
    dropped = DropLedger()
    dropped.record(5, "/cap/raw_instance/000005.png", STAGE_READ)

    assert dropped.record_item_failures(
        [{"frame": 5, "success": False, "error": "x", "error_path": ""}]) == 0
    assert dropped.drops == [(5, STAGE_READ, "/cap/raw_instance/000005.png")]


def test_record_item_failures_names_the_output_the_item_was_writing():
    """A failure that is NOT a decode has no source file to blame, so the drop
    names the artifact now missing -- and it must be the one that FAILED. Naming
    a sibling output that exists on disk sends the reader to the wrong file."""
    dropped = DropLedger()
    dropped.record_item_failures([{
        "frame": 12, "success": False, "error": "savefig blew up",
        "error_path": "", "output_path": "/out/frames/instance/000012.png",
    }])
    assert dropped.drops == [(12, STAGE_RENDER, "/out/frames/instance/000012.png")]


def test_a_decode_failure_still_blames_the_source_file_not_the_output():
    dropped = DropLedger()
    dropped.record_item_failures([{
        "frame": 12, "success": False, "error": "will not decode",
        "error_path": "/cap/raw_instance/000012.png",
        "output_path": "/out/frames/instance/000012.png",
    }])
    assert dropped.drops == [(12, STAGE_RENDER, "/cap/raw_instance/000012.png")]


def test_an_absent_file_failure_names_the_file_not_the_message(tmp_path):
    """FrameDecodeError is not the only failure that is ABOUT a file.

    ``read_image`` raises FileNotFoundError for an absent frame, and that drop
    used to land in the ledger with the MESSAGE in its path column -- a string
    that reads like a path and is not one. ``.filename`` is the carrier, and it
    is set only when the raiser used the errno form.
    """
    from rsforge.common.capture_reader import read_image
    from rsforge.common.frame_drops import guarded_item

    missing = tmp_path / "rgb" / "000009.png"
    result = guarded_item(lambda: {"image": read_image(missing)},
                          identity={"frame": 9})
    assert result["error_path"] == str(missing)

    dropped = DropLedger()
    dropped.record_item_failures([result], STAGE_READ)
    assert dropped.drops == [(9, STAGE_READ, str(missing))]


def test_a_failure_about_no_file_still_leaves_the_path_empty():
    """The other half: not every exception is about a file, and inventing one
    would be worse than the message. ``getattr(e, "filename", "")`` must not
    manufacture a path for a plain error."""
    from rsforge.common.frame_drops import guarded_item

    def boom():
        raise ValueError("the maths did not work")

    assert guarded_item(boom, identity={"frame": 4})["error_path"] == ""


def test_a_payload_that_returns_none_raises_rather_than_passing_silently():
    """A None result would merge to a bare identity and read as SUCCESS -- the
    2026-08-10 shape (a frame that produced nothing, reported as fine). No
    current payload does it; this is what keeps it that way."""
    from rsforge.common.frame_drops import guarded_item

    with pytest.raises(TypeError, match="return a dict or raise"):
        guarded_item(lambda: None, identity={"frame": 2})
