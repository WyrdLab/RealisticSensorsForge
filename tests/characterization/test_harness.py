"""Self-tests for the characterization harness (no lane, no fixture)."""
import json

from tests.characterization import harness


def _make_output(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "frames" / "000001.png").write_text("x")
    (tmp_path / "frames" / "_frame_manifest.json").write_text(json.dumps({
        "schema_version": 3, "sensor_type": "t", "frame_count": 1,
        "intrinsics": None, "frames": [{"frame_number": 1, "capture_start_ns": 5,
        "capture_end_ns": 5, "pose": None, "files": ["000001.png"]}],
        "frame_map": {"1": "000001.png"}}))
    (tmp_path / "_summary.json").write_text(json.dumps({"mean": 1.0000001, "n": 3}))
    (tmp_path / "stats.csv").write_text("frame,v\n1,2\n2,3\n")


def test_fingerprint_captures_structure(tmp_path):
    _make_output(tmp_path)
    fp = harness.fingerprint(tmp_path)
    assert fp["tree"] == ["_summary.json", "frames/000001.png",
                          "frames/_frame_manifest.json", "stats.csv"]
    m = fp["manifests"]["frames/_frame_manifest.json"]
    assert m["schema_version"] == 3 and m["frame_count"] == 1
    assert m["frame_numbers"] == [1]
    assert m["row_keys"] == ["capture_end_ns", "capture_start_ns", "files",
                             "frame_number", "pose"]
    assert m["timestamps_present"] is True
    assert fp["csv"]["stats.csv"] == {"header": ["frame", "v"], "rows": 2}
    assert fp["summary"]["n"] == 3


def test_fingerprint_strips_volatile_summary_fields(tmp_path):
    # Execution-context fields (timing, abs path, worker count) must not be
    # pinned — they drift run-to-run / across machines.
    (tmp_path / "_summary.json").write_text(json.dumps({
        "mean": 2.0, "elapsed_seconds": 0.37,
        "source_dir": "/abs/machine/path/raw", "workers": 8,
        "nested": {"elapsed_seconds": 0.1, "real": 5}}))
    fp = harness.fingerprint(tmp_path)
    assert fp["summary"] == {"mean": 2.0, "nested": {"real": 5}}


def test_assert_fingerprint_tolerates_float_drift(tmp_path, monkeypatch):
    # This exercises compare behavior, so force compare mode even when the whole
    # suite is run under REGEN_GOLDENS=1 (the documented re-baseline command) —
    # otherwise assert_fingerprint would write instead of comparing and the
    # structural-mismatch case below could never raise.
    monkeypatch.delenv("REGEN_GOLDENS", raising=False)
    _make_output(tmp_path)
    fp = harness.fingerprint(tmp_path)
    golden = tmp_path / "g.json"
    golden.write_text(json.dumps(fp))
    # numeric drift within tolerance passes; structural change fails.
    fp["summary"]["mean"] = 1.0000009
    harness.assert_fingerprint(fp, golden)  # no raise
    fp["tree"].append("extra.png")
    try:
        harness.assert_fingerprint(fp, golden)
        raised = False
    except AssertionError:
        raised = True
    assert raised


def test_regen_writes_golden(tmp_path, monkeypatch):
    _make_output(tmp_path)
    fp = harness.fingerprint(tmp_path)
    golden = tmp_path / "new_golden.json"
    monkeypatch.setenv("REGEN_GOLDENS", "1")
    harness.assert_fingerprint(fp, golden)  # writes instead of comparing
    assert golden.exists() and json.loads(golden.read_text())["summary"]["n"] == 3
