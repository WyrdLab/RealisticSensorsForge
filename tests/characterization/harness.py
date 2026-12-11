"""Hermetic golden-fingerprint harness for lane characterization.

A lane is run in-process; its output dir is reduced to a structural+numeric
fingerprint compared against a committed golden. Structure is matched exactly;
floats within a relative tolerance (absorbs minor dep-version skew). Set
REGEN_GOLDENS=1 to (re)write goldens instead of comparing.
"""
import csv
import json
import os
import re
import sys
from pathlib import Path

# Summary fields that are execution-context, not lane *behavior*: wall-clock
# timing, machine-specific absolute paths, and worker/core counts. They drift
# run-to-run and across machines, so a golden cannot pin them. Stripped from
# the summary before fingerprinting. Extend as new lanes surface such fields;
# each is a Phase-4 candidate (e.g. make source_dir relative). See Task 1.
VOLATILE_SUMMARY_KEYS = {"elapsed_seconds", "source_dir", "workers"}

# The committed capture fixtures (pre-RS-ADR-0034 form). The ``captures``
# fixture (tests/conftest.py) yields this or its ADR-0034 rewrite.
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "captures"


def run_lane(main, argv):
    """Invoke a lane ``main()`` in-process with ``argv`` (incl. prog name)."""
    old = sys.argv
    sys.argv = list(argv)
    try:
        main()
    except SystemExit as e:  # CLIs may sys.exit(0) on success
        if e.code not in (0, None):
            raise
    finally:
        sys.argv = old


def _normalize(obj):
    """Round floats so insignificant precision noise does not churn goldens."""
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize(v) for v in obj]
    return obj


def _strip_keys(obj, keys):
    """Recursively drop dict entries whose key is in ``keys`` (volatile fields)."""
    if isinstance(obj, dict):
        return {k: _strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_strip_keys(v, keys) for v in obj]
    return obj


def fingerprint(out_dir) -> dict:
    """Reduce an output dir to a comparable fingerprint."""
    out = Path(out_dir)
    tree = [p.relative_to(out).as_posix()
            for p in sorted(out.rglob("*")) if p.is_file()]
    fp = {"tree": tree, "manifests": {}, "summary": None, "csv": {}}
    for rel in tree:
        if rel.endswith("_frame_manifest.json"):
            data = json.loads((out / rel).read_text())
            frames = data.get("frames") or []
            fp["manifests"][rel] = {
                "schema_version": data.get("schema_version"),
                "sensor_type": data.get("sensor_type"),
                "frame_count": data.get("frame_count"),
                "frame_numbers": sorted(int(k) for k in data.get("frame_map", {})),
                "row_keys": sorted(frames[0].keys()) if frames else [],
                "has_intrinsics": data.get("intrinsics") is not None,
                # Pins the §5.3/§6.1 fusion property: is per-frame capture
                # time actually populated (from metadata), not left null? The
                # other fields pin row *keys*, not values, so without this a
                # lane could silently regress to null times. True iff every row
                # carries a non-null capture_start_ns AND capture_end_ns
                # (RS ADR-0034).
                "timestamps_present": bool(frames) and all(
                    f.get("capture_start_ns") is not None
                    and f.get("capture_end_ns") is not None for f in frames),
            }
        elif rel.endswith("_summary.json"):
            raw = _strip_keys(json.loads((out / rel).read_text()),
                              VOLATILE_SUMMARY_KEYS)
            fp["summary"] = _normalize(raw)
        elif rel.endswith(".csv"):
            with open(out / rel, newline="") as f:
                rows = list(csv.reader(f))
            fp["csv"][rel] = {"header": rows[0] if rows else [],
                              "rows": max(0, len(rows) - 1)}
    return fp


def _compare(a, b, rel_tol, path="root"):
    """Deep compare; floats within rel_tol, all else exact. Returns error or None."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return f"{path}: type mismatch {a!r} vs {b!r}"
        tol = rel_tol * max(1.0, abs(fb))
        return None if abs(fa - fb) <= tol else f"{path}: {fa} vs {fb} (>tol)"
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{path}: key set {sorted(a)} vs {sorted(b)}"
        for k in a:
            err = _compare(a[k], b[k], rel_tol, f"{path}.{k}")
            if err:
                return err
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            err = _compare(x, y, rel_tol, f"{path}[{i}]")
            if err:
                return err
        return None
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def assert_portable(fp) -> None:
    """No machine-specific absolute path may survive into a fingerprint.

    A golden is committed and compared on other machines, so an absolute path in
    one is a guaranteed future false failure — and worse, it is invisible until
    someone else runs the suite. This happened on 2026-08-19: a target that gets
    SKIPPED carries a free-text ``reason`` embedding its absolute sensor dir, and
    the per-file ``VOLATILE`` key drop could not see inside a value. It was
    caught by hand before the re-baseline froze it.

    So the requirement is enforced here rather than stated in a docstring: a
    fingerprint that normalises only the paths someone thought of (the fixtures
    root, but not the pytest ``tmp_path`` output dir, which also varies per run)
    would sail through ``REGEN_GOLDENS=1`` with nothing noticing. Call this from
    every ``_fingerprint``.
    """
    def walk(obj, path="root"):
        if isinstance(obj, str):
            # POSIX absolute, plus Windows drive letters (captures reach this
            # tree through DrvFs and a Windows-side run writes C:\... strings).
            if obj.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", obj) \
                    or "/mnt/" in obj or "\\" in obj and ":" in obj:
                raise AssertionError(
                    f"absolute path leaked into the fingerprint at {path}: {obj!r} "
                    "— normalise it before it is committed to a golden")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")
    walk(fp)


def assert_fingerprint(fp, golden_path, rel_tol=1e-3):
    """Compare ``fp`` to the golden at ``golden_path`` (or regen when asked)."""
    golden_path = Path(golden_path)
    if os.environ.get("REGEN_GOLDENS") == "1":
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(json.dumps(fp, indent=2, sort_keys=True))
        return
    assert golden_path.exists(), f"missing golden {golden_path} (run REGEN_GOLDENS=1)"
    golden = json.loads(golden_path.read_text())
    err = _compare(fp, golden, rel_tol)
    assert err is None, f"fingerprint drift: {err}"
