"""Unit/regression tests for the depth lane (no golden fixture)."""
import pytest

from rsforge.depth import core


def test_load_frame_fails_loudly_without_openexr(monkeypatch, tmp_path):
    # Simulate OpenEXR not installed: load_frame must raise a clear, actionable
    # error naming the dependency — not return None silently (depth#5).
    monkeypatch.setattr(core, "HAS_OPENEXR", False)
    fake = tmp_path / "000000.exr"
    fake.write_bytes(b"")
    with pytest.raises(RuntimeError, match="OpenEXR"):
        core.load_frame(fake)


def test_saturated_sky_is_not_a_surface():
    # The depth EXR saturates at 65504 (half-float max) for sky / no-hit;
    # 90% of a MultiCamera fixture frame is that value. The lane's
    # stats, coverage, colorize and edges must use capture_reader's one validity
    # policy and treat it as no hit, not as a surface 655 m away.
    import numpy as np
    d = np.array([[100.0, 65504.0], [200.0, np.inf]], dtype=np.float32)

    st = core.compute_frame_stats(d, 7)
    assert st.valid_pixels == 2 and st.total_pixels == 4
    assert st.coverage == 0.5
    assert (st.min_depth, st.max_depth, st.mean_depth) == (100.0, 200.0, 150.0)

    assert core.compute_coverage_map(d).tolist() == [[255, 0], [255, 0]]
    col = core.colorize_depth(d, 0.0, 1000.0)
    assert col[0, 1].tolist() == [0, 0, 0]          # sky drawn black
    assert col[0, 0].tolist() != [0, 0, 0]          # a surface is not
    edges = core.compute_edge_map(d)
    assert edges[0, 1] == 0 and edges[1, 1] == 0    # no edge value on sky


def test_all_sky_frame_has_zero_coverage():
    import numpy as np
    d = np.full((3, 3), 65504.0, dtype=np.float32)
    st = core.compute_frame_stats(d, 0)
    assert st.valid_pixels == 0 and st.coverage == 0.0
    # No depth at all, never a 0 cm sentinel (2026-10-27).
    assert st.empty and st.max_depth is None
