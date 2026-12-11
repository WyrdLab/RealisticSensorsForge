"""Characterization + unit tests for common.discovery."""
from rsforge.common import discovery


def _touch(d, *names):
    for n in names:
        (d / n).write_text("x")


def test_discover_frames_numeric_only(tmp_path):
    sub = tmp_path / "raw"
    sub.mkdir()
    _touch(sub, "000001.exr", "000003.exr", "notaframe.exr")
    assert discovery.discover_frames(tmp_path, "raw", ("exr",)) == [1, 3]


def test_discover_frames_missing_subfolder(tmp_path):
    assert discovery.discover_frames(tmp_path, "nope", ("exr",)) == []


def test_frame_number_from_stem_numeric():
    assert discovery.frame_number_from_stem("000042") == 42


def test_frame_number_from_stem_rejects_suffixed():
    assert discovery.frame_number_from_stem("12_left") is None
    assert discovery.frame_number_from_stem("frame_3") is None
    assert discovery.frame_number_from_stem("summary") is None


def test_frame_number_from_stem_rejects_non_decimal_digits():
    """The predicate is ``isdecimal``, not ``isdigit`` -- they disagree, and
    the disagreement RAISES.

    ``"\u00b2".isdigit()`` is True (superscript two is a digit character) but
    ``int("\u00b2")`` throws ValueError, so a file literally named
    ``\u00b2\u00b2.png`` used to crash every caller of this parser -- capture
    discovery, manifest building, and the viewer declaration's lane scan, all
    of which reach it. ``isdecimal`` is False for superscripts and True for the
    fullwidth digits ``int()`` does accept, so it is exactly the set that
    converts. ASCII stems are unaffected: pinned above and again here.
    """
    assert discovery.frame_number_from_stem("\u00b2") is None
    assert discovery.frame_number_from_stem("\u00b2\u00b2") is None
    assert discovery.frame_number_from_stem("000123") == 123
