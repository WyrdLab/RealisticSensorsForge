"""3DGS PLY round-trip, reference encoding values, fingerprint semantics."""
import re

import numpy as np
import pytest

from rsforge.splat import gaussians as g


def test_write_read_round_trip(tmp_path):
    xyz = np.array([[0.1, -0.2, 0.3], [1.0, 2.0, 3.0]], dtype=np.float32)
    rgb = np.array([[255, 0, 0], [0, 128, 255]], dtype=np.uint8)
    p = tmp_path / "s.ply"
    g.write_gaussian_ply(p, xyz, rgb_uint8=rgb, scale_m=0.025, opacity=0.9)
    out = g.read_gaussian_ply(p)
    assert np.allclose(out["xyz"], xyz, atol=1e-6)
    v = out["vertex"]
    assert set(g.GAUSSIAN_PROPS) <= set(v.dtype.names)


def test_reference_encoding_values(tmp_path):
    """Ecosystem conventions pinned BY VALUE (arch review: semantic, not cosmetic)."""
    p = tmp_path / "s.ply"
    g.write_gaussian_ply(p, np.zeros((1, 3), dtype=np.float32),
                         rgb_uint8=np.array([[255, 0, 0]], dtype=np.uint8),
                         scale_m=0.025, opacity=0.9)
    v = g.read_gaussian_ply(p)["vertex"]
    assert v["f_dc_0"][0] == pytest.approx((1.0 - 0.5) / g.SH_C0, rel=1e-6)   # ~1.77245
    assert v["f_dc_1"][0] == pytest.approx((0.0 - 0.5) / g.SH_C0, rel=1e-6)   # ~-1.77245
    assert v["opacity"][0] == pytest.approx(np.log(0.9 / 0.1), rel=1e-6)      # logit
    assert v["scale_0"][0] == pytest.approx(np.log(0.025), rel=1e-6)          # log-scale
    assert v["rot_0"][0] == pytest.approx(1.0)                                # identity quat


def test_reader_accepts_foreign_property_order(tmp_path):
    """Trainers reorder/extend properties; the reader must key by NAME."""
    header = (b"ply\nformat binary_little_endian 1.0\n"
              b"element vertex 1\n"
              b"property float z\nproperty float y\nproperty float x\n"
              b"property float f_rest_0\n"
              b"end_header\n")
    rec = np.array([(3.0, 2.0, 1.0, 0.5)],
                   dtype=[("z", "<f4"), ("y", "<f4"), ("x", "<f4"), ("f_rest_0", "<f4")])
    p = tmp_path / "foreign.ply"
    p.write_bytes(header + rec.tobytes())
    out = g.read_gaussian_ply(p)
    assert np.allclose(out["xyz"], [[1.0, 2.0, 3.0]])


def test_fingerprint_over_parsed_arrays():
    xyz = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    fp = g.geometry_fingerprint(xyz)
    assert fp["count"] == 1 and len(fp["sha256"]) == 64
    assert g.geometry_fingerprint(xyz.copy()) == fp          # stable
    changed = xyz.copy(); changed[0, 0] += 1e-3
    assert g.geometry_fingerprint(changed) != fp             # sensitive
    g.check_fingerprint(xyz, fp)                             # no raise
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        g.check_fingerprint(changed, fp)                     # fail loud


XYZ_LINES = b"property float x\nproperty float y\nproperty float z\n"


def _ply(pre: bytes = b"", pre_data: bytes = b"",
         vertex: bytes = b"element vertex 2\n" + XYZ_LINES, post: bytes = b"") -> bytes:
    """A PLY of header lines ``pre``, then ``vertex``, then ``post``.

    The body is ``pre_data`` and then the vertices (1, 2, 3), (4, 5, 6).
    """
    header = (b"ply\nformat binary_little_endian 1.0\n" + pre + vertex + post
              + b"end_header\n")
    xyz = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="<f4")
    return header + pre_data + xyz.tobytes()


def test_reader_skips_a_scalar_element_declared_before_vertex(tmp_path):
    """An element before vertex is skipped by count x row size, not read as vertices."""
    extra = np.array([(99.0, 7), (98.0, 6), (97.0, 5)], dtype=[("a", "<f4"), ("b", "u1")])
    p = tmp_path / "extra.ply"
    p.write_bytes(_ply(b"element extra 3\nproperty float a\nproperty uchar b\n",
                       extra.tobytes()))
    out = g.read_gaussian_ply(p)
    assert np.array_equal(out["xyz"], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_reader_refuses_a_list_property_before_vertex(tmp_path):
    """A list row's size needs parsing; refuse it, naming the element."""
    p = tmp_path / "list.ply"
    p.write_bytes(_ply(b"element extra 1\nproperty list uchar int idx\n",
                       np.array([1], "u1").tobytes() + np.array([5], "<i4").tobytes()))
    with pytest.raises(ValueError, match="'extra'"):
        g.read_gaussian_ply(p)


@pytest.mark.parametrize("pre, vertex, post", [
    # a negative count would seek backwards and read the wrong bytes
    (b"element extra -2\nproperty float a\n", None, b""),
    (b"", b"element vertex -1\n" + XYZ_LINES, b""),
    # malformed lines
    (b"element extra\nproperty float a\n", None, b""),
    (b"element extra two\nproperty float a\n", None, b""),
    (b"element extra --2\nproperty float a\n", None, b""),
    (b"element extra 1\nproperty float\n", None, b""),
    (b"", b"element vertex 2\nproperty float\n" + XYZ_LINES, b""),
    # duplicate names in the element that is parsed
    (b"", b"element vertex 2\nproperty float x\n" + XYZ_LINES, b""),
], ids=["negative-pre-count", "negative-vertex-count", "element-no-count",
        "element-count-not-int", "element-count-double-minus",
        "pre-property-no-name", "vertex-property-no-name", "vertex-duplicate-name"])
def test_reader_refuses_a_malformed_header_naming_the_file(tmp_path, pre, vertex, post):
    p = tmp_path / "bad.ply"
    kwargs = {} if vertex is None else {"vertex": vertex}
    p.write_bytes(_ply(pre, b"\0" * 64, post=post, **kwargs))
    with pytest.raises(ValueError, match=re.escape(str(p))):
        g.read_gaussian_ply(p)


def test_reader_skips_a_preceding_element_with_duplicate_names(tmp_path):
    """A skipped element is never parsed, so its property names may repeat."""
    p = tmp_path / "dup.ply"
    p.write_bytes(_ply(b"element extra 2\nproperty float a\nproperty uchar a\n",
                       b"\1" * 10))
    out = g.read_gaussian_ply(p)
    assert np.array_equal(out["xyz"], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_reader_names_a_second_vertex_element(tmp_path):
    p = tmp_path / "two.ply"
    p.write_bytes(_ply(post=b"element vertex 1\nproperty float x\n"))
    with pytest.raises(ValueError, match=r"'vertex' after the vertex element"):
        g.read_gaussian_ply(p)


def test_reader_refuses_a_format_line_without_version(tmp_path):
    p = tmp_path / "fmt.ply"
    p.write_bytes(_ply().replace(b"format binary_little_endian 1.0\n",
                                 b"format binary_little_endian\n"))
    with pytest.raises(ValueError, match=re.escape(str(p))):
        g.read_gaussian_ply(p)
