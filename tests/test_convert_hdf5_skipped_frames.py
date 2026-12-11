"""convert-hdf5: a skipped frame gets no row, so data[i] is frame_numbers[i].

The stacked writers (PNG, EXR, .flo) once sized ``data`` by the file count
and left a skipped file's row zero while ``frame_numbers`` listed only the
frames read: every row after a skip carried the wrong frame number.
"""
import h5py
import Imath
import numpy as np
import OpenEXR
import pytest

from rsforge.sensor_tools.convert_to_hdf5 import write_to_hdf5

Image = pytest.importorskip("PIL.Image")

H, W = 4, 6


def _frame(n, channels):
    """Frame ``n``'s pixels: every value distinct per frame, never zero."""
    return np.full((H, W, channels), 10 * (n + 1), dtype=np.float32)


def _write_png(path, n):
    Image.fromarray(_frame(n, 3).astype(np.uint8)).save(path)


def _write_exr(path, n):
    arr = _frame(n, 1)[..., 0]
    header = OpenEXR.Header(W, H)
    header["channels"] = {"R": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))}
    out = OpenEXR.OutputFile(str(path), header)
    out.writePixels({"R": arr.tobytes()})
    out.close()


def _write_flo(path, n):
    head = np.array([202021.25], "<f4").tobytes() + np.array([W, H], "<i4").tobytes()
    path.write_bytes(head + _frame(n, 2).tobytes())


KINDS = {
    "png": (_write_png, lambda n: _frame(n, 3).astype(np.uint8)),
    "exr": (_write_exr, lambda n: _frame(n, 1)[..., 0]),
    "flo": (_write_flo, lambda n: _frame(n, 2)),
}


def _convert(tmp_path, ext, writers, compress=False):
    """Write one file per ``writers`` entry (None: undecodable) and convert.

    Returns the output group's ``frame_numbers`` and ``data``.
    """
    files = []
    for n, write in enumerate(writers):
        p = tmp_path / f"{n:06d}.{ext}"
        if write is None:
            p.write_bytes(b"not decodable")
        else:
            write(p, n)
        files.append(p)
    structure = {"actors": {"A": {"sensors": {"S": {
        "config": None, "root_files": [], "outputs": {"out": files}}}}}}
    h5 = tmp_path / "out.h5"
    write_to_hdf5(structure, h5, compress=compress)
    with h5py.File(h5, "r") as hf:
        grp = hf["A/S/out"]
        if compress:
            assert grp["data"].compression == "gzip"
        return grp["frame_numbers"][()], grp["data"][()]


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("ext", sorted(KINDS))
def test_a_skipped_frame_gets_no_row(tmp_path, ext, compress):
    write, expected = KINDS[ext]
    frames, data = _convert(tmp_path, ext, [write, None, write, write], compress)
    assert frames.tolist() == [0, 2, 3]
    assert len(data) == len(frames)
    for row, n in zip(data, frames):
        assert np.array_equal(row, expected(n))


@pytest.mark.parametrize("ext", sorted(KINDS))
def test_an_undecodable_first_frame_drops_only_itself(tmp_path, ext):
    """The first file that LOADS sets the shape; a bad frame 0 loses only 0."""
    write, expected = KINDS[ext]
    frames, data = _convert(tmp_path, ext, [None, write, write])
    assert frames.tolist() == [1, 2]
    assert len(data) == len(frames)
    for row, n in zip(data, frames):
        assert np.array_equal(row, expected(n))


def test_a_frame_of_another_dtype_is_skipped_not_cast(tmp_path):
    """A 16-bit PNG after 8-bit ones would saturate at 255 if cast."""
    def png8(path, n):
        Image.fromarray(np.full((H, W), 10 * (n + 1), np.uint8)).save(path)

    def png16(path, n):
        Image.fromarray(np.full((H, W), 1000 * (n + 1), np.uint16)).save(path)

    frames, data = _convert(tmp_path, "png", [png8, png16, png8])
    assert frames.tolist() == [0, 2]
    assert data.dtype == np.uint8
    assert [int(row.max()) for row in data] == [10, 30]
