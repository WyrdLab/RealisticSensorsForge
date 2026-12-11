# tests/test_codecs.py
"""Tests for DVS codec system — EVT2 encode/decode, RAW container, registry."""

import tempfile
import os
from pathlib import Path

import numpy as np
import pytest

from rsforge.dvs.io.codecs import list_codecs, get_codec, detect_codec
from rsforge.dvs.io.codecs.prophesee_evt2 import (
    decode_evt2_words, encode_evt2_words, PropheseeEVT2Codec, _events_to_batch,
)
from rsforge.dvs.io.codecs.prophesee_raw import PropheseeRAWCodec, parse_raw_header
from rsforge.dvs.io.codecs.dvs2_codec import DVS2Codec
from rsforge.dvs.core.events import EventBatch


# ============================================================================
# EVT2 encode/decode
# ============================================================================

class TestEVT2RoundTrip:
    """Test EVT2 encode → decode produces identical events."""

    def test_basic(self):
        rng = np.random.default_rng(42)
        n = 1000
        x = rng.integers(0, 640, size=n, dtype=np.uint16)
        y = rng.integers(0, 480, size=n, dtype=np.uint16)
        t_us = np.sort(rng.integers(1_000_000, 1_100_000, size=n)).astype(np.int64)
        p = rng.integers(0, 2, size=n, dtype=np.uint8)

        encoded = encode_evt2_words(x, y, t_us, p)
        events, _ = decode_evt2_words(encoded)

        assert len(events['x']) == n
        assert np.array_equal(x, events['x'])
        assert np.array_equal(y, events['y'])
        assert np.array_equal(t_us, events['t_us'])
        assert np.array_equal(p, events['p'])

    def test_time_high_transitions(self):
        """TIME_HIGH boundary at t=64 (6-bit low rolls over)."""
        x = np.array([100, 200, 300, 400], dtype=np.uint16)
        y = np.array([50, 60, 70, 80], dtype=np.uint16)
        t_us = np.array([0, 63, 64, 200], dtype=np.int64)
        p = np.array([0, 1, 0, 1], dtype=np.uint8)

        encoded = encode_evt2_words(x, y, t_us, p)
        events, _ = decode_evt2_words(encoded)

        assert np.array_equal(events['t_us'], t_us)
        assert np.array_equal(events['x'], x)

    def test_large_timestamps(self):
        """34-bit max timestamp (~4h46m in microseconds)."""
        max_us = (1 << 34) - 1
        t_us = np.array([0, max_us], dtype=np.int64)
        x = np.array([0, 100], dtype=np.uint16)
        y = np.array([0, 100], dtype=np.uint16)
        p = np.array([0, 1], dtype=np.uint8)

        encoded = encode_evt2_words(x, y, t_us, p)
        events, _ = decode_evt2_words(encoded)
        assert np.array_equal(events['t_us'], t_us)

    def test_empty(self):
        encoded = encode_evt2_words(
            np.array([], dtype=np.uint16), np.array([], dtype=np.uint16),
            np.array([], dtype=np.int64), np.array([], dtype=np.uint8),
        )
        assert encoded == b''
        events, _ = decode_evt2_words(b'')
        assert len(events['x']) == 0

    def test_large_batch(self):
        """100K events round-trip."""
        rng = np.random.default_rng(99)
        n = 100_000
        x = rng.integers(0, 1280, size=n, dtype=np.uint16)
        y = rng.integers(0, 720, size=n, dtype=np.uint16)
        t_us = np.sort(rng.integers(0, 10_000_000, size=n)).astype(np.int64)
        p = rng.integers(0, 2, size=n, dtype=np.uint8)

        encoded = encode_evt2_words(x, y, t_us, p)
        events, _ = decode_evt2_words(encoded)

        assert len(events['x']) == n
        assert np.array_equal(x, events['x'])
        assert np.array_equal(t_us, events['t_us'])


# ============================================================================
# Chunk decoding (for live streaming)
# ============================================================================

class TestEVT2ChunkDecoding:
    """Test that splitting data across chunks preserves all events."""

    def test_unaligned_chunks(self):
        """100-byte chunks (not aligned to 4-byte words)."""
        rng = np.random.default_rng(99)
        n = 500
        x = rng.integers(0, 640, size=n, dtype=np.uint16)
        y = rng.integers(0, 480, size=n, dtype=np.uint16)
        t_us = np.sort(rng.integers(0, 1_000_000, size=n)).astype(np.int64)
        p = rng.integers(0, 2, size=n, dtype=np.uint8)

        encoded = encode_evt2_words(x, y, t_us, p)
        ref_events, _ = decode_evt2_words(encoded)

        codec = PropheseeEVT2Codec()
        chunk_size = 100
        all_x, all_t = [], []
        state = None

        for i in range(0, len(encoded), chunk_size):
            chunk = encoded[i:i + chunk_size]
            batches, state = codec.decode_chunk(chunk, state)
            for batch in batches:
                all_x.append(batch.x)
                all_t.append(batch.t // 1000)

        x_cat = np.concatenate(all_x)
        t_cat = np.concatenate(all_t)

        assert len(x_cat) == len(ref_events['x'])
        assert np.array_equal(x_cat, ref_events['x'])
        assert np.array_equal(t_cat, ref_events['t_us'])


# ============================================================================
# Vectorized decoder: chunk-boundary state carry
# ============================================================================

class TestEVT2DecoderStateCarry:
    """
    The vectorized decoder must reproduce the same events when the stream is
    split across multiple decode_evt2_words calls, as long as chunks land on
    4-byte word boundaries and the returned state is threaded through.
    """

    def _synthesize(self, n=50_000, seed=7):
        rng = np.random.default_rng(seed)
        x = rng.integers(0, 320, size=n, dtype=np.uint16)
        y = rng.integers(0, 320, size=n, dtype=np.uint16)
        # Wide timestamp range forces many TIME_HIGH emissions.
        t_us = np.sort(rng.integers(0, 50_000_000, size=n)).astype(np.int64)
        p = rng.integers(0, 2, size=n, dtype=np.uint8)
        return x, y, t_us, p

    def test_split_at_midpoint(self):
        x, y, t_us, p = self._synthesize()
        encoded = encode_evt2_words(x, y, t_us, p)

        whole, _ = decode_evt2_words(encoded)

        mid = len(encoded) // 2
        mid -= mid % 4  # align to word boundary
        part1, s1 = decode_evt2_words(encoded[:mid])
        part2, _ = decode_evt2_words(encoded[mid:], s1)

        for k in ('x', 'y', 't_us', 'p'):
            joined = np.concatenate([part1[k], part2[k]])
            assert np.array_equal(joined, whole[k]), f"chunked {k} mismatch"

    def test_events_to_batch_drops_out_of_bounds(self):
        """_events_to_batch must filter coordinates outside (width, height)."""
        events = {
            'x':    np.array([10, 1500, 200, 9, 50],  dtype=np.uint16),
            'y':    np.array([20, 30,   1900, 0, 60], dtype=np.uint16),
            't_us': np.array([1, 2, 3, 4, 5],         dtype=np.int64),
            'p':    np.array([0, 1, 0, 1, 0],         dtype=np.uint8),
        }
        batch = _events_to_batch(events, width=320, height=320)
        # Indices 1 (x=1500) and 2 (y=1900) must be dropped.
        assert batch.num_events == 3
        assert np.array_equal(batch.x, np.array([10, 9, 50], dtype=np.uint16))
        assert np.array_equal(batch.y, np.array([20, 0, 60], dtype=np.uint16))
        # Timestamps and polarities must stay aligned to the kept events.
        assert np.array_equal(batch.t, np.array([1000, 4000, 5000], dtype=np.int64))
        assert np.array_equal(batch.p, np.array([0, 1, 0], dtype=np.uint8))

    def test_split_before_first_time_high(self):
        """Decoder must skip CD events that precede any TIME_HIGH word."""
        x, y, t_us, p = self._synthesize(n=5000)
        encoded = encode_evt2_words(x, y, t_us, p)

        # First TIME_HIGH is at offset 0 for an encoded stream. Prepend a
        # standalone CD_ON word (no preceding TIME_HIGH) and confirm it is
        # dropped.
        stray = np.array([(1 << 28) | (10 << 22) | (50 << 11) | 25],
                         dtype='<u4').tobytes()
        events, _ = decode_evt2_words(stray + encoded)
        # The stray event must not appear: its x coordinate would be 50,
        # which may collide with a real event, so we instead verify the
        # event count equals the original.
        ref, _ = decode_evt2_words(encoded)
        assert len(events['x']) == len(ref['x'])
        assert np.array_equal(events['t_us'], ref['t_us'])


# ============================================================================
# Prophesee RAW container
# ============================================================================

class TestPropheseeRAW:
    """Test RAW file header parsing and round-trip."""

    def test_roundtrip(self):
        batch = _events_to_batch({
            'x': np.array([10, 20], dtype=np.uint16),
            'y': np.array([5, 15], dtype=np.uint16),
            't_us': np.array([1000, 2000], dtype=np.int64),
            'p': np.array([0, 1], dtype=np.uint8),
        }, 640, 480)

        codec = PropheseeRAWCodec()

        with tempfile.NamedTemporaryFile(suffix='.raw', delete=False) as f:
            tmp_path = Path(f.name)

        try:
            codec.encode_file(tmp_path, batch)

            header = parse_raw_header(tmp_path)
            assert header.width == 640
            assert header.height == 480
            assert 'EVT2' in header.encoding_format.upper()
            assert header.header_size_bytes > 0

            loaded = codec.load_file(tmp_path, 640, 480)
            assert loaded.num_events == 2
            assert loaded.t[0] == 1_000_000   # 1000us → 1_000_000ns
            assert loaded.t[1] == 2_000_000
        finally:
            os.unlink(tmp_path)


# ============================================================================
# DVS2 binary codec
# ============================================================================

class TestDVS2Codec:
    """Test DVS2 encode matches C++ export format."""

    def test_encode_header(self):
        import struct

        batch = EventBatch(
            x=np.array([10, 20, 30], dtype=np.uint16),
            y=np.array([5, 15, 25], dtype=np.uint16),
            t=np.array([100_000, 200_000, 300_000], dtype=np.int64),
            p=np.array([0, 1, 0], dtype=np.uint8),
            frame_number=42, capture_start_ns=100_000, capture_end_ns=300_000,
            width=640, height=480,
        )

        codec = DVS2Codec()
        encoded = codec.encode_batch(batch)

        assert encoded[:4] == b'DVS2'
        assert struct.unpack_from('<q', encoded, 4)[0] == 42
        assert struct.unpack_from('<q', encoded, 12)[0] == 100_000
        assert struct.unpack_from('<q', encoded, 20)[0] == 300_000
        assert struct.unpack_from('<i', encoded, 28)[0] == 640
        assert struct.unpack_from('<i', encoded, 32)[0] == 480
        assert struct.unpack_from('<i', encoded, 36)[0] == 3

    def test_encode_load_roundtrip(self):
        """DVS2Codec.encode_batch -> binary_loader.load_binary must be lossless."""
        from rsforge.dvs.io.binary_loader import load_binary

        rng = np.random.default_rng(3)
        n = 20_000
        batch = EventBatch(
            x=rng.integers(0, 320, size=n, dtype=np.uint16),
            y=rng.integers(0, 320, size=n, dtype=np.uint16),
            t=np.sort(rng.integers(0, 10_000_000, size=n)).astype(np.int64),
            p=rng.integers(0, 2, size=n, dtype=np.uint8),
            width=320, height=320, frame_number=9,
        )
        batch.capture_start_ns = int(batch.t.min())
        batch.capture_end_ns = int(batch.t.max())

        codec = DVS2Codec()
        with tempfile.NamedTemporaryFile(suffix='.dvs', delete=False) as f:
            f.write(codec.encode_batch(batch))
            tmp = Path(f.name)
        try:
            loaded = load_binary(tmp)
            assert loaded.num_events == n
            assert np.array_equal(loaded.x, batch.x)
            assert np.array_equal(loaded.y, batch.y)
            assert np.array_equal(loaded.t, batch.t)
            assert np.array_equal(loaded.p, batch.p)
        finally:
            os.unlink(tmp)

    def test_encode_empty(self):
        batch = EventBatch(
            x=np.array([], dtype=np.uint16),
            y=np.array([], dtype=np.uint16),
            t=np.array([], dtype=np.int64),
            p=np.array([], dtype=np.uint8),
            width=320, height=320, frame_number=0,
        )
        encoded = DVS2Codec().encode_batch(batch)
        assert encoded[:4] == b'DVS2'
        # Header-only, no event payload.
        from rsforge.dvs.io.formats import DVS2_HEADER_SIZE
        assert len(encoded) == DVS2_HEADER_SIZE


# ============================================================================
# Codec registry
# ============================================================================

class TestCodecRegistry:

    def test_all_builtins_registered(self):
        codecs = list_codecs()
        assert 'csv' in codecs
        assert 'dvs2' in codecs
        assert 'prophesee_evt2' in codecs
        assert 'prophesee_raw' in codecs

    def test_get_codec(self):
        raw = get_codec('prophesee_raw')
        assert raw.codec_info.can_encode
        assert raw.codec_info.can_stream

    def test_get_codec_unknown(self):
        with pytest.raises(KeyError):
            get_codec('nonexistent_codec')

    def test_detect_raw_by_extension(self):
        with tempfile.NamedTemporaryFile(suffix='.raw', delete=False) as f:
            f.write(b'% format EVT2\n% end\n')
            tmp = Path(f.name)
        try:
            codec = detect_codec(tmp)
            assert codec is not None
            assert codec.codec_info.name == 'prophesee_raw'
        finally:
            os.unlink(tmp)

    def test_detect_dvs2_by_magic(self):
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            f.write(b'DVS2' + b'\x00' * 36)
            tmp = Path(f.name)
        try:
            codec = detect_codec(tmp)
            assert codec is not None
            assert codec.codec_info.name == 'dvs2'
        finally:
            os.unlink(tmp)

    def test_detect_evt2_by_content_probing(self):
        """EVT2 content probing detects .bin files with valid EVT2 data."""
        from rsforge.dvs.io.codecs.prophesee_evt2 import encode_evt2_words

        # Create a small EVT2 stream
        x = np.array([100, 200], dtype=np.uint16)
        y = np.array([50, 60], dtype=np.uint16)
        t_us = np.array([1000, 2000], dtype=np.int64)
        p = np.array([0, 1], dtype=np.uint8)
        data = encode_evt2_words(x, y, t_us, p)

        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            f.write(data)
            tmp = Path(f.name)
        try:
            codec = detect_codec(tmp)
            assert codec is not None
            assert codec.codec_info.name == 'prophesee_evt2'
        finally:
            os.unlink(tmp)

    def test_detect_does_not_claim_random_bin(self):
        """Content probing rejects non-EVT2 binary data."""
        import secrets
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            f.write(secrets.token_bytes(64))  # Random data
            tmp = Path(f.name)
        try:
            codec = detect_codec(tmp)
            # Should either be None or not EVT2
            if codec is not None:
                # Might detect as DVS2 if random bytes happen to match magic
                assert codec.codec_info.name != 'prophesee_evt2' or codec is None
        finally:
            os.unlink(tmp)

# ============================================================================
# .evt2 discovery — the RealisticSensors plugin's EventsEVT2 output
# ============================================================================

class TestEvt2FileDiscovery:
    """
    The plugin writes bare EVT2 words as `<frame>.evt2`. Reading one such file
    already worked via content probing; being *found* by the batch and stream
    loaders did not. These pin the whole discovery path so a capture lane cannot
    silently come back empty.
    """

    @staticmethod
    def _write(dirpath, name, n=200, seed=7):
        rng = np.random.default_rng(seed)
        x = rng.integers(0, 640, size=n, dtype=np.uint16)
        y = rng.integers(0, 480, size=n, dtype=np.uint16)
        t_us = np.sort(rng.integers(1_000_000, 1_100_000, size=n)).astype(np.int64)
        p = rng.integers(0, 2, size=n, dtype=np.uint8)
        (dirpath / name).write_bytes(encode_evt2_words(x, y, t_us, p))
        return n

    def test_detect_format_recognises_evt2(self):
        from rsforge.dvs.io.formats import detect_format, FileFormat
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._write(d, '000003.evt2')
            assert detect_format(d / '000003.evt2') == FileFormat.PROPHESEE_EVT2

    def test_scan_folder_finds_evt2_and_reads_frame_numbers(self):
        from rsforge.dvs.io import scan_folder
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ('000003.evt2', '000004.evt2', '000005.evt2'):
                self._write(d, name)
            found = scan_folder(d)
            assert [f.path.name for f in found] == [
                '000003.evt2', '000004.evt2', '000005.evt2']
            assert [f.frame_number for f in found] == [3, 4, 5]

    def test_load_continuous_concatenates_evt2(self):
        """
        load_continuous used to `continue` past any format it had no branch for,
        so a directory of .evt2 raised "no valid event data" — and a directory
        mixing .csv with .evt2 silently returned only the CSV half.
        """
        from rsforge.dvs.io.continuous import load_continuous
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            total = sum(self._write(d, name, seed=s)
                        for s, name in enumerate(('000003.evt2', '000004.evt2')))
            batch = load_continuous(d, 640, 480)
            assert len(batch.x) == total

    def test_codec_claims_evt2_by_extension(self):
        """Resolves on the extension pass, without reading bytes to guess."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._write(d, '000003.evt2')
            codec = detect_codec(d / '000003.evt2')
            assert codec is not None
            assert codec.codec_info.name == 'prophesee_evt2'
            assert '.evt2' in codec.codec_info.extensions

    def test_raw_container_still_goes_to_raw_codec(self):
        """Claiming .evt2 must not steal .raw from PropheseeRAWCodec."""
        assert '.raw' not in PropheseeEVT2Codec().codec_info.extensions

    def test_loaded_batch_carries_its_frame_number(self):
        """
        EVT2 words carry no frame number, so it has to come from the filename —
        as it already does in load_csv. Without it every decoded batch was frame
        -1 and could not be joined to its per-frame metadata JSON (extrinsics,
        optics.focus_distance), which is what a per-frame capture is for.
        """
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._write(d, '000317.evt2')
            batch = detect_codec(d / '000317.evt2').load_file(
                d / '000317.evt2', 640, 480)
            assert batch.frame_number == 317

    def test_frame_numbers_are_distinct_per_file(self):
        """
        The guard that can fail: a hardcoded or shared frame number would still
        satisfy a single-file check. Two files must report their OWN numbers.
        """
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ('000317.evt2', '000318.evt2'):
                self._write(d, name)
            got = [detect_codec(d / n).load_file(d / n, 640, 480).frame_number
                   for n in ('000317.evt2', '000318.evt2')]
            assert got == [317, 318]

    def test_streaming_chunk_index_is_not_a_frame_number(self):
        """
        load_file_streaming labels chunks with a running index; a chunk is not a
        frame. Pinned so the filename fix above is never propagated into the
        streaming path, where it would silently relabel chunks as frames.
        """
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._write(d, '000317.evt2')
            chunks = list(PropheseeEVT2Codec().load_file_streaming(
                d / '000317.evt2', 640, 480))
            assert [c.frame_number for c in chunks] == list(range(len(chunks)))


# ============================================================================
# Standalone runner
# ============================================================================

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
