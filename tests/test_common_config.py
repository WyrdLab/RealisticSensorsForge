"""common.config.load_sensor_config: None for every unreadable file, never a raise."""
import pytest

from rsforge.common.config import load_sensor_config


@pytest.mark.parametrize("payload", [
    b'{"sensor_type": "\xff"}',      # not UTF-8: a decode error, not a JSON one
    b'{"sensor_type": "LiD',         # truncated JSON
    b"",                             # empty file
], ids=["non_utf8", "truncated", "empty"])
def test_an_undecodable_config_is_none(tmp_path, payload):
    # The documented contract is None for "absent, unreadable or not valid
    # JSON". Until 2026-10-26 the non-UTF-8 case raised UnicodeDecodeError out
    # of here instead: the text was read in the locale encoding and only
    # JSONDecodeError was caught.
    (tmp_path / "sensor_config.json").write_bytes(payload)
    assert load_sensor_config(tmp_path) is None


def test_an_absent_config_is_none(tmp_path):
    assert load_sensor_config(tmp_path) is None


def test_a_config_is_read_as_utf8(tmp_path):
    # Explicit UTF-8, not the locale: on a cp1252 Windows locale an implicit
    # read would turn this name into mojibake.
    (tmp_path / "sensor_config.json").write_bytes(
        '{"sensor_name": "Caméra °C"}'.encode("utf-8"))
    assert load_sensor_config(tmp_path) == {"sensor_name": "Caméra °C"}
