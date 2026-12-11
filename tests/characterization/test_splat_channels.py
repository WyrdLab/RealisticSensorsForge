"""Characterization: pin splat-channels (incl. the skip-report behavior:
class pairs zero frames on this fixture — that IS pinned behavior)."""
from pathlib import Path

from rsforge.splat import channels_cli, seed_cli
from tests.characterization import harness

GOLD = Path(__file__).parent / "golden"


def test_splat_channels_pin(tmp_path, captures):
    seed_out = tmp_path / "seed"
    harness.run_lane(
        seed_cli.main,
        ["splat-seed", str(captures / "SimpleScene"), "-o", str(seed_out),
         "--voxel-cm", "20", "--stride", "4"],
    )
    ch_out = tmp_path / "channels"
    harness.run_lane(
        channels_cli.main,
        ["splat-channels", str(captures / "SimpleScene"),
         "--ply", str(seed_out / "seed.ply"), "-o", str(ch_out),
         "--bake", "rgb"],
    )
    harness.assert_fingerprint(harness.fingerprint(ch_out),
                               GOLD / "splat_channels_ss.json")
