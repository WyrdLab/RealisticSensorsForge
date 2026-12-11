"""Characterization: pin splat-seed on the SimpleScene fixture."""
from pathlib import Path

from rsforge.splat import seed_cli
from tests.characterization import harness

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "captures"
GOLD = Path(__file__).parent / "golden"


def test_splat_seed_pin(tmp_path):
    harness.run_lane(
        seed_cli.main,
        ["splat-seed", str(FIX / "SimpleScene"), "-o", str(tmp_path),
         "--voxel-cm", "20", "--stride", "4"],
    )
    harness.assert_fingerprint(harness.fingerprint(tmp_path),
                               GOLD / "splat_seed_ss.json")
