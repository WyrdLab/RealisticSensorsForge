"""CLI for the rung-1 geometry seeder: ``rsforge splat-seed``."""
from __future__ import annotations

import argparse
import sys

from rsforge.common.output_paths import resolve_fusion_output
from rsforge.splat.seed import run_seed


def main() -> None:
    """Run ``rsforge splat-seed``: seed a geometry PLY from GT depth.

    Prints the counts and the output paths; exits 1 on a ValueError.
    """
    p = argparse.ArgumentParser(
        prog="rsforge splat-seed",
        description="Seed a deterministic 3DGS geometry PLY from GT depth "
                    "(all actors' depth sensors; each frame placed by its own pose).",
    )
    p.add_argument("session_dir", help="Capture session directory (walked for depth sensors).")
    p.add_argument("-o", "--out", default=None,
                   help="Output directory (default: <session_dir>/analysis_output/fusion/splat_seed/).")
    p.add_argument("--voxel-cm", type=float, default=5.0,
                   help="Voxel size for thinning, in UE cm (default: 5).")
    p.add_argument("--stride", type=int, default=1,
                   help="Pixel stride before backprojection (default: 1 = every pixel).")
    p.add_argument("--start", type=int, default=None, help="First frame (inclusive).")
    p.add_argument("--end", type=int, default=None, help="Last frame (inclusive).")
    p.add_argument("--max-frames", type=int, default=0, help="Max frames per sensor (0 = all).")
    args = p.parse_args()
    args.out = resolve_fusion_output(args.out, args.session_dir, "splat_seed")

    try:
        record = run_seed(args.session_dir, args.out, voxel_cm=args.voxel_cm,
                          stride=args.stride, start=args.start, end=args.end,
                          max_frames=args.max_frames)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    c = record["counts"]
    print(f"Seeded {c['points']} gaussians from {c['raw_points']} depth points "
          f"({c['frames']} frames, {c['sensors']} depth sensor(s))")
    print(f"PLY:     {args.out}/seed.ply")
    print(f"Summary: {args.out}/splat_seed_summary.json")


if __name__ == "__main__":
    main()
