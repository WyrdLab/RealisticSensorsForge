"""CLI for splat export: ``rsforge splat-export``."""
from __future__ import annotations

import argparse
import sys

from rsforge.common.output_paths import resolve_fusion_output
from rsforge.splat.export import run_export


def main() -> None:
    """Run ``rsforge splat-export``: export a session for splat trainers.

    Prints the counts and the output paths; exits 1 on a ValueError (no RGB
    lane, a frame without a pose, ...).
    """
    p = argparse.ArgumentParser(
        prog="rsforge splat-export",
        description="Export a capture into COLMAP + Nerfstudio Gaussian-splat "
                    "trainer inputs (known poses, LiDAR-seeded points; skips SfM).",
    )
    p.add_argument("session_dir",
                   help="Capture session directory (walked for RGB + LiDAR lanes).")
    p.add_argument("-o", "--out", default=None,
                   help="Output directory (default: <session_dir>/analysis_output/fusion/splat_export/).")
    p.add_argument("--max-points", type=int, default=None,
                   help="Cap the seed cloud (deterministic decimation; default: all).")
    p.add_argument("--no-copy-images", action="store_true",
                   help="Reference images in place; do not copy them into out/images/.")
    args = p.parse_args()
    args.out = resolve_fusion_output(args.out, args.session_dir, "splat_export")

    try:
        record = run_export(args.session_dir, args.out,
                            max_points=args.max_points,
                            copy_images=not args.no_copy_images)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    c = record["counts"]
    print(f"Exported {c['images']} views / {c['cameras']} camera(s) / "
          f"{c['points']} seed points")
    print(f"COLMAP:     {args.out}/sparse/0/")
    print(f"Nerfstudio: {args.out}/transforms.json")
    print(f"Record:     {args.out}/splat_export.json")


if __name__ == "__main__":
    main()
