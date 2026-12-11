"""CLI for the LiDAR -> RGB fusion proof: ``rsforge fuse-lidar-rgb``."""
from __future__ import annotations

import argparse
import sys

from rsforge.common.frame_drops import FrameDecodeError
from rsforge.common.output_paths import resolve_fusion_output
from rsforge.fusion.project import run_projection


def main() -> None:
    """Run ``rsforge fuse-lidar-rgb``: project LiDAR points into an RGB frame.

    Hands the parsed flags to :func:`~rsforge.fusion.project.run_projection`
    and prints the joined pair, the point counts and the paths written. Exits
    1 on a ValueError or a FrameDecodeError.
    """
    p = argparse.ArgumentParser(
        prog="rsforge fuse-lidar-rgb",
        description="Project LiDAR points into an RGB frame (Lane Doctrine §6.4 proof).",
    )
    p.add_argument("session_dir", help="Capture session directory (walked for LiDAR + RGB).")
    p.add_argument("-o", "--out", default=None,
                   help="Output directory (default: <session_dir>/analysis_output/fusion/lidar_rgb/).")
    p.add_argument("--rgb-frame", type=int, default=None,
                   help="RGB frame to project into (default: auto-selected).")
    p.add_argument("--lidar-frame", type=int, default=None,
                   help="LiDAR frame to project (default: timestamp-nearest match).")
    p.add_argument("--tolerance-ns", type=int, default=None,
                   help="Max timestamp gap for the join (default: one LiDAR interval).")
    p.add_argument("--color-by", choices=("depth", "label"), default="depth",
                   help="Overlay point coloring (default: depth).")
    p.add_argument("--full-sweep", action="store_true",
                   help="Project the whole sweep containing the matched frame "
                        "(fills more FOV; each frame placed by its own pose).")
    p.add_argument("--no-image", action="store_true",
                   help="Write only projection.json, skip the overlay PNG.")
    args = p.parse_args()
    args.out = resolve_fusion_output(args.out, args.session_dir, "lidar_rgb")

    try:
        record = run_projection(
            args.session_dir, args.out,
            rgb_frame=args.rgb_frame, lidar_frame=args.lidar_frame,
            tolerance_ns=args.tolerance_ns, color_by=args.color_by,
            full_sweep=args.full_sweep,
            write_image=not args.no_image,
        )
    # A decode fault is not a usage error and must not read like one: it names a
    # FILE the caller cannot fix by changing a flag (mirrors cli_annotate.py).
    except FrameDecodeError as exc:
        print(f"decode error: {exc}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    c = record["counts"]
    print(f"Joined RGB frame {record['rgb_frame']} <- LiDAR frame "
          f"{record['lidar_frame']} (Δ{record['timestamp_delta_ns']} ns)")
    print(f"Points: {c['in_frame']} in-frame / {c['in_front']} in-front / "
          f"{c['total']} total")
    if record.get("overlay_image"):
        print(f"Overlay: {record['overlay_image']}")
    print(f"Record:  {args.out}/projection.json")


if __name__ == "__main__":
    main()
