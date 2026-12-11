"""CLI for camera-to-camera depth reprojection: ``rsforge fuse-cam-cam``."""
from __future__ import annotations

import argparse
import sys

from rsforge.common.frame_drops import FrameDecodeError
from rsforge.common.output_paths import resolve_fusion_output
from rsforge.fusion.camcam import run_camcam


def main() -> None:
    """Run ``rsforge fuse-cam-cam``: reproject one actor's depth into another's camera.

    Hands the parsed flags to :func:`~rsforge.fusion.camcam.run_camcam` and
    prints the joined frames, the point counts and the paths written. Exits 1
    on a ValueError or a FrameDecodeError.
    """
    p = argparse.ArgumentParser(
        prog="rsforge fuse-cam-cam",
        description="Reproject a source depth camera into a target camera on "
                    "another actor (parallax demo, Lane Doctrine §6).",
    )
    p.add_argument("session_dir", help="Capture session directory (>=2 actors).")
    p.add_argument("-o", "--out", default=None,
                   help="Output directory (default: <session_dir>/analysis_output/fusion/cam_cam/).")
    p.add_argument("--source-actor", default=None,
                   help="Actor whose depth camera is back-projected (default: first).")
    p.add_argument("--target-actor", default=None,
                   help="Actor whose camera is projected into (default: first other).")
    p.add_argument("--rgb-frame", type=int, default=None,
                   help="Target RGB frame (default: auto-selected).")
    p.add_argument("--tolerance-ns", type=int, default=None,
                   help="Max timestamp gap for the join (default: one depth interval).")
    p.add_argument("--color-by", choices=("rgb", "depth"), default="rgb",
                   help="Point coloring: source RGB (default) or target-view depth.")
    p.add_argument("--no-image", action="store_true",
                   help="Write only reprojection.json, skip the overlay PNG.")
    args = p.parse_args()
    args.out = resolve_fusion_output(args.out, args.session_dir, "cam_cam")

    try:
        record = run_camcam(
            args.session_dir, args.out,
            source_actor=args.source_actor, target_actor=args.target_actor,
            rgb_frame=args.rgb_frame, tolerance_ns=args.tolerance_ns,
            color_by=args.color_by, write_image=not args.no_image,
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
    print(f"Reprojected {record['source_actor']} depth (frame {record['source_frame']}) "
          f"-> {record['target_actor']} camera (frame {record['target_frame']}, "
          f"Δ{record['timestamp_delta_ns']} ns)")
    print(f"Points: {c['in_frame']} in-frame / {c['in_front']} in-front / "
          f"{c['valid_depth']} valid-depth")
    if record.get("overlay_image"):
        print(f"Overlay: {record['overlay_image']}")
    print(f"Record:  {args.out}/reprojection.json")


if __name__ == "__main__":
    main()
