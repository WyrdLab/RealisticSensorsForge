"""CLI for channel attachment: ``rsforge splat-channels``."""
from __future__ import annotations

import argparse
import sys

from rsforge.common.frame_drops import FrameDecodeError
from rsforge.common.output_paths import resolve_fusion_output
from rsforge.splat.channels import CHANNEL_SPECS, run_channels


def main() -> None:
    """Run ``rsforge splat-channels``: attach channels to a splat PLY.

    Then bakes the ``--bake`` channels and extracts ``--extract-class``.
    Exits 1 on an unknown channel name, a ValueError or a frame that will not
    decode; the agreement report never affects the exit code.
    """
    p = argparse.ArgumentParser(
        prog="rsforge splat-channels",
        description="Attach per-modality channels (assigned by projection, "
                    "GT-depth z-test visibility) to a standard splat PLY.",
    )
    p.add_argument("session_dir", help="Capture session directory.")
    p.add_argument("--ply", required=True, help="Splat PLY (seeded or trained).")
    p.add_argument("-o", "--out", default=None,
                   help="Output directory (default: <session_dir>/analysis_output/fusion/splat_channels/).")
    p.add_argument("--channels", default=",".join(CHANNEL_SPECS),
                   help=f"Comma-separated channels (default: all of {','.join(CHANNEL_SPECS)}).")
    p.add_argument("--tolerance-ns", type=int, default=0,
                   help="Max timestamp gap for the frame-number join (default 0; "
                        "sim frames on one rig are ns-identical).")
    p.add_argument("--z-tol-frac", type=float, default=0.01,
                   help="Visibility depth tolerance, fraction of z (default 0.01).")
    p.add_argument("--z-tol-min-cm", type=float, default=2.0,
                   help="Visibility depth tolerance floor in cm (default 2).")
    p.add_argument("--bake", action="append", default=[],
                   help="Also write baked_<name>.ply colorized by this channel "
                        "(repeatable).")
    p.add_argument("--extract-class", type=int, default=None,
                   help="Also write class_<id>.ply with that class's gaussians.")
    args = p.parse_args()
    args.out = resolve_fusion_output(args.out, args.session_dir, "splat_channels")

    wanted = tuple(c.strip() for c in args.channels.split(",") if c.strip())
    unknown = [c for c in wanted if c not in CHANNEL_SPECS]
    if unknown:
        print(f"error: unknown channel(s) {unknown}; known: {sorted(CHANNEL_SPECS)}",
              file=sys.stderr)
        sys.exit(1)

    try:
        record = run_channels(args.session_dir, args.ply, args.out,
                              channels=wanted, tolerance_ns=args.tolerance_ns,
                              z_tol_frac=args.z_tol_frac,
                              z_tol_min_cm=args.z_tol_min_cm)
        from rsforge.splat.channels import bake_channel, extract_class
        for name in args.bake:
            b = bake_channel(args.ply, args.out, name,
                             f"{args.out}/baked_{name}.ply")
            print(f"baked {name}: {b['sampled']}/{b['count']} sampled -> {b['out']}")
        if args.extract_class is not None:
            e = extract_class(args.ply, args.out, args.extract_class,
                              f"{args.out}/class_{args.extract_class}.ply")
            print(f"extracted class {e['class_id']}: {e['count']} gaussians -> {e['out']}")
    # Splat reads capture frames through the same shared loaders fusion does, so
    # the 2026-08-25 read path hands it FrameDecodeError too. Without this the
    # corrupt-PNG case escapes as a traceback rather than a named file — the
    # sibling of the hole this pass closed in fuse-annotate. Splat has no
    # per-frame drop ledger to fall back on (a channel is an aggregate over
    # frames, not a per-frame stream), so a decode fault is fatal here.
    except FrameDecodeError as exc:
        print(f"decode error: {exc}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    for name, chan in record["channels"].items():
        rep = record["report"].get(name, {})
        print(f"{name}: {chan['frames_paired']} frames paired / "
              f"{chan['frames_skipped']} skipped, coverage {chan['coverage']:.2f}, "
              f"{rep.get('metric')}={rep.get('overall')}")
    print(f"Sidecars: {args.out}/channels/  Manifest: {args.out}/channels_manifest.json")
    print(f"Report:   {args.out}/channel_report.json (diagnostic — does not gate)")
    # Owner decision #3: the agreement report NEVER affects the exit code.


if __name__ == "__main__":
    main()
