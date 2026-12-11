"""CLI: ``rsforge splat-verify``, a fast GPU-free coordinate sanity check.

It reprojects an exported splat model onto its own images.
"""
from __future__ import annotations

import argparse
import json
import sys

from rsforge.splat.verify import run_verify


def main() -> None:
    """Run ``rsforge splat-verify``: reproject an exported model onto its images.

    Prints per-view stats, or JSON with ``--json``, and, when foreground
    fractions exist, a verdict: OK above a mean of 0.6, else SUSPECT. Exits 1
    on a ValueError.
    """
    p = argparse.ArgumentParser(
        prog="rsforge splat-verify",
        description="Reproject an exported COLMAP splat model onto its own images "
                    "(CPU, no trainer). Points should land on the scene geometry; "
                    "a mirror/rotation/scale bug throws them onto the background.",
    )
    p.add_argument("export_dir", help="splat-export output dir (has sparse/0/ + images/).")
    p.add_argument("-o", "--out", default=None,
                   help="Write overlay PNGs here (default: <export_dir>/verify/).")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--frame", type=int, action="append", dest="frames", metavar="N",
                     help="Frame id to check (repeatable).")
    sel.add_argument("--every", type=int, metavar="N", help="Check every Nth image.")
    sel.add_argument("--all", action="store_true", help="Check every image.")
    p.add_argument("--spread", type=int, default=6, metavar="N",
                   help="With no explicit selection, check N frames spread across "
                        "the orbit (default: 6).")
    p.add_argument("--no-overlays", action="store_true",
                   help="Compute stats only; do not write overlay images.")
    p.add_argument("--json", action="store_true", help="Emit per-frame stats as JSON.")
    args = p.parse_args()

    frames = args.frames
    every = args.every
    spread = None if (frames or every or args.all) else args.spread

    try:
        results = run_verify(
            args.export_dir, frames=frames, every=every, spread=spread,
            out_dir=args.out, write_overlays=not args.no_overlays)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(results, indent=2))
        return

    n = len(results)
    where = args.out or f"{args.export_dir.rstrip('/')}/verify"
    print(f"Verified {n} view(s)" + ("" if args.no_overlays else f"; overlays -> {where}/"))
    fgs = []
    for r in results:
        fg = r.get("frac_on_foreground")
        fgs.append(fg) if fg is not None else None
        fg_s = f"  on-fg {fg:.2f}" if fg is not None else ""
        print(f"  {r['image']}: in-frame {r['frac_in_frame']:.2f}"
              f"  depth[{r.get('depth_min', 0):.1f},{r.get('depth_max', 0):.1f}]{fg_s}")

    if fgs:
        mean_fg = sum(fgs) / len(fgs)
        verdict = ("OK — points land on the scene" if mean_fg > 0.6
                   else "SUSPECT — many points on background; check the coordinate export")
        print(f"mean on-foreground {mean_fg:.2f}  ->  {verdict}")


if __name__ == "__main__":
    main()
