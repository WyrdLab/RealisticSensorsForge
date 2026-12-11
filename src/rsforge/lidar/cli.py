# lidar/cli.py
"""CLI entry point with process/analyze/export/view/run subcommands."""
import argparse
import sys

from rsforge.common.frame_drops import DropLedger, EXIT_DROPPED_FRAMES


def _run_step(step, args):
    """Run ONE standalone sub-command under its own drop ledger.

    The ledger belongs to the INVOCATION, not to the step: the step records what
    it could not process and runs to the end, and the exit happens here, once,
    after everything the run was going to write has been written.
    ``run_pipeline`` does the same for its three steps with a single ledger.
    """
    dropped = DropLedger()
    step(args, dropped=dropped)
    # Imported here, not at module scope, for the same reason every step below
    # is: lidar.drops pulls in core.data and therefore numpy, and `--help` must
    # not pay for it. common.frame_drops is stdlib-only, so it can sit up top.
    from rsforge.lidar.drops import report_lidar_drops
    if report_lidar_drops(args, dropped):
        sys.exit(EXIT_DROPPED_FRAMES)


def main():
    """Run the lidar-analysis command line.

    ``run`` hands over to :func:`~rsforge.lidar.run.run_pipeline`; ``process``
    and ``analyze`` run under their own drop ledger and exit
    ``EXIT_DROPPED_FRAMES`` when a frame was dropped; ``export`` and ``view``
    take no ledger.
    """
    parser = argparse.ArgumentParser(
        description="LiDAR analysis tools for RealisticSensors",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Workflow:
  run      (recommended)  Run full pipeline from config or flags
  process  (optional)     Colorize, world-transform, sweep-merge
  analyze                 Stats, plots, cross-validation
  export                  Write PLY/PCD/LAS files
  view                    Interactive 3D viewer

Examples:
  uv run lidar-analysis run ./LiDAR_Front/ --config pipeline.json
  uv run lidar-analysis run ./LiDAR_Front/ --colorize --world --report --export ply
  uv run lidar-analysis view ./LiDAR_Front/
""")
    subparsers = parser.add_subparsers(dest='command', required=True)

    # ── run ──────────────────────────────────────────────────────────────
    p_run = subparsers.add_parser('run',
        help='Run full pipeline: process -> analyze -> export',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Run the full pipeline in one command using a config file, inline flags, or both.
Steps are auto-detected from which flags/config sections are present.

Config file (JSON or YAML):
  {
    "process":  {"colorize": true, "world": true, "per_sweep": true},
    "analyze":  {"report": true},
    "export":   {"format": "ply", "fields": "xyz,rgb"}
  }

Examples:
  # From config
  uv run lidar-analysis run ./LiDAR_Front/ --config pipeline.json

  # Inline flags (process + analyze + export)
  uv run lidar-analysis run ./LiDAR_Front/ --colorize --world --report --export ply

  # Config + overrides
  uv run lidar-analysis run ./LiDAR_Front/ --config pipeline.json --export pcd

  # Process + export only (no analyze)
  uv run lidar-analysis run ./LiDAR_Front/ --colorize --world --export ply

  # Analyze + export only (no process, reads raw)
  uv run lidar-analysis run ./LiDAR_Front/ --report --export ply
""")
    p_run.add_argument('path', help='LiDAR sensor output directory')
    p_run.add_argument('--output', '-o', default=None,
                       help='Output directory (default: <path>/analysis)')
    p_run.add_argument('--config', '-c', default=None,
                       help='Pipeline config file (JSON or YAML)')
    # Process flags
    p_run.add_argument('--colorize', action='store_true',
                       help='[process] Colorize from cubemap')
    p_run.add_argument('--cubemap-dir', default=None,
                       help='[process] Explicit cubemap directory')
    p_run.add_argument('--world', action='store_true',
                       help='[process] Transform to world space')
    p_run.add_argument('--per-sweep', action='store_true',
                       help='[process] Merge frames by sweep_id')
    # Analyze flags
    p_run.add_argument('--report', action='store_true',
                       help='[analyze] Generate visualization report')
    p_run.add_argument('--animate', action='store_true',
                       help='[analyze] Create BEV animation GIF')
    p_run.add_argument('--verify', action='store_true',
                       help='[analyze] Cross-check BIN vs CSV')
    # Export flags
    p_run.add_argument('--export', default=None, metavar='FORMAT',
                       choices=['ply', 'pcd', 'las'],
                       help='[export] Output format')
    p_run.add_argument('--fields', default=None,
                       help='[export] Comma-separated fields')
    p_run.add_argument('--export-ascii', action='store_true',
                       help='[export] ASCII output')
    p_run.add_argument('--accumulate', action='store_true',
                       help='[export] Merge all frames into one file')
    # Frame range
    p_run.add_argument('--start-frame', type=int, default=None,
                       help='First frame number to process (inclusive)')
    p_run.add_argument('--end-frame', type=int, default=None,
                       help='Last frame number to process (inclusive)')
    p_run.add_argument('--max-frames', type=int, default=None,
                       help='Maximum number of frames to process')
    # Shared
    p_run.add_argument('--workers', '-w', type=int, default=None,
                       help='Worker count (default: auto)')
    p_run.add_argument('--dpi', type=int, default=150,
                       help='Plot resolution (default: 150)')
    p_run.add_argument('--light', action='store_true',
                       help='Skip per-frame reports and animation')
    p_run.add_argument('--quiet', '-q', action='store_true',
                       help='Suppress progress output')

    # ── process ──────────────────────────────────────────────────────────
    p_proc = subparsers.add_parser('process',
        help='Preprocess raw CSV: colorize, world-transform, sweep-merge',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  uv run lidar-analysis process ./LiDAR_Front/ --colorize --world
  uv run lidar-analysis process ./LiDAR_Front/ --colorize --world --per-sweep
""")
    p_proc.add_argument('path', help='LiDAR sensor output directory')
    p_proc.add_argument('--output', '-o', default=None,
                        help='Output directory (default: <path>/analysis)')
    p_proc.add_argument('--colorize', action='store_true',
                        help='Colorize from sibling cubemap sensor')
    p_proc.add_argument('--cubemap-dir', default=None,
                        help='Explicit cubemap directory path')
    p_proc.add_argument('--world', action='store_true',
                        help='Transform to world space')
    p_proc.add_argument('--per-sweep', action='store_true',
                        help='Merge frames by sweep_id')
    p_proc.add_argument('--start-frame', type=int, default=None,
                        help='First frame number to process (inclusive)')
    p_proc.add_argument('--end-frame', type=int, default=None,
                        help='Last frame number to process (inclusive)')
    p_proc.add_argument('--max-frames', type=int, default=None,
                        help='Maximum number of frames to process')
    p_proc.add_argument('--workers', '-w', type=int, default=None,
                        help='Worker count (default: auto)')

    # ── analyze ──────────────────────────────────────────────────────────
    p_analyze = subparsers.add_parser('analyze',
        help='Statistics, diagnostic plots, and cross-validation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  uv run lidar-analysis analyze ./LiDAR_Front/
  uv run lidar-analysis analyze ./LiDAR_Front/ --report
  uv run lidar-analysis analyze ./LiDAR_Front/ --frame 42 --verify
""")
    p_analyze.add_argument('path', help='LiDAR sensor output directory')
    p_analyze.add_argument('--report', action='store_true',
                           help='Generate visualization report')
    p_analyze.add_argument('--frame', type=int, default=None,
                           help='Inspect a single frame')
    p_analyze.add_argument('--animate', action='store_true',
                           help='Create BEV animation GIF')
    p_analyze.add_argument('--verify', action='store_true',
                           help='Cross-check BIN vs CSV and labels')
    p_analyze.add_argument('--output', '-o', default=None,
                           help='Output directory for plots')
    p_analyze.add_argument('--max-frames', type=int, default=None)
    p_analyze.add_argument('--start-frame', type=int, default=None,
                           help='First frame number to process (inclusive)')
    p_analyze.add_argument('--end-frame', type=int, default=None,
                           help='Last frame number to process (inclusive)')
    p_analyze.add_argument('--workers', '-w', type=int, default=None,
                           help='Worker count for report generation (default: auto)')
    p_analyze.add_argument('--dpi', type=int, default=150,
                           help='Plot resolution (default: 150)')
    p_analyze.add_argument('--light', action='store_true',
                           help='Skip per-frame reports and animation')
    p_analyze.add_argument('--quiet', '-q', action='store_true',
                           help='Suppress progress output')
    p_analyze.add_argument('--raw', action='store_true',
                           help='Force reading raw data')

    # ── export ───────────────────────────────────────────────────────────
    p_export = subparsers.add_parser('export',
        help='Export to PLY, PCD, or LAS format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  uv run lidar-analysis export ./LiDAR_Front/ --format ply
  uv run lidar-analysis export ./LiDAR_Front/ --format ply --fields xyz,rgb
  uv run lidar-analysis export ./LiDAR_Front/ --list
""")
    p_export.add_argument('path', help='LiDAR sensor output directory')
    p_export.add_argument('--format', '-f', choices=['ply', 'pcd', 'las'],
                          default='ply', help='Output format (default: ply)')
    p_export.add_argument('--fields', default='xyz,normals,intensity,rgba',
                          help='Comma-separated fields (default: xyz,normals,intensity,rgba)')
    p_export.add_argument('--ascii', action='store_true',
                          help='ASCII output (default: binary)')
    p_export.add_argument('--frame', type=int, default=None,
                          help='Export single frame')
    p_export.add_argument('--accumulate', action='store_true',
                          help='Merge all frames into one file')
    p_export.add_argument('--start-frame', type=int, default=None,
                          help='First frame number to export (inclusive)')
    p_export.add_argument('--end-frame', type=int, default=None,
                          help='Last frame number to export (inclusive)')
    p_export.add_argument('--max-frames', type=int, default=None,
                          help='Maximum number of frames to export')
    p_export.add_argument('--output', '-o', default=None,
                          help='Output directory')
    p_export.add_argument('--list', action='store_true',
                          help='List available frames and exit')
    p_export.add_argument('--workers', '-w', type=int, default=None,
                          help='Worker count (default: auto)')
    p_export.add_argument('--raw', action='store_true',
                          help='Force reading raw CSV')

    # ── view ─────────────────────────────────────────────────────────────
    p_view = subparsers.add_parser('view',
        help='Interactive 3D point cloud viewer',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  uv run lidar-analysis view ./LiDAR_Front/
  uv run lidar-analysis view ./LiDAR_Front/ --world --accumulate
  uv run lidar-analysis view ./LiDAR_Front/ --color class
  uv run lidar-analysis view ./LiDAR_Front/ --render
""")
    p_view.add_argument('path', help='LiDAR sensor output directory')
    p_view.add_argument('--output', '-o', default=None,
                        help='Output directory (default: <path>/analysis)')
    p_view.add_argument('--frame', type=int, default=None, help='Start frame')
    p_view.add_argument('--color', choices=['intensity', 'height', 'class', 'range', 'rgb'],
                        default='intensity')
    p_view.add_argument('--accumulate', action='store_true')
    p_view.add_argument('--world', action='store_true', help='Transform to world space')
    p_view.add_argument('--window', type=int, default=0,
                        help='Sliding window for accumulation (0=keep all)')
    p_view.add_argument('--point-size', type=float, default=2.0)
    p_view.add_argument('--no-trajectory', action='store_true')
    p_view.add_argument('--render', action='store_true', help='Render frames to PNG')
    p_view.add_argument('--video', action='store_true', help='Render to MP4')
    p_view.add_argument('--fps', type=float, default=10.0)
    p_view.add_argument('--max-frames', type=int, default=None)
    p_view.add_argument('--raw', action='store_true', help='Force reading raw data')

    args = parser.parse_args()

    if args.command == 'run':
        from rsforge.lidar.run import run_pipeline
        run_pipeline(args)
    elif args.command == 'process':
        from rsforge.lidar.process import run_process
        _run_step(run_process, args)
    elif args.command == 'analyze':
        from rsforge.lidar.analyze import run_analyze
        _run_step(run_analyze, args)
    elif args.command == 'export':
        # No ledger: export reads only the .npz/.csv an earlier step already
        # vouched for and never per-frame metadata, so it records nothing. It
        # still ABORTS on an unreadable one rather than recording it -- a known
        # gap, parked deliberately: turning that abort into a recorded drop is a
        # behaviour change and belongs in its own commit with its own red test.
        from rsforge.lidar.export import run_export
        run_export(args)
    elif args.command == 'view':
        from rsforge.lidar.viewer import run_view
        run_view(args)
