"""Unified CLI dispatcher for rsforge."""

import importlib
import sys

SENSOR_COMMANDS = {
    "depth":            "rsforge.depth.cli:main",
    "dvs":              "rsforge.dvs.cli.commands:main",
    "flow":             "rsforge.flow.cli:main",
    "imu":              "rsforge.imu.cli:main",
    "lidar":            "rsforge.lidar.cli:main",
    "scenecapture":     "rsforge.scenecapture.cli:main",
    "scenecapturecube": "rsforge.scenecapturecube.cli:main",
    "segmentation":     "rsforge.segmentation.cli:main",
    "thermal":          "rsforge.thermal.cli:main",
}

FUSION_COMMANDS = {
    "fuse-lidar-rgb": "rsforge.fusion.cli:main",
    "fuse-cam-cam":   "rsforge.fusion.cli_camcam:main",
    "fuse-annotate":  "rsforge.fusion.cli_annotate:main",
    "splat-export":   "rsforge.splat.cli:main",
    "splat-verify":   "rsforge.splat.verify_cli:main",
    "splat-seed":     "rsforge.splat.seed_cli:main",
    "splat-channels": "rsforge.splat.channels_cli:main",
}

TOOL_COMMANDS = {
    "run-all":      "rsforge.run_all_analysis:main",
    "grid-video":   "rsforge.make_grid_video:main",
    "convert-hdf5": "rsforge.sensor_tools.convert_to_hdf5:main",
    "timestamps":   "rsforge.sensor_tools.analyze_timestamps:main",
    "context":      "rsforge.sensor_tools.context:main",
    "pack":         "rsforge.sensor_tools.pack:main_pack",
    "pack-analysis": "rsforge.sensor_tools.pack:main_pack_analysis",
    "unpack":       "rsforge.sensor_tools.pack:main_unpack",
    "extract":      "rsforge.sensor_tools.pack:main_extract",
}

ALL_COMMANDS = {**SENSOR_COMMANDS, **FUSION_COMMANDS, **TOOL_COMMANDS}

# One-line help per non-sensor command (sensor lanes are self-describing).
_HELP = {
    "run-all":        "Run all sensor pipelines on a capture directory",
    "grid-video":     "Create grid video from analysis results",
    "convert-hdf5":   "Convert sensor output to HDF5 format",
    "timestamps":     "Analyze timestamp synchronization across sensors",
    "context":        "Print the declared-context stretches of a capture (RS ADR-0047)",
    "pack":           "Write a recording into one MCAP file (checked with --verify)",
    "pack-analysis":  "Write a recording's analysis_output into one MCAP file beside it",
    "unpack":         "Give back the whole recording (or analysis folder) from a packed MCAP file",
    "extract":        "Give back chosen sensors in a time or frame range from a packed MCAP file",
    "fuse-lidar-rgb": "Project LiDAR into an RGB camera (overlay)",
    "fuse-cam-cam":   "Cross-camera depth reprojection (parallax overlay)",
    "fuse-annotate":  "Draw segmentation 2D boxes onto an aligned camera (labels + overlay)",
    "splat-export":   "Export a capture to COLMAP + Nerfstudio splat inputs",
    "splat-verify":   "Reproject an exported splat model onto its images (GPU-free check)",
    "splat-seed":     "Seed a deterministic splat geometry PLY from GT depth",
    "splat-channels": "Attach per-modality channels to a splat PLY (+ agreement report)",
}


def _section(title: str, cmds) -> str:
    width = max(len(c) for c in ALL_COMMANDS)
    lines = "\n".join(f"  {c:<{width}}  {_HELP.get(c, '')}".rstrip()
                      for c in sorted(cmds))
    return f"{title}:\n{lines}"


def main():
    """Dispatch ``rsforge <command>`` to that command's own ``main``.

    No argument, ``-h`` or ``--help`` prints the command list; ``--version``
    prints the version; an unknown command prints a hint and exits 1.
    Otherwise ``sys.argv`` is rewritten to ``["rsforge <command>", *rest]``,
    so the sub-CLI's usage line names the real command, and the command's
    module is imported only then.

    Returns
    -------
    None
        Nothing; the command runs, or the help or version is printed.
    """
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        _print_help()
        return

    if sys.argv[1] == "--version":
        from rsforge import __version__
        print(f"rsforge {__version__}")
        return

    cmd = sys.argv[1]
    if cmd not in ALL_COMMANDS:
        print(f"Unknown command: {cmd}")
        print("Run 'rsforge --help' for available commands.")
        sys.exit(1)

    # Rewrite argv so the sub-CLI sees a clean prog name
    module_path, func_name = ALL_COMMANDS[cmd].rsplit(":", 1)
    sys.argv = [f"rsforge {cmd}"] + sys.argv[2:]

    mod = importlib.import_module(module_path)
    getattr(mod, func_name)()


def _print_help():
    from rsforge import __version__
    print(f"""rsforge {__version__}

Usage: rsforge <command> [args...]

{_section("Sensor lanes", SENSOR_COMMANDS)}

{_section("Fusion lanes", FUSION_COMMANDS)}

{_section("Tools", TOOL_COMMANDS)}

Options:
  --version       Show version
  -h, --help      Show this help

Use 'rsforge <command> --help' for command-specific help.""")
