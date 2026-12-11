#!/usr/bin/env python3
"""Generate a new sensor analysis package from template.

Usage:
    python create_analysis.py depth --subfolder raw --ext exr
    python create_analysis.py scenecapture --subfolder rgb --ext png
    python create_analysis.py scenecapturecube --subfolder rgb --ext png

Creates {name}/ as a sibling package next to this script, ready to customize.
"""
import argparse
import os
import sys
import textwrap


def create_package(name: str, subfolder: str, ext: str, output_dir: str):
    """Generate a new analysis package from the templates.

    Writes ``__init__.py``, ``__main__.py``, ``cli.py``, ``core.py``,
    ``console.py``, ``pipeline.py``, ``renderers.py`` and ``README.md`` into
    ``<output_dir>/<name>/`` and prints the next steps. Exits 1 (without
    writing) when that folder already exists.

    Parameters
    ----------
    name : str
        The package (and folder) name, e.g. ``depth``.
    subfolder : str
        The sensor subfolder the generated code reads frames from.
    ext : str
        The frame files' extension, without the dot.
    output_dir : str
        The folder the package is created in.
    """
    pkg = name
    pkg_dir = os.path.join(output_dir, pkg)

    if os.path.exists(pkg_dir):
        print(f"Error: {pkg_dir} already exists")
        sys.exit(1)

    os.makedirs(pkg_dir)

    # Display name for docstrings (e.g. "depth" -> "Depth")
    display = name.replace("_", " ").title()

    files = {
        "__init__.py": _template_init(pkg, display),
        "__main__.py": _template_main(pkg),
        "cli.py": _template_cli(pkg, name, display, subfolder, ext),
        "core.py": _template_core(pkg, name, display, subfolder, ext),
        "console.py": _template_console(pkg, name, display),
        "pipeline.py": _template_pipeline(pkg, name, display, subfolder),
        "renderers.py": _template_renderers(pkg, name, display),
        "README.md": _template_readme(pkg, name, display, subfolder, ext),
    }

    for filename, content in files.items():
        path = os.path.join(pkg_dir, filename)
        with open(path, "w", newline="\n", encoding="utf-8") as f:
            f.write(content)
        print(f"  Created {os.path.join(pkg, filename)}")

    print(f"\nPackage {pkg}/ created with {len(files)} files.")
    print("\nNext steps:")
    print("  1. Edit core.py — fill in load_frame() and compute_frame_stats()")
    print("  2. Edit renderers.py — implement render_frame() and sequence plots")
    print("  3. Edit console.py — customize stat display")
    print(f"  4. Test: python -m {pkg} /path/to/SensorOutput")
    print(f"  5. Test: python -m {pkg} /path/to/SensorOutput -o analysis/")


# ============================================================================
# Template generators
# ============================================================================

def _template_init(pkg, display):
    return textwrap.dedent(f"""\

        \"""{display} analysis package.\"""
    """)


def _template_main(pkg):
    return textwrap.dedent(f"""\

        \"""Entry point for python -m {pkg}.\"""
        from .cli import main

        if __name__ == "__main__":
            main()
    """)


def _template_cli(pkg, name, display, subfolder, ext):
    return textwrap.dedent(f"""\

        \"""CLI entry point for {name} analysis.\"""
        import argparse
        import sys
        from pathlib import Path


        def main():
            parser = argparse.ArgumentParser(
                description="Analyze RealisticSensors {display} output data.",
                formatter_class=argparse.RawDescriptionHelpFormatter,
                epilog=\"""Examples:
          # Console analysis
          python -m {pkg} /path/to/Sensor

          # Pipeline mode
          python -m {pkg} /path/to/Sensor -o results/ -w 4
        \""")
            parser.add_argument("sensor_dir", type=Path,
                                help="Path to sensor export directory")
            parser.add_argument("-o", "--output", type=Path, default=None,
                                help="Output directory (default: console mode)")
            parser.add_argument("--start-frame", type=int, default=None,
                                help="First frame number to include")
            parser.add_argument("--end-frame", type=int, default=None,
                                help="Last frame number to include")
            parser.add_argument("-w", "--workers", type=int, default=None,
                                help="Parallel workers (default: auto)")
            parser.add_argument("--dpi", type=int, default=150,
                                help="DPI for saved figures (default: 150)")
            parser.add_argument("--light", action="store_true",
                                help="Skip matplotlib plots; output frames + stats only")
            parser.add_argument("--quiet", "-q", action="store_true",
                                help="Suppress progress output")
            # CUSTOMIZE: Add sensor-specific flags here
            args = parser.parse_args()

            if not args.sensor_dir.is_dir():
                print(f"Error: {{args.sensor_dir}} is not a directory")
                sys.exit(1)

            if not args.quiet:
                print(f"{display} Analysis -- {{args.sensor_dir.name}}")
                print("=" * 60)

            if args.output:
                from .pipeline import run_pipeline
                run_pipeline(args.sensor_dir, args.output,
                             start_frame=args.start_frame,
                             end_frame=args.end_frame,
                             dpi=args.dpi, light=args.light,
                             workers=args.workers, quiet=args.quiet)
            else:
                from .core import (
                    discover_data, list_frames, filter_frames,
                    load_frame, compute_frame_stats, frame_number,
                )
                from .console import print_config, print_stats_table

                data = discover_data(args.sensor_dir)

                config = data.get("sensor_config")
                if config:
                    print_config(config)

                source_dir = data["{subfolder}_dir"]
                if not source_dir:
                    print("No data found. Expected {subfolder}/ with .{ext} files.")
                    return

                frames = list_frames(source_dir)
                frames = filter_frames(frames, args.start_frame, args.end_frame)

                print(f"Source: {{source_dir.name}}/ (.{ext})")
                print(f"Frames: {{len(frames)}}")
                print()

                all_stats = []
                for fp in frames:
                    raw = load_frame(fp)
                    if raw is None:
                        continue
                    all_stats.append(compute_frame_stats(raw, frame_number(fp)))

                if not all_stats:
                    print("No frames processed.")
                    return

                print_stats_table(all_stats)
    """)


def _template_core(pkg, name, display, subfolder, ext):
    if ext == "exr":
        loader_block = '''\
# Optional EXR support
try:
    import OpenEXR
    import Imath
    HAS_OPENEXR = True
except ImportError:
    HAS_OPENEXR = False


def load_frame(path: Path) -> Optional[np.ndarray]:
    """Load raw EXR frame data. Returns 2D float32 array, or None on failure.

    CUSTOMIZE: Adjust channel selection and reshaping for your sensor.
    The R channel is read by default (single-value-per-pixel sensors).
    For multi-channel data, read R/G/B and stack as needed.
    """
    if not HAS_OPENEXR:
        return None
    try:
        exr = OpenEXR.InputFile(str(path))
        header = exr.header()
        dw = header["dataWindow"]
        w = dw.max.x - dw.min.x + 1
        h = dw.max.y - dw.min.y + 1
        pt = Imath.PixelType(Imath.PixelType.FLOAT)
        buf = exr.channel("R", pt)
        return np.frombuffer(buf, dtype=np.float32).reshape(h, w)
    except Exception as e:
        print(f"  Warning: Failed to load EXR {path.name}: {e}")
        return None'''
        render_block = '''\
    # CUSTOMIZE: Convert raw data to a visual image (BGR uint8 for cv2)
    # Example: normalize single-channel float data and apply colormap
    normalized = cv2.normalize(data, None, 0, 255, cv2.NORM_MINMAX)
    colorized = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_INFERNO)

    out_path = Path(output_dir_str) / f"{frame_num:06d}.png"
    cv2.imwrite(str(out_path), colorized)
    return True'''
    else:
        loader_block = '''\
def load_frame(path: Path) -> Optional[np.ndarray]:
    """Load raw frame data. Returns array, or None on failure.

    CUSTOMIZE: Implement loading for your sensor's file format.
    """
    try:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        return img
    except Exception as e:
        print(f"  Warning: Failed to load {path.name}: {e}")
        return None'''
        render_block = '''\
    # CUSTOMIZE: Apply any visual processing here.
    # For RGB sensors the input is already visual, so default is
    # to write it directly. Replace with your own rendering logic.
    out_path = Path(output_dir_str) / f"{frame_num:06d}.png"
    cv2.imwrite(str(out_path), data)
    return True'''

    template = '''\

"""Data loading, statistics, and discovery for NAME analysis."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import cv2

from rsforge.common import load_sensor_config


LOADER_BLOCK


# ============================================================================
# Frame Statistics
# ============================================================================

@dataclass
class FrameStats:
    """Per-frame statistics.

    CUSTOMIZE: Add or remove fields for your sensor's data.
    These fields drive console output, CSV export, and summary JSON.
    """
    frame_number: int
    min_val: float
    max_val: float
    mean_val: float
    std_val: float
    pixel_count: int


def compute_frame_stats(data: np.ndarray, frame_number: int) -> FrameStats:
    """Compute statistics from raw frame data.

    CUSTOMIZE: Adapt to your sensor's data structure.
    """
    flat = data.ravel().astype(np.float64)
    valid = flat[np.isfinite(flat)]
    # FIXME: this scaffold teaches every new lane the 0-sentinel bug the
    # thermal and depth lanes had: a frame with no valid value returns 0.0
    # for min / max / mean, which the generated pipeline then reduces as
    # data. Generate None statistics and an `empty` property, skipped in
    # every reduction (see rsforge.thermal.core.FrameStats).
    if len(valid) == 0:
        return FrameStats(frame_number=frame_number,
                          min_val=0.0, max_val=0.0, mean_val=0.0,
                          std_val=0.0, pixel_count=0)
    return FrameStats(
        frame_number=frame_number,
        min_val=float(np.min(valid)),
        max_val=float(np.max(valid)),
        mean_val=float(np.mean(valid)),
        std_val=float(np.std(valid)),
        pixel_count=len(valid),
    )


# ============================================================================
# Workers (for parallel processing)
# ============================================================================

def stats_worker(args: tuple) -> Optional[FrameStats]:
    """Worker: load frame -> compute stats.
    Args tuple: (frame_path_str, frame_num)"""
    frame_path_str, frame_num = args
    data = load_frame(Path(frame_path_str))
    if data is None:
        return None
    return compute_frame_stats(data, frame_num)


def render_worker(args: tuple) -> bool:
    """Worker: load frame -> render -> write PNG.
    Args tuple: (frame_path_str, frame_num, output_dir_str, ...)
    """
    frame_path_str, frame_num, output_dir_str = args[:3]
    data = load_frame(Path(frame_path_str))
    if data is None:
        return False

RENDER_BLOCK


# ============================================================================
# Discovery
# ============================================================================

def discover_data(sensor_dir: Path) -> dict:
    """Find available data subfolders and config."""
    result = {
        "sensor_config": None,
        "SUBFOLDER_dir": None,
        "metadata_dir": None,
    }

    config_path = sensor_dir / "sensor_config.json"
    if config_path.exists():
        result["sensor_config"] = load_sensor_config(str(sensor_dir))

    for subdir in sensor_dir.iterdir():
        if not subdir.is_dir():
            continue
        name = subdir.name
        if name == "SUBFOLDER":
            result["SUBFOLDER_dir"] = subdir
        elif name == "metadata":
            result["metadata_dir"] = subdir
        # CUSTOMIZE: Add other subfolders your sensor exports

    return result


def list_frames(directory: Path,
                extensions: tuple = (".EXT",)) -> list:
    """List frame files sorted numerically."""
    frames = [f for f in directory.iterdir()
              if f.suffix.lower() in extensions]
    frames.sort(key=lambda p: int("".join(filter(str.isdigit, p.stem)) or "0"))
    return frames


def frame_number(path: Path) -> int:
    """Extract frame number from filename stem."""
    digits = "".join(filter(str.isdigit, path.stem))
    return int(digits) if digits else 0


def filter_frames(frames: list, start_frame: int = None,
                  end_frame: int = None) -> list:
    """Filter frame list by frame number."""
    result = []
    for fp in frames:
        fn = frame_number(fp)
        if start_frame is not None and fn < start_frame:
            continue
        if end_frame is not None and fn > end_frame:
            continue
        result.append(fp)
    return result
'''

    return (template
            .replace("PACKAGE", pkg)
            .replace("NAME", name)
            .replace("LOADER_BLOCK", loader_block)
            .replace("RENDER_BLOCK", render_block)
            .replace("SUBFOLDER", subfolder)
            .replace("EXT", ext))


def _template_console(pkg, name, display):
    return textwrap.dedent(f"""\

        \"""Console display for {name} analysis.\"""
        import numpy as np


        def print_config(config: dict):
            \"""Print sensor configuration summary.

            CUSTOMIZE: Display the fields that matter for your sensor.
            \"""
            print(f"Sensor: {{config.get('sensor_name', '?')}}")
            res = config.get("resolution") or {{}}
            print(f"Resolution: {{res.get('width', '?')}}x{{res.get('height', '?')}}")
            print()


        def print_stats_table(all_stats: list):
            \"""Print summary table from frame stats.

            CUSTOMIZE: Adjust column names and formatting for your data.
            \"""
            mins = [s.min_val for s in all_stats]
            maxs = [s.max_val for s in all_stats]
            means = [s.mean_val for s in all_stats]

            print(f"{{'Metric':<25}} {{'Min':>12}} {{'Mean':>12}} {{'Max':>12}}")
            print("-" * 63)
            print(f"{{'Min value':<25}} {{min(mins):>12.4f}} "
                  f"{{np.mean(mins):>12.4f}} {{max(mins):>12.4f}}")
            print(f"{{'Max value':<25}} {{min(maxs):>12.4f}} "
                  f"{{np.mean(maxs):>12.4f}} {{max(maxs):>12.4f}}")
            print(f"{{'Mean value':<25}} {{min(means):>12.4f}} "
                  f"{{np.mean(means):>12.4f}} {{max(means):>12.4f}}")
            print(f"{{'Resolution':<25}} {{all_stats[0].pixel_count:>12}} pixels")


        def print_pipeline_summary(n_frames: int, elapsed: float, out_dir: str):
            \"""Print pipeline completion summary.\"""
            import os
            fps = n_frames / max(elapsed, 0.001)
            file_count = sum(len(files) for _, _, files in os.walk(out_dir))
            print(f"\\n{{'='*60}}")
            print(f"  {display.upper()} ANALYSIS RESULTS")
            print(f"{{'='*60}}")
            print(f"  Frames:        {{n_frames}}")
            print(f"  Speed:         {{fps:.1f}} fps")
            print(f"\\n  Output:        {{out_dir}}")
            print(f"  Files:         {{file_count}}")
            print(f"  Time:          {{elapsed:.1f}}s")
            print(f"{{'='*60}}")
    """)


def _template_pipeline(pkg, name, display, subfolder):
    return textwrap.dedent(f"""\

        \"""Pipeline orchestration for {name} analysis.\"""
        import json
        import time
        from pathlib import Path
        from typing import Optional

        import numpy as np

        from rsforge.common.parallel import resolve_workers, run_parallel
        from rsforge.common.manifest import (
            build_frame_index, make_frame_row, write_frame_manifest_rows,
        )
        from .core import (
            discover_data, list_frames, filter_frames,
            frame_number, stats_worker, render_worker,
        )

        # Optional matplotlib
        try:
            import matplotlib
            HAS_MATPLOTLIB = True
        except ImportError:
            HAS_MATPLOTLIB = False


        def run_pipeline(sensor_dir: Path, out_dir: Path,
                         start_frame: int = None, end_frame: int = None,
                         dpi: int = 150, light: bool = False,
                         workers: Optional[int] = None, quiet: bool = False):
            \"""Process all frames: stats -> render -> sequence plots -> summary.\"""

            if not HAS_MATPLOTLIB and not light:
                print("matplotlib required for pipeline mode. "
                      "Install: pip install matplotlib")
                print("  (or use --light for rendered frames + stats only)")
                return

            data = discover_data(sensor_dir)
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            source_dir = data.get("{subfolder}_dir")
            if not source_dir:
                print("No source data found.")
                return

            frames = list_frames(source_dir)
            frames = filter_frames(frames, start_frame, end_frame)

            n_frames = len(frames)
            if n_frames == 0:
                print("No frames to process.")
                return

            n_workers = resolve_workers(n_frames, workers)
            t0 = time.perf_counter()

            # ── Pass 1: Statistics ──────────────────────────────────────────
            if not quiet:
                print(f"Collecting stats for {{n_frames}} frames "
                      f"({{n_workers}} workers)...")

            stats_work = [(str(fp), frame_number(fp)) for fp in frames]
            results = run_parallel(stats_worker, stats_work,
                                   workers=n_workers, label="stats", quiet=quiet)
            all_stats = sorted([r for r in results if r is not None],
                               key=lambda s: s.frame_number)

            if not all_stats:
                print("No frames processed successfully.")
                return

            # ── Pass 2: Frame rendering ─────────────────────────────────────
            frames_dir = out_dir / "frames" / "colorized"
            frames_dir.mkdir(parents=True, exist_ok=True)

            if not quiet:
                print(f"Rendering {{len(all_stats)}} frames...")

            # CUSTOMIZE: Add parameters to render_worker as needed
            render_work = [
                (str(fp), frame_number(fp), str(frames_dir))
                for fp in frames
            ]
            run_parallel(render_worker, render_work, workers=n_workers,
                         label="render", quiet=quiet)

            # ── Frame manifest ──────────────────────────────────────────────
            index = build_frame_index(frames_dir, (".png", ".jpg", ".jpeg"))
            write_frame_manifest_rows(
                frames_dir, "{name}",
                [make_frame_row(n, files[:1]) for n, files in index.items()])

            # ── Per-frame statistics CSV ────────────────────────────────────
            csv_path = out_dir / "frame_statistics.csv"
            with open(csv_path, "w") as f:
                # CUSTOMIZE: Match columns to your FrameStats fields
                f.write("frame,min_val,max_val,mean_val,std_val\\n")
                for s in all_stats:
                    f.write(f"{{s.frame_number}},{{s.min_val:.6f}},{{s.max_val:.6f}},"
                            f"{{s.mean_val:.6f}},{{s.std_val:.6f}}\\n")

            # ── Sequence plots ──────────────────────────────────────────────
            if not light and HAS_MATPLOTLIB:
                from .renderers import (
                    render_sequence_plots, render_summary_composite,
                )
                sequence_dir = out_dir / "sequence"
                sequence_dir.mkdir(parents=True, exist_ok=True)
                render_sequence_plots(all_stats, sequence_dir, dpi)
                render_summary_composite(all_stats, out_dir / "_summary.png", dpi)

            # ── _summary.json ───────────────────────────────────────────────
            elapsed = time.perf_counter() - t0
            means = [s.mean_val for s in all_stats]
            summary = {{
                "source_dir": str(source_dir),
                "frames_analyzed": len(all_stats),
                "workers": n_workers,
                "elapsed_seconds": round(elapsed, 2),
                # CUSTOMIZE: Add sensor-specific summary fields
                "value_stats": {{
                    "global_min": round(min(s.min_val for s in all_stats), 6),
                    "global_max": round(max(s.max_val for s in all_stats), 6),
                    "mean_of_means": round(float(np.mean(means)), 6),
                    "std_of_means": round(float(np.std(means)), 6),
                }},
            }}
            with open(out_dir / "_summary.json", "w") as f:
                json.dump(summary, f, indent=2)

            if not quiet:
                from .console import print_pipeline_summary
                print_pipeline_summary(len(all_stats), elapsed, str(out_dir))
    """)


def _template_renderers(pkg, name, display):
    return textwrap.dedent(f"""\

        \"""Matplotlib visualizations for {name} analysis.\"""
        from pathlib import Path

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            HAS_MATPLOTLIB = True
        except ImportError:
            HAS_MATPLOTLIB = False


        def render_sequence_plots(all_stats: list, sequence_dir: Path, dpi: int):
            \"""Generate time-series and aggregate plots.

            CUSTOMIZE: Replace these with visualizations appropriate for your sensor.
            \"""
            if not HAS_MATPLOTLIB:
                return

            frame_nums = [s.frame_number for s in all_stats]
            means = [s.mean_val for s in all_stats]
            mins = [s.min_val for s in all_stats]
            maxs = [s.max_val for s in all_stats]

            # Temporal plot: min/mean/max over time
            if len(all_stats) > 1:
                fig, ax = plt.subplots(figsize=(12, 5))
                ax.fill_between(frame_nums, mins, maxs,
                                alpha=0.2, color="#4c72b0", label="Min-Max range")
                ax.plot(frame_nums, means, color="#4c72b0", lw=1.5, label="Mean")
                ax.set_xlabel("Frame")
                ax.set_ylabel("Value")  # CUSTOMIZE: units
                ax.set_title("{display} — Value Over Time")
                ax.legend()
                fig.tight_layout()
                fig.savefig(sequence_dir / "temporal_values.png", dpi=dpi)
                plt.close(fig)

            # Histogram of per-frame means
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.hist(means, bins=min(50, len(means)),
                    color="#c44e52", alpha=0.8, edgecolor="none")
            ax.set_xlabel("Mean Value")  # CUSTOMIZE: units
            ax.set_ylabel("Frame Count")
            ax.set_title("{display} — Distribution of Per-Frame Means")
            fig.tight_layout()
            fig.savefig(sequence_dir / "histogram_mean_values.png", dpi=dpi)
            plt.close(fig)


        def render_summary_composite(all_stats: list, output_path: Path, dpi: int):
            \"""Generate a single _summary.png composite image.

            CUSTOMIZE: Combine the most useful plots into a single overview.
            \"""
            if not HAS_MATPLOTLIB:
                return

            frame_nums = [s.frame_number for s in all_stats]
            means = [s.mean_val for s in all_stats]

            fig, axes = plt.subplots(1, 2, figsize=(16, 5))
            fig.suptitle("{display} Summary", fontsize=14, fontweight="bold")

            # Left: temporal
            axes[0].plot(frame_nums, means, color="#4c72b0", lw=1)
            axes[0].set_xlabel("Frame")
            axes[0].set_ylabel("Mean Value")  # CUSTOMIZE: units
            axes[0].set_title("Over Time")

            # Right: histogram
            axes[1].hist(means, bins=min(50, len(means)),
                         color="#c44e52", alpha=0.8, edgecolor="none")
            axes[1].set_xlabel("Mean Value")  # CUSTOMIZE: units
            axes[1].set_ylabel("Count")
            axes[1].set_title("Distribution")

            fig.tight_layout()
            fig.savefig(output_path, dpi=dpi)
            plt.close(fig)
    """)


def _template_readme(pkg, name, display, subfolder, ext):
    return textwrap.dedent(f"""\
        # {display} Analysis Toolkit

        ## Overview

        Python toolkit for processing and analyzing {display} sensor output data
        from the RealisticSensors Unreal Engine plugin.

        ## Requirements

        ```bash
        pip install numpy opencv-python matplotlib
        {"pip install openexr" if ext == "exr" else ""}
        ```

        ## Quick Start

        ```bash
        # Console mode — print statistics only
        python -m {pkg} /path/to/Sensor

        # Pipeline mode — rendered frames + plots + summary
        python -m {pkg} /path/to/Sensor -o analysis/

        # With frame range and parallel workers
        python -m {pkg} /path/to/Sensor -o analysis/ --start-frame 2 --end-frame 50 -w 8
        ```

        ## Expected Directory Layout

        ```
        Sensor/
        ├── sensor_config.json
        ├── {subfolder}/
        │   ├── 000000.{ext}
        │   └── ...
        └── metadata/
            └── ...
        ```

        ## Output Structure

        ```
        analysis/
        ├── _summary.json
        ├── _summary.png
        ├── frame_statistics.csv
        ├── frames/
        │   └── colorized/
        │       ├── 000000.png
        │       ├── ...
        │       └── _frame_manifest.json
        └── sequence/
            ├── temporal_values.png
            └── histogram_mean_values.png
        ```

        ## Options

        ```
        positional:
          sensor_dir              Path to sensor output directory

        output:
          --output, -o            Output directory (triggers pipeline mode)
          --light                 Skip matplotlib plots; output frames + stats only
          --dpi                   Output DPI (default: 150)
          --quiet, -q             Suppress progress output

        frame selection:
          --start-frame           First frame number to process
          --end-frame             Last frame number to process

        performance:
          --workers, -w           Parallel workers (default: half the CPUs this process may use)
        ```

        ## Dependencies

        - numpy
        - opencv-python (cv2)
        - matplotlib (optional with --light)
        {"- OpenEXR" if ext == "exr" else ""}
    """)


# ============================================================================
# Main
# ============================================================================

def main():
    """Run create_analysis: generate a new sensor analysis package.

    The name is lowercased, ``-`` and spaces become ``_``, any leading path
    and a trailing ``_analysis`` are dropped. Without ``--output-dir`` the
    package is created beside this script, inside the ``rsforge`` package.
    """
    parser = argparse.ArgumentParser(
        description="Generate a new sensor analysis package.",
        epilog="""Examples:
  python create_analysis.py depth --subfolder raw --ext exr
  python create_analysis.py scenecapture --subfolder rgb --ext png
""")
    parser.add_argument("name", help="Sensor name (e.g. depth, scenecapture)")
    parser.add_argument("--subfolder", default="raw",
                        help="Primary data subfolder (default: raw)")
    parser.add_argument("--ext", default="exr",
                        help="Primary file extension without dot (default: exr)")
    parser.add_argument("--output-dir", "-o", default=None,
                        help="Parent directory for the package "
                             "(default: same directory as this script)")
    args = parser.parse_args()

    name = args.name.lower().replace("-", "_").replace(" ", "_")
    # Strip path components and trailing _analysis if user passed a path
    name = name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    if name.endswith("_analysis"):
        name = name[:-len("_analysis")]

    # Default to the directory containing this script
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))

    print(f"Creating {name}/ ...")
    create_package(name, args.subfolder, args.ext, output_dir)


if __name__ == "__main__":
    main()
