# lidar/run.py
"""Orchestrate process -> analyze -> export in one command.

Driven by config file (JSON/YAML) and/or inline CLI flags.
"""
import argparse
import json
import os
import sys
import types

from rsforge.common.frame_drops import DropLedger, EXIT_DROPPED_FRAMES
from rsforge.lidar.core.data import OUTPUT_DIR
from rsforge.lidar.drops import report_lidar_drops


# ============================================================================
# Config Loading
# ============================================================================

def load_config(config_path: str):
    """Read a pipeline config: YAML for ``.yaml`` / ``.yml``, else JSON.

    Exits 1 when the file is absent, or is YAML and PyYAML is not installed.

    Parameters
    ----------
    config_path : str
        The config file.

    Returns
    -------
    dict
        The file's top-level value, parsed: a mapping of ``process``,
        ``analyze`` and ``export`` step settings is what the pipeline reads.
    """
    if not os.path.exists(config_path):
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path) as f:
        text = f.read()

    if config_path.endswith(('.yaml', '.yml')):
        try:
            import yaml
            return yaml.safe_load(text)
        except ImportError:
            print("ERROR: PyYAML required for .yaml configs: pip install pyyaml")
            sys.exit(1)
    else:
        return json.loads(text)


def save_config(config: dict, output_dir: str):
    """Save the pipeline's settings to ``<output_dir>/pipeline_config.json``.

    Creates the folder if absent and prints the file's path.

    Parameters
    ----------
    config : dict
        The settings to save.
    output_dir : str
        The analysis output root.
    """
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, 'pipeline_config.json')
    with open(out_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"  Config saved: {out_path}")


# ============================================================================
# Config -> Args Conversion
# ============================================================================

def _make_args(base_dict, **overrides):
    """Build a namespace object from a dict + overrides."""
    merged = dict(base_dict)
    merged.update({k: v for k, v in overrides.items() if v is not None})
    return types.SimpleNamespace(**merged)


def _apply_range_overrides(defaults, cli_args):
    """Propagate frame-range CLI flags into a step's arg dict (if present)."""
    for key in ('start_frame', 'end_frame', 'max_frames'):
        val = getattr(cli_args, key, None)
        if val is not None:
            defaults[key] = val


def _build_process_args(path, cfg, cli_args, output_dir):
    """Build process args from config + CLI overrides."""
    defaults = {
        'path': path,
        'output': output_dir,
        'colorize': False,
        'cubemap_dir': None,
        'world': False,
        'per_sweep': False,
        'workers': None,
        'start_frame': None,
        'end_frame': None,
        'max_frames': None,
    }
    # Apply config
    proc_cfg = cfg.get('process', {})
    for k, v in proc_cfg.items():
        key = k.replace('-', '_')
        if key in defaults:
            defaults[key] = v

    # Apply CLI overrides
    if cli_args.colorize:
        defaults['colorize'] = True
    if cli_args.world:
        defaults['world'] = True
    if cli_args.per_sweep:
        defaults['per_sweep'] = True
    if cli_args.cubemap_dir:
        defaults['cubemap_dir'] = cli_args.cubemap_dir
    if cli_args.workers is not None:
        defaults['workers'] = cli_args.workers
    _apply_range_overrides(defaults, cli_args)

    return _make_args(defaults)


def _build_analyze_args(path, cfg, cli_args, output_dir):
    """Build analyze args from config + CLI overrides."""
    defaults = {
        'path': path,
        'output': output_dir,
        'report': False,
        'animate': False,
        'verify': False,
        'frame': None,
        'max_frames': None,
        'start_frame': None,
        'end_frame': None,
        'workers': None,
        'dpi': 150,
        'light': False,
        'quiet': False,
        'raw': False,
    }
    analyze_cfg = cfg.get('analyze', {})
    for k, v in analyze_cfg.items():
        key = k.replace('-', '_')
        if key in defaults:
            defaults[key] = v

    if cli_args.report:
        defaults['report'] = True
    if cli_args.animate:
        defaults['animate'] = True
    if cli_args.verify:
        defaults['verify'] = True
    if cli_args.workers is not None:
        defaults['workers'] = cli_args.workers
    if getattr(cli_args, 'dpi', None) is not None:
        defaults['dpi'] = cli_args.dpi
    if getattr(cli_args, 'light', False):
        defaults['light'] = True
    if getattr(cli_args, 'quiet', False):
        defaults['quiet'] = True
    _apply_range_overrides(defaults, cli_args)

    return _make_args(defaults)


def _build_export_args(path, cfg, cli_args, output_dir):
    """Build export args from config + CLI overrides."""
    defaults = {
        'path': path,
        'output': output_dir,
        'format': 'ply',
        'fields': 'xyz,normals,intensity,rgba',
        'ascii': False,
        'frame': None,
        'accumulate': False,
        'list': False,
        'workers': None,
        'raw': False,
        'start_frame': None,
        'end_frame': None,
        'max_frames': None,
    }
    export_cfg = cfg.get('export', {})
    for k, v in export_cfg.items():
        key = k.replace('-', '_')
        if key in defaults:
            defaults[key] = v

    if cli_args.export:
        defaults['format'] = cli_args.export
    if cli_args.fields:
        defaults['fields'] = cli_args.fields
    if cli_args.export_ascii:
        defaults['ascii'] = True
    if cli_args.accumulate:
        defaults['accumulate'] = True
    if cli_args.workers is not None:
        defaults['workers'] = cli_args.workers
    _apply_range_overrides(defaults, cli_args)

    return _make_args(defaults)


# ============================================================================
# Step Detection
# ============================================================================

def _should_process(cfg, cli_args):
    """Determine if processing step should run."""
    proc_cfg = cfg.get('process', {})
    if any(proc_cfg.get(k) for k in ['colorize', 'world', 'per_sweep', 'per-sweep']):
        return True
    return cli_args.colorize or cli_args.world or cli_args.per_sweep


def _should_analyze(cfg, cli_args):
    """Determine if analyze step should run."""
    analyze_cfg = cfg.get('analyze', {})
    if any(analyze_cfg.get(k) for k in ['report', 'animate', 'verify']):
        return True
    return cli_args.report or cli_args.animate or cli_args.verify


def _should_export(cfg, cli_args):
    """Determine if export step should run."""
    if cfg.get('export', {}).get('format'):
        return True
    return cli_args.export is not None


# ============================================================================
# Main Entry Point
# ============================================================================

def run_pipeline(args: argparse.Namespace):
    """Run the pipeline: process, then analyze, then export.

    A step runs when its config section or its flags ask for it: process for
    ``colorize``, ``world`` or ``per_sweep``; analyze for ``report``,
    ``animate`` or ``verify``; export for ``export.format`` or ``--export``.
    A flag can switch a setting on or replace a value, never switch a config
    setting off. With no step asked for it prints a hint and returns. The
    steps share one :class:`~rsforge.common.frame_drops.DropLedger`. After the
    last step, or after a step stops the run (an exception or ``sys.exit``),
    it saves ``pipeline_config.json`` (the settings of the steps that ran)
    under the output root and prints the drop report. Then a stopped step's
    exception or exit status propagates unchanged: it takes precedence over
    the drops, which never turn a failure into success or replace its status.
    With no step stopped it exits ``EXIT_DROPPED_FRAMES`` when anything was
    dropped. Exits 1 when the path is missing.

    Parameters
    ----------
    args : argparse.Namespace
        The ``run`` sub-command's arguments.

    Returns
    -------
    None
        Nothing; the outcome is the output files and the exit status.

    Raises
    ------
    BaseException
        Whatever a step raised (``SystemExit`` included), re-raised unchanged
        once ``pipeline_config.json`` and the drop report are written.
    """
    base_path = args.path
    quiet = getattr(args, 'quiet', False)
    if not os.path.isdir(base_path):
        print(f"ERROR: {base_path} not found")
        sys.exit(1)

    # Resolve output root
    output_dir = getattr(args, 'output', None) or os.path.join(base_path, OUTPUT_DIR)

    # Load config (if provided)
    cfg = {}
    if args.config:
        cfg = load_config(args.config)
        if not quiet:
            print(f"Loaded config: {args.config}")

    # Determine which steps to run
    do_process = _should_process(cfg, args)
    do_analyze = _should_analyze(cfg, args)
    do_export = _should_export(cfg, args)

    if not any([do_process, do_analyze, do_export]):
        print("Nothing to do. Specify processing flags, analysis flags, or --export.")
        print("Run 'uv run lidar-analysis run --help' for options.")
        return

    # Print plan
    if not quiet:
        steps = []
        if do_process:
            steps.append('process')
        if do_analyze:
            steps.append('analyze')
        if do_export:
            steps.append('export')
        print(f"\nPipeline: {' -> '.join(steps)}")
        print(f"  Path: {base_path}")
        print(f"  Output: {output_dir}")
        print()

    # Save config for reproducibility
    run_config = {'process': {}, 'analyze': {}, 'export': {}}

    # ONE ledger for the whole pipeline. The steps record drops into it and
    # never exit for one: a frame dropped in step 1 must not cost the run its
    # step 3 or its pipeline_config.json, which is what a sys.exit inside
    # run_analyze did until 2026-08-25. A step may still STOP the run (export
    # exits 1 on an empty processed set, any step can raise); the config and
    # the drop report are then written anyway, below, before the stop
    # propagates. record_unique means a frame the process step and the
    # analyze step both meet is named once.
    dropped = DropLedger()
    try:
        _run_steps(base_path, cfg, args, output_dir, run_config, dropped,
                   do_process, do_analyze, do_export, quiet)
    except BaseException:
        save_config(run_config, output_dir)
        report_lidar_drops(args, dropped)
        raise  # the step's own failure wins over the drop exit

    save_config(run_config, output_dir)

    # Reported LAST, once, after every step has written what it could.
    if report_lidar_drops(args, dropped):
        sys.exit(EXIT_DROPPED_FRAMES)

    if not quiet:
        print("\nPipeline complete.")


def _run_steps(base_path, cfg, args, output_dir, run_config, dropped,
               do_process, do_analyze, do_export, quiet):
    """Run the asked-for steps in order, recording each one's settings first.

    A step's settings go into ``run_config`` before it runs, so a step that
    stops the run is still recorded.
    """
    # ── Process ──────────────────────────────────────────────────────────
    if do_process:
        from rsforge.lidar.process import run_process

        proc_args = _build_process_args(base_path, cfg, args, output_dir)
        run_config['process'] = {
            'colorize': proc_args.colorize,
            'world': proc_args.world,
            'per_sweep': proc_args.per_sweep,
            'cubemap_dir': proc_args.cubemap_dir,
        }

        if not quiet:
            print(f"{'='*60}")
            print("Step 1: Process")
            print(f"{'='*60}")
        run_process(proc_args, dropped=dropped)
        if not quiet:
            print()

    # ── Analyze ──────────────────────────────────────────────────────────
    if do_analyze:
        from rsforge.lidar.analyze import run_analyze

        analyze_args = _build_analyze_args(base_path, cfg, args, output_dir)
        run_config['analyze'] = {
            'report': analyze_args.report,
            'animate': analyze_args.animate,
            'verify': analyze_args.verify,
        }

        if not quiet:
            print(f"{'='*60}")
            step_n = 2 if do_process else 1
            print(f"Step {step_n}: Analyze")
            print(f"{'='*60}")
        run_analyze(analyze_args, dropped=dropped)
        if not quiet:
            print()

    # ── Export ───────────────────────────────────────────────────────────
    if do_export:
        from rsforge.lidar.export import run_export

        export_args = _build_export_args(base_path, cfg, args, output_dir)
        run_config['export'] = {
            'format': export_args.format,
            'fields': export_args.fields,
            'ascii': export_args.ascii,
            'accumulate': export_args.accumulate,
        }

        if not quiet:
            step_n = sum([do_process, do_analyze]) + 1
            print(f"{'='*60}")
            print(f"Step {step_n}: Export")
            print(f"{'='*60}")
        run_export(export_args)
        if not quiet:
            print()
