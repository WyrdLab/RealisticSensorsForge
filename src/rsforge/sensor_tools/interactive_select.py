"""Interactive selection UI for convert_to_hdf5.

Guides the user through actor → sensor → output selection using checkbox
prompts, then saves a reusable JSON config.

Requires: questionary (pip install questionary)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import questionary
from questionary import Choice


def _file_summary(files: list) -> str:
    """Summarize file count and type for display."""
    if not files:
        return "empty"
    ext = files[0].suffix
    return f"{len(files)} {ext} files"


def _sensor_label(sensor_name: str, sensor_data: dict) -> str:
    """Build a descriptive label for a sensor checkbox."""
    parts = []
    for output_name, files in sorted(sensor_data['outputs'].items()):
        parts.append(f"{output_name}/")
    for f in sensor_data.get('root_files', []):
        parts.append(f.name)
    detail = ", ".join(parts) if parts else "no outputs"
    return f"{sensor_name}  ({detail})"


def _output_label(output_name: str, files: list) -> str:
    """Build a descriptive label for an output checkbox."""
    return f"{output_name}/  ({_file_summary(files)})"


def run_interactive(structure: dict, input_dir: Path,
                    output_path: Optional[Path] = None,
                    compress: bool = False) -> Optional[dict]:
    """Run interactive selection, return config dict or None if cancelled.

    Prompts with questionary for actors, then each actor's sensors, then
    each sensor's outputs (all checked by default); then the output format
    and, for HDF5, gzip; then offers to save the config as JSON and asks
    whether to proceed. ``compress`` is not used (the FIXME below).

    Parameters
    ----------
    structure : dict
        As :func:`~rsforge.sensor_tools.convert_to_hdf5.discover_structure`
        returns it.
    input_dir : Path
        The SensorSystem folder: the config's default path is
        ``<input_dir>.export.json`` beside it, and the reuse hint names it.
    output_path : Optional[Path]
        The planned ``.h5``; when given, the config's default path is
        ``<output_path stem>.export.json`` beside it. Default None.
    compress : bool
        Meant as the gzip prompt's default; not used. Default False.

    Returns
    -------
    dict or None
        ``{"selections": {actor: {sensor: [output, ...]}}, "output_format":
        "hdf5" | "zip" | "both", "compress": bool}``; None when cancelled,
        when nothing is selected, or when the user declines to proceed.
    """
    actors = sorted(structure['actors'].keys())
    if not actors:
        print("No actors found in structure.")
        return None

    print()
    print("  Note: sensor_config.json and root-level files (e.g., imu_data.csv)")
    print("  are always included. Select which output folders to convert.\n")

    # --- Step 1: Select actors ---
    actor_choices = [
        Choice(
            title=f"{name}  ({len(structure['actors'][name]['sensors'])} sensors)",
            value=name,
            checked=True
        )
        for name in actors
    ]

    selected_actors = questionary.checkbox(
        "Select actors to include:",
        choices=actor_choices,
        instruction="(Space to toggle, Enter to confirm)"
    ).ask()

    if selected_actors is None:  # Ctrl+C
        return None
    if not selected_actors:
        print("No actors selected.")
        return None

    # --- Step 2: For each actor, select sensors ---
    selections = {}

    for actor_name in selected_actors:
        actor_data = structure['actors'][actor_name]
        sensors = sorted(actor_data['sensors'].keys())

        if not sensors:
            continue

        if len(selected_actors) > 1:
            print(f"\n  {actor_name}:")

        sensor_choices = [
            Choice(
                title=_sensor_label(name, actor_data['sensors'][name]),
                value=name,
                checked=True
            )
            for name in sensors
        ]

        selected_sensors = questionary.checkbox(
            f"Select sensors for {actor_name}:",
            choices=sensor_choices,
            instruction="(Space to toggle, Enter to confirm)"
        ).ask()

        if selected_sensors is None:
            return None
        if not selected_sensors:
            continue

        # --- Step 3: For each sensor, select outputs ---
        selections[actor_name] = {}

        for sensor_name in selected_sensors:
            sensor_data = actor_data['sensors'][sensor_name]
            outputs = sorted(sensor_data['outputs'].keys())

            if not outputs:
                # Sensor with only root files / config, include it
                selections[actor_name][sensor_name] = []
                continue

            output_choices = [
                Choice(
                    title=_output_label(name, sensor_data['outputs'][name]),
                    value=name,
                    checked=True
                )
                for name in outputs
            ]

            selected_outputs = questionary.checkbox(
                f"Select outputs for {actor_name}/{sensor_name}:",
                choices=output_choices,
                instruction="(Space to toggle, Enter to confirm)"
            ).ask()

            if selected_outputs is None:
                return None

            selections[actor_name][sensor_name] = selected_outputs

    if not selections:
        print("Nothing selected.")
        return None

    # --- Step 4: Options ---
    output_format = questionary.select(
        "Output format:",
        choices=[
            Choice(title="HDF5 (.h5)", value="hdf5"),
            Choice(title="ZIP (.zip) — preserves raw folder structure", value="zip"),
            Choice(title="Both", value="both"),
        ],
        default="hdf5"
    ).ask()

    if output_format is None:
        return None

    # FIXME: this overwrites the `compress` parameter before it is read, so the
    # gzip prompt always defaults to No, whatever --compress said.
    compress = False
    if output_format in ('hdf5', 'both'):
        compress = questionary.confirm(
            "Enable gzip compression (HDF5)?",
            default=compress
        ).ask()

        if compress is None:
            return None

    config = {
        "selections": selections,
        "output_format": output_format,
        "compress": compress,
    }

    # --- Step 5: Save config ---
    if output_path is not None:
        default_config_path = output_path.with_suffix('.export.json')
    else:
        default_config_path = input_dir.parent / f"{input_dir.name}.export.json"

    save = questionary.confirm(
        f"Save config to {default_config_path.name}?",
        default=True
    ).ask()

    if save is None:
        return None

    if save:
        config_path_str = questionary.text(
            "Config path:",
            default=str(default_config_path)
        ).ask()

        if config_path_str is None:
            return None

        config_path = Path(config_path_str)
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        print(f"Saved: {config_path}")
        print(f"Reuse: rsforge convert-hdf5 {input_dir} -c {config_path}")

    # --- Step 6: Proceed? ---
    proceed = questionary.confirm(
        "Proceed with conversion now?",
        default=True
    ).ask()

    if not proceed:
        return None

    return config


def apply_selections(structure: dict, config: dict) -> dict:
    """Filter a structure using a selections-based config.

    Config format::

        {
            "selections": {
                "ActorName": {
                    "SensorName": ["output1", "output2", ...]
                }
            },
            "compress": false
        }

    An empty output list means include config + root_files only. An actor or
    sensor the structure lacks is warned about and skipped.

    Parameters
    ----------
    structure : dict
        As :func:`~rsforge.sensor_tools.convert_to_hdf5.discover_structure`
        returns it.
    config : dict
        With ``selections``, as :func:`run_interactive` returns or saves it.

    Returns
    -------
    dict
        The structure's shape, filtered.
    """
    selections = config.get('selections', {})
    filtered = {'actors': {}, 'tracked_actors': structure.get('tracked_actors')}

    for actor_name, sensor_map in selections.items():
        if actor_name not in structure['actors']:
            print(f"  [WARN] Actor not found: {actor_name}")
            continue

        actor_data = structure['actors'][actor_name]
        filtered_actor = {'sensors': {}}

        for sensor_name, output_list in sensor_map.items():
            if sensor_name not in actor_data['sensors']:
                print(f"  [WARN] Sensor not found: {actor_name}/{sensor_name}")
                continue

            sensor_data = actor_data['sensors'][sensor_name]
            filtered_sensor = {
                'config': sensor_data['config'],
                'outputs': {},
                'root_files': sensor_data.get('root_files', []),
            }

            if output_list:
                selected = set(output_list)
                for output_name, files in sensor_data['outputs'].items():
                    if output_name in selected:
                        filtered_sensor['outputs'][output_name] = files
            # else: no outputs selected, just config + root_files

            if filtered_sensor['outputs'] or filtered_sensor['config'] or filtered_sensor['root_files']:
                filtered_actor['sensors'][sensor_name] = filtered_sensor

        if filtered_actor['sensors']:
            filtered['actors'][actor_name] = filtered_actor

    return filtered
