"""Sensor config loader for sensor_config.json files."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple
import json


@dataclass
class DVSConfig:
    """The DVS simulation settings from ``sensor_config.json``'s ``dvs_config``.

    Read and carried, not used by the analysis. The defaults are what
    :func:`load_sensor_config` falls back to for a missing key.

    Attributes
    ----------
    positive_threshold : float
        ON contrast threshold. Default 0.3.
    negative_threshold : float
        OFF contrast threshold. Default 0.3.
    sigma_positive : float
        ON threshold mismatch sigma. Default 0.0.
    sigma_negative : float
        OFF threshold mismatch sigma. Default 0.0.
    refractory_period_ns : int
        Refractory period, ns. Default 1000000.
    use_log_intensity : bool
        Whether the simulation works on log intensity. Default True.
    log_epsilon : float
        The log offset. Default 0.001.
    timestamp_mode : str
        The timestamp mode's bare enum name (``Uniform``, ``RateBased``,
        ``Stochastic``, ...). Default ``"Uniform"``.
    timestamp_seeding : str
        The timestamp seeding's bare enum name. Default ``"PerFrame"``.
    sigma_timestamp : float
        Timestamp jitter sigma. Default 0.2.
    timestamp_seed : int
        Timestamp random seed. Default 54321.
    threshold_mismatch_seed : int
        Threshold mismatch random seed. Default 12345.
    """

    positive_threshold: float = 0.3
    negative_threshold: float = 0.3
    sigma_positive: float = 0.0
    sigma_negative: float = 0.0
    refractory_period_ns: int = 1000000
    use_log_intensity: bool = True
    log_epsilon: float = 0.001
    timestamp_mode: str = "Uniform"
    timestamp_seeding: str = "PerFrame"
    sigma_timestamp: float = 0.2
    timestamp_seed: int = 54321
    threshold_mismatch_seed: int = 12345


@dataclass
class VisualizationColors:
    """The event colours from ``sensor_config.json``'s ``visualization_colors``.

    Attributes
    ----------
    positive_rgb : Tuple[int, int, int]
        ON colour. Default ``(0, 0, 255)``, blue.
    negative_rgb : Tuple[int, int, int]
        OFF colour. Default ``(255, 0, 0)``, red.
    background_rgb : Tuple[int, int, int]
        Background colour. Default ``(0, 0, 0)``, black.
    """

    positive_rgb: Tuple[int, int, int] = (0, 0, 255)   # Blue
    negative_rgb: Tuple[int, int, int] = (255, 0, 0)   # Red
    background_rgb: Tuple[int, int, int] = (0, 0, 0)   # Black


@dataclass
class SensorConfig:
    """A DVS sensor's parsed ``sensor_config.json``.

    Attributes
    ----------
    sensor_name : str
        The ``sensor_name``. Default ``"DVSSensor"``.
    width : int
        Sensor width; 0 when the file gives none. Default 0.
    height : int
        Sensor height; 0 when the file gives none. Default 0.
    dvs_config : DVSConfig
        The simulation settings. Default all-default.
    colors : VisualizationColors
        The event colours. Default all-default.
    source_path : Optional[str]
        The file read. Default None.
    """

    sensor_name: str = "DVSSensor"
    width: int = 0
    height: int = 0
    dvs_config: DVSConfig = field(default_factory=DVSConfig)
    colors: VisualizationColors = field(default_factory=VisualizationColors)
    source_path: Optional[str] = None
    
    @property
    def has_resolution(self) -> bool:
        """Whether both width and height are positive."""
        return self.width > 0 and self.height > 0


def load_sensor_config(path: str | Path) -> SensorConfig:
    """Load a DVS ``sensor_config.json``.

    The size comes from ``resolution: {width, height}``, else from
    ``image_width`` and ``image_height`` (both required; the shape ``dvs
    window`` and ``dvs convert`` write), else stays 0. ``dvs_config`` and
    ``visualization_colors`` are read key by key, a missing key taking the
    dataclass default; an enum value such as ``EDVSTimestampMode::Stochastic``
    keeps only its name after ``::``.

    Parameters
    ----------
    path : str | Path
        The JSON file.

    Returns
    -------
    SensorConfig
        The parsed configuration.
    """
    path = Path(path)
    
    with open(path, 'r') as f:
        data = json.load(f)
    
    config = SensorConfig(source_path=str(path))
    
    # Basic info
    config.sensor_name = data.get('sensor_name', 'DVSSensor')
    
    # Resolution - support both formats
    if 'resolution' in data:
        config.width = data['resolution'].get('width', 0)
        config.height = data['resolution'].get('height', 0)
    elif 'image_width' in data and 'image_height' in data:
        # Alternative format (from window command)
        config.width = data.get('image_width', 0)
        config.height = data.get('image_height', 0)
    
    # DVS config
    if 'dvs_config' in data:
        dc = data['dvs_config']
        config.dvs_config = DVSConfig(
            positive_threshold=dc.get('positive_threshold', 0.3),
            negative_threshold=dc.get('negative_threshold', 0.3),
            sigma_positive=dc.get('sigma_positive', 0.0),
            sigma_negative=dc.get('sigma_negative', 0.0),
            refractory_period_ns=dc.get('refractory_period_ns', 1000000),
            use_log_intensity=dc.get('use_log_intensity', True),
            log_epsilon=dc.get('log_epsilon', 0.001),
            timestamp_mode=_parse_enum(dc.get('timestamp_mode', 'Uniform')),
            timestamp_seeding=_parse_enum(dc.get('timestamp_seeding', 'PerFrame')),
            sigma_timestamp=dc.get('sigma_timestamp', 0.2),
            timestamp_seed=dc.get('timestamp_seed', 54321),
            threshold_mismatch_seed=dc.get('threshold_mismatch_seed', 12345),
        )
    
    # Visualization colors
    if 'visualization_colors' in data:
        vc = data['visualization_colors']
        config.colors = VisualizationColors(
            positive_rgb=tuple(vc.get('positive_event_rgb', [0, 0, 255])),
            negative_rgb=tuple(vc.get('negative_event_rgb', [255, 0, 0])),
            background_rgb=tuple(vc.get('background_rgb', [0, 0, 0])),
        )
    
    return config


def find_sensor_config(data_folder: str | Path) -> Optional[Path]:
    """Find the ``sensor_config.json`` beside a data folder.

    Looks in ``data_folder`` itself, then in its parent (the usual layout is
    ``<Sensor>/raw/`` with the config in ``<Sensor>/``).

    Parameters
    ----------
    data_folder : str | Path
        The folder holding the event files.

    Returns
    -------
    Optional[Path]
        The config's path, or None if neither place has one.
    """
    data_folder = Path(data_folder)
    
    # Check in data folder itself
    config_path = data_folder / 'sensor_config.json'
    if config_path.exists():
        return config_path
    
    # Check parent folder (typical structure: SensorOutput/dvs/)
    config_path = data_folder.parent / 'sensor_config.json'
    if config_path.exists():
        return config_path
    
    return None


def _parse_enum(value: str) -> str:
    """Extract enum value from UE-style string like 'EDVSTimestampMode::Stochastic'."""
    if '::' in value:
        return value.split('::')[-1]
    return value
