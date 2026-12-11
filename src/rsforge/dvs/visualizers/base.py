"""Base visualizer class and registry."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Type
import numpy as np

from rsforge.dvs.core.events import EventBatch
from rsforge.dvs.core.statistics import FrameStatistics

if TYPE_CHECKING:  # importing matplotlib.axes costs noticeable time; pyplot callers load it
    from matplotlib.axes import Axes


@dataclass
class VisualizerResult:
    """What a visualizer's ``compute`` returns, for its renderers to draw.

    Attributes
    ----------
    name : str
        The visualizer's name.
    data : np.ndarray
        The main data (a dict of arrays for ``event_tensor_preview``).
    metadata : Dict[str, Any]
        Extra values for rendering; None becomes ``{}``. Default None.
    """

    name: str
    data: np.ndarray  # Primary visualization data
    metadata: Dict[str, Any] = None  # Optional extra info for rendering
    
    def __post_init__(self):
        """Replace a None ``metadata`` with an empty dict."""
        if self.metadata is None:
            self.metadata = {}


class BaseVisualizer(ABC):
    """Abstract base for the per-frame visualizers.

    A subclass registers with :func:`register` under its ``name``. The
    renderers call ``render_matplotlib`` and ``render_raw`` with the same
    keyword options for every visualizer (``colors``, ``theme``), so each
    takes ``**kwargs`` for the ones it does not use.

    Attributes
    ----------
    name : str
        The registry key and output folder name. Default ``"base"``.
    category : str
        ``spatial``, ``temporal``, ``summary``, ``validation`` or ``ml``
        (what ``--preset`` selects on). Default ``"other"``.
    """
    
    name: str = "base"
    category: str = "other"  # spatial, temporal, validation, summary
    
    @abstractmethod
    def compute(self, batch: EventBatch, stats: FrameStatistics) -> VisualizerResult:
        """Compute the visualization data for one frame.

        Parameters
        ----------
        batch : EventBatch
            The frame's events.
        stats : FrameStatistics
            Their statistics (:func:`~rsforge.dvs.core.statistics.compute_statistics`).

        Returns
        -------
        VisualizerResult
            The data to render.
        """
        pass
    
    @abstractmethod
    def render_matplotlib(self, result: VisualizerResult, ax: "Axes",
                          **kwargs: Any) -> None:
        """Draw a computed result on a matplotlib axes.

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        ax : "Axes"
            The axes to draw on.
        **kwargs : Any
            Rendering options (``colors``, ``theme``).
        """
        pass
    
    def render_raw(self, result: VisualizerResult, **kwargs: Any) -> np.ndarray:
        """Return the result as an RGB uint8 image (this default raises).

        The fast PIL path; a visualizer without one is drawn with matplotlib
        instead (``dvs viz``) or skipped (``--raw``).

        Parameters
        ----------
        result : VisualizerResult
            From :meth:`compute`.
        **kwargs : Any
            Rendering options (``colors``).

        Returns
        -------
        np.ndarray
            ``(height, width, 3)`` uint8.

        Raises
        ------
        NotImplementedError
            Always, unless a visualizer overrides it.
        """
        raise NotImplementedError(f"{self.name} does not support raw rendering")


# Registry
VISUALIZERS: Dict[str, Type[BaseVisualizer]] = {}


def register(cls: Type[BaseVisualizer]) -> Type[BaseVisualizer]:
    """Register a visualizer class under its ``name`` (a class decorator).

    A later class with the same name replaces the earlier one.

    Parameters
    ----------
    cls : Type[BaseVisualizer]
        The visualizer class.

    Returns
    -------
    Type[BaseVisualizer]
        The class, unchanged.
    """
    VISUALIZERS[cls.name] = cls
    return cls


def get_visualizer(name: str) -> BaseVisualizer:
    """Return a new instance of the visualizer registered under ``name``.

    Parameters
    ----------
    name : str
        The visualizer's name.

    Returns
    -------
    BaseVisualizer
        A fresh instance.

    Raises
    ------
    ValueError
        If no visualizer has that name; the message lists the registered ones.
    """
    if name not in VISUALIZERS:
        raise ValueError(f"Unknown visualizer: {name}. Available: {list(VISUALIZERS.keys())}")
    return VISUALIZERS[name]()


def list_visualizers() -> Dict[str, str]:
    """Return each registered visualizer's category.

    Returns
    -------
    Dict[str, str]
        Visualizer name to category, in registration order.
    """
    return {name: cls.category for name, cls in VISUALIZERS.items()}
