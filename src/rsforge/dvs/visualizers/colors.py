"""Color and theme configuration for visualizers."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ColorConfig:
    """Event colours for the DVS visualizations.

    Attributes
    ----------
    positive_rgb : Tuple[int, int, int]
        ON colour. Default ``(51, 102, 204)``, blue.
    negative_rgb : Tuple[int, int, int]
        OFF colour. Default ``(204, 51, 51)``, red.
    background_rgb : Tuple[int, int, int]
        Background colour. Default ``(0, 0, 0)``, black.
    """

    positive_rgb: Tuple[int, int, int] = (51, 102, 204)   # Blue
    negative_rgb: Tuple[int, int, int] = (204, 51, 51)    # Red
    background_rgb: Tuple[int, int, int] = (0, 0, 0)      # Black


@dataclass
class ThemeConfig:
    """The matplotlib theme: dark or light, and the resolution.

    Attributes
    ----------
    dark_mode : bool
        Dark theme. Default True.
    dpi : int
        Saved figures' DPI. Default 300 (the CLIs pass their ``--dpi``,
        default 150).
    """

    dark_mode: bool = True
    dpi: int = 300
    
    @property
    def fig_facecolor(self) -> str:
        """The figure background."""
        return '#1a1a1a' if self.dark_mode else '#ffffff'
    
    @property
    def ax_facecolor(self) -> str:
        """The axes background."""
        return '#1a1a1a' if self.dark_mode else '#ffffff'
    
    @property
    def text_color(self) -> str:
        """The title and text colour."""
        return 'white' if self.dark_mode else 'black'
    
    @property
    def label_color(self) -> str:
        """The axis label and tick colour."""
        return 'gray' if self.dark_mode else '#333333'
    
    @property
    def grid_alpha(self) -> float:
        """The grid line opacity."""
        return 0.2 if self.dark_mode else 0.3
    
    @property
    def panel_facecolor(self) -> str:
        """The background of text panels."""
        return '#252525' if self.dark_mode else '#f5f5f5'


def make_diverging_colormap(negative_rgb: Tuple[int, int, int],
                            center_rgb: Tuple[int, int, int],
                            positive_rgb: Tuple[int, int, int]):
    """Make a three-stop matplotlib colormap: negative, centre, positive.

    Parameters
    ----------
    negative_rgb : Tuple[int, int, int]
        Colour at the low end, 0-255.
    center_rgb : Tuple[int, int, int]
        Colour in the middle.
    positive_rgb : Tuple[int, int, int]
        Colour at the high end.

    Returns
    -------
    LinearSegmentedColormap
        The colormap, named ``dvs_diverging``.
    """
    from matplotlib.colors import LinearSegmentedColormap
    
    colors = [
        tuple(c / 255.0 for c in negative_rgb),
        tuple(c / 255.0 for c in center_rgb),
        tuple(c / 255.0 for c in positive_rgb),
    ]
    return LinearSegmentedColormap.from_list('dvs_diverging', colors)


# Default configurations
DEFAULT_COLORS = ColorConfig()
DEFAULT_THEME = ThemeConfig()
