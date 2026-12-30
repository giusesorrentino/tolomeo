from .._lib.optional import _require_matplotlib

# before the modules below, which import it: a clear message if it is missing
_require_matplotlib()

from ._focal_plane import plot_focal_plane
from ._map import plot_map, plot_overlay
from ._psd import plot_psd

__all__ = ["plot_focal_plane", "plot_map", "plot_overlay", "plot_psd"]
