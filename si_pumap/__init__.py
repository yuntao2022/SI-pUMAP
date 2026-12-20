"""Public API for the SI-pUMAP package."""

from importlib.metadata import PackageNotFoundError, version

from .parametric_umap import ParametricUMAP, load_ParametricUMAP
from .si_pumap import si_pumap
from .summary_plot import summary_plot
from .umap import UMAP


try:
    __version__ = version("si_umap")
except PackageNotFoundError:
    # Fallback used when running directly from the source tree
    # without installing the package.
    __version__ = "0.1.1"


__all__ = [
    "UMAP",
    "ParametricUMAP",
    "load_ParametricUMAP",
    "si_pumap",
    "summary_plot",
    "__version__",
]
