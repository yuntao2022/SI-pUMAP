"""Public API for the SI-pUMAP package."""

from importlib.metadata import PackageNotFoundError, version

from .parametric_umap import ParametricUMAP, load_ParametricUMAP
from .umap import UMAP


try:
    __version__ = version("si_umap")
except PackageNotFoundError:
    # Fallback used when running directly from the source tree
    # without installing the package.
    __version__ = "0.1.0"


__all__ = [
    "UMAP",
    "ParametricUMAP",
    "load_ParametricUMAP",
    "__version__",
]
