"""Public API for the umap_pytorch package."""

from importlib.metadata import PackageNotFoundError, version

from .parametric_umap_pytorch import ParametricUMAP, load_ParametricUMAP
from .umap_ import UMAP


try:
    __version__ = version("umap-pytorch")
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
