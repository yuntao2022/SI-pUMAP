# Bundled SI-pUMAP backend

`umap_pytorch/` contains the unchanged modules used by the original Lawrencium
benchmark. `code/train_si_pumap.py` imports this local copy.

SHA-256 of `umap_pytorch/parametric_umap_pytorch.py`:

`b3e57d386610bc0c959731422ed1efcc940eb4a33e5aaaeb6b8e7a19c9292777`

This matches `implementation_sha256` in all selected SI-pUMAP runs.
The package license is included as `LICENSE.umap-pytorch`; the upstream
UMAP license is included as `LICENSE.umap-learn`.
