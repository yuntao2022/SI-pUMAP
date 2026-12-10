# SI-pUMAP

**SI-pUMAP** is a PyTorch implementation of **S**pectrally **I**nitialized Parametric **UMAP** for learning collective variables from atomistic ensembles [1]. 

## Requirements

> Python 3.11 or 3.12. (Tested with Python 3.11.18.)
>

The installation command also installs PyTorch, NumPy, SciPy, scikit-learn, Numba, PyNNDescent, tqdm, and UMAP-learn [2-4]. (Tested with PyTorch `2.5.1+cu121`, NumPy `2.2.6`, SciPy `1.14.1`, scikit-learn `1.6.1`, Numba `0.61.2`, PyNNDescent `0.5.13`, tqdm `4.70.1`, and UMAP-learn `0.5.12`.)

## Installation

The distribution is named `si_umap`. In Python, import it as `si_pumap`.

Clone the repository and install the package from source.

```bash
git clone https://github.com/yuntao2022/SI-pUMAP.git
cd SI-pUMAP
python -m pip install .
```

## Quick start

- The following command trains SI-pUMAP from scratch on the bundled toy dataset. The script runs on CPU and saves the new embedding and training report in
`examples/toy_model/training/rerun/`.

```bash
git clone https://github.com/yuntao2022/SI-pUMAP.git
cd SI-pUMAP
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/toy_model/training/train_si_pumap.py \
  --output-dir examples/toy_model/training/rerun
```

- The example below uses `ParametricUMAP` to fit a custom encoder on 10,000 ten-dimensional points. For the full two-stage workflow with spectral pretraining, see the [Trp-cage](examples/trp_cage/train_si_pumap.ipynb) and [villin](examples/villin/train_si_pumap.ipynb) notebooks.

```python
import torch
from torch import nn

from si_pumap import ParametricUMAP

torch.manual_seed(42)
input_dim = 10
output_dim = 2
features = torch.rand(10_000, input_dim)

encoder = nn.Sequential(
    nn.Linear(input_dim, 64),
    nn.Tanh(),
    nn.Linear(64, 32),
    nn.Tanh(),
    nn.Linear(32, output_dim),
)

reducer = ParametricUMAP(
    # UMAP graph
    n_neighbors=500,
    min_dist=0.8,
    dims=[input_dim],
    n_components=output_dim,
    metric="euclidean",
    n_epochs=500,
    # Pair sampling
    negative_sample_rate=1,
    repulsion_strength=0.001,
    edge_sample_with_replacement=True,
    edge_samples_per_epoch=100_000,
    # PyTorch training
    encoder=encoder,
    batch_size=2048,
    training_epoch=100,
    optimizer_class=torch.optim.Adam,
    optimizer_lr=1e-3,
    gradient_clip_value=4.0,
    use_lr_scheduler=True,
    lr_scheduler_factor=0.5,
    lr_scheduler_patience=5,
    lr_scheduler_min_lr=1e-7,
    # Device and performance parameters
    device=None,
    num_workers=0,
    sample_buffer_size=8192,
    random_state=42,
    verbose=True,
)

embedding = reducer.fit_transform(features)
print(embedding.shape)  # (10000, 2)
```

`edge_samples_per_epoch` sets the number of positive pairs per training epoch. Multiply it by `negative_sample_rate` to get the number of negative pairs. The logged ratio `S/W` of graph mass to complement mass is a starting point for tuning `repulsion_strength`.

## Examples

The examples below accompany the SI-pUMAP study [1].

| Example | SI-pUMAP training code | Summary plot |
| --- | --- | --- |
| Two-state toy model | [train_si_pumap.py](examples/toy_model/training/train_si_pumap.py) | [summary.pdf](examples/toy_model/publication/summary.pdf) |
| PbTiO₃ | [train_si_pumap.py](examples/PbTiO3/code/train_si_pumap.py) | [summary.pdf](examples/PbTiO3/figures/summary.pdf) |
| Trp-cage | [train_si_pumap.ipynb](examples/trp_cage/train_si_pumap.ipynb) | [summary.pdf](examples/trp_cage/figures/summary.pdf) |
| Villin headpiece | [train_si_pumap.ipynb](examples/villin/train_si_pumap.ipynb) | [summary.pdf](examples/villin/figures/summary.pdf) |

Rendering protein structure overlays requires PyMOL, and exporting the reference-observable illustrations to PDF requires `rsvg-convert`.

### Data required for reproduction

Restore the original `data/` directory under each of `examples/PbTiO3/`, `examples/trp_cage/`, and `examples/villin/` before running their reproduction or refitting workflows. The tetragonal PbTiO$_3$ trajectories will be made publicly available on Zenodo. The molecular dynamics trajectories of trp-cage and villin headpiece were obtained from D. E. Shaw Research and are available from D. E. Shaw Research upon request.

### File layout

```text
examples/
├── toy_model/
│   ├── plot_toy_model.ipynb
│   ├── publication/
│   └── training/train_si_pumap.py
├── PbTiO3/
│   ├── README.md
│   ├── data/
│   ├── code/
│   ├── figures/
│   └── results/
├── trp_cage/
│   ├── prepare_trajectory.ipynb
│   ├── train_si_pumap.ipynb
│   ├── baselines/
│   ├── correlations/
│   ├── figures/
│   ├── states/
│   └── structures/
├── villin/
│   ├── prepare_trajectory.ipynb
│   ├── train_si_pumap.ipynb
│   ├── baselines/
│   ├── correlations/
│   ├── figures/
│   ├── states/
│   └── structures/
├── compute_protein_correlations.py
└── replay_protein_embeddings.py
```

## License

The original SI-pUMAP code is released under the [MIT License](LICENSE). Code adapted from UMAP is distributed under the [BSD 3-Clause License](LICENSE-UMAP.txt).

## Citation

[1] Y. Lu, Y. Qiu, and P. Xie, *Reconstruction versus Neighborhood Preservation in Learning Collective Variables from Imbalanced Atomistic Ensembles*, [arXiv:2612.00668](https://arxiv.org/abs/2612.00668), 2026.

```bibtex
@misc{lu2026reconstruction,
  author        = {Lu, Yuntao and Qiu, Yunrui and Xie, Pinchen},
  title         = {Reconstruction versus Neighborhood Preservation in Learning Collective Variables from Imbalanced Atomistic Ensembles},
  year          = {2026},
  eprint        = {2612.00668},
  archivePrefix = {arXiv},
  primaryClass  = {physics.comp-ph},
  url           = {https://arxiv.org/abs/2612.00668},
}
```

## References

[2] L. McInnes, J. Healy, and J. Melville, *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*, 2018.

[3] T. Sainburg, L. McInnes, and T. Q. Gentner, *Parametric UMAP Embeddings for Representation and Semisupervised Learning*, Neural Comput., 33 (2021), pp. 2881–2907.

[4] L. McInnes, J. Healy, N. Saul, and L. Großberger, *UMAP: Uniform Manifold Approximation and Projection*, J. Open Source Softw., 3 (2018), 861.
