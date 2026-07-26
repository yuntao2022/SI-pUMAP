# umap-pytorch

A PyTorch-oriented implementation of Parametric UMAP for dimensionality reduction and manifold learning.

| Category    | Dependency   | Version Requirement |
| ----------- | ------------ | ------------------- |
| Environment | Python       | `>=3.10,<3.13`      |
| Environment | PyTorch      | `>=2.1`             |
| Core        | numpy        | `>=1.23`            |
| Core        | scipy        | `>=1.9`             |
| Core        | scikit-learn | `>=1.2`             |
| Core        | numba        | `>=0.57`            |
| Core        | pynndescent  | `>=0.5.10`          |
| Core        | torch        | `>=2.1`             |
| Core        | tqdm         | `>=4.64`            |

## Installation

Install from source:

```bash
git clone https://github.com/yuntao2022/Parametric_UMAP_PyTorch.git
cd Parametric_UMAP_PyTorch
python -m pip install .
```

For development:

```bash
python -m pip install -e .
```

## Usage

```python
import umap_pytorch
```

See the `examples/` for examples.
