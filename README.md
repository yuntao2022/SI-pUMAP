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
from umap_pytorch.parametric_umap_pytorch import ParametricUMAP
import torch
import torch.nn as nn

torch.manual_seed(42)
features = torch.rand(10000, 10)

input_dim=10
output_dim=2

class FNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(),
            nn.Linear(32, output_dim)
        )

    def forward(self, x):
        return self.net(x)
custom_encoder = FNN(input_dim, output_dim)

reducer = ParametricUMAP(
    batch_size=2048,
    dims=[input_dim],
    # UMAP graph construction parameters
    n_neighbors=500,
    min_dist=0.8,
    n_components=output_dim,
    metric="euclidean",
    # In the custom implementation, this parameter may still affect the retention of low-	     weight edges
    n_epochs=500,
    # Number of positive UMAP edges sampled during each PyTorch training epoch
    edge_samples_per_epoch=100_000,
    edge_sample_with_replacement=True,
    # PyTorch encoder training parameters
    training_epoch=100,
    negative_sample_rate=1,
    repulsion_strength=1.0,
    encoder=custom_encoder,
    optimizer_lr=1e-3,
    optimizer_class=torch.optim.Adam,
    # Training stability parameters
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
distances_reduced = reducer.fit_transform(features)
```

See more examples on molecular dynamcis simulation dataset of alanine dipeptide, chignolin and trp-cage in  `examples/`.
