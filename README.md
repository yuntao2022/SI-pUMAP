# umap-pytorch

A PyTorch implementation of Parametric UMAP for dimensionality reduction and manifold learning.

### Requirements

> Python 3.11–3.12

Dependencies:

```bash
python -m pip install torch numpy scipy scikit-learn numba pynndescent tqdm
```

### Installation

Install the latest version from source:

```bash
git clone https://github.com/yuntao2022/Parametric_UMAP_PyTorch.git
cd Parametric_UMAP_PyTorch
python -m pip install .
```

For development, install the package in editable mode:

```bash
git clone https://github.com/yuntao2022/Parametric_UMAP_PyTorch.git
cd Parametric_UMAP_PyTorch
python -m pip install -e .
```

### Quick Start

```python
from umap_pytorch.parametric_umap_pytorch import ParametricUMAP
import torch
import torch.nn as nn

# Generate input data: 
torch.manual_seed(42)
features = torch.rand(10000, 10)
input_dim= 10
output_dim= 2

# Define the neural network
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

# Parametric UMAP
reducer = ParametricUMAP(
  
    # UMAP parameters
    n_neighbors=500,
    min_dist=0.8,
  	dims=[input_dim],
    n_components=output_dim,
    metric="euclidean",
  
    # Sampling parameters
    negative_sample_rate=1,# typically do not require adjustment
    repulsion_strength=0.001,# We suggest setting repulsion_strength to about S/W
  	n_epochs=500,# typically do not require adjustment
    edge_sample_with_replacement=True, # typically do not require adjustment
    edge_samples_per_epoch=100_000,# decide the sample size of positive pairs
    # edge_samples_per_epoch * negative_sample_rate decides the sample size of negative pairs
  
    # PyTorch training parameters
  	batch_size=2048,
    training_epoch=100,
    encoder=custom_encoder,
    optimizer_lr=1e-3,
    optimizer_class=torch.optim.Adam,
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
```

### Real-world examples on soft and condensed matter

Additional examples using molecular dynamics datasets for **alanine dipeptide**, **chignolin**, **trp-cage**, **villin headpiece**, and **high-pressure ice** are available in the `examples/` directory.

To run the examples, install the additional dependencies:

```bash
python -m pip install plotly mdtraj pandas
```

File tree:

```
examples/
├── alanine dipeptide/
│   ├── alanine dipeptide.pdb
│   ├── parametric UMAP/
│   ├── ParametricUMAP.ipynb
│   ├── process.ipynb
│   ├── processed data/
│   ├── raw data/
│   └── state label/
│
├── chignolin/
│   ├── 2RVD.pdb
│   ├── cluster structures/
│   ├── conformation_pdb.ipynb
│   ├── parametric UMAP/
│   ├── ParametricUMAP.ipynb
│   ├── process.ipynb
│   ├── processed data/
│   ├── raw data/
│   └── RMSD/
│
├── trp-cage/
│   ├── cluster structures/
│   ├── conformation_pdb.ipynb
│   ├── parametric UMAP/
│   ├── ParametricUMAP.ipynb
│   ├── process.ipynb
│   ├── processed data/
│   ├── raw data/
│   ├── RMSD/
│   └── trp_cage.pdb
│
├── villin headpiece/
│   ├── cluster structures/
│   ├── conformation_pdb.ipynb
│   ├── parametric UMAP/
│   ├── ParametricUMAP.ipynb
│   ├── process.ipynb
│   ├── processed data/
│   ├── raw data/
│   ├── RMSD/
│   ├── hp35.pdb
│   └── 2F4K.pdb
│
└── ice/
    ├── ice_model/
    ├── lammps_simulation/
    ├── openmm_simulation/
    ├── parametric UMAP/
    └── ParametricUMAP.ipynb
```

For each protein, we provide three notebooks: `process.ipynb`, `ParametricUMAP.ipynb`, and `conformation_pdb.ipynb`. 

- `process.ipynb` processes the raw trajectory data stored in `raw data` and generates the `processed data` and `RMSD` outputs. For alanine dipeptide, it generates `state label` instead of `RMSD`. 

- `ParametricUMAP.ipynb` applies parametric UMAP to the data in `processed data`, colors the resulting embedding using the corresponding `RMSD` values (`state label` for alanine dipeptide), and saves the outputs to `parametric UMAP`.

- `conformation_pdb.ipynb` clusters the parametric UMAP embeddings and extracts several representative PDB structures from each cluster.

For the high-pressure ice, we provide one notebook `ParametricUMAP.ipynb`, applying parametric UMAP to the data in `openmm_simulation/results_npt`.

