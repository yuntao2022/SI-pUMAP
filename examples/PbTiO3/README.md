# PbTiO₃ manuscript benchmark

This directory includes the selected one-dimensional models, embeddings,
saved figures, AUROC tables, and code for the PCA, autoencoder, and SI-pUMAP
comparison. View the [saved benchmark figure](figures/summary.pdf) or the
[AUROC summary](source_data/auroc_summary.csv) directly. To regenerate the
panels or refit the models, place the original feature data and frozen splits
in a separate `data/` directory here.
SI-pUMAP uses **10 neighbors and min_dist = 0.1** throughout this package.

## Reproduce the panels

With the original `data/` directory in place, run these commands from this
directory with Python 3.11, NumPy, scikit-learn, and Matplotlib.

```bash
# Panel (c): raw descriptor distributions
python -B feature_distributions/plot_feature_distributions.py
# Panels (d-e): AUROC comparison and embeddings
python -B code/reproduce.py
```

The first command writes `feature_distributions/feature_components_xyz.png` for panel c.

The panel-(c) curves use the complete balanced dataset (72,171 environments
per domain), independently of the training minority fraction. The upper plot
pools the eight x components of each 24D descriptor. The lower plot pools its
y and z components across the eight block sites. Each domain's histogram is
normalized to unit area. The displayed sigma values are population standard
deviations (`ddof=0`) of the corresponding pooled values.

The second command recomputes validation and test AUROC for all 120 runs and
checks them against the saved run metadata. It writes the following files.

- `figures/fig2d_AUROC.png`: eight training fractions, three methods, five repeats.
- `figures/fig2e_embeddings.png`: repeat 0 at 5% and 0.5% training minority.
- `source_data/auroc_runs.csv`: all 120 individual results, including full precision.
- `source_data/auroc_summary.csv`: means and sample standard deviations.
- `source_data/reproduction_report.json`: metric verification results.

Install Times New Roman for matching typography. The plotting scripts use the
saved features and embeddings, so they run on a CPU. They resolve paths
relative to their own location.

The manuscript uses the composed `figures/summary.pdf`. The `geometry/` folder
contains the reference snapshots and rendering code for the Ti-to-O₁
illustration. The geometry renderer requires ASE.

## Organization

```text
README.md
load_data.py                  NumPy-only loader and majority/minority helpers
feature_distributions/
  plot_feature_distributions.py  Plot the longitudinal and transverse densities
  feature_components_xyz.png     Panel (c): pooled x and transverse distributions
code/
  reproduce.py               Recompute metrics and draw panels (d-e)
  train.py                   Refit one case or the complete benchmark
  config.json                Published training settings
  baselines.py               PCA and tanh autoencoder training
  train_si_pumap.py          Spectral teacher, pretraining and graph refinement
  common.py                  Training normalization and shared functions
  vendor/                    Exact core implementation used in the original runs
results/<method>/<case>/     Selected saved outputs for each of 120 runs
source_data/                 Machine-readable figure values and verification
figures/                     Manuscript composite and reproduced PNG panels d–e
geometry/                    Reference geometries and illustration renderer
```

Each result directory contains `embedding.npy`, `feature_cv.pt`,
`normalization.npz`, and `run.json`. Neural training histories and the
autoencoder candidate scores are retained. Only the selected inference model
is stored per run; graph caches, duplicate encoder exports, intermediate
checkpoints, alternate hyperparameter sweeps, and scheduler logs are omitted.

## Dataset and splits

The scripts expect these original files under `data/`. All arrays use the
same row order.

| File | Contents |
| --- | --- |
| `features.npy` | Raw Ti-to-O₁ vectors |
| `labels.npy` | Domain label for each row |
| `subsets.npz` | Row indices for validation, test, and the 40 training cases |
| `cases.json` | Case IDs, fractions, counts, and seeds |
| `sample_metadata.npz` | Frame indices and atom IDs |
| `signed_polar_order_A.npy` | Signed reference polar order in angstrom |
| `descriptor_definition.json` | Vector convention and column order |
| `frame_blocks.csv` and `split_info.json` | Frame-to-row mappings and split metadata |

`features.npy` is a float32 array of shape **(144342, 24)**, in angstrom.
Each row concatenates eight Ti-to-O1 displacement vectors in a 2x2x2 block:
`(dx_0, dy_0, dz_0, ..., dx_7, dy_7, dz_7)`. It is not a block average.
O1 ownership is fixed along crystallographic +x, giving the short reference
bond in the +x domain and the long reference bond in the -x domain. The same
Cartesian frame is used for both domains.

Label **0** is the +x domain (majority); label **1** is the -x domain
(minority). The full dataset has 72,171 environments from 99 saved frames
per domain, with 729 environments per frame. Local environments within a
frame are spatially correlated and are not independent trajectory replicas.

The split is fixed at the frame level: 79/10/10 frames per domain for
training/validation/test. Validation and test are balanced, each containing
7,290 environments per domain. No frame is shared across these splits.

All training cases use the same 57,591 majority rows. Minority rows are
subsampled at eight fractions, with five saved random-seed repeats:

| Requested minority (%) | Minority rows | Majority rows |
|---:|---:|---:|
| 50 | 57,591 | 57,591 |
| 30 | 24,682 | 57,591 |
| 10 | 6,399 | 57,591 |
| 5 | 3,031 | 57,591 |
| 2 | 1,175 | 57,591 |
| 1 | 582 | 57,591 |
| 0.5 | 289 | 57,591 |
| 0.1 | 58 | 57,591 |

The requested percentage is `100 * n_minority / (n_majority + n_minority)`;
the actual fraction differs slightly where integer counts require rounding.
`data/cases.json` records both fractions, counts and seeds. `p0.5_rep0` means
0.5% minority, repeat index 0; a repeat is a subsampling/model seed, not a new MD run.

```python
from load_data import load_data, extract_majority, extract_minority

data = load_data()
X_majority, majority_rows = extract_majority(data)
X_minority, minority_rows = extract_minority(data, "p0.5_rep0")
# Equivalent: extract_minority(data, 0.5, repeat=0)
X_test = data["features"][data["subsets"]["test"]]
```

## Metrics and plotting conventions

The sign of each scalar CV is selected using validation AUROC, then held
fixed for test evaluation. Test labels do not select its sign or checkpoint.
AUROC is recomputed on the balanced held-out **test** rows only.

Panel (c) uses raw feature components in angstrom, as described above.

Panel (d) originally used completion-log AUROCs printed to five decimal
places. To reproduce that panel, the script rounds each independently
recomputed AUROC to five decimals before calculating the mean and sample
standard deviation (`ddof=1`) over the five repeats. The source tables also
provide the unrounded values and corresponding statistics. Error bars show
variation across the five repeats, not standard errors or variation across
independent simulations.

Panel (e) displays **all 144,342 rows**, including training, validation, test,
and any unused minority training-pool rows. Its two rows use `p5_rep0` and
`p0.5_rep0`. The horizontal coordinate is the saved CV multiplied by its
validation-selected sign, with no rescaling. Vertical jitter is for display
only, using seed 20261113 and the same jitter/draw order in every subplot.
The 3,031 and 289 counts refer to the minority **training** rows, not the
number of minority points displayed.

## Data source and software

The feature arrays, frozen splits, selected models, and saved embeddings come
from the completed Lawrencium sweep. The saved tables record the 120 AUROC
values used for the figure.

The recorded environment used Python 3.11.17; NumPy 2.2.6; SciPy 1.14.1; scikit-learn 1.6.1; Matplotlib 3.11.2; PyTorch 2.5.1+cu121; UMAP-learn 0.5.12; PyNNDescent 0.5.13; Numba 0.61.2; pandas 3.0.6; tqdm 4.70.1; joblib 1.6.0. The original SI-pUMAP core implementation is bundled in `code/vendor/`.

## Optional refitting

The saved embeddings and the original labels and splits provide numerical
reproduction of the figure. To refit, restore the original `data/` directory
and use an allocated compute node with the software environment summarized above.

```bash
python -B code/train.py --method pca --case p5_rep0
python -B code/train.py --method autoencoder --case p5_rep0 --device cuda
python -B code/train.py --method si_pumap --case p5_rep0 --device cuda
# All 120 fits, performed sequentially; neural training benefits from a GPU:
python -B code/train.py --method all --case all --device cuda
python -B code/reproduce.py --results-dir reruns --output-dir rerun_figures
```

New fits go to `reruns/` and skip already completed cases. GPU/runtime
differences can change newly fitted neural coordinates; the original
outputs in `results/` are the reference for this figure.

Every fit subtracts its training-feature mean and divides all components by
one common training RMS, preserving their relative variance. PCA retains
one component. The autoencoder compares two tanh architectures
(24-256-32-1 and 24-1024-256-64-1, with mirrored decoders), each with random
and PCA warm-start initialization. Checkpoints/candidates minimize
validation reconstruction MSE weighted to the training domain proportions.

SI-pUMAP uses a spectrally initialized, one-dimensional UMAP teacher with
exact Euclidean neighbors (500 epochs), followed by MSE pretraining of a
24-1024-256-64-1 tanh encoder (500 epochs), and 300 graph-refinement epochs.
The teacher uses repulsion_strength=1; neural refinement uses
repulsion_strength=0.0001. The selected checkpoint minimizes the fixed
training-graph loss probe, including the pretrained checkpoint as epoch 0.
Full settings are in `code/config.json`; per-run selections are in `run.json`.

To apply a saved map to raw descriptors (PyTorch required):

```python
import torch
model = torch.jit.load("results/si_pumap/p0.5_rep0/feature_cv.pt", map_location="cpu")
with torch.no_grad():
    z = model(torch.tensor(X_test[:100], dtype=torch.float64)).numpy()
```

Normalization is already included in this model. Its output has the raw
saved-map sign; use `auc_sign_from_validation` in the matching `run.json`
when reproducing the plotted orientation.
