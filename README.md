# SI-pUMAP

**SI-pUMAP** is a PyTorch implementation of **S**pectrally **I**nitialized **P**arametric **UMAP** for learning collective variables from atomistic ensembles [1]. It also serves as a general parametric dimensionality reduction algorithm. Compared with Parametric UMAP [2], SI-pUMAP uses spectral initialization [3] and an unbiased Monte Carlo estimator of the weighted cross-entropy loss [4].

## Requirements

> Python 3.11 or 3.12. (Tested with Python 3.11.18.)
>

The installation command also installs PyTorch, NumPy, SciPy, scikit-learn, Numba, PyNNDescent, tqdm, Matplotlib, and UMAP-learn [2, 5, 6]. (Tested with PyTorch `2.5.1+cu121`, NumPy `2.2.6`, SciPy `1.14.1`, scikit-learn `1.6.1`, Numba `0.61.2`, PyNNDescent `0.5.13`, tqdm `4.70.1`, Matplotlib `3.11.2`, and UMAP-learn `0.5.12`.)

## Installation

The distribution is named `si_umap`. In Python, import it as `si_pumap`.

```bash
git clone https://github.com/yuntao2022/SI-pUMAP.git
cd SI-pUMAP
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

## Quick start

- [Tiny ImageNet](https://zenodo.org/records/10720917) contains 120,000 images at 64 × 64 pixels across 200 classes.
- The benchmark fits a 3D embedding to 384-dimensional frozen DINOv2 features from
  90,000 images and uses another 10,000 for tuning.

- [Training script that calls `si_pumap()`](quick-start/tiny-imagenet/train.py).
- [Interactive 3D viewer](quick-start/tiny-imagenet/all-points-3d.html).

![Tiny ImageNet training summary for seed 73 showing the stage embeddings and loss curves](quick-start/tiny-imagenet/training-summary-seed-73.png)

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

## License

The original SI-pUMAP code is released under the [MIT License](LICENSE). Code adapted from UMAP is distributed under the [BSD 3-Clause License](LICENSE-UMAP.txt).

## Citation

[1] Y. Lu, Y. Qiu, and P. Xie, *Reconstruction versus Neighborhood Preservation in Learning Collective Variables from Imbalanced Atomistic Ensembles*, [arXiv:2612.00668](https://arxiv.org/abs/2612.00668) (2026).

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

[2] T. Sainburg, L. McInnes, and T. Q. Gentner, *Parametric UMAP Embeddings for Representation and Semisupervised Learning*, Neural Comput., 33 (2021), 2881–2907.

[3] D. Kobak and G. C. Linderman, *Initialization is critical for preserving global data structure in both t-SNE and UMAP*, Nat. Biotechnol., 39 (2021), 156–157.

[4] S. Damrich and F. A. Hamprecht, *On UMAP’s True Loss Function*, Adv. Neural Inf. Process. Syst., 34 (2021), 5798–5809.

[5] L. McInnes, J. Healy, and J. Melville, *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*, [arXiv:1802.03426](https://arxiv.org/abs/1802.03426) (2018).

[6] L. McInnes, J. Healy, N. Saul, and L. Großberger, *UMAP: Uniform Manifold Approximation and Projection*, J. Open Source Softw., 3 (2018), 861.
