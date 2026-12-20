"""Fit a 3D SI-pUMAP model to prepared Tiny ImageNet features."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from si_pumap import si_pumap, summary_plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="NPZ produced by prepare_features.py")
    parser.add_argument(
        "--summary", type=Path, default=Path("tiny-imagenet-training.png")
    )
    args = parser.parse_args()

    with np.load(args.features, allow_pickle=False) as data:
        features = data["train"]
        labels = data["train_y"]

    torch.manual_seed(73)
    layers = [nn.Linear(features.shape[1], 512), nn.GELU()]
    for _ in range(5):
        layers.extend((nn.Linear(512, 512), nn.GELU()))
    encoder = nn.Sequential(*layers, nn.Linear(512, 3))

    model = si_pumap(
        features,
        encoder=encoder,
        n_components=3,
        n_neighbors=64,
        metric="cosine",
        min_dist=0.02,
        repulsion_strength=0.00225,
        negative_sample_rate=5,
        init="spectral",
        layout_solver="weighted",
        layout_epochs=140,
        layout_learning_rate=0.05,
        layout_batch_size=8192,
        layout_samples_per_epoch=196608,
        pretrain_epochs=200,
        pretrain_learning_rate=0.0015,
        pretrain_batch_size=1536,
        pretrain_gradient_clip_value=None,
        pretrain_use_lr_scheduler=True,
        pretrain_lr_scheduler_factor=0.8,
        pretrain_lr_scheduler_patience=5,
        pretrain_min_learning_rate=1e-7,
        refinement_epochs=400,
        refinement_learning_rate=0.0007,
        refinement_batch_size=1536,
        refinement_samples_per_epoch=73728,
        refinement_sample_buffer_size=73728,
        refinement_use_lr_scheduler=True,
        refinement_lr_scheduler_factor=0.8,
        refinement_lr_scheduler_patience=8,
        refinement_min_learning_rate=1e-7,
        random_state=73,
        n_jobs=1,
        record_stage_embeddings=True,
    )
    summary_plot(model, labels=labels, max_points=8000, save_path=args.summary)
    print(f"Embedding shape {model.embedding_.shape}. Saved summary to {args.summary}.")


if __name__ == "__main__":
    main()
