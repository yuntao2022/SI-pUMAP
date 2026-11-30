"""Fit the toy model's one-dimensional neighborhood-preserving embedding.

Run from the repository root with the project's umap_dev environment.
    python examples/toy_model/training/train_si_pumap.py --output-dir /tmp/toy_model_fit
The frozen publication coordinates are stored under training/selected.
"""

from pathlib import Path
import argparse
import json
import os
import random
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/toy_paraumap_numba_cache")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from scipy.sparse import save_npz
from scipy.sparse.csgraph import connected_components
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
import torch
from torch import nn
from si_pumap import ParametricUMAP, UMAP
from si_pumap.spectral import spectral_layout


PUBLISHED_CONFIG = dict(
    name="spectral_tanh_128_64_k80_gamma3e_minus4",
    hidden=[128, 64],
    activation="tanh",
    n_neighbors=80,
    min_dist=0.1,
    repulsion_strength=0.0003,
    pretrain_umap="spectral",
    training_epoch=400,
)
COMMON = dict(
    n_components=1,
    metric="euclidean",
    spread=1.0,
    optimizer_lr=1e-3,
    training_epoch=150,
    edge_samples_per_epoch=10000,
    batch_size=500,
    negative_sample_rate=5,
    n_epochs=200,
    use_lr_scheduler=False,
    gradient_clip_value=4.0,
    device="cpu",
    n_jobs=1,
    num_workers=0,
    edge_sample_with_replacement=True,
    sample_buffer_size=8192,
)


def encoder(hidden, activation):
    layers = []
    previous = 4
    for width in hidden:
        layers += [
            nn.Linear(previous, width),
            nn.Tanh() if activation == "tanh" else nn.ReLU(),
        ]
        previous = width
    layers += [nn.Linear(previous, 1)]
    return nn.Sequential(*layers)


def separation(z, labels):
    z = np.asarray(z).reshape(-1)
    common, rare = z[labels == 0], z[labels == 1]
    left, right = (common, rare) if common.mean() < rare.mean() else (rare, common)
    gap = float(right.min() - left.max())
    width = max(float(np.ptp(common)), float(np.ptp(rare)), 1e-12)
    return dict(
        silhouette=float(silhouette_score(z[:, None], labels)),
        signed_interval_gap=gap,
        gap_over_max_phase_width=gap / width,
        strictly_separated=bool(gap > 0),
        common_interval=[float(common.min()), float(common.max())],
        rare_interval=[float(rare.min()), float(rare.max())],
        common_std=float(common.std()),
        rare_std=float(rare.std()),
    )


def fresh_sample(seed=20261024, n=2000):
    rng = np.random.default_rng(seed)
    labels = np.r_[
        np.zeros(int(n * 0.9), dtype=np.int8), np.ones(n - int(n * 0.9), dtype=np.int8)
    ]
    rng.shuffle(labels)
    angles = rng.uniform(0, 2 * np.pi, n)
    x = np.column_stack(
        [2 * labels - 1, np.zeros(n), np.cos(angles), np.sin(angles)]
    ).astype(np.float32)
    return x, labels, angles


def run(config, seed, x, labels, heldout, heldout_labels, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net = encoder(config["hidden"], config["activation"])
    parameters = {
        **COMMON,
        **{
            k: v
            for k, v in config.items()
            if k not in ["name", "hidden", "activation", "pretrain_umap"]
        },
    }
    parameters.update(random_state=seed, dims=[4], verbose=True)
    started = time.perf_counter()
    pretraining_report = None
    if config.get("pretrain_umap", False):
        # Initialization targets come solely from an unsupervised UMAP fit.
        initializer = UMAP(
            n_neighbors=config["n_neighbors"],
            n_components=1,
            min_dist=config["min_dist"],
            spread=1.0,
            metric="euclidean",
            n_epochs=300,
            random_state=seed,
            n_jobs=1,
        )
        if config.get("pretrain_umap") == "spectral":
            initializer.set_params(transform_mode="graph")
            initializer.fit(x)
            initial = (
                10
                * spectral_layout(
                    x,
                    initializer.graph_,
                    dim=1,
                    random_state=np.random.RandomState(seed),
                    metric="euclidean",
                )
            ).astype(np.float32)
        else:
            initial = initializer.fit_transform(x).astype(np.float32)
        np.save(run_dir / "initial_umap_embedding.npy", initial)
        tensor = torch.from_numpy(x)
        target = torch.from_numpy(initial)
        preoptimizer = torch.optim.Adam(net.parameters(), lr=2e-3)
        prelosses = []
        net.train()
        for _ in range(1000):
            preoptimizer.zero_grad(set_to_none=True)
            preloss = torch.mean((net(tensor) - target) ** 2)
            preloss.backward()
            preoptimizer.step()
            prelosses.append(float(preloss.detach()))
        np.save(run_dir / "pretraining_loss_history.npy", np.array(prelosses))
        with torch.no_grad():
            np.save(run_dir / "pretrained_encoder_embedding.npy", net(tensor).numpy())
        pretraining_report = dict(
            target=(
                "built-in UMAP spectral_layout, scaled by 10 (no UMAP SGD)"
                if config.get("pretrain_umap") == "spectral"
                else "unsupervised one-dimensional UMAP; raw coordinates"
            ),
            UMAP_n_epochs=(0 if config.get("pretrain_umap") == "spectral" else 300),
            optimizer="Adam",
            lr=2e-3,
            epochs=1000,
            full_batch_size=len(x),
            final_mse=prelosses[-1],
            uses_phase_labels=False,
        )
    model = ParametricUMAP(encoder=net, **parameters)
    # Deliberately do not supply y, labels, pretraining, or manual latent offsets.
    with (run_dir / "training.log").open("w") as stream:
        from contextlib import redirect_stdout

        with redirect_stdout(stream):
            model.fit(x)
    z = model.transform(x)
    zh = model.transform(heldout)
    np.testing.assert_allclose(z, model.embedding_, atol=1e-6)
    assert np.isfinite(z).all() and np.isfinite(zh).all()
    np.save(run_dir / "embedding.npy", z)
    np.save(run_dir / "heldout_embedding.npy", zh)
    np.save(run_dir / "loss_history.npy", np.array(model.loss_history_))
    save_npz(run_dir / "fuzzy_graph.npz", model.graph_)
    torch.save(
        {k: v.detach().cpu() for k, v in model.encoder.state_dict().items()},
        run_dir / "encoder_state.pt",
    )
    graph = model.graph_.tocoo()
    cross = labels[graph.row] != labels[graph.col]
    train_metrics = separation(z, labels)
    heldout_metrics = separation(zh, heldout_labels)
    report = dict(
        config=config,
        parameters={k: v for k, v in parameters.items() if k != "verbose"},
        seed=seed,
        training=train_metrics,
        heldout=heldout_metrics,
        trustworthiness_15=float(trustworthiness(x, z, n_neighbors=15)),
        graph_components=int(
            connected_components(model.graph_, directed=False, return_labels=False)
        ),
        graph_cross_phase_edges=int(cross.sum()),
        graph_cross_phase_weight=float(graph.data[cross].sum()),
        fitted_a=float(model._a),
        fitted_b=float(model._b),
        last_loss=float(model.loss_history_[-1]),
        pretraining=pretraining_report,
        seconds=time.perf_counter() - started,
        run_directory=str(run_dir),
    )
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: report[k] for k in ["run_directory", "training", "heldout", "seconds"]}
        ),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sample = HERE.parent / "data/toy_model_data.npz"
    with np.load(sample, allow_pickle=False) as archive:
        features, labels = archive["gamma"].astype(np.float32), archive["phase"]
    heldout, heldout_labels, _ = fresh_sample()
    report = run(
        PUBLISHED_CONFIG,
        args.seed,
        features,
        labels,
        heldout,
        heldout_labels,
        args.output_dir.resolve(),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
