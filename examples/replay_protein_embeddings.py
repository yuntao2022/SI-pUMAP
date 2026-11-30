"""Evaluate the saved protein CV maps over the full trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

EXAMPLES_DIR = Path(__file__).resolve().parent
FRAME_STRIDE = 30
BATCH_SIZE = 8192
DATASETS = {
    "trp_cage": ("trpcage_ALL105", "trpcage_ALL105_two_stage", "umap_2d"),
    "villin": ("hp35_ALL153", "hp35_ALL153", "parametric_umap_2d"),
}


def load_network(folder, stem, input_size):
    metadata = json.loads((folder / f"{stem}_ann_metadata.json").read_text())
    if (
        metadata["input_dim"] != input_size
        or metadata["output_dim"] != 2
        or metadata["activation"].lower() != "tanh"
        or metadata["weight_layout"] != "[out_features, in_features]"
        or metadata["flatten_order"] != "C"
    ):
        raise ValueError(f"Unexpected network convention in {folder}")
    if folder.name == "deep_tica" and not (
        metadata["normalization_folded_into_first_linear"]
        and metadata["tica_folded_into_last_linear"]
    ):
        raise ValueError(
            "Expected a Deep-TICA export that includes normalization and TICA"
        )
    weights = np.loadtxt(folder / f"{stem}_ann_weights.txt", delimiter=",").ravel()
    biases = np.loadtxt(folder / f"{stem}_ann_biases.txt", delimiter=",").ravel()
    layers = []
    weight_offset = bias_offset = 0
    for layer in metadata["linear_layers"]:
        output_size, input_size = layer["weight_shape"]
        weight_stop = weight_offset + output_size * input_size
        bias_stop = bias_offset + output_size
        weight = weights[weight_offset:weight_stop].reshape(output_size, input_size)
        layers.append((weight, biases[bias_offset:bias_stop]))
        weight_offset, bias_offset = weight_stop, bias_stop
    if (weight_offset, bias_offset) != (weights.size, biases.size):
        raise ValueError("Exported parameter count mismatch")

    def project(features):
        for index, (weight, bias) in enumerate(layers):
            features = features @ weight.T + bias
            if index < len(layers) - 1:
                np.tanh(features, out=features)
        return features

    return project


def load_pca(folder, stem):
    with np.load(folder / f"{stem}_pca_parameters.npz", allow_pickle=False) as model:
        mean, components = model["mean"], model["components"]

    def project(features):
        return (features - mean) @ components.T

    return project


def replay(protein, output):
    stem, si_stem, si_suffix = DATASETS[protein]
    root = EXAMPLES_DIR / protein
    prefix, run_count = stem.split("_")
    source = root / "data/features" / f"{prefix}_dihedrals_sincos_{run_count}.npy"
    features = np.load(source, mmap_mode="r", allow_pickle=False)
    methods = {
        "si_pumap": ("models/si_pumap", si_stem, si_suffix, 0, 0.01),
        "pca": ("baselines/pca", stem, "pca_2d", 5e-5, 5e-5),
        "autoencoder": ("baselines/autoencoder", stem, "ae_2d", 5e-5, 5e-5),
        "deep_tica": ("baselines/deep_tica", stem, "deeptica_2d", 1e-9, 1e-9),
    }
    output.mkdir(parents=True, exist_ok=True)
    for method, (directory, model_stem, suffix, rtol, atol) in methods.items():
        folder = root / directory
        project = (
            load_pca(folder, model_stem)
            if method == "pca"
            else load_network(folder, model_stem, features.shape[1])
        )
        target = output / f"{method}_all_frames_2d.npy"
        staged = target.with_suffix(".partial.npy")
        coordinates = np.lib.format.open_memmap(
            staged, mode="w+", dtype=np.float64, shape=(len(features), 2)
        )
        try:
            for start in range(0, len(features), BATCH_SIZE):
                batch = slice(start, min(start + BATCH_SIZE, len(features)))
                coordinates[batch] = project(
                    np.asarray(features[batch], dtype=np.float64)
                )
            coordinates.flush()
            if not np.isfinite(coordinates).all():
                raise ValueError(f"Nonfinite {method} coordinates")
            # Check the original stride-30 snapshots without modifying the replayed coordinates.
            snapshot = np.load(
                folder / f"{model_stem}_{suffix}.npy", allow_pickle=False
            )
            np.testing.assert_allclose(
                coordinates[::FRAME_STRIDE], snapshot, atol=atol, rtol=rtol
            )
            max_error = np.max(np.abs(coordinates[::FRAME_STRIDE] - snapshot))
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
        print(
            f"{method}: {len(features):,} coordinates, max stride-30 difference {max_error:.3g}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protein", choices=DATASETS)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    replay(args.protein, args.output_dir)
