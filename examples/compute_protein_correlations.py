"""Compute the SI Pearson matrices from all trajectory frames."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from replay_protein_embeddings import BATCH_SIZE, DATASETS, EXAMPLES_DIR, FRAME_STRIDE


def compute_correlations(protein, output_dir):
    stem, _, _ = DATASETS[protein]
    prefix, run_count = stem.split("_")
    root = EXAMPLES_DIR / protein
    feature_path = root / "data/features" / f"{prefix}_dihedrals_sincos_{run_count}.npy"
    features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    si_pumap = np.load(
        root / "data/embeddings/si_pumap_all_frames_2d.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    if len(features) != len(si_pumap):
        raise ValueError("Feature and SI-pUMAP rows must correspond to the same frames")

    correlations = root / "correlations"
    with np.load(
        correlations / "pca/pca_parameters.npz", allow_pickle=False
    ) as parameters:
        mean, components = parameters["mean"], parameters["components"]
    deep_tica = torch.jit.load(
        str(correlations / "deep_tica/deeptica10_complete_cv.pt"), map_location="cpu"
    ).eval()

    def project_pca(batch):
        return (batch.astype(np.float64) - mean) @ components.T

    @torch.inference_mode()
    def project_deep_tica(batch):
        return deep_tica(torch.from_numpy(batch.astype(np.float32))).numpy()

    for method, label, project in [
        ("pca", "PC", project_pca),
        ("deep_tica", "DeepTICA", project_deep_tica),
    ]:
        coordinates = np.empty((len(features), 10), dtype=np.float64)
        for start in range(0, len(features), BATCH_SIZE):
            batch = slice(start, min(start + BATCH_SIZE, len(features)))
            coordinates[batch] = project(features[batch])
        # The fit used stride-30 inputs. Check their alignment before evaluating all frames.
        saved = np.load(correlations / method / "components_10.npy", allow_pickle=False)
        np.testing.assert_allclose(
            coordinates[::FRAME_STRIDE], saved, atol=1e-5, rtol=1e-5
        )
        coefficients = np.corrcoef(coordinates, si_pumap, rowvar=False)[:10, 10:]
        if not np.isfinite(coefficients).all():
            raise ValueError(f"Undefined Pearson coefficient for {method}")
        output = (output_dir or correlations) / method
        output.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(
            coefficients,
            columns=["SI-pUMAP 1", "SI-pUMAP 2"],
            index=pd.Index([f"{label} {i}" for i in range(1, 11)], name="component"),
        )
        table.to_csv(output / "pearson_matrix.csv", float_format="%.10g")
        np.save(output / "pearson_matrix.npy", coefficients)
        print(f"{protein} {method}: Pearson r over {len(features):,} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protein", choices=DATASETS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    compute_correlations(args.protein, args.output_dir)
