"""Refit the published 1D models using the frozen splits and saved settings."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import sys
import time

os.environ.setdefault(
    "NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / f"pto_numba_{os.getuid()}")
)

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines import fit_autoencoder, fit_pca
from common import load_case, scores
from load_data import load_data

METHODS = ("pca", "autoencoder", "si_pumap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*METHODS, "all"), required=True)
    parser.add_argument(
        "--case", default="p5_rep0", help="Case ID, or all for all 40 cases"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "reruns")
    args = parser.parse_args()
    dataset = load_data(args.data_dir)
    cases = [c for c in dataset["cases"] if args.case in ("all", c["subset"])]
    if not cases:
        parser.error(f"Unknown case {args.case!r}; see data/cases.json")
    methods = METHODS if args.method == "all" else (args.method,)
    config = json.loads((ROOT / "code/config.json").read_text())

    for case in cases:
        data = load_case(dataset, case)
        for method in methods:
            out = args.output.resolve() / method / case["subset"]
            if (out / "run.json").is_file():
                print(f"Already complete: {out}", flush=True)
                continue
            device = torch.device("cpu" if method == "pca" else args.device)
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested but unavailable; use an allocated GPU node."
                )
            start = time.perf_counter()
            out.mkdir(parents=True, exist_ok=True)
            print(f"Starting {method}: {case['subset']} on {device}", flush=True)
            if method == "pca":
                embedding, details = fit_pca(data, out)
            elif method == "autoencoder":
                embedding, details = fit_autoencoder(data, out, config, device)
            else:
                from train_si_pumap import fit_si_pumap

                embedding, details = fit_si_pumap(
                    data, out, config, device, config["n_neighbors"], config["min_dist"]
                )
                details.update(
                    n_neighbors=config["n_neighbors"], min_dist=config["min_dist"]
                )
            if embedding.shape != (len(data.x), 1) or not np.isfinite(embedding).all():
                raise ValueError("Expected one finite CV value per dataset row")
            np.save(out / "embedding.npy", embedding)
            np.savez(out / "normalization.npz", mean=data.mean, scale=data.scale)
            run = {
                "method": method,
                "case": case,
                **details,
                **scores(data, embedding),
                "device": str(device),
                "torch_version": str(torch.__version__),
                "elapsed_seconds": time.perf_counter() - start,
                "embedding_dimension": 1,
            }
            (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
            print(f"Completed: {out}; test AUROC={run['test_auroc']:.8f}", flush=True)


if __name__ == "__main__":
    main()
