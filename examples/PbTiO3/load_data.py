"""Load the raw 24-dimensional PbTiO3 descriptors and frozen benchmark splits.

Only NumPy is required. Numeric benchmark arguments are percentages:
extract_minority(data, 0.5, repeat=0) selects the 0.5% case, p0.5_rep0.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load_data(data_dir=None):
    """Return raw features, labels, split indices, cases and sample metadata."""
    root = Path(data_dir) if data_dir else Path(__file__).resolve().parent / "data"
    if (root / "data").is_dir():
        root /= "data"
    with np.load(root / "subsets.npz", allow_pickle=False) as archive:
        subsets = {key: archive[key] for key in archive.files}
    with np.load(root / "sample_metadata.npz", allow_pickle=False) as archive:
        metadata = {key: archive[key] for key in archive.files}
    return {
        "data_dir": root,
        "features": np.load(root / "features.npy", mmap_mode="r", allow_pickle=False),
        "labels": np.load(root / "labels.npy", allow_pickle=False),
        "signed_polar_order_A": np.load(
            root / "signed_polar_order_A.npy", allow_pickle=False
        ),
        "subsets": subsets,
        "metadata": metadata,
        "cases": json.loads((root / "cases.json").read_text()),
    }


def _extract(data, benchmark, repeat, label):
    name = (
        benchmark
        if isinstance(benchmark, str)
        else f"p{float(benchmark):g}_rep{repeat}"
    )
    if name not in {case["subset"] for case in data["cases"]}:
        raise ValueError(f"Unknown benchmark {name!r}; run print_info(data).")
    indices = data["subsets"][name]
    indices = indices[data["labels"][indices] == label]
    return data["features"][indices], indices


def extract_majority(data, benchmark=50, repeat=0):
    """Return raw label-0 training features and full-dataset row indices.

    The 57,591 majority training rows are shared by all benchmark cases.
    Validation and test rows are excluded.
    """
    return _extract(data, benchmark, repeat, 0)


def extract_minority(data, benchmark, repeat=0):
    """Return raw label-1 training features and full-dataset row indices.

    benchmark is a case ID (e.g. 'p0.5_rep0') or a percentage (e.g. 0.5).
    repeat is the repeat index 0..4, used only for numeric benchmark values.
    """
    return _extract(data, benchmark, repeat, 1)


def print_info(data):
    """Summarize feature meanings, held-out sizes and all training fractions."""
    x, labels = data["features"], data["labels"]
    print(f"Features: {x.shape}, {x.dtype}; raw Cartesian coordinates in angstrom")
    print("Each row concatenates eight Ti->O1 vectors from a 2x2x2 block.")
    print("Column order: (dx,dy,dz) for cell 0, then cell 1, ..., cell 7.")
    print("Labels: 0 = +x majority domain; 1 = -x minority domain")
    print("Full dataset domain counts:", np.bincount(labels, minlength=2).tolist())
    for split in ("validation", "test"):
        print(
            f"{split}: {len(data['subsets'][split]):,} rows; counts "
            f"{np.bincount(labels[data['subsets'][split]], minlength=2).tolist()}"
        )
    print("Training %   Majority   Minority   Repeat-0 ID")
    for case in data["cases"]:
        if case["rep"] == 0:
            print(
                f"{100*case['requested_p']:10g} {case['n_majority']:10,d} "
                f"{case['n_minority']:10,d}   {case['subset']}"
            )
    print("Five repeats (0..4) per fraction; split indices are frozen at frame level.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="p0.5_rep0")
    args = parser.parse_args()
    dataset = load_data()
    print_info(dataset)
    for label, extract in [
        ("Majority", extract_majority),
        ("Minority", extract_minority),
    ]:
        x, indices = extract(dataset, args.benchmark)
        print(
            f"{args.benchmark}: {label} features {x.shape}, row indices {indices.shape}"
        )
