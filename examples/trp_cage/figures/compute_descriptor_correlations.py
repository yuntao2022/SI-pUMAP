"""Calculate the Pearson descriptor correlations in the Trp-cage SI table."""

from pathlib import Path

import sys
import pandas as pd
import numpy as np


HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data" / "descriptor_values_all_frames.npz"
sys.path.insert(0, str(HERE.parent / "states"))
from assign_states import KEYS

LABELS = (
    "Ala2 φ",
    "Gly11 ψ",
    "Pro12 ψ",
    "DSSP H count",
    "Asp9···Arg16\nsalt-bridge distance",
)


def load_descriptors():
    """Return one column per descriptor, in the order used to assign Trp-cage states."""
    with np.load(CACHE, allow_pickle=False) as cache:
        values = np.column_stack([cache[key] for key in KEYS])
    if not np.isfinite(values).all():
        raise ValueError("The full-frame descriptor cache contains non-finite values")

    values[:, :3] = (values[:, :3] + 180) % 360 - 180
    values[:, 3] = np.rint(7 * values[:, 3])
    return values


def main():
    values = load_descriptors()
    if np.any(np.ptp(values, axis=0) == 0):
        raise ValueError("Pearson correlation is undefined for a constant descriptor")
    correlations = np.corrcoef(values, rowvar=False)
    pd.DataFrame(correlations, columns=LABELS, index=LABELS).to_csv(
        HERE / "descriptor_correlations.csv"
    )
    print(np.array2string(correlations, precision=8))


if __name__ == "__main__":
    main()
