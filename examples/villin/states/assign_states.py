"""Assign the ten villin conformational states from the saved descriptors."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

STATE_DIR = Path(__file__).resolve().parent
DATA_DIR = STATE_DIR.parent / "data"
LETTERS = list("ABCDEFGHIJ")
UNFOLDED = ("H", "I", "J")
FOLDED = tuple(state for state in LETTERS if state not in UNFOLDED)
COMPACT_H3_MIN = 8
CORE_CUT_ANGSTROM = 8.5
NCAP_CUT_ANGSTROM = 4.5
ASP3_PHI_INTERVAL = (0, 130)
SER2_PSI_INTERVAL = (-120, 90)
COLORS = [
    "#E69F00",
    "#3C9D73",
    "#55A5CF",
    "#8B663E",
    "#3B5BA9",
    "#A05CAB",
    "#DA5966",
    "#206E73",
    "#B4B4B4",
    "#5C7FCE",
]


def angle_in(values, lo, hi):
    angle = (values.to_numpy(dtype=float) + 180) % 360 - 180
    return (angle >= lo) & (angle < hi)


def assign_core_groups(df, core_cut=8.5, ncap_cut=4.5):
    compact = df.core.to_numpy() < core_cut
    phi = angle_in(df.phi3, *ASP3_PHI_INTERVAL)
    psi = angle_in(df.psi2, *SER2_PSI_INTERVAL)
    short_ncap = df.Ncap.to_numpy() < ncap_cut
    first = compact & phi & psi
    second = compact & phi & ~psi
    third = compact & ~phi & psi
    masks = np.stack(
        [
            first & short_ncap,
            first & ~short_ncap,
            second & short_ncap,
            second & ~short_ncap,
            third & short_ncap,
            third & ~short_ncap,
            compact & ~phi & ~psi,
            ~compact,
        ]
    )
    assert (masks.sum(axis=0) == 1).all()
    return (masks.argmax(axis=0) + 1).astype("uint8")


def assign(
    df,
    core_cut=CORE_CUT_ANGSTROM,
    ncap_cut=4.5,
    compact_h3_min=COMPACT_H3_MIN,
    extended_psi_interval=SER2_PSI_INTERVAL,
):
    labels = assign_core_groups(df, core_cut, ncap_cut)
    extended = labels == 8
    labels[extended] = np.where(
        angle_in(df.psi2, *extended_psi_interval)[extended], 9, 10
    )
    compact_torsion_group = np.flatnonzero(labels == 7)
    if compact_torsion_group.size:
        h3 = df.H3.to_numpy()[compact_torsion_group]
        labels[compact_torsion_group[h3 < compact_h3_min]] = 8
    return labels


def load_descriptors():
    values = np.load(DATA_DIR / "descriptors_all_frames.npy", mmap_mode="r")
    columns = json.loads((DATA_DIR / "descriptor_columns.json").read_text())
    with np.load(DATA_DIR / "core_and_helix.npz", allow_pickle=False) as cache:
        frame = pd.DataFrame({"core": cache["core"], "H3": cache["H3"]})
    for name, column in (
        ("phi3", "phi_3_deg"),
        ("psi2", "psi_2_deg"),
        ("Ncap", "N4_O1_distance_A"),
    ):
        frame[name] = values[:, columns.index(column)]
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("The descriptor data contain nonfinite values")
    return frame


def main():
    labels = assign(load_descriptors())
    np.save(STATE_DIR / "state_labels.npy", labels)
    np.save(STATE_DIR / "state_labels_stride_30.npy", labels[::30])
    table = pd.read_csv(STATE_DIR / "state_populations.csv")
    np.testing.assert_array_equal(table["state"], LETTERS)
    table["frames"] = np.bincount(labels, minlength=len(LETTERS) + 1)[1:]
    table["percent"] = 100 * table["frames"] / len(labels)
    table.to_csv(STATE_DIR / "state_populations.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
