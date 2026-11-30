"""Assign the eight Trp-cage states from five measured observables."""

from pathlib import Path
import numpy as np
import pandas as pd

STATE_DIR = Path(__file__).resolve().parent
DATA_DIR = STATE_DIR.parent / "data"
STATE_LETTERS = "ABCDEFGH"
STATE_D_MIN_Q = 0.90
STATE_D_MIN_HELIX = 6
KEYS = ["phi_2_deg", "psi_11_deg", "psi_12_deg", "H1_DSSP_alpha", "Asp9_Arg16_salt_A"]

ANGLE_INTERVALS = {
    "phi_2_deg": (-125.0, 5.0),
    "psi_11_deg": (-90.0, 30.0),
    "psi_12_deg": (-75.0, 45.0),
}

SALT_CUTOFF = 4.0


def interval_text(interval, degree="°", separator=", "):
    lo, hi = interval
    return f"[{lo:g}{degree}{separator}{hi:g}{degree})"


COLORS = [
    "#3B5BA9",
    "#E69F00",
    "#3C9D73",
    "#A05CAB",
    "#DA5966",
    "#55A5CF",
    "#8B663E",
    "#A6AFBA",
]

RULES = [
    "P, G; h = 7",
    "P, G; 3 <= h <= 6; A",
    "P, G; 3 <= h <= 6; outside A",
    "P; outside G; h >= 3",
    "Outside P; h >= 3",
    "P; h < 3",
    "Outside P; h < 3; d <= 4 Å",
    "Outside P; h < 3; d > 4 Å",
]

SPECS = [
    (
        "phi_2_deg",
        "ala2_phi",
        r"Ala2 $\varphi$",
        r"Ala2 $\varphi$ (degrees)",
        ANGLE_INTERVALS["phi_2_deg"],
        "A: " + interval_text(ANGLE_INTERVALS["phi_2_deg"]),
    ),
    (
        "psi_11_deg",
        "gly11_psi",
        r"Gly11 $\psi$",
        r"Gly11 $\psi$ (degrees)",
        ANGLE_INTERVALS["psi_11_deg"],
        "G: " + interval_text(ANGLE_INTERVALS["psi_11_deg"]),
    ),
    (
        "psi_12_deg",
        "pro12_psi",
        r"Pro12 $\psi$",
        r"Pro12 $\psi$ (degrees)",
        ANGLE_INTERVALS["psi_12_deg"],
        "P: " + interval_text(ANGLE_INTERVALS["psi_12_deg"]),
    ),
    (
        "H1_DSSP_alpha",
        "helix_count",
        "N-terminal H occupancy",
        "DSSP H count, residues 2-8",
        [2.5, 6.5],
        "h < 3 | 3 <= h <= 6 | h = 7",
    ),
    (
        "Asp9_Arg16_salt_A",
        "salt_contact",
        "Asp9-Arg16 salt contact",
        "Minimum charged atom-pair distance (Å)",
        [SALT_CUTOFF],
        "Contact: d <= 4 Å",
    ),
]


def assign(values, intervals=ANGLE_INTERVALS):
    """Zero-based R codes. Intervals are half-open on wrapped [-180,180) angles."""
    ala_phi, gly_psi, pro_psi = [
        ((np.asarray(values[k], float) + 180) % 360) - 180 for k in KEYS[:3]
    ]
    helix_fraction, salt_distance = [np.asarray(values[k], float) for k in KEYS[3:]]
    if not all(
        x.shape == ala_phi.shape and np.isfinite(x).all()
        for x in [ala_phi, gly_psi, pro_psi, helix_fraction, salt_distance]
    ):
        raise ValueError("Descriptors must be finite and have matching shapes")
    helix_count = np.rint(7 * helix_fraction).astype(int)
    if np.any((helix_count < 0) | (helix_count > 7)) or not np.allclose(
        helix_fraction, helix_count / 7, atol=1e-6
    ):
        raise ValueError("DSSP H fraction must encode an integer count from 0 to 7")
    if np.any(salt_distance < 0):
        raise ValueError("Distances must be nonnegative")
    in_ala, in_gly, in_pro = [
        (angle >= intervals[key][0]) & (angle < intervals[key][1])
        for key, angle in zip(KEYS, (ala_phi, gly_psi, pro_psi))
    ]
    partial_helix = (helix_count >= 3) & (helix_count <= 6)
    masks = np.array(
        [
            in_pro & in_gly & (helix_count == 7),
            in_pro & in_gly & partial_helix & in_ala,
            in_pro & in_gly & partial_helix & ~in_ala,
            in_pro & ~in_gly & (helix_count >= 3),
            ~in_pro & (helix_count >= 3),
            in_pro & (helix_count < 3),
            ~in_pro & (helix_count < 3) & (salt_distance <= SALT_CUTOFF),
            ~in_pro & (helix_count < 3) & (salt_distance > SALT_CUTOFF),
        ]
    )
    if not np.all(masks.sum(axis=0) == 1):
        raise AssertionError("Each frame must be assigned exactly once")
    return masks.argmax(axis=0).astype(np.int16)


def main():
    with np.load(
        DATA_DIR / "descriptor_values_all_frames.npz", allow_pickle=False
    ) as cache:
        labels = assign({key: cache[key] for key in KEYS})
    np.savez_compressed(STATE_DIR / "state_labels.npz", category_code_zero_based=labels)
    counts = np.bincount(labels, minlength=len(STATE_LETTERS))
    table = pd.DataFrame(
        {
            "state": list(STATE_LETTERS),
            "count": counts,
            "percent": 100 * counts / len(labels),
            "color": COLORS,
            "rule": RULES,
        }
    )
    table.to_csv(STATE_DIR / "state_populations.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
