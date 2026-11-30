#!/usr/bin/env python3
"""Plot the five state descriptors across all saved trajectory frames."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
HIST_COLOR = "#386b91"
CUTOFF_COLOR = "#a4442e"
N_FRAMES = 1_044_000


def apply_style():
    for path in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#85919c",
            "axes.linewidth": 0.65,
            "axes.axisbelow": True,
            "axes.labelcolor": "#20252a",
            "text.color": "#20252a",
            "xtick.color": "#43505a",
            "ytick.color": "#43505a",
            "pdf.fonttype": 42,
        }
    )


def distance_edges(values, cutoff):
    # Align the 0.1 Å bins with the cutoff.
    scaled = (values - cutoff) * 10
    lo = int(np.floor(scaled.min()))
    hi = int(np.ceil(scaled.max()))
    return cutoff + np.arange(lo, hi + 1) / 10


def plot_panel(ax, panel, title, values, edges, cutoffs, xlabel, *, ticks=None):
    counts, _ = np.histogram(values, bins=edges)
    if len(values) != N_FRAMES or counts.sum() != N_FRAMES:
        raise ValueError(f"Histogram for {title} must cover all {N_FRAMES:,} frames")
    heights = 100 * counts / N_FRAMES
    ax.stairs(heights, edges, fill=True, linewidth=0, alpha=0.86, color=HIST_COLOR)
    ax.set(
        xlim=(edges[0], edges[-1]),
        ylim=(0, heights.max() * 1.20),
        xlabel=xlabel,
        ylabel="Frames (%)",
    )
    if ticks is None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    else:
        ax.set_xticks(ticks)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y", color="#e8edf1", linewidth=0.65)
    ax.set_title(
        f"{panel}   {title}", loc="left", pad=7, fontweight="bold", fontsize=14
    )

    for position, label in cutoffs:
        ax.axvline(
            position,
            color=CUTOFF_COLOR,
            linestyle=(0, (4, 3)),
            linewidth=1.05,
            zorder=4,
        )
        ax.annotate(
            label,
            xy=(position, 0.975),
            xycoords=ax.get_xaxis_transform(),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="top",
            color=CUTOFF_COLOR,
            fontsize=11,
            zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.9},
        )


def plot_histograms(protein_dir, output_dir):
    sys.path.insert(0, str(protein_dir / "states"))
    from assign_states import KEYS, SPECS, assign

    cache = protein_dir / "data" / "descriptor_values_all_frames.npz"
    with np.load(cache, allow_pickle=False) as source:
        values = {key: source[key] for key in KEYS}
    with np.load(
        protein_dir / "states" / "state_labels.npz", allow_pickle=False
    ) as source:
        np.testing.assert_array_equal(
            assign(values), source["category_code_zero_based"]
        )
    cuts = {spec[0]: spec[4] for spec in SPECS}

    apply_style()
    fig = plt.figure(figsize=(12, 6.4))
    grid = fig.add_gridspec(
        2, 6, left=0.065, right=0.976, bottom=0.10, top=0.93, wspace=0.72, hspace=0.47
    )
    angles = np.arange(-180, 181, 5)
    angle_ticks = np.arange(-180, 181, 60)
    torsions = (
        ("a", "phi_2_deg", "Ala2 φ", r"$\phi_2$ (°)"),
        ("b", "psi_11_deg", "Gly11 ψ", r"$\psi_{11}$ (°)"),
        ("c", "psi_12_deg", "Pro12 ψ", r"$\psi_{12}$ (°)"),
    )
    for column, (panel, key, title, xlabel) in enumerate(torsions):
        ax = fig.add_subplot(grid[0, 2 * column : 2 * column + 2])
        wrapped = (values[key] + 180) % 360 - 180
        cutoffs = [(cut, f"{cut:g}°".replace("-", "−")) for cut in cuts[key]]
        plot_panel(
            ax, panel, title, wrapped, angles, cutoffs, xlabel, ticks=angle_ticks
        )

    distance_key = "Asp9_Arg16_salt_A"
    distance = values[distance_key]
    (distance_cut,) = cuts[distance_key]
    plot_panel(
        fig.add_subplot(grid[1, 1:3]),
        "d",
        "Asp9–Arg16 salt-bridge distance",
        distance,
        distance_edges(distance, distance_cut),
        [(distance_cut, f"{distance_cut:.2f} Å")],
        r"$d_{\mathrm{sb}}$ (Å)",
    )

    helix_key = "H1_DSSP_alpha"
    helix_count = np.rint(7 * values[helix_key]).astype(int)
    partial_cut, intact_cut = cuts[helix_key]
    plot_panel(
        fig.add_subplot(grid[1, 3:5]),
        "e",
        "N-terminal α-helical residue count",
        helix_count,
        np.arange(-0.5, 8),
        [
            (partial_cut, rf"$n_\mathrm{{H}} \geq {partial_cut + 0.5:g}$"),
            (intact_cut, rf"$n_\mathrm{{H}} = {intact_cut + 0.5:g}$"),
        ],
        r"$n_\mathrm{H}$ (residues)",
        ticks=np.arange(8),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(output_dir / f"descriptor_histograms.{extension}", dpi=300)
    plt.close(fig)
    print(f"Wrote five histograms using all {N_FRAMES:,} frames to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protein-dir",
        type=Path,
        default=HERE.parent,
        help="Path to the Trp-cage example (default: parent of this script's folder)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE,
        help="Directory for the PDF and PNG (default: this script's folder)",
    )
    args = parser.parse_args()
    plot_histograms(args.protein_dir.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
