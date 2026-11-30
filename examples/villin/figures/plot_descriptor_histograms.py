#!/usr/bin/env python3
"""Plot the five state descriptors across all saved trajectory frames."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PHI_INTERVAL = (0, 130)
HIST_COLOR = "#386b91"
CUTOFF_COLOR = "#a4442e"


def apply_style():
    font_dir = Path("/System/Library/Fonts/Supplemental")
    for path in font_dir.glob("Times New Roman*.ttf"):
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


def wrap_angle(series):
    return (series.to_numpy(dtype=float) + 180) % 360 - 180


def distance_edges(values, cutoff):
    # Make the cutoff a bin edge, with 0.1 Å bins on both sides.
    scaled = 10 * (values - cutoff)
    lo = min(0, int(np.floor(scaled.min())))
    hi = max(1, int(np.ceil(scaled.max())))
    return cutoff + np.arange(lo, hi + 1) / 10


def histogram_percent(values, edges):
    counts, _ = np.histogram(values, bins=edges)
    if counts.sum() != len(values) or not len(values):
        raise ValueError("Histogram bins must cover a nonempty set of frames.")
    return 100 * counts / len(values)


def plot_panel(ax, panel, title, values, edges, cutoffs, xlabel, *, ticks=None):
    heights = histogram_percent(values, edges)
    ax.stairs(heights, edges, fill=True, linewidth=0, alpha=0.86, color=HIST_COLOR)

    ax.set(
        xlim=(edges[0], edges[-1]),
        ylim=(0, heights.max() * 1.20),
        xlabel=xlabel,
        ylabel="Frames (%)",
    )
    if ticks is not None:
        ax.set_xticks(ticks)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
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


def angle_cutoffs(interval):
    return [(angle, f"{angle:g}°".replace("-", "−")) for angle in interval]


def plot_histograms(state_dir, output_dir):
    sys.path.insert(0, str(state_dir / "states"))
    from assign_states import (
        COMPACT_H3_MIN,
        CORE_CUT_ANGSTROM,
        SER2_PSI_INTERVAL,
        assign,
        load_descriptors,
    )

    data = load_descriptors()
    codes = np.load(state_dir / "states" / "state_labels.npy")
    np.testing.assert_array_equal(
        assign(data),
        codes,
        err_msg="Stored state labels differ from the assignment rules.",
    )
    counts = pd.read_csv(state_dir / "states" / "state_populations.csv")[
        "frames"
    ].to_numpy()
    np.testing.assert_array_equal(
        np.bincount(codes, minlength=len(counts) + 1)[1:], counts
    )

    core = data.core.to_numpy()
    phi = wrap_angle(data.phi3)
    psi = wrap_angle(data.psi2)
    ncap = data.Ncap.to_numpy()
    h3 = data.H3.to_numpy()
    ncap_cut = 4.50

    apply_style()
    fig = plt.figure(figsize=(12, 6.4))
    grid = fig.add_gridspec(
        2, 6, left=0.065, right=0.976, bottom=0.10, top=0.93, wspace=0.72, hspace=0.47
    )
    ax_core = fig.add_subplot(grid[0, :2])
    ax_phi = fig.add_subplot(grid[0, 2:4])
    ax_psi = fig.add_subplot(grid[0, 4:])
    ax_ncap = fig.add_subplot(grid[1, 1:3])
    ax_h3 = fig.add_subplot(grid[1, 3:5])
    angles = np.arange(-180, 181, 5)
    angle_ticks = np.arange(-180, 181, 60)

    plot_panel(
        ax_core,
        "a",
        "Hydrophobic core distance",
        core,
        distance_edges(core, CORE_CUT_ANGSTROM),
        [(CORE_CUT_ANGSTROM, f"{CORE_CUT_ANGSTROM:.2f} Å")],
        r"$d_{\mathrm{core}}$ (Å)",
    )
    plot_panel(
        ax_phi,
        "b",
        "Asp3 φ",
        phi,
        angles,
        angle_cutoffs(PHI_INTERVAL),
        r"$\phi_3$ (°)",
        ticks=angle_ticks,
    )
    plot_panel(
        ax_psi,
        "c",
        "Ser2 ψ",
        psi,
        angles,
        angle_cutoffs(SER2_PSI_INTERVAL),
        r"$\psi_2$ (°)",
        ticks=angle_ticks,
    )
    plot_panel(
        ax_ncap,
        "d",
        "Glu4 N–Leu1 O distance",
        ncap,
        distance_edges(ncap, ncap_cut),
        [(ncap_cut, f"{ncap_cut:.2f} Å")],
        r"$d_{4,1}$ (Å)",
    )
    plot_panel(
        ax_h3,
        "e",
        "H3 α-helical residue count",
        h3,
        np.arange(-0.5, 11.5),
        [(COMPACT_H3_MIN - 0.5, rf"$n_3 \geq {COMPACT_H3_MIN}$")],
        r"$n_3$ (residues)",
        ticks=np.arange(11),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(output_dir / f"descriptor_histograms.{extension}", dpi=300)
    plt.close(fig)
    print(f"Wrote five histograms using all {len(data):,} frames to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=HERE.parent,
        help="Path to the villin example (default: parent of this script's folder)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE,
        help="Directory for the PDF and PNG (default: this script's folder)",
    )
    args = parser.parse_args()
    plot_histograms(args.state_dir.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
