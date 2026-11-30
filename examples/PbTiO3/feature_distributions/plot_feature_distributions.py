"""Plot the pooled descriptor distributions in Fig. 2c."""

from pathlib import Path
import argparse
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

for directory in (
    Path.home() / ".local/share/fonts",
    Path("/System/Library/Fonts/Supplemental"),
):
    for font in directory.rglob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(font)
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Nimbus Roman"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from load_data import load_data

GROUPS = [
    (0, "Majority: PTO-x (+x)", "#4477aa"),
    (1, "Minority: PTO-minus-x (−x)", "#ee7733"),
]


def density(ax, values, edges, color, linewidth=1.6):
    histogram, _ = np.histogram(values, bins=edges, density=True)
    ax.stairs(histogram, edges, color=color, fill=True, alpha=0.14)
    ax.stairs(histogram, edges, color=color, linewidth=linewidth)
    return float(histogram.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUT / "feature_components_xyz.png"
    )
    args = parser.parse_args()
    data = load_data(ROOT)
    raw, labels = data["features"], data["labels"]
    assert raw.ndim == 2 and raw.shape[1] == 24
    sets = {
        label: np.asarray(raw[labels == label]).reshape(-1, 8, 3)
        for label, _, _ in GROUPS
    }
    assert all(np.isfinite(values).all() for values in sets.values())
    transverse_limit = 1.01 * max(
        float(np.abs(values[:, :, 1:]).max()) for values in sets.values()
    )
    low = min(float(values[:, :, 0].min()) for values in sets.values())
    high = max(float(values[:, :, 0].max()) for values in sets.values())
    padding = 0.01 * (high - low)
    longitudinal_edges = np.linspace(low - padding, high + padding, 151)
    transverse_edges = np.linspace(-transverse_limit, transverse_limit, 151)

    fig, axes = plt.subplots(2, 1, figsize=(5, 5))
    panels = [
        (np.s_[:, :, 0], longitudinal_edges, r"$d_{x}$ ($\mathrm{\AA}$)", 1.14),
        (np.s_[:, :, 1:], transverse_edges, r"$d_{y,z}$ ($\mathrm{\AA}$)", 1.95),
    ]
    for ax, (selector, bins, xlabel, headroom) in zip(axes, panels):
        peak, legend_handles = 0, []
        for label, _, color in GROUPS:
            values = np.asarray(sets[label][selector].ravel(), dtype=np.float64)
            peak = max(peak, density(ax, values, bins, color, linewidth=2.0))
            sigma = f"σ = {values.std(ddof=0):.2f} Å"
            if label == 0:
                legend_label = "+x domain\n" + sigma
            else:
                legend_label = "-x domain\n" + sigma
            legend_handles.append(
                Line2D([], [], color=color, linewidth=2.4, label=legend_label)
            )
        center = 0.5 * (bins[0] + bins[-1])
        ax.set_xlabel(xlabel, fontsize=22, labelpad=1)
        ax.set_xlim(center - 0.8, center + 0.8)
        ax.set_ylim(0, headroom * peak)
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=20,
            width=1.6,
            length=6,
            direction="in",
        )
        ax.tick_params(axis="both", which="minor", width=1.2, length=3.5)
        for spine in ax.spines.values():
            spine.set_linewidth(1.6)
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
        if ax is axes[1]:
            ax.legend(
                handles=legend_handles,
                loc="upper center",
                ncol=2,
                frameon=False,
                fontsize=18,
                handlelength=1.0,
                handletextpad=0.4,
                columnspacing=0.8,
                borderaxespad=0.2,
            )
        else:
            ax.legend(
                handles=legend_handles,
                loc="upper right",
                frameon=False,
                fontsize=18,
                handlelength=1.2,
                borderaxespad=0.1,
            )
    axes[0].set_ylabel(
        r"$\rho(d_{{x}})$ $(\mathrm{{\AA}}^{-1})$", fontsize=22, labelpad=8
    )
    axes[1].set_ylabel(
        r"$\rho(d_{{y,z}})$ $(\mathrm{{\AA}}^{-1})$", fontsize=22, labelpad=8
    )
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
