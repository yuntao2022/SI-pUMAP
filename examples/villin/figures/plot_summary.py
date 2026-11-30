#!/usr/bin/env python3
"""Plot the villin manuscript summary using saved all-frame coordinates."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.colors import TwoSlopeNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
VILLIN = HERE.parent
STATE_DIR = VILLIN / "states"
DATA = VILLIN / "data"
REP_DIR = VILLIN / "structures"
CORE_CACHE = DATA / "core_and_helix.npz"
sys.path.insert(0, str(STATE_DIR))
from assign_states import (
    COLORS,
    CORE_CUT_ANGSTROM,
    SER2_PSI_INTERVAL,
    FOLDED,
    LETTERS,
    UNFOLDED,
    load_descriptors,
)

# The pooled Cα RMSD distribution has a valley near 4 Å.
CONTRAST_MIDPOINT_ANGSTROM = 4.0


def load_rmsd():
    rmsd_nm = np.load(DATA / "rmsd/hp35_rmsd_ALL153.npy", mmap_mode="r")
    if not np.isfinite(rmsd_nm).all() or np.any(rmsd_nm < 0):
        raise ValueError("RMSD values must be finite and nonnegative")
    return 10 * rmsd_nm.astype(np.float64)


BASE_MM = (290, 158)
LEFT_MARGIN_MM = 3
PANEL_GAP_MM = 11
ROW_GAP_MM = 11
FIGURE_MM = (BASE_MM[0] + LEFT_MARGIN_MM + PANEL_GAP_MM, BASE_MM[1] + ROW_GAP_MM)
TOP_RIGHT_SHIFT = (PANEL_GAP_MM, ROW_GAP_MM)
AXES_BOXES = [
    [0.063, 0.575, 0.267, 0.333],
    [0.453, 0.575, 0.281, 0.333],
    [0.063, 0.100, 0.247, 0.366],
    [0.389, 0.100, 0.247, 0.366],
    [0.715, 0.100, 0.247, 0.366],
    [0.342, 0.575, 0.011, 0.333],
]
AXES_SHIFTS = (
    (0, ROW_GAP_MM),
    TOP_RIGHT_SHIFT,
    (0, 0),
    (PANEL_GAP_MM / 2, 0),
    (PANEL_GAP_MM, 0),
    (0, ROW_GAP_MM),
)
METHODS = ("si_pumap", "pca", "autoencoder", "deep_tica")
COMPACT_CORE = tuple(LETTERS[:8])
EXTENDED_CORE = tuple(LETTERS[8:])
SNAPSHOTS = (
    (
        "Compact Core",
        "compact_states.png",
        COMPACT_CORE,
        [0.793, 0.724, 0.188, 0.174],
        0.961,
        0.919,
    ),
    (
        "Extended Core",
        "extended_states.png",
        EXTENDED_CORE,
        [0.793, 0.505, 0.188, 0.150],
        0.705,
        0.669,
    ),
)
INK = "#20252a"
TICK = "#4c5864"
AXIS_LABEL_SIZE = 17
TICK_LABEL_SIZE = 15
PANEL_TITLE_SIZE = 20
AXIS_LINE_WIDTH = 1.1
SUMMARY_STYLE = {
    "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
    "axes.linewidth": AXIS_LINE_WIDTH,
    "axes.edgecolor": "black",
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": AXIS_LINE_WIDTH,
    "ytick.major.width": AXIS_LINE_WIDTH,
}


def shift_position(x, y, dx, dy):
    return (
        (x * BASE_MM[0] + LEFT_MARGIN_MM + dx) / FIGURE_MM[0],
        (y * BASE_MM[1] + dy) / FIGURE_MM[1],
    )


def shift_box(box, dx, dy):
    x, y, width, height = box
    return [
        *shift_position(x, y, dx, dy),
        width * BASE_MM[0] / FIGURE_MM[0],
        height * BASE_MM[1] / FIGURE_MM[1],
    ]


def apply_style():
    font_dir = Path("/System/Library/Fonts/Supplemental")
    for path in font_dir.glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(str(path))
    font = font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#82909d",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": TICK,
            "ytick.color": TICK,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
        }
    )
    return font


def add_snapshot(fig, source, box):
    with Image.open(source) as image:
        rgba = image.convert("RGBA")
    crop = rgba.getchannel("A").getbbox()
    if crop is None:
        raise ValueError(f"Empty conformation snapshot: {source}")
    ax = fig.add_axes(box)
    ax.imshow(rgba.crop(crop))
    ax.set_axis_off()
    return crop


def add_arrows(fig, ax, xy, codes, colors):
    reps = pd.read_csv(REP_DIR / "representatives_manifest.csv").set_index("category")
    assert reps.index.is_unique and set(reps.index) == set(colors)
    frame_manifest = pd.read_csv(DATA / "frame_manifest.csv").set_index("file")
    fig.canvas.draw()
    origins = {}
    for category, rep in reps.iterrows():
        frame = int(rep.global_frame)
        local = int(rep.local_frame)
        run = frame_manifest.loc[rep.source_dcd]
        assert 0 <= local < run.n_frames and run.global_start + local == frame
        assert 0 <= frame < len(codes) and codes[frame] == LETTERS.index(category) + 1
        assert rep.verified_pdb_category == category
        remarks = (REP_DIR / rep.pdb_file).read_text().splitlines()[:5]
        assert f"REMARK 900 VILLIN REVERSE7 STATE {category}" in remarks
        assert (
            f"REMARK 900 GLOBAL FRAME {frame}; DCD FRAME {local} (ZERO-BASED)"
            in remarks
        )
        assert f"REMARK 900 SOURCE {rep.source_dcd}" in remarks
        point = xy[frame]
        np.testing.assert_allclose(
            point, [rep.si_pumap_1, rep.si_pumap_2], atol=1e-10, rtol=0
        )
        start = fig.transFigure.inverted().transform(ax.transData.transform(point))
        origins[category] = {
            "global_frame": frame,
            "local_frame": local,
            "dcd": rep.source_dcd,
            "pdb": rep.pdb_file,
            "si_pumap": point.tolist(),
            "start": start.tolist(),
        }

    # Match the reference's tip positions and order each group by arrow-origin height.
    ends = {}
    for states, bottom, top in (
        (COMPACT_CORE, 0.745, 0.878),
        (EXTENDED_CORE, 0.529, 0.639),
    ):
        ranked = sorted(states, key=lambda state: origins[state]["start"][1])
        for state, y in zip(ranked, np.linspace(bottom, top, len(ranked))):
            ends[state] = shift_position(0.806, float(y), *TOP_RIGHT_SHIFT)
    for category, origin in origins.items():
        start = origin["start"]
        end = ends[category]
        color = colors[category]
        arrow = FancyArrowPatch(
            start,
            end,
            transform=fig.transFigure,
            connectionstyle="arc3,rad=0",
            arrowstyle="-|>",
            shrinkA=0,
            shrinkB=0,
            mutation_scale=7,
            linewidth=0.85,
            color=color,
            zorder=12,
            path_effects=[patheffects.withStroke(linewidth=1.9, foreground="white")],
        )
        arrow.set_gid(f"State_{category}_arrow")
        fig.add_artist(arrow)
        np.testing.assert_allclose(
            arrow.get_path().vertices[0], start, atol=1e-12, rtol=0
        )
        fig.add_artist(
            Line2D(
                [start[0]],
                [start[1]],
                transform=fig.transFigure,
                linestyle="",
                marker="o",
                markersize=4.5,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.9,
                zorder=13,
                gid=f"State_{category}_frame",
            )
        )
        origin["end"] = end
    return origins


def save_figure(fig, name, formats, png_dpi=200):
    for extension in formats:
        fig.savefig(
            HERE / f"{name}.{extension}", dpi=png_dpi if extension == "png" else 600
        )
        print(f"Saved {name}.{extension}", flush=True)
    plt.close(fig)


def plot_summary(rmsd, codes, maps, colors):
    fig = plt.figure(figsize=tuple(size / 25.4 for size in FIGURE_MM))
    low, high = float(rmsd.min()), float(rmsd.max())
    midpoint = CONTRAST_MIDPOINT_ANGSTROM
    norm = TwoSlopeNorm(vmin=low, vcenter=midpoint, vmax=high)
    np.testing.assert_array_equal(norm([low, midpoint, high]), [0.0, 0.5, 1.0])
    boxes = [shift_box(box, *shift) for box, shift in zip(AXES_BOXES, AXES_SHIFTS)]
    axes = [fig.add_axes(box) for box in boxes[:5]]
    order = np.random.default_rng(20261104).permutation(len(codes))
    rgba = np.array([to_rgba(color) for color in colors.values()])[codes[order] - 1]
    for i, (ax, xy) in enumerate(zip(axes, [maps[0], *maps])):
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        pad = 0.055 * (hi - lo)
        ax.set(
            xlim=(lo[0] - pad[0], hi[0] + pad[0]),
            ylim=(lo[1] - pad[1], hi[1] + pad[1]),
            xlabel="CV1",
            ylabel="CV2",
        )
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        scatter = ax.scatter(
            xy[order, 0],
            xy[order, 1],
            c=rmsd[order] if i == 0 else rgba,
            **({"cmap": "viridis", "norm": norm} if i == 0 else {}),
            s=0.12,
            linewidths=0,
            rasterized=True,
            alpha=0.88,
        )
        assert len(scatter.get_offsets()) == len(codes)
        if i == 0:
            rmsd_scatter = scatter
    cb = fig.colorbar(
        rmsd_scatter, cax=fig.add_axes(boxes[5]), ticks=[low, 2, midpoint, 8, 12, high]
    )
    cb.set_ticklabels([f"{low:.2f}", "2", f"{midpoint:g}", "8", "12", f"{high:.2f}"])
    cb.set_label("Cα RMSD (Å)", labelpad=-3)
    titles = ("SI-pUMAP", "SI-pUMAP", "PCA", "Autoencoder", "Deep-TICA")
    for letter, title, (x, y, _, height) in zip("abcde", titles, boxes):
        baseline = y + height + 3.8 / FIGURE_MM[1]
        fig.text(x, baseline, letter, fontsize=17.5, fontweight="bold", va="baseline")
        fig.text(
            x + 4.4 / FIGURE_MM[0],
            baseline,
            title,
            fontsize=PANEL_TITLE_SIZE,
            va="baseline",
        )

    crops = {}
    for title, filename, states, box, title_y, letter_y in SNAPSHOTS:
        crops[filename] = add_snapshot(
            fig, REP_DIR / filename, shift_box(box, *TOP_RIGHT_SHIFT)
        )
        fig.text(
            *shift_position(0.887, title_y, *TOP_RIGHT_SHIFT),
            title,
            fontsize=13.5,
            ha="center",
            va="center",
        )
        for state, x in zip(states, np.linspace(0.821, 0.953, len(states))):
            fig.text(
                *shift_position(x, letter_y, *TOP_RIGHT_SHIFT),
                state,
                color=colors[state],
                fontsize=17,
                fontweight="bold",
                ha="center",
                va="center",
            )
    origins = add_arrows(fig, axes[1], maps[0], codes, colors)
    save_figure(fig, "summary", ("pdf", "png", "svg"), png_dpi=220)
    return {"axes_bounds": boxes, "snapshot_crops": crops, "arrow_origins": origins}


def plot_correlations(coefficients):
    labels = coefficients.columns.tolist()
    fig = plt.figure(figsize=(6.25, 4.25))
    ax = fig.add_axes([0.28, 0.18, 0.55, 0.76])
    matrix = coefficients.to_numpy()
    im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r", interpolation="nearest")
    ticks = np.arange(len(labels))
    ax.set_yticks(ticks, labels)
    xlabels = [
        label.replace("···", "\n···").replace("Core distance", "Core\ndistance")
        for label in labels
    ]
    ax.set_xticks(ticks, xlabels)
    ax.tick_params(axis="both", length=0, pad=6, labelsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(matrix):
        for j, rho in enumerate(row):
            ax.text(
                j,
                i,
                f"{rho:.3f}",
                ha="center",
                va="center",
                fontsize=11,
                color="white" if abs(rho) > 0.63 else INK,
            )
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.83, 0.18, 0.022, 0.76]), ticks=np.linspace(-1, 1, 5)
    )
    cb.set_label("Pearson correlation", fontsize=11)
    cb.outline.set_linewidth(0.45)
    save_figure(fig, "descriptor_correlations", ("pdf", "png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip the companion correlation plot.",
    )
    args = parser.parse_args()
    font = apply_style()
    codes = np.load(STATE_DIR / "state_labels.npy")
    categories = LETTERS
    populations = pd.read_csv(STATE_DIR / "state_populations.csv").set_index("state")
    colors = dict(zip(categories, COLORS))
    assert len(codes) == 1526041
    np.testing.assert_array_equal(np.unique(codes), np.arange(1, len(categories) + 1))
    np.testing.assert_array_equal(
        np.bincount(codes)[1:], populations.loc[list(categories), "frames"]
    )
    np.testing.assert_array_equal(
        codes[::30], np.load(STATE_DIR / "state_labels_stride_30.npy")
    )
    maps = [
        np.load(DATA / "embeddings" / f"{method}_all_frames_2d.npy", mmap_mode="r")
        for method in METHODS
    ]
    assert all(xy.shape == (len(codes), 2) and np.isfinite(xy).all() for xy in maps)

    rmsd = load_rmsd()
    assert rmsd.shape == codes.shape

    values = load_descriptors()
    descriptors = pd.DataFrame(
        {
            "Asp3 φ": (values.phi3.astype(float) + 180) % 360 - 180,
            "Ser2 ψ": (values.psi2.astype(float) + 180) % 360 - 180,
            "Glu4 N···Leu1 O": values.Ncap,
            "Core distance": values.core,
            "H3 count": values.H3,
        }
    )
    assert len(descriptors) == len(codes) and np.isfinite(descriptors).all().all()
    coefficients = descriptors.corr()
    assert coefficients.shape == (5, 5) and coefficients.columns.equals(
        coefficients.index
    )
    matrix = coefficients.to_numpy()
    assert np.isfinite(matrix).all() and np.all(np.abs(matrix) <= 1)
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(np.diag(matrix), 1)
    if not args.summary_only:
        coefficients.to_csv(
            HERE / "descriptor_correlations.csv",
            float_format="%.8f",
            index_label="descriptor",
        )
        plot_correlations(coefficients)
    with plt.rc_context(SUMMARY_STYLE):
        layout = plot_summary(rmsd, codes, maps, colors)
    provenance = {
        "n_frames_per_panel": len(codes),
        "font_file": font,
        "figure_size_mm": FIGURE_MM,
        "panel_gap_mm": PANEL_GAP_MM,
        "row_gap_mm": ROW_GAP_MM,
        "left_margin_mm": LEFT_MARGIN_MM,
        "axis_labels": ["CV1", "CV2"],
        "axis_label_size_pt": AXIS_LABEL_SIZE,
        "tick_label_size_pt": TICK_LABEL_SIZE,
        "panel_title_size_pt": PANEL_TITLE_SIZE,
        "axis_line_width_pt": AXIS_LINE_WIDTH,
        "visible_panel_spines": ["bottom", "left"],
        "category_counts": {
            category: int(populations.loc[category, "frames"])
            for category in categories
        },
        "state_names": {category: f"State {category}" for category in categories},
        "category_colors": colors,
        "folded_states": FOLDED,
        "unfolded_states": UNFOLDED,
        "compact_core": COMPACT_CORE,
        "expanded_core": EXTENDED_CORE,
        "extended_core_assignment": {
            "minimum_core_distance_A": CORE_CUT_ANGSTROM,
            "descriptor": "Ser2 ψ",
            "wrapped_angle_domain_deg": "[-180, 180)",
            "I_interval_deg": SER2_PSI_INTERVAL,
            "I_boundary_inclusion": "left-closed, right-open",
            "J": "complement of I within the extended core",
        },
        "conformation_overlay_states": {
            title: states for title, _, states, *_ in SNAPSHOTS
        },
        "rmsd": {
            "reference": "2F4K.pdb",
            "atom_selection": "Cα",
            "unit": "Å",
            "range": [float(rmsd.min()), float(rmsd.max())],
            "color_midpoint": CONTRAST_MIDPOINT_ANGSTROM,
            "colormap": "viridis",
        },
        "assignment_descriptors": coefficients.columns.tolist(),
        "descriptors": coefficients.columns.tolist(),
        "descriptor_correlation": "Pearson correlation of the five state-assignment descriptors, using wrapped angles in degrees",
        **layout,
    }
    (HERE / "plot_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
