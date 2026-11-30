"""Render the two domain snapshots as a 2D descriptor illustration (PNG only).

Inputs beside this script: the majority/minority XYZ files and
descriptor_geometry.json. Requires NumPy, Matplotlib and ASE.
"""

from pathlib import Path
import json
import numpy as np

OUT = Path(__file__).resolve().parent
from ase.io import read
from ase.geometry import find_mic
from ase.visualize.plot import Matplotlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

TI, O1, OTHER_O, PB, VECTOR = "#2876a8", "#df623c", "#e3bfc0", "#b9c4ce", "#b2760a"
CAGE = "#a13d55"
O_CAGE_SCALE = 2.0  # Display only: magnify the coherent O-cage offset relative to Ti.


def main():
    records = json.loads((OUT / "descriptor_geometry.json").read_text())[
        "configurations"
    ]
    items = []
    for record in records:
        source = read(OUT / record["snapshot"], format="extxyz")
        source_lookup = {
            int(atom_id): i for i, atom_id in enumerate(source.arrays["atom_id"])
        }
        indices = [source_lookup[i] for i in record["block_atom_ids"]]
        block = source[indices]
        origin = source.positions[source_lookup[record["anchor_Ti_atom_id"]]]
        block.positions = find_mic(block.positions - origin, source.cell, source.pbc)[0]
        block.positions -= block.positions[block.numbers == 82].mean(axis=0)
        block.cell = source.cell.array * (2 / 9)
        block.pbc = False
        ids = block.arrays["atom_id"]
        lookup = {int(value): index for index, value in enumerate(ids)}
        ti = np.array([lookup[i] for i in record["Ti_atom_ids"]])
        oxygen = np.array([lookup[i] for i in record["O1_atom_ids"]])
        vector = block.positions[oxygen] - block.positions[ti]
        np.testing.assert_allclose(vector, record["vectors_A"], atol=1e-7, rtol=0)
        cages = np.array(
            [[lookup[i] for i in cage] for cage in record["O_cage_atom_ids"]]
        )
        inplane = cages[:, :4]  # Fixed -x, +x, -y, +y reference-neighbor slots.
        lead = np.array(
            [[lookup[i] for i in sites] for sites in record["lower_Pb_atom_ids"]]
        )
        cage_offset_x = float(
            (block.positions[cages].mean(axis=1) - block.positions[ti])[:, 0].mean()
        )
        # Shift every shared oxygen once, preserving O-O geometry and thermal fluctuations.
        added_shift_x = (O_CAGE_SCALE - 1) * cage_offset_x
        block.positions[block.numbers == 8, 0] += added_shift_x
        displayed_offset_x = float(
            (block.positions[cages].mean(axis=1) - block.positions[ti])[:, 0].mean()
        )
        np.testing.assert_allclose(
            displayed_offset_x, O_CAGE_SCALE * cage_offset_x, atol=1e-12
        )
        assert np.all((block.positions[oxygen] - block.positions[ti])[:, 0] > 0)
        print(
            record["dataset"],
            "raw O-cage minus Ti x offset:",
            cage_offset_x,
            "displayed:",
            displayed_offset_x,
            "magnification:",
            O_CAGE_SCALE,
            flush=True,
        )
        items.append((record, block, ti, oxygen, inplane, lead, cage_offset_x))

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 13.5))
    fig.subplots_adjust(
        left=0.075, right=0.98, top=0.815, bottom=0.20, hspace=0.24, wspace=0.14
    )
    bounds = (-5.7, -4.8, 5.7, 4.8)
    for col, (record, block, ti, oxygen, inplane, lead, cage_offset_x) in enumerate(
        items
    ):
        offsets = np.array(record["offsets"])
        for layer in [0, 1]:
            ax = axes[layer, col]
            selected = np.flatnonzero(offsets[:, 2] == layer)
            feature_atoms = np.r_[ti[selected], oxygen[selected]]
            context_o = np.setdiff1d(np.unique(inplane[selected]), feature_atoms)
            context_pb = np.unique(lead[selected])
            assert len(context_o) == 8 and len(context_pb) == 9
            shown = np.r_[context_pb, context_o, ti[selected], oxygen[selected]]
            atoms = block[shown]
            colors = (
                [to_rgb(PB)] * 9
                + [to_rgb(OTHER_O)] * 8
                + [to_rgb(TI)] * 4
                + [to_rgb(O1)] * 4
            )
            radii = [0.27] * 9 + [0.17] * 8 + [0.22] * 4 + [0.18] * 4
            renderer = Matplotlib(
                atoms,
                ax,
                rotation="",
                radii=radii,
                colors=colors,
                scale=1,
                bbox=bounds,
                show_unit_cell=0,
            )
            renderer.write()
            points = renderer.to_image_plane_positions(block.positions)
            for k in selected:
                start, end = points[ti[k], :2], points[oxygen[k], :2]
                for neighbor in inplane[k]:
                    if neighbor != oxygen[k]:
                        ax.plot(
                            *points[[neighbor, ti[k]], :2].T,
                            color="#c4cbd3",
                            linewidth=1,
                            zorder=0,
                        )
                ax.add_patch(
                    FancyArrowPatch(
                        start,
                        end,
                        arrowstyle="-|>",
                        mutation_scale=14,
                        linewidth=2.1,
                        color=VECTOR,
                        shrinkA=6,
                        shrinkB=5,
                        zorder=100,
                    )
                )
                ax.text(
                    *start,
                    str(k + 1),
                    color="white",
                    fontsize=9,
                    ha="center",
                    va="center",
                    fontweight="bold",
                    zorder=101,
                )
                middle = (start + end) / 2
                ax.text(
                    middle[0],
                    middle[1] + 0.31,
                    rf"$\mathbf{{d}}_{{{k+1}}}$",
                    fontsize=12,
                    ha="center",
                    va="bottom",
                    color="#795006",
                )
            mean_ti_x = float(block.positions[ti[selected], 0].mean())
            cage_arrow = renderer.to_image_plane_positions(
                np.array(
                    [
                        [mean_ti_x, 0.85, 0],
                        [mean_ti_x + O_CAGE_SCALE * cage_offset_x, 0.85, 0],
                    ]
                )
            )
            ax.add_patch(
                FancyArrowPatch(
                    cage_arrow[0, :2],
                    cage_arrow[1, :2],
                    arrowstyle="-|>",
                    mutation_scale=15,
                    linewidth=2.2,
                    color=CAGE,
                    zorder=100,
                )
            )
            middle = cage_arrow[:, :2].mean(axis=0)
            ax.text(
                middle[0],
                middle[1] + 0.35,
                "O-cage shift",
                color=CAGE,
                ha="center",
                va="bottom",
                fontsize=9,
            )
            xticks, yticks = np.array([-4, -2, 0, 2, 4]), np.array([-4, -2, 0, 2, 4])
            xp = renderer.to_image_plane_positions(
                np.column_stack([xticks, np.zeros((len(xticks), 2))])
            )
            yp = renderer.to_image_plane_positions(
                np.column_stack([np.zeros(len(yticks)), yticks, np.zeros(len(yticks))])
            )
            ax.set_xticks(xp[:, 0], [str(x) for x in xticks])
            ax.set_yticks(yp[:, 1], [str(y) for y in yticks])
            ax.set_xlabel("x (illustration; Å)", fontsize=10)
            if col == 0:
                ax.set_ylabel("y (Å)", fontsize=10)
            ax.grid(color="#e4e8ed", linewidth=0.7, zorder=-10)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_color("#bdc7d2")
            title = (
                "Majority: +x domain" if record["label"] == 0 else "Minority: −x domain"
            )
            ax.set_title(title + f" · z-layer {layer}", fontsize=12, pad=10)

    fig.suptitle("PbTiO₃ input feature in the x–y plane", fontsize=19, y=0.975)
    fig.text(
        0.5,
        0.943,
        f"Oxygen-cage off-centering along x magnified {O_CAGE_SCALE:g}× for visibility (illustration only).\n"
        "Two reference z layers shown separately; four Ti→O₁ vectors per panel.",
        ha="center",
        va="top",
        fontsize=10.5,
        linespacing=1.5,
    )
    handles = [
        Line2D(
            [], [], marker="o", linestyle="none", markersize=8, color=color, label=label
        )
        for label, color in [
            ("Ti (1–8)", TI),
            ("Selected O₁", O1),
            ("Other in-plane O", OTHER_O),
            ("Pb (one layer)", PB),
        ]
    ]
    handles.append(
        Line2D([], [], color=VECTOR, linewidth=2, label="Input vector Ti→O₁")
    )
    handles.append(Line2D([], [], color=CAGE, linewidth=2, label="O-cage displacement"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.892),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.132,
        r"$\mathbf{d}_j=\mathbf{r}_{\mathrm{O}_1(+x)}-\mathbf{r}_{\mathrm{Ti}},"
        r"\qquad \mathbf{x}=(d_{1x},d_{1y},d_{1z},\ldots,d_{8z})\in\mathbb{R}^{24}$",
        ha="center",
        fontsize=16,
    )
    fig.text(
        0.5,
        0.092,
        "Illustration only: saved XYZ coordinates and the actual 24D feature values are unmodified.",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.058,
        "Each panel: 4 Ti, 12 in-plane O and one adjacent Pb layer (9 Pb). Out-of-plane O are omitted.",
        ha="center",
        fontsize=9,
    )
    fig.text(
        0.5,
        0.030,
        "ASE-derived schematic: Ti and Pb fixed; all O share one extra x translation. Internal O-cage fluctuations are preserved.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(OUT / "descriptor_definition_xy.png", dpi=200)
    plt.close(fig)
    print(
        "Saved descriptor_definition_xy.png (PNG only). Raw vectors and 2D display magnification verified."
    )


if __name__ == "__main__":
    main()
