#!/usr/bin/env python3
"""Plot the Trp-cage manuscript summary using saved all-frame coordinates."""
from pathlib import Path
import os, sys, json, hashlib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/trpcage_summary_mpl")
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from PIL import Image

FIGURE_DIR = Path(__file__).resolve().parent
ROOT = FIGURE_DIR.parent
DATA_DIR = ROOT / "data"
STATE_DIR = ROOT / "states"
REP_DIR = ROOT / "structures"
sys.path.insert(0, str(STATE_DIR))
from assign_states import (
    ANGLE_INTERVALS,
    COLORS,
    STATE_D_MIN_HELIX,
    STATE_D_MIN_Q,
    STATE_LETTERS,
)

METHODS = {
    "SI-pUMAP": "si_pumap",
    "PCA": "pca",
    "Autoencoder": "autoencoder",
    "Deep-TICA": "deep_tica",
}
DPI = 600
BASE_MM = (290, 158)
LEFT_MARGIN_MM = 3
PANEL_GAP_MM = 11
ROW_GAP_MM = 11
FIGURE_MM = (BASE_MM[0] + LEFT_MARGIN_MM + PANEL_GAP_MM, BASE_MM[1] + ROW_GAP_MM)
AXES_BOXES = [
    [0.063, 0.575, 0.267, 0.333],
    [0.453, 0.575, 0.281, 0.333],
    [0.063, 0.100, 0.247, 0.366],
    [0.389, 0.100, 0.247, 0.366],
    [0.715, 0.100, 0.247, 0.366],
    [0.342, 0.575, 0.011, 0.333],
]
SNAPSHOTS = (
    (
        "Folded",
        "folded_states.png",
        range(4),
        [0.793, 0.724, 0.188, 0.174],
        0.961,
        0.919,
    ),
    (
        "Unfolded",
        "unfolded_states.png",
        range(4, 8),
        [0.793, 0.505, 0.188, 0.150],
        0.705,
        0.669,
    ),
)
INK = "#20252a"
AXIS_LABEL_SIZE = 17
TICK_LABEL_SIZE = 15
PANEL_TITLE_SIZE = 20
AXIS_LINE_WIDTH = 1.1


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


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def load_native_contact_fraction():
    import mdtraj as md

    out = DATA_DIR / "native_contact_fraction.npy"
    reference = md.load(str(ROOT / "trp_cage.pdb"))
    atoms = list(reference.topology.atoms)
    heavy = [
        a.index for a in atoms if a.element is not None and a.element.symbol != "H"
    ]
    pairs = np.array(
        [
            (a, b)
            for n, a in enumerate(heavy)
            for b in heavy[n + 1 :]
            if abs(atoms[a].residue.index - atoms[b].residue.index) > 3
        ]
    )
    distances = md.compute_distances(reference, pairs, periodic=False)[0]
    pairs = pairs[distances < 0.45]
    r0 = distances[distances < 0.45]
    assert len(pairs) == 131
    original = json.loads((DATA_DIR / "native_contact_reference.json").read_text())[
        "Q_atom_smooth"
    ]
    np.testing.assert_array_equal(pairs, original["atom_pairs"])
    np.testing.assert_allclose(
        r0, original["reference_distances_nm"], rtol=0, atol=1e-7
    )
    definition = dict(
        reference_pair_count=131,
        beta_inverse_nm=50.0,
        lambda_factor=1.8,
        reference_cutoff_nm=0.45,
        minimum_residue_separation=4,
        periodic=False,
        atom_pairs=pairs.tolist(),
        reference_distances_nm=r0.tolist(),
    )
    (DATA_DIR / "native_contacts.json").write_text(
        json.dumps(definition, indent=2) + "\n"
    )
    if not out.exists():
        protein = {a for a in reference.topology.atoms if a.residue.is_protein}
        lookup = {(a.residue.resSeq, a.name): a.index for a in atoms}
        cn = np.array([(lookup[i, "C"], lookup[i + 1, "N"]) for i in range(1, 20)])
        manifest = pd.read_csv(DATA_DIR / "trajectory_manifest.csv")
        q = np.empty(1044000, dtype=np.float32)
        for i, row in manifest.iterrows():
            offset = int(row.global_start)
            for t in md.iterload(
                str(DATA_DIR / "trajectories" / row.dcd_file),
                top=reference.topology,
                chunk=2000,
            ):
                box = t.unitcell_vectors
                if box is not None:
                    if not np.isfinite(box).all() or np.any(np.linalg.det(box) <= 0):
                        raise ValueError("Invalid periodic box")
                    t = t.image_molecules(
                        inplace=False, anchor_molecules=[protein], make_whole=True
                    )
                assert np.isfinite(t.xyz).all()
                assert md.compute_distances(t, cn, periodic=False).max() < 0.18
                d = md.compute_distances(t, pairs, periodic=False)
                q[offset : offset + len(t)] = (
                    1 / (1 + np.exp(np.clip(50 * (d - 1.8 * r0), -80, 80)))
                ).mean(axis=1)
                offset += len(t)
            assert offset == int(row.global_stop_exclusive)
            if i % 10 == 0:
                print(f"Q calculated: {offset:,}/1,044,000 frames", flush=True)
        np.save(out, q)
    q = np.load(out)
    saved = pd.read_csv(
        DATA_DIR / "native_contact_validation.csv.gz",
        usecols=["global_frame", "Q_atom_smooth"],
    )
    assert np.array_equal(saved.global_frame, np.arange(0, len(q), 30))
    err = float(np.max(np.abs(q[saved.global_frame] - saved.Q_atom_smooth)))
    assert err < 2e-6, err
    assert (
        q.shape == (1044000,) and np.isfinite(q).all() and np.all((q >= 0) & (q <= 1))
    )
    return q, err


def style():
    fp = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
    if fp.exists():
        for path in fp.parent.glob("Times New Roman*.ttf"):
            font_manager.fontManager.addfont(str(path))
    resolved = font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "xtick.labelsize": TICK_LABEL_SIZE,
            "ytick.labelsize": TICK_LABEL_SIZE,
            "axes.linewidth": AXIS_LINE_WIDTH,
            "axes.edgecolor": "black",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": AXIS_LINE_WIDTH,
            "ytick.major.width": AXIS_LINE_WIDTH,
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
    return resolved


def setup(ax, xy):
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    pad = (hi - lo) * 0.055
    ax.set(
        xlim=(lo[0] - pad[0], hi[0] + pad[0]),
        ylim=(lo[1] - pad[1], hi[1] + pad[1]),
        xlabel="CV1",
        ylabel="CV2",
    )
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def snapshot(fig, filename, box):
    """Crop transparent margins for display."""
    source = REP_DIR / filename
    with Image.open(source) as image:
        rgba = image.convert("RGBA")
    crop = rgba.getchannel("A").getbbox()
    if crop is None:
        raise ValueError(f"Empty conformation snapshot: {source}")
    ax = fig.add_axes(box)
    ax.imshow(rgba.crop(crop))
    ax.set_axis_off()
    return crop


def main():
    from importlib.metadata import version

    q, err = load_native_contact_fraction()
    font = style()
    codes = np.load(STATE_DIR / "state_labels.npz")["category_code_zero_based"]
    assert codes.shape == q.shape and set(np.unique(codes)) == set(range(8))
    sources = {
        name: f"data/embeddings/{slug}_all_frames_2d.npy"
        for name, slug in METHODS.items()
    }
    maps = [np.load(ROOT / path, mmap_mode="r") for path in sources.values()]
    for xy in maps:
        assert xy.shape == (len(q), 2) and np.isfinite(xy).all()
    fig = plt.figure(figsize=tuple(value / 25.4 for value in FIGURE_MM))
    top_right_shift = (PANEL_GAP_MM, ROW_GAP_MM)
    shifts = (
        (0, ROW_GAP_MM),
        top_right_shift,
        (0, 0),
        (PANEL_GAP_MM / 2, 0),
        (PANEL_GAP_MM, 0),
        (0, ROW_GAP_MM),
    )
    boxes = [shift_box(box, *shift) for box, shift in zip(AXES_BOXES, shifts)]
    axes = [fig.add_axes(box) for box in boxes[:5]]
    xylist = [maps[0], maps[0], *maps[1:]]
    order = np.random.default_rng(20261104).permutation(len(q))
    rgba = np.array([to_rgba(c) for c in COLORS])[codes[order]]
    for i, (ax, xy) in enumerate(zip(axes, xylist)):
        setup(ax, xy)
        if i == 0:
            im = ax.scatter(
                xy[order, 0],
                xy[order, 1],
                c=q[order],
                cmap="viridis",
                vmin=0,
                vmax=1,
                s=0.12,
                linewidths=0,
                rasterized=True,
                alpha=0.88,
            )
        else:
            ax.scatter(
                xy[order, 0],
                xy[order, 1],
                c=rgba,
                s=0.12,
                linewidths=0,
                rasterized=True,
                alpha=0.88,
            )
    cb = fig.colorbar(
        im,
        cax=fig.add_axes(boxes[5]),
        ticks=np.linspace(0, 1, 6),
        format=StrMethodFormatter("{x:.1f}"),
    )
    cb.set_label("Native-contact fraction", labelpad=6)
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
    for title, filename, state_indices, box, title_y, letter_y in SNAPSHOTS:
        crops[title.lower()] = snapshot(fig, filename, shift_box(box, *top_right_shift))
        fig.text(
            *shift_position(0.887, title_y, *top_right_shift),
            title,
            ha="center",
            va="center",
            fontsize=13.5,
        )
        for i, x in zip(state_indices, np.linspace(0.821, 0.953, len(state_indices))):
            fig.text(
                *shift_position(x, letter_y, *top_right_shift),
                STATE_LETTERS[i],
                color=COLORS[i],
                ha="center",
                va="center",
                fontsize=17,
                fontweight="bold",
            )

    # Anchor each arrow to the embedded frame used for its representative PDB.
    rep_manifest = REP_DIR / "representatives_manifest.csv"
    reps = pd.read_csv(rep_manifest).set_index("category")
    assert reps.index.is_unique
    arrow_origins = {}
    fig.canvas.draw()
    for i in range(8):
        state = STATE_LETTERS[i]
        rec = reps.loc[f"R{i+1}"]
        frame = int(rec.global_frame)
        assert 0 <= frame < len(codes) and codes[frame] == i
        assert (
            rec.state == state
            and rec.color == COLORS[i]
            and rec.verified_pdb_category == rec.name
        )
        if state == "D":
            assert (
                q[frame] >= STATE_D_MIN_Q
                and round(7 * rec.H1_DSSP_alpha) >= STATE_D_MIN_HELIX
            )
        remarks = (REP_DIR / rec.pdb_file).read_text().splitlines()[:5]
        assert (
            f"REMARK 900 GLOBAL FRAME {frame} (ZERO-BASED); DCD FRAME {rec.local_frame}"
            in remarks
        )
        assert f"REMARK 900 SOURCE {rec.source_dcd}" in remarks
        point = maps[0][frame]
        np.testing.assert_allclose(
            point, [rec.si_pumap_1, rec.si_pumap_2], rtol=0, atol=1e-10
        )
        start = fig.transFigure.inverted().transform(axes[1].transData.transform(point))
        arrow_origins[state] = dict(
            global_frame=frame,
            source_dcd=rec.source_dcd,
            local_frame=int(rec.local_frame),
            pdb_file=rec.pdb_file,
            si_pumap=point.tolist(),
            figure_coordinates=start.tolist(),
            distance_to_centroid=rec.distance_to_centroid,
            original_distance_to_centroid=rec.original_distance_to_centroid,
        )

    # Keep each arrow's original target on the snapshot group.
    for target_order, bottom, top in (("ADCB", 0.745, 0.878), ("EGHF", 0.529, 0.639)):
        for state, y in zip(target_order, np.linspace(bottom, top, len(target_order))):
            start = arrow_origins[state]["figure_coordinates"]
            end = shift_position(0.806, float(y), *top_right_shift)
            color = COLORS[STATE_LETTERS.index(state)]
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
                path_effects=[
                    patheffects.withStroke(linewidth=1.9, foreground="white")
                ],
            )
            arrow.set_gid(f"state_{state}_arrow")
            fig.add_artist(arrow)
            np.testing.assert_allclose(
                arrow.get_path().vertices[0], start, rtol=0, atol=1e-12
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
                    gid=f"state_{state}_frame",
                )
            )
            arrow_origins[state]["target_figure_coordinates"] = end

    for extension in ["pdf", "png", "svg"]:
        fig.savefig(
            FIGURE_DIR / f"summary.{extension}",
            dpi=DPI if extension != "png" else 220,
            metadata=(
                {"Creator": "Trp-cage publication summary"}
                if extension in ["pdf", "svg"]
                else None
            ),
        )
        print(f"Saved summary.{extension}", flush=True)
    plt.close(fig)
    used = [
        STATE_DIR / "state_labels.npz",
        STATE_DIR / "assign_states.py",
        DATA_DIR / "native_contact_fraction.npy",
        ROOT / "trp_cage.pdb",
        DATA_DIR / "native_contact_reference.json",
        DATA_DIR / "native_contact_validation.csv.gz",
        rep_manifest,
    ]
    used += [ROOT / p for p in sources.values()]
    used += [REP_DIR / name for name in reps.pdb_file]
    used += [REP_DIR / filename for _, filename, *_ in SNAPSHOTS]
    provenance = dict(
        n_frames=len(q),
        frame_stride=1,
        all_frames_in_all_five_panels=True,
        font="Times New Roman",
        font_file=font,
        figure_size_mm=FIGURE_MM,
        axes_bounds=boxes,
        added_top_panel_gap_mm=PANEL_GAP_MM,
        added_row_gap_mm=ROW_GAP_MM,
        axis_labels=["CV1", "CV2"],
        axis_label_size_pt=AXIS_LABEL_SIZE,
        tick_label_size_pt=TICK_LABEL_SIZE,
        axis_line_width_pt=AXIS_LINE_WIDTH,
        visible_panel_spines=["bottom", "left"],
        panel_title_size_pt=PANEL_TITLE_SIZE,
        source_coordinates=sources,
        angle_intervals=ANGLE_INTERVALS,
        category_colors={f"R{i+1}": c for i, c in enumerate(COLORS)},
        displayed_state_names={
            f"R{i+1}": state for i, state in enumerate(STATE_LETTERS)
        },
        displayed_folded_states=list("ABCD"),
        displayed_unfolded_states=list("EFGH"),
        arrow_origins=arrow_origins,
        representative_selection="Nearest to the SI-pUMAP state centroid in the denser half by 200th-neighbor radius",
        state_d_snapshot_filter=dict(
            minimum_smooth_native_contact_fraction=STATE_D_MIN_Q,
            minimum_dssp_h_count_residues_2_to_8=STATE_D_MIN_HELIX,
            selected_smooth_native_contact_fraction=float(
                q[arrow_origins["D"]["global_frame"]]
            ),
            selected_dssp_h_count_residues_2_to_8=round(
                7 * reps.loc["R4", "H1_DSSP_alpha"]
            ),
        ),
        folded=["R1", "R2", "R3", "R4"],
        unfolded=["R5", "R6", "R7", "R8"],
        category_counts=np.bincount(codes, minlength=8).tolist(),
        q_range=[float(q.min()), float(q.max())],
        q_validation_saved_subset_frames=34800,
        q_validation_max_absolute_error=err,
        q_definition="native_contacts.json",
        snapshot_display_crops=crops,
        scatter_dpi=DPI,
        point_area_pt2=0.12,
        face_alpha=0.88,
        draw_order_seed=20261104,
        model_training_or_inference_repeated=False,
        sources_sha256={str(p.relative_to(ROOT)): sha(p) for p in used},
        software=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            matplotlib=matplotlib.__version__,
            mdtraj=version("mdtraj"),
        ),
    )
    (FIGURE_DIR / "plot_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(
        f"Validated Q against 34,800 saved measurements: max error {err:.3g}",
        flush=True,
    )


if __name__ == "__main__":
    main()
