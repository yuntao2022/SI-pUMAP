"""Recompute all test AUROCs and reproduce Fig. 2d-e from the saved embeddings."""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / f"pto_mpl_{os.getuid()}")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
METHODS = (("pca", "PCA"), ("autoencoder", "Autoencoder"), ("si_pumap", "SI-pUMAP"))

# Register Times New Roman from common user and macOS locations.
for directory in (
    Path.home() / ".local/share/fonts",
    Path("/System/Library/Fonts/Supplemental"),
):
    for font in directory.rglob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(font)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calculate_metrics(data_dir, results):
    """Independently recompute signs, validation AUROC and held-out test AUROC."""
    labels = np.load(data_dir / "labels.npy", allow_pickle=False)
    with np.load(data_dir / "subsets.npz", allow_pickle=False) as archive:
        validation, test = archive["validation"], archive["test"]
        subsets = {key: archive[key] for key in archive.files}
    cases = json.loads((data_dir / "cases.json").read_text())
    runs, summaries = [], []
    maximum_error = 0.0
    for method, _ in METHODS:
        for case in cases:
            directory = results / method / case["subset"]
            run = json.loads((directory / "run.json").read_text())
            z = np.load(directory / "embedding.npy", allow_pickle=False).ravel()
            if z.shape != labels.shape or not np.isfinite(z).all():
                raise ValueError(f"Invalid embedding: {directory}")
            fit = subsets[case["subset"]]
            counts = np.bincount(labels[fit], minlength=2)
            if tuple(counts) != (case["n_majority"], case["n_minority"]):
                raise ValueError(f"Training counts disagree: {case['subset']}")
            validation_auc = float(roc_auc_score(labels[validation], z[validation]))
            sign = 1 if validation_auc >= 0.5 else -1
            if sign != run["auc_sign_from_validation"]:
                raise ValueError(f"Validation-selected sign disagrees: {directory}")
            validation_auc = validation_auc if sign == 1 else 1 - validation_auc
            auc = float(roc_auc_score(labels[test], sign * z[test]))
            error = max(
                abs(auc - run["test_auroc"]),
                abs(validation_auc - run["validation_auroc"]),
            )
            maximum_error = max(maximum_error, error)
            if error > 1e-12:
                raise ValueError(f"AUROC disagrees with saved run: {directory}")
            if method == "si_pumap" and (run["n_neighbors"], run["min_dist"]) != (
                10,
                0.1,
            ):
                raise ValueError("Expected SI-pUMAP k=10, min_dist=0.1")
            runs.append(
                {
                    "method": method,
                    "case": case["subset"],
                    "repeat": case["rep"],
                    "seed": case["seed"],
                    "minority_percent": 100 * case["requested_p"],
                    "actual_minority_percent": 100 * case["actual_p"],
                    "n_majority": case["n_majority"],
                    "n_minority": case["n_minority"],
                    "validation_selected_sign": sign,
                    "validation_auroc": validation_auc,
                    "test_auroc": auc,
                    "figure_test_auroc": float(f"{auc:.5f}"),
                }
            )
        for fraction in sorted({row["minority_percent"] for row in runs}):
            selected = [
                r
                for r in runs
                if r["method"] == method and r["minority_percent"] == fraction
            ]
            values = [r["figure_test_auroc"] for r in selected]
            exact = [r["test_auroc"] for r in selected]
            if len(values) != 5:
                raise ValueError("Expected five repeats per method and fraction")
            summaries.append(
                {
                    "method": method,
                    "minority_percent": fraction,
                    "n": len(values),
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "full_precision_mean": float(np.mean(exact)),
                    "full_precision_sd": float(np.std(exact, ddof=1)),
                }
            )
    report = {
        "runs_verified": len(runs),
        "maximum_auroc_difference_from_saved_metadata": maximum_error,
        "test_rows": len(test),
        "test_domain_counts": np.bincount(labels[test]).tolist(),
        "panel_e_rows_per_subplot": len(labels),
        "figure_d_precision": "Five decimal places per run, matching the published completion logs.",
        "error_bars": "Sample standard deviation across five repeats (ddof=1).",
    }
    return labels, runs, summaries, report


def plot_auroc(summary, output):
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 14,
            "axes.labelsize": 17,
            "axes.linewidth": 1.3,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "savefig.facecolor": "white",
        }
    )
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.28, top=0.97)
    styles = {
        "pca": dict(
            label="PCA",
            color="#4E79A7",
            marker="s",
            markersize=8.5,
            markerfacecolor="none",
            markeredgewidth=1.5,
            linestyle="--",
        ),
        "autoencoder": dict(
            label="Autoencoder",
            color="#E68623",
            marker="^",
            markersize=8,
            markeredgewidth=1.1,
            linestyle="-.",
        ),
        "si_pumap": dict(
            label="SI-pUMAP",
            color="#16856B",
            marker="o",
            markersize=6,
            markeredgewidth=1.1,
            linestyle="-",
        ),
    }
    for zorder, (method, style) in enumerate(styles.items(), start=3):
        rows = sorted(
            (r for r in summary if r["method"] == method),
            key=lambda r: r["minority_percent"],
        )
        ax.errorbar(
            [r["minority_percent"] for r in rows],
            [r["mean"] for r in rows],
            yerr=[r["sd"] for r in rows],
            linewidth=1.4,
            elinewidth=1.0,
            capsize=2.5,
            capthick=1.0,
            zorder=zorder,
            **style,
        )
    ax.set_xscale("log")
    fractions = [0.1, 0.5, 1, 2, 5, 10, 30, 50]
    ax.set_xticks(fractions, [str(v) for v in fractions])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.075, 68)
    ax.set_ylim(0.39, 1.035)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Minority fraction (%)", labelpad=4)
    ax.set_ylabel("AUROC", labelpad=4)
    ax.grid(axis="both", color="#ECECEC", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        loc="center right",
        bbox_to_anchor=(0.98, 0.43),
        frameon=False,
        fontsize=16,
        handlelength=2.0,
        labelspacing=0.45,
        borderpad=0.15,
    )
    fig.savefig(output, dpi=600)
    plt.close(fig)


def plot_embeddings(labels, results, output):
    colors = np.array(["#4E79A7", "#FF7F0E"])
    rng = np.random.default_rng(20261113)
    jitter = rng.uniform(-0.30, 0.30, len(labels))
    order = rng.permutation(len(labels))
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 14,
            "axes.linewidth": 1.3,
            "xtick.labelsize": 18,
            "xtick.major.width": 1.2,
            "xtick.major.size": 3.5,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(8.5, 2.15))
    fig.subplots_adjust(
        left=0.16, right=0.99, bottom=0.34, top=0.835, hspace=0.85, wspace=0.20
    )
    ticks = [
        [0, 5, 10],
        [-2, 2, 6],
        [-10, 0, 10],
        [-4, 0, 4],
        [-5, 0, 5],
        [-10, 0, 10, 20],
    ]
    for row, case in enumerate(["p5_rep0", "p0.5_rep0"]):
        for col, (method, name) in enumerate(METHODS):
            directory = results / method / case
            run = json.loads((directory / "run.json").read_text())
            z = (
                np.load(directory / "embedding.npy").ravel()
                * run["auc_sign_from_validation"]
            )
            ax = axes[row, col]
            ax.scatter(
                z[order],
                jitter[order],
                c=colors[labels[order]],
                s=0.6,
                alpha=0.14,
                linewidths=0,
            )
            lo, hi = float(z.min()), float(z.max())
            pad = 0.045 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(-0.41, 0.41)
            ax.set_xticks(ticks[row * 3 + col])
            ax.set_yticks([])
            for edge in ["left", "right", "top"]:
                ax.spines[edge].set_visible(False)
            ax.tick_params(axis="x", pad=2)
            pos = ax.get_position()
            if row == 0:
                fig.text(
                    (pos.x0 + pos.x1) / 2,
                    0.985,
                    name,
                    ha="center",
                    va="top",
                    fontsize=18,
                )
            if col == 0:
                mid = (pos.y0 + pos.y1) / 2
                percent, n = 100 * run["case"]["requested_p"], run["case"]["n_minority"]
                fig.text(
                    0.14,
                    mid + 0.04,
                    f"{percent:g}%",
                    ha="right",
                    va="center",
                    fontsize=16,
                )
                fig.text(
                    0.14,
                    mid - 0.065,
                    f"{n:,} minority",
                    ha="right",
                    va="center",
                    fontsize=12,
                )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=7.5,
            color=colors[i],
            label=name,
        )
        for i, name in enumerate(["+x domain", "-x domain"])
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.57, -0.015),
        ncol=2,
        frameon=False,
        fontsize=13,
        handletextpad=0.2,
        columnspacing=1.4,
    )
    fig.savefig(output, dpi=600, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    labels, runs, summary, report = calculate_metrics(args.data_dir, args.results_dir)
    for name in ["source_data", "figures"]:
        (args.output_dir / name).mkdir(parents=True, exist_ok=True)
    source = args.output_dir / "source_data"
    write_csv(source / "auroc_runs.csv", runs)
    write_csv(source / "auroc_summary.csv", summary)
    (source / "reproduction_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    plot_auroc(summary, args.output_dir / "figures/fig2d_AUROC.png")
    plot_embeddings(
        labels, args.results_dir, args.output_dir / "figures/fig2e_embeddings.png"
    )
    print(json.dumps(report, indent=2))
    print(f"Figures and source tables written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
