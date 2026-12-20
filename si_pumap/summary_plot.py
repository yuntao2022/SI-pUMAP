"""Plot the recorded stages of a fitted SI-pUMAP model."""

from operator import index

import numpy as np


def _plot_embedding(ax, points, colors, components):
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    if len(components) == 1:
        points = np.column_stack((points[:, 0], np.zeros(len(points))))
        ax.set_yticks([])

    color = "#226b91" if colors is None else colors[valid]
    ax.scatter(*points.T, color=color, s=6, alpha=0.7, linewidths=0)
    ax.set_xlabel(f"Component {components[0] + 1}")
    if len(components) >= 2:
        ax.set_ylabel(f"Component {components[1] + 1}")
    if len(components) == 3:
        ax.set_zlabel(f"Component {components[2] + 1}")
        ax.set_box_aspect((
            np.ptp(ax.get_xlim()),
            np.ptp(ax.get_ylim()),
            np.ptp(ax.get_zlim()),
        ))
        ax.view_init(elev=25, azim=-58)
    elif len(components) == 2:
        ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8)


def _plot_loss(ax, values, title, ylabel, empty, *, marker_epoch=None):
    from matplotlib.ticker import MaxNLocator

    epochs = np.arange(1, len(values) + 1)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.grid(color="#e1e8ef", linewidth=0.7)
    ax.set_axisbelow(True)
    if len(epochs):
        ax.plot(
            epochs, values, color="#226b91", linewidth=1.6,
            marker="." if len(epochs) == 1 else None,
        )
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
        if marker_epoch:
            ax.axvline(marker_epoch, color="#9466a8", linestyle="--", linewidth=1)
    else:
        ax.text(0.5, 0.5, empty, ha="center", va="center", transform=ax.transAxes)


def summary_plot(
    model,
    *,
    labels=None,
    components=None,
    max_points=None,
    title="SI-pUMAP training summary",
    save_path=None,
):
    """Return a Matplotlib figure for a fitted SI-pUMAP model.

    Fit the model with ``si_pumap(X, record_stage_embeddings=True, ...)``
    to record the post-pretraining and midpoint embeddings. The midpoint
    follows ``refinement_epochs // 2`` completed epochs. The dashed line
    on the refinement loss marks that checkpoint.

    ``labels`` optionally assigns a class color to each input row.
    ``components`` selects one, two, or three zero-based axes. By default,
    3D embeddings use all three axes and higher-dimensional embeddings use
    their first two. ``max_points`` optionally limits the scatter panels to
    the same reproducible subset of input rows. ``save_path`` saves the
    figure in the format implied by its file extension.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = (
        "teacher_embedding_",
        "pretrain_embedding_",
        "midpoint_embedding_",
        "embedding_",
    )
    snapshots = [getattr(model, name, None) for name in names]
    if any(snapshot is None for snapshot in snapshots):
        raise ValueError(
            "summary_plot requires a fitted model with recorded embeddings. "
            "Fit it with si_pumap(X, record_stage_embeddings=True, ...)."
        )
    snapshots = [np.asarray(snapshot) for snapshot in snapshots]
    shape = snapshots[0].shape
    if len(shape) != 2 or any(snapshot.shape != shape for snapshot in snapshots):
        raise ValueError("Recorded embeddings must share a (rows, components) shape.")
    row_count, output_dim = shape
    if components is None:
        components = tuple(range(3 if output_dim == 3 else min(2, output_dim)))
    else:
        components = tuple(index(component) for component in components)
    if (
        len(components) not in (1, 2, 3)
        or len(set(components)) != len(components)
        or any(component < 0 or component >= output_dim for component in components)
    ):
        raise ValueError("Select one to three distinct, valid component indices.")

    if max_points is not None and index(max_points) < 1:
        raise ValueError("max_points must be positive.")
    if max_points is not None and max_points < row_count:
        rows = np.sort(
            np.random.default_rng(0).choice(row_count, max_points, replace=False)
        )
    else:
        rows = slice(None)

    legend = []
    colors = None
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != (row_count,):
            raise ValueError("labels must contain one class label per input row.")
        classes, class_ids = np.unique(labels, return_inverse=True)
        cmap = plt.get_cmap("tab20" if len(classes) <= 20 else "turbo")
        palette = cmap(np.linspace(0, 1, len(classes)))
        colors = palette[class_ids[rows]]
        if len(classes) <= 12:
            legend = [
                Line2D([], [], color=color, marker="o", markersize=4,
                       linestyle="none", label=str(label))
                for label, color in zip(classes, palette, strict=True)
            ]

    figure = plt.figure(figsize=(15, 7.8), dpi=150, layout="constrained")
    figure.suptitle(title, fontsize=17, fontweight="bold")
    grid = figure.add_gridspec(2, 1, height_ratios=(1.25, 1))
    embedding_grid = grid[0].subgridspec(1, 4)
    loss_grid = grid[1].subgridspec(1, 3)
    epoch = model.midpoint_epoch_
    final_epoch = len(model.loss_history_)
    labels_for_panels = (
        "Nonparametric UMAP",
        "After pretraining",
        f"Fine-tuning · epoch {epoch}",
        f"Final embedding · epoch {final_epoch}",
    )
    projection = "3d" if len(components) == 3 else None
    for column, (snapshot, label) in enumerate(
        zip(snapshots, labels_for_panels, strict=True)
    ):
        axis = figure.add_subplot(embedding_grid[0, column], projection=projection)
        _plot_embedding(axis, snapshot[rows][:, components], colors, components)
        axis.set_title(label, fontweight="bold")

    _plot_loss(
        figure.add_subplot(loss_grid[0, 0]), model.layout_loss_history_,
        "Nonparametric UMAP loss", "Weighted cross-entropy", "No layout loss recorded",
    )
    _plot_loss(
        figure.add_subplot(loss_grid[0, 1]), model.pretrain_loss_history_,
        "Pretraining loss", "Mean squared error", "No pretraining epochs",
    )
    _plot_loss(
        figure.add_subplot(loss_grid[0, 2]), model.loss_history_,
        "Fine-tuning loss", "Weighted cross-entropy", "No fine-tuning epochs",
        marker_epoch=epoch,
    )
    if legend:
        figure.legend(handles=legend, loc="outside lower center", ncols=min(6, len(legend)))
    if save_path is not None:
        figure.savefig(save_path)
    return figure
