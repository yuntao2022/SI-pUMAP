"""Spectral UMAP initialization, neural pretraining, and graph refinement."""

import hashlib
import importlib.metadata
import inspect
import math
from pathlib import Path

from common import full_batch_step, mlp, predict, save_cv, seed_everything


def load_backend():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
    from umap_pytorch.parametric_umap_pytorch import ParametricUMAP

    module_path = Path(inspect.getfile(ParametricUMAP)).resolve()
    required = {
        "encoder",
        "optimizer_class",
        "training_epoch",
        "edge_samples_per_epoch",
    }
    missing = required.difference(inspect.signature(ParametricUMAP).parameters)
    if missing:
        raise RuntimeError(
            f"Incompatible ParametricUMAP at {module_path}: missing "
            f"{', '.join(sorted(missing))}. Activate your ParaUMAP environment."
        )
    return ParametricUMAP, module_path


class CheckpointMonitor:
    """Observe Adam steps without replacing the library loss or scheduler.

    Exact attraction plus a fixed uniform-pair repulsion probe. Probability
    clamping follows UMAPModel._umap_loss, including its float32 epsilon.
    LR values are the values used for that epoch's optimizer updates.
    """

    def __init__(self, reducer, fit_x, device, settings, seed):
        import numpy as np
        import torch

        self.reducer, self.x, self.device = reducer, fit_x, device
        self.steps_per_epoch = math.ceil(
            settings["positive_samples_per_epoch"] / settings["batch_size"]
        )
        self.steps, self.epoch = 0, 0
        graph = reducer.graph_.tocsr(copy=True)
        graph.sum_duplicates()
        graph.setdiag(0)
        graph.eliminate_zeros()
        coo = graph.tocoo()
        self.n = graph.shape[0]
        pairs = self.n * (self.n - 1)
        self.i = torch.as_tensor(coo.row.astype(np.int64), device=device)
        self.j = torch.as_tensor(coo.col.astype(np.int64), device=device)
        self.edge_weight = torch.as_tensor(
            coo.data / pairs, dtype=torch.float32, device=device
        )
        rng = np.random.default_rng(seed + 1)
        i = rng.integers(self.n, size=settings["monitor_negative_pairs"])
        j = rng.integers(self.n - 1, size=len(i))
        j += j >= i
        self.neg_i = torch.as_tensor(i, device=device)
        self.neg_j = torch.as_tensor(j, device=device)
        complement = 1 - np.asarray(graph[i, j]).reshape(-1)
        self.complement = torch.as_tensor(
            complement, dtype=torch.float32, device=device
        )
        self.gamma = settings["repulsion_strength"]
        initial = self.evaluate()
        self.best, self.best_epoch = initial, 0
        self.best_weights = self.snapshot()
        self.rows = [
            {
                "epoch": 0,
                "monitor_loss": initial,
                "lr": settings["learning_rate"],
                "sampled_loss": float("nan"),
            }
        ]

    def snapshot(self):
        return {
            k: v.detach().cpu().clone()
            for k, v in self.reducer.encoder.state_dict().items()
        }

    def evaluate(self):
        import numpy as np
        import torch

        z = torch.from_numpy(predict(self.reducer.encoder, self.x, self.device)).to(
            self.device
        )
        kernel = self.reducer.parametric_model._low_dim_probability
        eps = torch.finfo(z.dtype).eps
        with torch.no_grad():
            positive = torch.zeros((), device=self.device)
            for start in range(0, len(self.i), 65536):
                stop = start + 65536
                d2 = (z[self.i[start:stop]] - z[self.j[start:stop]]).square().sum(1)
                a = -torch.log(kernel(d2).clamp(min=eps, max=1.0))
                positive += (self.edge_weight[start:stop] * a).sum()
            negative = torch.zeros((), device=self.device)
            for start in range(0, len(self.neg_i), 65536):
                stop = start + 65536
                d2 = (
                    (z[self.neg_i[start:stop]] - z[self.neg_j[start:stop]])
                    .square()
                    .sum(1)
                )
                r = -torch.log((1 - kernel(d2)).clamp(min=eps, max=1.0))
                negative += (self.complement[start:stop] * r).sum()
            value = float(positive + self.gamma * negative / len(self.neg_i))
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite checkpoint monitor loss")
        return value

    def after_step(self, optimizer, _args, _kwargs):
        self.steps += 1
        if self.steps % self.steps_per_epoch:
            return
        self.epoch += 1
        value = self.evaluate()
        self.rows.append(
            {
                "epoch": self.epoch,
                "monitor_loss": value,
                "lr": optimizer.param_groups[0]["lr"],
                "sampled_loss": float("nan"),
            }
        )
        if value < self.best:
            self.best, self.best_epoch = value, self.epoch
            self.best_weights = self.snapshot()
        print(
            f"Fixed-probe monitor epoch {self.epoch}: loss={value:.9g}; best_epoch={self.best_epoch}",
            flush=True,
        )


def fit_si_pumap(data, out, config, device, n_neighbors, min_dist):
    import numpy as np
    import pandas as pd
    import torch
    import umap
    from sklearn.neighbors import NearestNeighbors

    parametric_umap, source = load_backend()
    fit_x = np.ascontiguousarray(data.x[data.fit])
    seed = data.case["seed"]
    seed_everything(seed)

    print("Stage 1A: conventional UMAP teacher", flush=True)
    distances, indices = (
        NearestNeighbors(
            n_neighbors=n_neighbors, algorithm="brute", n_jobs=torch.get_num_threads()
        )
        .fit(fit_x)
        .kneighbors(fit_x)
    )
    teacher = umap.UMAP(
        n_components=1,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        spread=1.0,
        metric="euclidean",
        n_epochs=config["teacher_epochs"],
        init="spectral",
        random_state=seed,
        n_jobs=1,
        repulsion_strength=1.0,
        precomputed_knn=(indices.copy(), distances.copy(), None),
    )
    target = np.asarray(teacher.fit_transform(fit_x), dtype=np.float32)
    if target.shape != (len(fit_x), 1) or not np.isfinite(target).all():
        raise FloatingPointError(
            "Expected one finite teacher coordinate per training row"
        )

    print("Stage 1B: full-batch MSE pretraining", flush=True)
    seed_everything(seed)
    encoder = mlp([fit_x.shape[1], *config["encoder_hidden_layers"], 1]).to(device)
    input_tensor = torch.from_numpy(fit_x).to(device)
    target_tensor = torch.from_numpy(target).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=10, min_lr=1e-7
    )
    prehistory = []

    def mse(s, input_tensor=input_tensor, target_tensor=target_tensor):
        return torch.nn.functional.mse_loss(encoder(input_tensor[s]), target_tensor[s])

    for epoch in range(1, config["pretrain_epochs"] + 1):
        value = full_batch_step(
            encoder, optimizer, mse, len(fit_x), config["gradient_batch_size"]
        )
        scheduler.step(value)
        prehistory.append(
            {
                "epoch": epoch,
                "teacher_MSE": value,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if epoch == 1 or epoch % 25 == 0 or epoch == config["pretrain_epochs"]:
            print(f"MSE epoch {epoch}: {value:.9g}", flush=True)
    pd.DataFrame(prehistory).to_csv(out / "pretrain_history.csv", index=False)
    initial_weights = {
        key: value.detach().cpu().clone() for key, value in encoder.state_dict().items()
    }
    del mse, input_tensor, target_tensor, optimizer, scheduler

    print("Stage 2: SI-pUMAP graph refinement", flush=True)
    r = config["refinement"]
    observer = {}

    def make_optimizer(parameters, lr, **kwargs):
        opt = torch.optim.Adam(parameters, lr=lr, **kwargs)
        monitor = CheckpointMonitor(reducer, fit_x, device, r, seed)
        observer["monitor"] = monitor
        observer["hook"] = opt.register_step_post_hook(monitor.after_step)
        return opt

    reducer = parametric_umap(
        n_components=1,
        dims=[fit_x.shape[1]],
        encoder=encoder,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        spread=1.0,
        metric="euclidean",
        precomputed_knn=(indices.copy(), distances.copy(), None),
        n_epochs=config["teacher_epochs"],
        training_epoch=r["epochs"],
        batch_size=r["batch_size"],
        edge_samples_per_epoch=r["positive_samples_per_epoch"],
        edge_sample_with_replacement=True,
        negative_sample_rate=r["negative_rate"],
        repulsion_strength=r["repulsion_strength"],
        optimizer_lr=r["learning_rate"],
        optimizer_class=make_optimizer,
        gradient_clip_value=4.0,
        use_lr_scheduler=True,
        lr_scheduler_factor=0.5,
        lr_scheduler_patience=5,
        lr_scheduler_min_lr=1e-7,
        device=device,
        num_workers=0,
        sample_buffer_size=8192,
        random_state=seed,
        verbose=True,
    )
    handoff_verified = False

    def verify_handoff(module, _inputs):
        nonlocal handoff_verified
        if not handoff_verified:
            for name, value in module.state_dict().items():
                torch.testing.assert_close(
                    value.detach().cpu(), initial_weights[name], rtol=0, atol=0
                )
            handoff_verified = True

    hook = encoder.register_forward_pre_hook(verify_handoff)
    try:
        reducer.fit_transform(fit_x)
    finally:
        hook.remove()
        if "hook" in observer:
            observer["hook"].remove()
    monitor = observer["monitor"]
    if (
        not handoff_verified
        or monitor.epoch != r["epochs"]
        or len(reducer.loss_history_) != r["epochs"]
    ):
        raise RuntimeError("Pretraining handoff or epoch monitoring failed")
    for row, sampled_loss in zip(monitor.rows[1:], reducer.loss_history_):
        row["sampled_loss"] = sampled_loss
    pd.DataFrame(monitor.rows).to_csv(out / "history.csv", index=False)
    reducer.encoder.load_state_dict(monitor.best_weights)
    embedding = predict(reducer.encoder, data.x, device)
    save_cv(out, reducer.encoder, data)
    return embedding, {
        "implementation": str(source),
        "implementation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "umap_learn_version": importlib.metadata.version("umap-learn"),
        "pretrained_handoff_verified": True,
        "selected_refinement_epoch": monitor.best_epoch,
        "initial_monitor_loss": monitor.rows[0]["monitor_loss"],
        "selected_monitor_loss": monitor.best,
        "last_monitor_loss": monitor.rows[-1]["monitor_loss"],
        "checkpoint_rule": "Lowest fixed-probe training graph loss, including pretraining.",
    }
