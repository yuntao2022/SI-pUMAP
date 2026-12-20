"""Single-graph spectral initialization, encoder pretraining and refinement."""

from functools import wraps

import numba
import numpy as np
import torch
from scipy.sparse import issparse
from torch import nn

from .parametric_umap import (
    ParametricUMAP,
    _InputDataAccessor,
    _normalize_input_array,
    _validate_encoder_output_tensor,
    prepare_encoder,
)
from .umap import UMAP
from .unbiased_layout import optimize_weighted_layout, parallel_module


class _EdgeBatchLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        batch_size = inputs["to_x"].shape[0]
        for key in ("negative_anchor_x", "negative_x"):
            if key in inputs:
                inputs[key] = inputs[key].flatten(end_dim=1)
        loss = self.model.compute_loss(inputs)
        return torch.stack((
            loss * batch_size,
            self.model.last_positive_loss_ * batch_size,
            self.model.last_negative_loss_ * batch_size,
        )).unsqueeze(0)


class _ParallelRefinement(nn.Module):
    """Keep each positive row and its negative draws on the same GPU."""

    def __init__(self, model, gpu_ids):
        super().__init__()
        self.parallel_loss = parallel_module(_EdgeBatchLoss(model), gpu_ids)

    @property
    def model(self):
        return self.parallel_loss.module.model

    @property
    def encoder(self):
        return self.model.encoder

    def set_fuzzy_graph_masses(self, **masses):
        self.model.set_fuzzy_graph_masses(**masses)

    def compute_loss(self, inputs):
        batch_size = inputs["to_x"].shape[0]
        negative_rate = self.model.negative_sample_rate
        grouped = {
            key: value.reshape(batch_size, negative_rate, *value.shape[1:])
            if key in ("negative_anchor_x", "negative_x") else value
            for key, value in inputs.items()
        }
        loss, positive, negative = self.parallel_loss(grouped).sum(dim=0) / batch_size
        self.last_positive_loss_ = positive.detach()
        self.last_negative_loss_ = negative.detach()
        return loss


class _SIPUMAP(ParametricUMAP):
    def fit(self, X, y=None, ensure_all_finite=True, **kwargs):
        X = _normalize_input_array(X)
        if X.ndim < 2 or X.shape[0] < 2:
            raise ValueError("SI-pUMAP requires at least two samples with features.")
        if issparse(X) and self.unique:
            raise ValueError("Sparse SI-pUMAP input requires unique=False.")
        if self.dims is None:
            self.dims = list(X.shape[1:])
        X = self._prepare_input_array(X)
        if not issparse(X):
            X = X.reshape(X.shape[0], -1)

        self.teacher_embedding_ = None
        record = getattr(self, "_record_stage_embeddings", False)
        if record:
            self.pretrain_embedding_ = None
            self.midpoint_embedding_ = None
            self.midpoint_epoch_ = None
        threads = numba.get_num_threads()
        try:
            super().fit(X, y=y, ensure_all_finite=ensure_all_finite, **kwargs)
        finally:
            numba.set_num_threads(threads)
        if self.teacher_embedding_ is None:
            raise ValueError("SI-pUMAP requires at least two distinct graph vertices.")
        if self.unique:
            inverse = self._unique_inverse_
            self.teacher_embedding_ = self.teacher_embedding_[inverse]
            if record:
                self.pretrain_embedding_ = self.pretrain_embedding_[inverse]
                self.midpoint_embedding_ = self.midpoint_embedding_[inverse]
        return self

    def _prepare_input_array(self, X, update_dims=False):
        return super()._prepare_input_array(X, update_dims=self.dims is None)

    def _define_model(self):
        super()._define_model()
        if len(self.gpu_ids_) > 1:
            self.parametric_model = _ParallelRefinement(
                self.parametric_model, self.gpu_ids_
            )

    def _encode_stage_embedding(self, X):
        training_modes = [(module, module.training) for module in self.encoder.modules()]
        # Encoding through a DataLoader consumes a CPU RNG draw even in eval mode.
        with torch.random.fork_rng(devices=self.gpu_ids_):
            try:
                return self._batch_encode(X)
            finally:
                for module, training in training_modes:
                    module.training = training

    def _log(self, message):
        super()._log(message)
        # ParametricUMAP emits its epoch message after updating the encoder.
        midpoint_input = getattr(self, "_midpoint_input", None)
        if (
            midpoint_input is not None
            and message.startswith("Epoch ")
            and len(self.loss_history_) == self.midpoint_epoch_
        ):
            self.midpoint_embedding_ = self._encode_stage_embedding(midpoint_input)
            self._midpoint_input = None

    def _fit_embed_data(self, X, n_epochs, init, random_state, **kwargs):
        # UMAP.fit has already constructed graph_ and aligned X to its vertices.
        if isinstance(init, str) and init in ("spectral", "tswspectral"):
            if X.shape[0] <= self.n_components + 1:
                init = "random"
        if self.unique and isinstance(init, np.ndarray):
            _, representatives = np.unique(self._unique_inverse_, return_index=True)
            init = init[representatives]

        self._log("Fit nonparametric UMAP teacher.")
        graph = self.graph_
        teacher_epochs = (
            0 if self._layout_solver == "weighted" else self._layout_options["epochs"]
        )
        # The standard layout prunes its COO input in place when it is already COO.
        if graph.format == "coo":
            self.graph_ = graph.copy()
        try:
            teacher, _ = UMAP._fit_embed_data(
                self, X, teacher_epochs, init, random_state
            )
        finally:
            self.graph_ = graph

        self.layout_loss_history_ = []
        if self._layout_solver == "weighted":
            teacher, self.layout_loss_history_ = optimize_weighted_layout(
                graph,
                teacher,
                a=self._a,
                b=self._b,
                random_state=random_state,
                device=self.device,
                gpu_ids=self.gpu_ids_,
                negative_sample_rate=int(self.negative_sample_rate),
                repulsion_strength=self.repulsion_strength,
                **self._layout_options,
            )

        counts = np.bincount(self._unique_inverse_) if self.unique else None
        self.teacher_mean_ = np.average(
            teacher.astype(np.float64), axis=0, weights=counts
        )
        self.teacher_embedding_ = (teacher - self.teacher_mean_).astype(np.float32)
        if not np.isfinite(self.teacher_embedding_).all():
            raise FloatingPointError("The UMAP teacher produced non-finite coordinates.")

        self._log("Pretrain encoder on centered UMAP coordinates.")
        self._pretrain_encoder(X, random_state)
        record = getattr(self, "_record_stage_embeddings", False)
        if record:
            self.pretrain_embedding_ = self._encode_stage_embedding(X)
            self.midpoint_epoch_ = self.training_epoch // 2
            if self.midpoint_epoch_ > 0:
                self._midpoint_input = X
            else:
                self.midpoint_embedding_ = self.pretrain_embedding_
        if self.edge_samples_per_epoch is None:
            self.edge_samples_per_epoch = min(131_072, max(4096, self.graph_.nnz))
        self.parametric_model = None
        try:
            return super()._fit_embed_data(X, n_epochs, init, random_state, **kwargs)
        finally:
            if record:
                self._midpoint_input = None
            if isinstance(self.parametric_model, _ParallelRefinement):
                self.parametric_model = self.parametric_model.model

    def _pretrain_encoder(self, X, random_state):
        data = _InputDataAccessor(X, self.dims)
        self.encoder = prepare_encoder(self.encoder, self.n_components, self.dims)
        self.encoder.to(self.device)
        self._validate_encoder_with_sample(data)
        network = parallel_module(self.encoder, self.gpu_ids_)
        network.train()
        optimizer = self._pretrain_optimizer_class(
            network.parameters(), lr=self._pretrain_lr, **self._pretrain_optimizer_kwargs
        )
        scheduler = None
        if self._pretrain_scheduler_options is not None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", threshold=1e-6, **self._pretrain_scheduler_options
            )
        self.pretrain_loss_history_ = []
        for _ in range(self._pretrain_epochs):
            total = torch.zeros((), device=self.device)
            order = random_state.permutation(len(data))
            for start in range(0, len(data), self._pretrain_batch_size):
                rows = order[start : start + self._pretrain_batch_size]
                inputs = data.take(rows, device=self.device)
                targets = torch.as_tensor(
                    self.teacher_embedding_[rows], device=self.device
                )
                predictions = network(inputs)
                _validate_encoder_output_tensor(
                    predictions, len(rows), self.n_components, "Encoder pretraining"
                )
                loss = nn.functional.mse_loss(predictions, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self._pretrain_gradient_clip_value is not None:
                    nn.utils.clip_grad_value_(
                        network.parameters(), clip_value=self._pretrain_gradient_clip_value
                    )
                optimizer.step()
                total += loss.detach() * len(rows)
            mean = float(total) / len(data)
            if not np.isfinite(mean):
                raise FloatingPointError("Encoder pretraining loss became non-finite.")
            self.pretrain_loss_history_.append(mean)
            if scheduler is not None:
                scheduler.step(mean)


_REFINEMENT_KEYWORDS = {
    "training_epoch": "refinement_epochs",
    "optimizer_lr": "refinement_learning_rate",
    "batch_size": "refinement_batch_size",
    "edge_samples_per_epoch": "refinement_samples_per_epoch",
    "sample_buffer_size": "refinement_sample_buffer_size",
    "edge_sample_with_replacement": "refinement_sample_with_replacement",
    "optimizer_class": "refinement_optimizer_class",
    "optimizer_kwargs": "refinement_optimizer_kwargs",
    "gradient_clip_value": "refinement_gradient_clip_value",
    "use_lr_scheduler": "refinement_use_lr_scheduler",
    "lr_scheduler_factor": "refinement_lr_scheduler_factor",
    "lr_scheduler_patience": "refinement_lr_scheduler_patience",
    "lr_scheduler_min_lr": "refinement_min_learning_rate",
}


def _accept_legacy_refinement_keywords(fit):
    @wraps(fit)
    def call(*args, **kwargs):
        # Translate explicit keywords before Python applies the public defaults.
        for legacy_name, name in _REFINEMENT_KEYWORDS.items():
            if legacy_name in kwargs:
                if name in kwargs:
                    raise TypeError(f"si_pumap() received both {name!r} and {legacy_name!r}.")
                kwargs[name] = kwargs.pop(legacy_name)
        return fit(*args, **kwargs)

    return call


@_accept_legacy_refinement_keywords
def si_pumap(
    X,
    *,
    y=None,
    ensure_all_finite=True,
    n_components=2,
    n_neighbors=50,
    metric="euclidean",
    min_dist=0.1,
    spread=1.0,
    init="spectral",
    negative_sample_rate=5,
    repulsion_strength=1e-3,
    random_state=42,
    encoder=None,
    layout_solver="weighted",
    layout_epochs=100,
    layout_learning_rate=0.05,
    layout_batch_size=4096,
    layout_samples_per_epoch=40960,
    pretrain_epochs=200,
    pretrain_learning_rate=0.01,
    pretrain_batch_size=4096,
    pretrain_optimizer_class=torch.optim.Adam,
    pretrain_optimizer_kwargs=None,
    pretrain_gradient_clip_value=4.0,
    pretrain_use_lr_scheduler=True,
    pretrain_lr_scheduler_factor=0.8,
    pretrain_lr_scheduler_patience=5,
    pretrain_min_learning_rate=1e-7,
    refinement_epochs=100,
    refinement_learning_rate=0.01,
    refinement_batch_size=4096,
    refinement_samples_per_epoch=40960,
    refinement_sample_buffer_size=40960,
    refinement_sample_with_replacement=True,
    refinement_optimizer_class=torch.optim.Adam,
    refinement_optimizer_kwargs=None,
    refinement_gradient_clip_value=4.0,
    refinement_use_lr_scheduler=True,
    refinement_lr_scheduler_factor=0.8,
    refinement_lr_scheduler_patience=5,
    refinement_min_learning_rate=1e-7,
    precomputed_knn=(None, None, None),
    n_jobs=-1,
    device=None,
    gpu_ids=None,
    record_stage_embeddings=False,
    **parametric_options,
):
    """Fit SI-pUMAP and return a trained ParametricUMAP estimator.

    Read the training embedding from `embedding_`, the centered teacher
    targets from `teacher_embedding_` and encode new data with `transform`.
    Set `record_stage_embeddings=True` to save `pretrain_embedding_` and
    `midpoint_embedding_` for `si_pumap.summary_plot.summary_plot`. The latter
    is captured after `refinement_epochs // 2` completed refinement epochs.

    Use `layout_*`, `pretrain_*`, and `refinement_*` to configure the
    three training stages. Pretraining uses its own optimizer instance,
    configured by `pretrain_optimizer_class`, `pretrain_learning_rate`,
    and `pretrain_optimizer_kwargs`. Enable `pretrain_use_lr_scheduler`
    to reduce its learning rate when the mean training MSE plateaus, down
    to `pretrain_min_learning_rate`. Set `pretrain_gradient_clip_value`
    to enable gradient value clipping during pretraining.

    `refinement_samples_per_epoch` counts positive edge draws.
    `refinement_sample_buffer_size` controls how many draws the sampler
    generates at a time. `refinement_min_learning_rate` is the floor used
    by the refinement learning-rate scheduler.
    Set `refinement_gradient_clip_value=None` to disable gradient clipping.

    Legacy keywords such as `training_epoch`, `optimizer_lr`, `batch_size`,
    and `edge_samples_per_epoch` are also accepted. Supply one name per
    option. Legacy keywords override the displayed defaults the same way
    as their refinement names. Additional options such as `dims` are
    forwarded to ParametricUMAP.

    `negative_sample_rate` is the number of negative pairs drawn per
    positive edge draw. The weighted layout and refinement share this
    rate and the `repulsion_strength` multiplier on their negative loss.
    The weighted layout requires at least one negative draw when enabled.

    The default teacher uses weighted cross-entropy. Use
    `layout_solver="umap"` for the standard UMAP optimizer, or
    `layout_epochs=0` to pretrain directly on the initialization.
    The standard UMAP optimizer uses `learning_rate`.
    `layout_batch_size` counts positive pair draws before adding negative
    draws. A `layout_samples_per_epoch` of `None` uses the weighted
    layout's graph-based draw count, capped at 131,072. A
    `refinement_samples_per_epoch` of `None` uses the graph size clamped
    between 4,096 and 131,072 draws. `pretrain_batch_size` and
    `refinement_batch_size` are global batch sizes. With automatic CUDA
    selection, all visible GPUs are used for batched training. Set
    `gpu_ids` or an indexed `device` to select devices explicitly.
    Neighbor search and initialization use CPU.
    """
    if layout_solver not in ("weighted", "umap"):
        raise ValueError("layout_solver must be 'weighted' or 'umap'.")
    if layout_epochs < 0 or pretrain_epochs < 0:
        raise ValueError("Stage epoch counts must be non-negative.")
    if not (layout_learning_rate > 0 and pretrain_learning_rate > 0):
        raise ValueError("Stage learning rates must be positive.")
    for size in (layout_batch_size, layout_samples_per_epoch, pretrain_batch_size):
        if size is not None and size < 1:
            raise ValueError("Stage batch sizes and sample counts must be positive.")

    refinement_values = locals()
    for legacy_name, name in _REFINEMENT_KEYWORDS.items():
        value = refinement_values[name]
        if value is not None or legacy_name == "gradient_clip_value":
            parametric_options[legacy_name] = value

    model = _SIPUMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        metric=metric,
        min_dist=min_dist,
        spread=spread,
        init=init,
        negative_sample_rate=negative_sample_rate,
        repulsion_strength=repulsion_strength,
        random_state=random_state,
        encoder=encoder,
        precomputed_knn=precomputed_knn,
        n_jobs=n_jobs,
        device=device,
        **parametric_options,
    )
    if model.output_metric not in ("euclidean", "l2"):
        raise ValueError("SI-pUMAP requires a Euclidean output metric.")
    if gpu_ids is not None:
        ids = tuple(gpu_ids)
        if model.device.type != "cuda" or not ids or len(set(ids)) != len(ids):
            raise ValueError("gpu_ids requires CUDA and a nonempty set of distinct IDs.")
        if any(not 0 <= index < torch.cuda.device_count() for index in ids):
            raise ValueError("gpu_ids contains a device ID outside visible CUDA devices.")
        if model.device.index is not None and model.device.index != ids[0]:
            raise ValueError("An indexed device must match the first GPU in gpu_ids.")
    elif model.device.type == "cuda":
        ids = (
            tuple(range(torch.cuda.device_count())) if model.device.index is None
            else (model.device.index,)
        )
    else:
        ids = ()
    if ids:
        model.device = torch.device("cuda", ids[0])
    model.gpu_ids_ = ids
    devices = max(1, len(ids))
    if model.batch_size is None:
        model.batch_size = 512 * devices
    model._layout_solver = layout_solver
    model._layout_options = {
        "epochs": layout_epochs,
        "learning_rate": layout_learning_rate,
        "batch_size": layout_batch_size or 4096 * devices,
        "samples_per_epoch": layout_samples_per_epoch,
    }
    model._pretrain_epochs = pretrain_epochs
    model._pretrain_lr = pretrain_learning_rate
    model._pretrain_batch_size = pretrain_batch_size or 1024 * devices
    model._pretrain_optimizer_class = pretrain_optimizer_class
    model._pretrain_optimizer_kwargs = dict(pretrain_optimizer_kwargs or {})
    model._pretrain_gradient_clip_value = pretrain_gradient_clip_value
    model._record_stage_embeddings = record_stage_embeddings
    model._pretrain_scheduler_options = (
        {
            "factor": pretrain_lr_scheduler_factor,
            "patience": pretrain_lr_scheduler_patience,
            "min_lr": pretrain_min_learning_rate,
        }
        if pretrain_use_lr_scheduler
        else None
    )
    return model.fit(X, y=y, ensure_all_finite=ensure_all_finite)
