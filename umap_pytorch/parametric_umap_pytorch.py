import os
import pickle
import random
from typing import Any, Dict, Optional, Sequence, Union
from warnings import catch_warnings, filterwarnings, warn

import numpy as np
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler

try:
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None

from .umap_ import UMAP


ArrayLike = Any


def _select_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Select the best available torch device."""
    if device is not None:
        return torch.device(device)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def _seed_from_random_state(random_state: Any) -> Optional[int]:
    """Convert common random_state objects to a deterministic integer seed."""
    if isinstance(random_state, (int, np.integer)):
        return int(random_state)

    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**31 - 1))

    if hasattr(random_state, "randint"):
        return int(random_state.randint(0, 2**31 - 1))

    return None


def _set_global_seed(seed: Optional[int]) -> None:
    """Set global seeds for Python, NumPy and PyTorch."""
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _state_dict_to_cpu(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Move a state_dict to CPU before saving."""
    return {
        key: value.detach().cpu() if torch.is_tensor(value) else value
        for key, value in state_dict.items()
    }


def _is_sparse_matrix(X: Any) -> bool:
    """Return True when X is a scipy sparse matrix."""
    return sp is not None and sp.issparse(X)


def _as_csr_float32(X: Any):
    """Convert a scipy sparse matrix to sorted CSR float32 without densifying."""
    if sp is None or not sp.issparse(X):
        raise TypeError("X is not a scipy sparse matrix.")

    X = X.tocsr(copy=False)

    if X.dtype != np.float32:
        X = X.astype(np.float32, copy=False)

    if not X.has_sorted_indices:
        X.sort_indices()

    return X


def _as_dense_numpy_float32(X: Any) -> np.ndarray:
    """Convert dense input data to a contiguous float32 numpy array."""
    if _is_sparse_matrix(X):
        raise TypeError(
            "Sparse input should be handled with _as_csr_float32; "
            "do not densify sparse matrices eagerly."
        )

    X = np.asarray(X, dtype=np.float32)

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    return np.ascontiguousarray(X, dtype=np.float32)


def _normalize_input_array(X: Any) -> ArrayLike:
    """
    Normalize X to float32 while preserving scipy sparse matrices.

    Dense arrays are returned as contiguous np.ndarray objects. Sparse matrices
    are returned as CSR float32 matrices and are densified only row-by-row when
    a mini-batch is fetched for the encoder.
    """
    if _is_sparse_matrix(X):
        X = _as_csr_float32(X)

        if X.ndim != 2:
            raise ValueError("Sparse input must be 2-dimensional.")

        return X

    return _as_dense_numpy_float32(X)


def _shape_tail(X: ArrayLike) -> Sequence[int]:
    """Return the feature shape after the sample axis."""
    if _is_sparse_matrix(X):
        return (int(X.shape[1]),)

    return tuple(int(v) for v in X.shape[1:])


def _validate_encoder_output_tensor(
    output: Any,
    expected_rows: int,
    expected_components: int,
    context: str = "Encoder",
) -> None:
    """Validate encoder output type and shape."""
    if not torch.is_tensor(output):
        raise TypeError(
            f"{context} must return a torch.Tensor. "
            f"Got {type(output)!r} instead."
        )

    if output.ndim != 2:
        raise ValueError(
            f"{context} output must be a 2D tensor with shape "
            f"(batch_size, n_components). Got shape {tuple(output.shape)}."
        )

    if int(output.shape[0]) != int(expected_rows):
        raise ValueError(
            f"{context} output batch dimension mismatch. Expected "
            f"{expected_rows}, got {int(output.shape[0])}."
        )

    if int(output.shape[1]) != int(expected_components):
        raise ValueError(
            f"{context} output dimension mismatch. Expected n_components="
            f"{expected_components}, got {int(output.shape[1])}."
        )


class _InputDataAccessor:
    """
    Mini-batch row accessor for dense or scipy sparse input data.

    Sparse input is kept as CSR and only selected rows are converted to dense
    tensors. This avoids converting the full training matrix to a dense array.
    """

    def __init__(self, data: ArrayLike, dims: Sequence[int]):
        self.data = data
        self.dims = tuple(int(v) for v in dims)
        self.is_sparse = _is_sparse_matrix(data)

        if self.is_sparse:
            self.data = _as_csr_float32(self.data)
        else:
            self.data = _as_dense_numpy_float32(self.data)

        self.n_samples = int(self.data.shape[0])

    def __len__(self) -> int:
        return self.n_samples

    def _indices_to_numpy(self, indices: Any) -> np.ndarray:
        if torch.is_tensor(indices):
            indices = indices.detach().cpu().numpy()

        indices = np.asarray(indices, dtype=np.int64).reshape(-1)

        if indices.size == 0:
            return indices

        if indices.min() < 0 or indices.max() >= self.n_samples:
            raise IndexError("Row index out of bounds while fetching input batch.")

        return indices

    def take(
        self,
        indices: Any,
        device: Optional[torch.device] = None,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        """Fetch selected rows as a dense float32 torch tensor."""
        indices_np = self._indices_to_numpy(indices)

        if self.is_sparse:
            batch = self.data[indices_np].toarray().astype(np.float32, copy=False)
        else:
            batch = np.asarray(self.data[indices_np], dtype=np.float32)

        if batch.ndim == 1:
            batch = batch.reshape(len(indices_np), -1)

        expected_flat_dim = int(np.prod(self.dims))
        actual_flat_dim = int(np.prod(batch.shape[1:]))

        if actual_flat_dim != expected_flat_dim:
            raise ValueError(
                f"Fetched batch shape {tuple(batch.shape[1:])} is incompatible "
                f"with dims={list(self.dims)}. Expected flattened size "
                f"{expected_flat_dim}, got {actual_flat_dim}."
            )

        if tuple(batch.shape[1:]) != self.dims:
            batch = batch.reshape((len(indices_np), *self.dims))

        batch = np.ascontiguousarray(batch, dtype=np.float32)
        tensor = torch.as_tensor(batch, dtype=torch.float32)

        if device is not None:
            tensor = tensor.to(device, non_blocking=non_blocking)

        return tensor


class ParametricUMAP(UMAP):
    def __init__(
        self,
        batch_size: Optional[int] = None,
        dims: Optional[Sequence[int]] = None,
        encoder: Optional[nn.Module] = None,
        optimizer_lr: float = 1e-3,
        optimizer_class=torch.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        training_epoch: int = 10,
        edge_samples_per_epoch: Optional[int] = None,
        edge_sample_with_replacement: bool = True,
        device: Optional[Union[str, torch.device]] = None,
        gradient_clip_value: Optional[float] = 4.0,
        use_lr_scheduler: bool = True,
        lr_scheduler_factor: float = 0.5,
        lr_scheduler_patience: int = 5,
        lr_scheduler_min_lr: float = 1e-7,
        repulsion_strength: float = 1.0,
        num_workers: int = 0,
        sample_buffer_size: int = 8192,
        verbose: bool = False,
        **kwargs,
    ):
        if kwargs.get("metric", None) == "precomputed":
            raise ValueError(
                "metric='precomputed' is no longer supported by this "
                "ParametricUMAP implementation. Please pass the original "
                "feature matrix X and use a non-precomputed metric."
            )

        if bool(kwargs.get("densmap", False)):
            raise ValueError(
                "densmap=True is not supported by this encoder-only "
                "ParametricUMAP implementation."
            )

        if bool(kwargs.get("output_dens", False)):
            raise ValueError(
                "output_dens=True is not supported by this encoder-only "
                "ParametricUMAP implementation."
            )

        if kwargs.get("transform_mode", "embedding") == "graph":
            raise ValueError(
                "transform_mode='graph' is not supported by this "
                "encoder-only ParametricUMAP implementation."
            )

        kwargs["random_state"] = random_state
        kwargs["verbose"] = verbose
        kwargs["densmap"] = False

        super().__init__(**kwargs)

        self.dims = list(dims) if dims is not None else None
        self.encoder = encoder
        self.batch_size = batch_size
        self.training_epoch = int(training_epoch)

        if edge_samples_per_epoch is None:
            self.edge_samples_per_epoch = None
        else:
            self.edge_samples_per_epoch = int(edge_samples_per_epoch)
            if self.edge_samples_per_epoch <= 0:
                raise ValueError("edge_samples_per_epoch must be a positive integer.")

        self.edge_sample_with_replacement = bool(edge_sample_with_replacement)

        self.parametric_model = None

        self.optimizer_class = optimizer_class
        self.optimizer_lr = float(optimizer_lr)
        self.optimizer_kwargs = dict(optimizer_kwargs or {})
        self.optimizer = None

        self.device = _select_device(device)
        self.gradient_clip_value = gradient_clip_value

        self.use_lr_scheduler = bool(use_lr_scheduler)
        self.lr_scheduler_factor = float(lr_scheduler_factor)
        self.lr_scheduler_patience = int(lr_scheduler_patience)
        self.lr_scheduler_min_lr = float(lr_scheduler_min_lr)
        self.repulsion_strength = float(repulsion_strength)

        self.num_workers = int(num_workers)
        self.sample_buffer_size = int(sample_buffer_size)
        self.verbose = bool(verbose)

        self.loss_history_ = []

        seed = _seed_from_random_state(self.random_state)
        _set_global_seed(seed)

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _prepare_input_array(self, X: Any, update_dims: bool = False) -> ArrayLike:
        """
        Normalize X to float32 and align it with self.dims.

        Dense inputs stay dense and contiguous. Sparse inputs stay CSR and are
        not converted to dense until individual mini-batches are fetched.

        If dims is None and update_dims=True, dims will be inferred from X.
        """
        X = _normalize_input_array(X)
        input_shape_tail = tuple(_shape_tail(X))

        if update_dims or self.dims is None:
            self.dims = list(input_shape_tail)

        expected_dim = int(np.prod(self.dims))
        actual_dim = int(np.prod(input_shape_tail))

        if input_shape_tail == tuple(self.dims):
            return X

        if actual_dim != expected_dim:
            raise ValueError(
                f"Input shape {input_shape_tail} is incompatible with "
                f"dims={self.dims}. Expected flattened size {expected_dim}, "
                f"got {actual_dim}."
            )

        if _is_sparse_matrix(X):
            return X

        return np.ascontiguousarray(X.reshape((len(X), *self.dims)), dtype=np.float32)

    def fit(self, X, y=None, ensure_all_finite=True, **kwargs):
        """Fit the model on the original feature matrix X."""
        return super().fit(
            X,
            y=y,
            ensure_all_finite=ensure_all_finite,
            **kwargs,
        )

    def fit_transform(self, X, y=None, ensure_all_finite=True, **kwargs):
        """Fit the model on X and return the learned embedding."""
        return super().fit_transform(
            X,
            y=y,
            ensure_all_finite=ensure_all_finite,
            **kwargs,
        )

    def transform(self, X, batch_size: Optional[int] = None):
        """Transform X into the existing embedded space using the trained encoder."""
        if self.encoder is None:
            raise ValueError("Model has not been trained or loaded yet.")

        X = self._prepare_input_array(X, update_dims=False)
        return self._batch_encode(X, batch_size=batch_size)

    def inverse_transform(self, X):
        """
        Inverse transform is intentionally unsupported.

        This class is encoder-only and does not keep a parametric decoder.
        The method is overridden so the inherited UMAP.inverse_transform is
        not used accidentally.
        """
        raise NotImplementedError(
            "inverse_transform is not supported by this encoder-only "
            "ParametricUMAP implementation."
        )

    def _define_model(self):
        """Define encoder-only UMAP model in PyTorch."""
        if self.encoder is None:
            raise ValueError("Encoder is not defined.")

        self.device = _select_device(self.device)

        self.parametric_model = UMAPModel(
            umap_loss_a=self._a,
            umap_loss_b=self._b,
            negative_sample_rate=self.negative_sample_rate,
            repulsion_strength=self.repulsion_strength,
            n_components=self.n_components,
            encoder=self.encoder,
        ).to(self.device)

        self.encoder = self.parametric_model.encoder

    def _build_optimizer(self):
        if self.parametric_model is None:
            raise ValueError("parametric_model has not been initialized.")

        try:
            return self.optimizer_class(
                self.parametric_model.parameters(),
                lr=self.optimizer_lr,
                **self.optimizer_kwargs,
            )
        except TypeError as exc:
            raise TypeError(
                "Failed to initialize optimizer. If your optimizer requires "
                "extra arguments, pass them through optimizer_kwargs."
            ) from exc

    def _validate_encoder_with_sample(self, data_accessor: _InputDataAccessor) -> None:
        """Run a small forward pass and check encoder output dimensionality."""
        if self.encoder is None:
            raise ValueError("Encoder is not available.")

        if len(data_accessor) == 0:
            return

        sample_count = min(2, len(data_accessor))
        sample_indices = np.arange(sample_count, dtype=np.int64)
        sample_x = data_accessor.take(
            sample_indices,
            device=self.device,
            non_blocking=self.device.type == "cuda",
        )

        was_training = self.encoder.training
        self.encoder.eval()

        with torch.no_grad():
            output = self.encoder(sample_x)

        _validate_encoder_output_tensor(
            output=output,
            expected_rows=sample_count,
            expected_components=int(self.n_components),
            context="Encoder validation",
        )

        if was_training:
            self.encoder.train()

    def _fit_embed_data(
        self,
        X,
        n_epochs,
        init,
        random_state,
        landmark_positions=None,
        **kwargs,
    ):
        """
        Called internally by UMAP.

        This implementation trains a PyTorch encoder on UMAP graph edges and
        returns the learned embedding.
        """
        X = self._prepare_input_array(X, update_dims=True)
        data_accessor = _InputDataAccessor(X, dims=self.dims)

        (
            edge_loader,
            self.batch_size,
            n_sampled_edges,
            head,
            tail,
            self.edge_weight,
        ) = construct_edge_dataset(
            graph_=self.graph_,
            n_epochs=n_epochs,
            batch_size=self.batch_size,
            negative_sample_rate=self.negative_sample_rate,
            n_vertices=len(data_accessor),
            random_state=random_state,
            num_workers=self.num_workers,
            sample_buffer_size=self.sample_buffer_size,
            edge_samples_per_epoch=self.edge_samples_per_epoch,
            edge_sample_with_replacement=self.edge_sample_with_replacement,
        )

        self._log(f"Input shape: {X.shape}")
        self._log(f"Graph head size: {head.shape}, tail size: {tail.shape}")
        self._log(f"Sampled edge pairs per training epoch: {n_sampled_edges}")
        if self.edge_samples_per_epoch is not None:
            self._log(
                "Fixed edge_samples_per_epoch is enabled: "
                f"{self.edge_samples_per_epoch}"
            )
        self._log(f"Batch size: {self.batch_size}")
        self._log(f"Negative sample rate: {int(self.negative_sample_rate)}")
        self._log(f"Repulsion strength: {float(self.repulsion_strength)}")

        if self.parametric_model is None:
            self.encoder = prepare_encoder(
                encoder=self.encoder,
                n_components=self.n_components,
                dims=self.dims,
            )
            self._define_model()
            self._log("Neural network prepared.")
        else:
            self.parametric_model.to(self.device)
            self.encoder = self.parametric_model.encoder

        self._validate_encoder_with_sample(data_accessor)
        self.optimizer = self._build_optimizer()

        scheduler = None
        if self.use_lr_scheduler:
            scheduler = lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=self.lr_scheduler_factor,
                patience=self.lr_scheduler_patience,
                threshold=1e-6,
                min_lr=self.lr_scheduler_min_lr,
            )

        self.parametric_model.train()
        self.loss_history_ = []

        self._log("Start training.")

        for epoch in range(self.training_epoch):
            if hasattr(edge_loader.dataset, "set_epoch"):
                edge_loader.dataset.set_epoch(epoch)

            total_loss = 0.0
            num_batches = 0

            for batch_data in edge_loader:
                to_x = data_accessor.take(
                    batch_data["to_index"],
                    device=self.device,
                    non_blocking=self.device.type == "cuda",
                )
                from_x = data_accessor.take(
                    batch_data["from_index"],
                    device=self.device,
                    non_blocking=self.device.type == "cuda",
                )

                batch_inputs = {
                    "to_x": to_x,
                    "from_x": from_x,
                }

                if int(self.negative_sample_rate) > 0:
                    negative_indices = batch_data["negative_indices"].reshape(-1)
                    negative_x = data_accessor.take(
                        negative_indices,
                        device=self.device,
                        non_blocking=self.device.type == "cuda",
                    )
                    batch_inputs["negative_x"] = negative_x

                loss = self.parametric_model.compute_loss(batch_inputs)

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss encountered at epoch {epoch + 1}."
                    )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()

                if self.gradient_clip_value is not None:
                    torch.nn.utils.clip_grad_value_(
                        self.parametric_model.parameters(),
                        clip_value=float(self.gradient_clip_value),
                    )

                self.optimizer.step()

                total_loss += float(loss.detach().cpu())
                num_batches += 1

            avg_loss = total_loss / max(1, num_batches)
            self.loss_history_.append(avg_loss)

            if scheduler is not None:
                scheduler.step(avg_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]

            self._log(
                f"Epoch {epoch + 1}/{self.training_epoch} | "
                f"avg_loss={avg_loss:.6f} | lr={current_lr:.8g}"
            )

        self.parametric_model.eval()

        embedding = self._batch_encode(X, batch_size=self.batch_size)

        return embedding, {}

    def _batch_encode(self, X: ArrayLike, batch_size: Optional[int] = None) -> np.ndarray:
        """Encode X by mini-batch, preserving sparse inputs until row fetch."""
        if self.encoder is None:
            raise ValueError("Encoder is not available.")

        X = self._prepare_input_array(X, update_dims=False)
        data_accessor = _InputDataAccessor(X, dims=self.dims)

        if len(data_accessor) == 0:
            return np.empty((0, int(self.n_components)), dtype=np.float32)

        batch_size = int(batch_size or self.batch_size or 1024)
        batch_size = max(1, batch_size)

        index_tensor = torch.arange(len(data_accessor), dtype=torch.long)

        loader = torch.utils.data.DataLoader(
            index_tensor,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
            drop_last=False,
        )

        self.encoder.eval()
        output_list = []

        with torch.no_grad():
            for batch_indices in loader:
                batch_x = data_accessor.take(
                    batch_indices,
                    device=self.device,
                    non_blocking=self.device.type == "cuda",
                )

                embedding = self.encoder(batch_x)

                _validate_encoder_output_tensor(
                    output=embedding,
                    expected_rows=int(batch_x.shape[0]),
                    expected_components=int(self.n_components),
                    context="Encoder",
                )

                output_list.append(embedding.detach().cpu().numpy())

        return np.concatenate(output_list, axis=0).astype(np.float32, copy=False)

    def __getstate__(self):
        excluded_keys = {
            "optimizer",
            "encoder",
            "parametric_model",
        }

        state = {}

        for key, value in self.__dict__.items():
            if key in excluded_keys:
                continue

            if should_pickle(key, value):
                state[key] = value

        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

        self.optimizer = None
        self.encoder = None
        self.parametric_model = None

        if not hasattr(self, "device"):
            self.device = _select_device(None)
        else:
            self.device = _select_device(self.device)

        if not hasattr(self, "repulsion_strength"):
            self.repulsion_strength = 1.0

    def save(self, save_location: str, verbose: bool = True, exclude_raw_data: bool = False):
        """
        Save the ParametricUMAP object and PyTorch weights.

        Files saved:
        - model.pkl
        - encoder.pth
        - parametric_model.pth
        """
        os.makedirs(save_location, exist_ok=True)

        if self.encoder is not None:
            encoder_output = os.path.join(save_location, "encoder.pth")
            torch.save(_state_dict_to_cpu(self.encoder.state_dict()), encoder_output)

            if verbose:
                print(f"PyTorch encoder model saved to {encoder_output}")

        if self.parametric_model is not None:
            parametric_model_output = os.path.join(
                save_location,
                "parametric_model.pth",
            )
            torch.save(
                _state_dict_to_cpu(self.parametric_model.state_dict()),
                parametric_model_output,
            )

            if verbose:
                print(f"PyTorch full model saved to {parametric_model_output}")

        raw_data = {}

        try:
            if exclude_raw_data:
                if hasattr(self, "_raw_data"):
                    raw_data["root"] = self._raw_data
                    del self._raw_data

                if hasattr(self, "knn_search_index") and hasattr(
                    self.knn_search_index,
                    "_raw_data",
                ):
                    raw_data["knn"] = self.knn_search_index._raw_data
                    del self.knn_search_index._raw_data

            with catch_warnings():
                filterwarnings("ignore")

                model_output = os.path.join(save_location, "model.pkl")

                with open(model_output, "wb") as output:
                    pickle.dump(self, output, pickle.HIGHEST_PROTOCOL)

            if verbose:
                print(f"Pickle of ParametricUMAP model saved to {model_output}")

        finally:
            if exclude_raw_data:
                if "root" in raw_data:
                    self._raw_data = raw_data["root"]

                if "knn" in raw_data:
                    self.knn_search_index._raw_data = raw_data["knn"]

    def to_ONNX(self, save_location: str):
        """Export trained encoder to ONNX."""
        if self.encoder is None:
            raise ValueError("Model has not been trained or loaded. Cannot export ONNX.")

        directory = os.path.dirname(os.path.abspath(save_location))
        os.makedirs(directory, exist_ok=True)

        device = next(self.encoder.parameters()).device

        if self.dims is not None:
            dummy_input_shape = (1, *self.dims)
        else:
            dummy_input_shape = None

            for module in self.encoder.modules():
                if isinstance(module, nn.Linear):
                    dummy_input_shape = (1, module.in_features)
                    break

            if dummy_input_shape is None:
                raise ValueError(
                    "Cannot infer input shape for ONNX export. "
                    "Please set dims manually."
                )

        dummy_input = torch.randn(*dummy_input_shape, device=device)

        self.encoder.eval()

        with torch.no_grad():
            dummy_output = self.encoder(dummy_input)

        _validate_encoder_output_tensor(
            output=dummy_output,
            expected_rows=1,
            expected_components=int(self.n_components),
            context="Encoder ONNX validation",
        )

        return torch.onnx.export(
            self.encoder,
            dummy_input,
            save_location,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"},
            },
        )


def get_graph_elements(graph_, n_epochs):
    """
    Extract UMAP graph edges and convert edge weights into sampling counts.

    The graph is processed in sparse COO form without densifying. Filtering is
    performed with boolean masks on the non-zero entries, which is cheaper than
    mutating the sparse graph and calling eliminate_zeros on very large graphs.
    """
    if sp is None or not sp.issparse(graph_):
        raise TypeError("UMAP graph must be a scipy sparse matrix.")

    if isinstance(n_epochs, (list, tuple, np.ndarray)):
        raise ValueError(
            "List-valued n_epochs is not supported by this encoder-only "
            "ParametricUMAP implementation."
        )

    if n_epochs is None:
        if graph_.shape[0] <= 10000:
            n_epochs = 500
        else:
            n_epochs = 200

    n_epochs = int(n_epochs)

    if n_epochs <= 0:
        raise ValueError("n_epochs must be a positive integer.")

    graph = graph_.tocoo(copy=False)
    graph.sum_duplicates()

    n_vertices = int(graph.shape[0])

    if graph.data.size == 0:
        raise ValueError("UMAP graph has no non-zero edges.")

    data = np.asarray(graph.data, dtype=np.float32)
    max_weight = float(data.max())

    if max_weight <= 0:
        raise ValueError("UMAP graph contains no positive edge weights.")

    threshold = max_weight / float(n_epochs)
    valid_mask = data >= threshold

    if not np.any(valid_mask):
        raise ValueError(
            "All graph edges were removed by the sampling threshold. "
            "Try increasing n_epochs."
        )

    head = np.asarray(graph.row[valid_mask], dtype=np.int64)
    tail = np.asarray(graph.col[valid_mask], dtype=np.int64)
    weight = np.asarray(data[valid_mask], dtype=np.float32)
    samples_per_edge = np.floor(n_epochs * weight).astype(np.int64)

    positive_mask = samples_per_edge > 0

    head = head[positive_mask]
    tail = tail[positive_mask]
    weight = weight[positive_mask]
    samples_per_edge = samples_per_edge[positive_mask]

    if samples_per_edge.size == 0 or int(samples_per_edge.sum()) == 0:
        raise ValueError(
            "No edges are available for training. "
            "Try increasing n_epochs or checking the UMAP graph."
        )

    filtered_graph = sp.coo_matrix(
        (weight, (head, tail)),
        shape=graph.shape,
        dtype=np.float32,
    )

    return filtered_graph, samples_per_edge, head, tail, weight, n_vertices


def prepare_encoder(encoder, n_components, dims):
    """
    Prepare default encoder if user does not provide one.
    """
    if dims is None:
        raise ValueError("dims must be known before preparing the encoder.")

    input_dim = int(np.prod(dims))

    if encoder is None:
        encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.ReLU(),
            nn.Linear(100, 100),
            nn.ReLU(),
            nn.Linear(100, int(n_components)),
        )

    return encoder


class UMAPEdgeDataset(torch.utils.data.IterableDataset):
    """
    Lazily samples UMAP graph edge indices and all-dataset negative indices.

    This avoids materializing large arrays like:
        np.repeat(head, samples_per_edge)
        np.repeat(tail, samples_per_edge)

    It also avoids storing the full input matrix inside worker processes. The
    dataset yields row indices only; rows are fetched in the main training loop.
    Positive edges are sampled with replacement, weighted by samples_per_edge.
    Negative samples are drawn uniformly from all points in the dataset.
    """

    def __init__(
        self,
        edges_to,
        edges_from,
        samples_per_edge,
        n_vertices: int,
        negative_sample_rate: int = 5,
        random_state: Optional[int] = None,
        sample_buffer_size: int = 8192,
        edge_weight: Optional[np.ndarray] = None,
        edge_samples_per_epoch: Optional[int] = None,
        edge_sample_with_replacement: bool = True,
    ):
        super().__init__()

        self.edges_to = np.asarray(edges_to, dtype=np.int64)
        self.edges_from = np.asarray(edges_from, dtype=np.int64)
        self.samples_per_edge = np.asarray(samples_per_edge, dtype=np.int64)
        self.n_vertices = int(n_vertices)
        self.negative_sample_rate = max(0, int(negative_sample_rate))

        if self.n_vertices <= 0:
            raise ValueError("n_vertices must be positive.")

        if not (
            len(self.edges_to)
            == len(self.edges_from)
            == len(self.samples_per_edge)
        ):
            raise ValueError(
                "edges_to, edges_from and samples_per_edge must have the same length."
            )

        valid_mask = self.samples_per_edge > 0

        self.edges_to = self.edges_to[valid_mask]
        self.edges_from = self.edges_from[valid_mask]
        self.samples_per_edge = self.samples_per_edge[valid_mask]

        if len(self.samples_per_edge) == 0:
            raise ValueError("No positive edge samples are available.")

        if self.edges_to.min() < 0 or self.edges_from.min() < 0:
            raise ValueError("Graph edge indices must be non-negative.")

        if self.edges_to.max() >= self.n_vertices or self.edges_from.max() >= self.n_vertices:
            raise ValueError("Graph edge indices exceed n_vertices.")

        if edge_weight is None:
            sampling_weight = self.samples_per_edge.astype(np.float64)
        else:
            sampling_weight = np.asarray(edge_weight, dtype=np.float64)

        if len(sampling_weight) != len(self.edges_to):
            raise ValueError("edge_weight must have the same length as edges.")

        if np.any(sampling_weight < 0) or float(sampling_weight.sum()) <= 0.0:
            raise ValueError(
                "edge sampling weights must be non-negative and sum to a "
                "positive value."
            )

        self.probabilities = sampling_weight / float(sampling_weight.sum())
        self.available_edges = int(len(self.edges_to))
        self.edge_sample_with_replacement = bool(edge_sample_with_replacement)

        if edge_samples_per_epoch is None:
            self.total_samples = int(self.samples_per_edge.sum())
        else:
            self.total_samples = int(edge_samples_per_epoch)

            if self.total_samples <= 0:
                raise ValueError("edge_samples_per_epoch must be positive.")

            if (
                not self.edge_sample_with_replacement
                and self.total_samples > self.available_edges
            ):
                raise ValueError(
                    "edge_samples_per_epoch cannot exceed the number of "
                    "available edges when edge_sample_with_replacement=False."
                )

        self.random_state = random_state
        self.sample_buffer_size = max(1, int(sample_buffer_size))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self):
        return self.total_samples

    def _make_rng(self, worker_id: int = 0):
        if self.random_state is None:
            return np.random.default_rng()

        seed = (
            int(self.random_state)
            + 1000003 * int(self.epoch)
            + 9176 * int(worker_id)
        ) % (2**32)

        return np.random.default_rng(seed)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()

        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        per_worker = int(np.ceil(self.total_samples / num_workers))
        start = worker_id * per_worker
        end = min(start + per_worker, self.total_samples)
        count = max(0, end - start)

        rng = self._make_rng(worker_id)

        if count == 0:
            return

        if self.edge_sample_with_replacement:
            remaining = count

            while remaining > 0:
                chunk_size = min(remaining, self.sample_buffer_size)

                edge_indices = rng.choice(
                    len(self.edges_to),
                    size=chunk_size,
                    replace=True,
                    p=self.probabilities,
                )

                if self.negative_sample_rate > 0:
                    negative_indices = rng.integers(
                        low=0,
                        high=self.n_vertices,
                        size=(chunk_size, self.negative_sample_rate),
                        dtype=np.int64,
                    )
                else:
                    negative_indices = np.empty((chunk_size, 0), dtype=np.int64)

                for offset, edge_idx in enumerate(edge_indices):
                    idx_to = int(self.edges_to[edge_idx])
                    idx_from = int(self.edges_from[edge_idx])

                    yield {
                        "to_index": np.int64(idx_to),
                        "from_index": np.int64(idx_from),
                        "negative_indices": negative_indices[offset],
                    }

                remaining -= chunk_size

            return

        # For sampling without replacement, every worker constructs the same
        # global weighted sample for this training epoch and then consumes only
        # its own slice. This avoids duplicate positive edges across workers.
        edge_rng = self._make_rng(worker_id=0)
        edge_indices_global = edge_rng.choice(
            len(self.edges_to),
            size=self.total_samples,
            replace=False,
            p=self.probabilities,
        )
        edge_indices_all = edge_indices_global[start:end]

        position = 0

        while position < count:
            chunk_size = min(count - position, self.sample_buffer_size)
            edge_indices = edge_indices_all[position : position + chunk_size]

            if self.negative_sample_rate > 0:
                negative_indices = rng.integers(
                    low=0,
                    high=self.n_vertices,
                    size=(chunk_size, self.negative_sample_rate),
                    dtype=np.int64,
                )
            else:
                negative_indices = np.empty((chunk_size, 0), dtype=np.int64)

            for offset, edge_idx in enumerate(edge_indices):
                idx_to = int(self.edges_to[edge_idx])
                idx_from = int(self.edges_from[edge_idx])

                yield {
                    "to_index": np.int64(idx_to),
                    "from_index": np.int64(idx_from),
                    "negative_indices": negative_indices[offset],
                }

            position += chunk_size


def construct_edge_dataset(
    graph_,
    n_epochs,
    batch_size,
    negative_sample_rate: int,
    n_vertices: int,
    random_state=None,
    num_workers: int = 0,
    sample_buffer_size: int = 8192,
    edge_samples_per_epoch: Optional[int] = None,
    edge_sample_with_replacement: bool = True,
):
    (
        _,
        samples_per_edge,
        head,
        tail,
        weight,
        graph_n_vertices,
    ) = get_graph_elements(
        graph_,
        n_epochs,
    )

    if int(graph_n_vertices) != int(n_vertices):
        raise ValueError(
            f"Graph vertex count ({graph_n_vertices}) does not match "
            f"input sample count ({n_vertices})."
        )

    if batch_size is None:
        batch_size = int(min(n_vertices, 1000))

    batch_size = max(1, int(batch_size))

    seed = _seed_from_random_state(random_state)

    dataset = UMAPEdgeDataset(
        edges_to=head,
        edges_from=tail,
        samples_per_edge=samples_per_edge,
        n_vertices=n_vertices,
        negative_sample_rate=negative_sample_rate,
        random_state=seed,
        sample_buffer_size=sample_buffer_size,
        edge_weight=weight,
        edge_samples_per_epoch=edge_samples_per_epoch,
        edge_sample_with_replacement=edge_sample_with_replacement,
    )

    dataloader_kwargs = {}

    if int(num_workers) > 0:
        dataloader_kwargs["prefetch_factor"] = 2

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        **dataloader_kwargs,
    )

    return dataloader, batch_size, len(dataset), head, tail, weight


def should_pickle(key, val):
    """
    Check whether an attribute should be included in the pickle.
    """
    if isinstance(val, (nn.Module, torch.optim.Optimizer)):
        return False

    try:
        pickle.dumps(val, protocol=pickle.HIGHEST_PROTOCOL)

    except (
        pickle.PicklingError,
        TypeError,
        OverflowError,
        AttributeError,
    ) as e:
        warn(f"Did not pickle {key}: {e}")
        return False

    except ValueError as e:
        warn(f"Failed at pickling {key}: {val} due to {e}")
        return False

    except Exception as e:
        warn(f"Did not pickle {key} due to generic error: {e}")
        return False

    return True


def load_ParametricUMAP(
    save_location,
    encoder=None,
    verbose=True,
    device: Optional[Union[str, torch.device]] = None,
):
    """
    Load a simplified ParametricUMAP model.

    If you used a custom encoder architecture, pass the same architecture
    through the encoder argument before loading weights.
    """
    model_output = os.path.join(save_location, "model.pkl")

    with open(model_output, "rb") as f:
        model = pickle.load(f)

    if verbose:
        print(f"Pickle of ParametricUMAP model loaded from {model_output}")

    model.device = _select_device(device or getattr(model, "device", None))

    if not hasattr(model, "repulsion_strength"):
        model.repulsion_strength = 1.0

    if getattr(model, "metric", None) == "precomputed":
        raise ValueError(
            "Loaded model uses metric='precomputed', which is no longer "
            "supported by this implementation."
        )

    if bool(getattr(model, "densmap", False)):
        raise ValueError(
            "Loaded model was saved with densmap=True, which is not supported "
            "by this implementation."
        )

    if bool(getattr(model, "output_dens", False)):
        raise ValueError(
            "Loaded model was saved with output_dens=True, which is not "
            "supported by this implementation."
        )

    if getattr(model, "transform_mode", "embedding") == "graph":
        raise ValueError(
            "Loaded model was saved with transform_mode='graph', which is not "
            "supported by this implementation."
        )

    model.encoder = prepare_encoder(
        encoder=encoder,
        n_components=model.n_components,
        dims=model.dims,
    )

    encoder_output = os.path.join(save_location, "encoder.pth")

    if os.path.exists(encoder_output):
        state_dict = torch.load(encoder_output, map_location=model.device)
        model.encoder.load_state_dict(state_dict)
        model.encoder.to(model.device)

        if verbose:
            print(f"PyTorch encoder model loaded from {encoder_output}")
    else:
        warn(
            f"Encoder weights not found at {encoder_output}. "
            "Model encoder remains initialized but untrained."
        )

    model._define_model()

    parametric_model_output = os.path.join(save_location, "parametric_model.pth")

    if os.path.exists(parametric_model_output):
        state_dict = torch.load(parametric_model_output, map_location=model.device)
        model.parametric_model.load_state_dict(state_dict)
        model.parametric_model.to(model.device)
        model.encoder = model.parametric_model.encoder

        if verbose:
            print(f"PyTorch full model loaded from {parametric_model_output}")

    model.parametric_model.eval()
    model.encoder.eval()

    return model


class UMAPModel(nn.Module):
    def __init__(
        self,
        umap_loss_a,
        umap_loss_b,
        negative_sample_rate,
        repulsion_strength,
        n_components,
        encoder,
    ):
        super().__init__()

        self.encoder = encoder
        self.negative_sample_rate = int(negative_sample_rate)
        self.repulsion_strength = float(repulsion_strength)
        self.n_components = int(n_components)
        self.umap_loss_a = float(umap_loss_a)
        self.umap_loss_b = float(umap_loss_b)

    def forward(self, inputs):
        to_x = inputs["to_x"]
        from_x = inputs["from_x"]
        negative_x = inputs.get("negative_x", None)

        batch_size = int(to_x.shape[0])
        k = max(0, int(self.negative_sample_rate))

        combined_parts = [to_x, from_x]

        if k > 0:
            if negative_x is None:
                raise ValueError(
                    "negative_x must be supplied when negative_sample_rate > 0."
                )

            expected_negative_rows = batch_size * k

            if int(negative_x.shape[0]) != expected_negative_rows:
                raise ValueError(
                    f"negative_x has {int(negative_x.shape[0])} rows, expected "
                    f"{expected_negative_rows} for batch_size={batch_size} and "
                    f"negative_sample_rate={k}."
                )

            combined_parts.append(negative_x)

        combined_x = torch.cat(combined_parts, dim=0)
        combined_emb = self.encoder(combined_x)

        _validate_encoder_output_tensor(
            output=combined_emb,
            expected_rows=int(combined_x.shape[0]),
            expected_components=self.n_components,
            context="Encoder inside UMAPModel",
        )

        embedding_to = combined_emb[:batch_size]
        embedding_from = combined_emb[batch_size : batch_size * 2]

        result = {
            "embedding_to": embedding_to,
            "embedding_from": embedding_from,
        }

        if k > 0:
            embedding_neg = combined_emb[batch_size * 2 :]
            embedding_neg = embedding_neg.reshape(batch_size, k, self.n_components)
            result["embedding_neg"] = embedding_neg

        return result

    def compute_loss(self, inputs):
        y_pred = self.forward(inputs)
        return self._umap_loss(y_pred)

    def _low_dim_probability(self, dist_squared: torch.Tensor) -> torch.Tensor:
        """
        Compute UMAP's low-dimensional membership probability.

        q_ij = 1 / (1 + a * ||y_i - y_j||^(2b))

        The input is squared Euclidean distance, so dist_squared ** b is used.
        A small clamp avoids undefined gradients and log(0) at exactly zero
        distance without changing the large-distance behavior.
        """
        dist_squared = torch.clamp(dist_squared, min=1e-12)
        return 1.0 / (
            1.0 + self.umap_loss_a * dist_squared.pow(self.umap_loss_b)
        )

    def _umap_loss(self, y_pred):
        """
        Binary cross-entropy form of UMAP's fuzzy set objective.

        Positive graph edges have target 1 and negative samples have target 0.
        This expression is equivalent to:
            -log(q_ij) for positive pairs
            -log(1 - q_ij) for negative pairs
        where q_ij is UMAP's low-dimensional membership probability.
        """
        embedding_to = y_pred["embedding_to"]
        embedding_from = y_pred["embedding_from"]

        batch_size = int(embedding_to.shape[0])
        k = max(0, int(self.negative_sample_rate))
        eps = torch.finfo(embedding_to.dtype).eps

        dist_squared_pos = torch.sum(
            (embedding_to - embedding_from) ** 2,
            dim=1,
        )

        prob_pos = self._low_dim_probability(dist_squared_pos)
        attraction_loss = -torch.log(torch.clamp(prob_pos, min=eps, max=1.0))

        if k > 0:
            if "embedding_neg" not in y_pred:
                raise ValueError(
                    "embedding_neg is required when negative_sample_rate > 0."
                )

            embedding_neg = y_pred["embedding_neg"]
            embedding_to_neg = embedding_to[:, None, :].expand(-1, k, -1)

            dist_squared_neg = torch.sum(
                (embedding_to_neg - embedding_neg) ** 2,
                dim=2,
            )

            prob_neg = self._low_dim_probability(dist_squared_neg)
            repellant_loss = (
                -torch.log(torch.clamp(1.0 - prob_neg, min=eps, max=1.0))
                * self.repulsion_strength
            )

            total_loss = attraction_loss.sum() + repellant_loss.sum()
            normalizer = batch_size * (1 + k)
        else:
            total_loss = attraction_loss.sum()
            normalizer = batch_size

        return total_loss / max(1, normalizer)