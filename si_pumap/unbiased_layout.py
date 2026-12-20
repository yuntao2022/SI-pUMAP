"""Stochastic optimization of the weighted UMAP cross-entropy."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _PairLoss(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.log_a = math.log(a)
        self.b = b

    def forward(self, differences, attractive):
        squared_distance = differences.square().sum(dim=1).clamp_min(1e-12)
        log_odds = self.log_a + self.b * squared_distance.log()
        return F.softplus(torch.where(attractive, log_odds, -log_odds))


def parallel_module(module, gpu_ids):
    """Shard a module's leading batch dimension across selected CUDA devices."""
    if len(gpu_ids) > 1:
        return nn.DataParallel(module, device_ids=gpu_ids)
    return module


def optimize_weighted_layout(
    graph,
    initial,
    *,
    a,
    b,
    random_state,
    device,
    gpu_ids=(),
    epochs=100,
    learning_rate=0.05,
    batch_size=4096,
    negative_sample_rate=5,
    repulsion_strength=1.0,
    samples_per_epoch=None,
):
    """Optimize a Euclidean layout using an unbiased minibatch gradient.

    Over the N = n(n-1) ordered non-self pairs, let w be a fuzzy membership,
    S = sum(w) and q = 1 / (1 + a * squared_distance ** b). Sample attraction
    pairs proportional to w and multiply their mean -log(q) by S/N.
    Independently sample uniform non-self pairs and average
    (1-w) * -log(1-q) for repulsion. Absent sparse edges have w=0.
    Thus every term has its original weight in expectation. The distance
    floor regularizes the logarithm at coincident points. Adam updates the
    coordinates using this gradient.
    """
    if epochs == 0:
        return initial.copy(), []
    if negative_sample_rate < 1:
        raise ValueError("The weighted layout requires negative_sample_rate >= 1.")
    if a <= 0 or b <= 0:
        raise ValueError("The weighted layout requires positive a and b.")

    csr = graph.tocsr(copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    edges = csr.tocoo()
    n = csr.shape[0]
    keep = (edges.row != edges.col) & (edges.data > 0)
    weights = edges.data[keep]
    if not len(weights):
        raise ValueError("The fuzzy graph must have positive off-diagonal edges.")

    # searchsorted on sorted linearized indices gives sparse membership lookup.
    # MPS lacks the float64 CDF used for accurate draws on large graphs.
    sampling_device = torch.device("cpu") if device.type == "mps" else device
    edge_keys = edges.row[keep].astype(np.int64) * n + edges.col[keep]
    keys = torch.as_tensor(edge_keys, device=sampling_device)
    membership = torch.as_tensor(weights, device=sampling_device)
    cdf = torch.as_tensor(np.cumsum(weights, dtype=np.float64), device=sampling_device)
    mass_scale = float(cdf[-1]) / (n * (n - 1))
    generator = torch.Generator(device=sampling_device)
    generator.manual_seed(int(random_state.randint(0, 2**31)))

    coordinates = nn.Parameter(torch.tensor(initial, dtype=torch.float32, device=device))
    loss_fn = parallel_module(_PairLoss(a, b), gpu_ids)
    optimizer = torch.optim.Adam([coordinates], lr=learning_rate)
    samples = samples_per_epoch or min(len(weights), 131_072)
    history = []

    for _ in range(epochs):
        total = torch.zeros((), device=device)
        for start in range(0, samples, batch_size):
            count = min(batch_size, samples - start)
            draws = torch.rand(
                count, generator=generator, device=sampling_device, dtype=cdf.dtype
            ) * cdf[-1]
            positive_keys = keys[torch.searchsorted(cdf, draws, right=True)]

            neg_count = count * negative_sample_rate
            # Decode a uniform integer into one of the n(n-1) admissible pairs.
            flat = torch.randint(
                n * (n - 1), (neg_count,), generator=generator, device=sampling_device
            )
            row, col = flat // (n - 1), flat % (n - 1)
            negative_keys = row * n + col + (col >= row)
            slots = torch.searchsorted(keys, negative_keys).clamp_max(len(keys) - 1)
            complement = 1 - membership[slots] * (keys[slots] == negative_keys)

            pairs = torch.cat((positive_keys, negative_keys)).to(device)
            attractive = torch.arange(len(pairs), device=device) < count
            losses = loss_fn(
                coordinates[pairs // n] - coordinates[pairs % n], attractive
            )
            loss = mass_scale * losses[:count].mean() + repulsion_strength * (
                losses[count:] * complement.to(device)
            ).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * count

        mean = float(total) / samples
        if not math.isfinite(mean):
            raise FloatingPointError("The weighted UMAP layout loss became non-finite.")
        history.append(mean)

    return coordinates.detach().cpu().numpy(), history
