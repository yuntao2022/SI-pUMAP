"""Frozen PbTiO3 splits, common normalization, and scalar CV utilities."""

import copy
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn


def load_case(dataset, case):
    raw, labels = dataset["features"], dataset["labels"]
    subsets = dataset["subsets"]
    fit, validation, test = (
        subsets[key] for key in (case["subset"], "validation", "test")
    )
    if raw.ndim != 2 or raw.shape[1] != 24 or raw.shape[:1] != labels.shape:
        raise ValueError("Expected one label per row of a 24-column feature matrix")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected only domain labels 0 and 1")
    seen = np.zeros(len(raw), dtype=bool)
    for indices in (fit, validation, test):
        if (
            indices.ndim != 1
            or not len(indices)
            or not np.issubdtype(indices.dtype, np.integer)
            or indices.min() < 0
            or indices.max() >= len(raw)
            or len(np.unique(indices)) != len(indices)
            or seen[indices].any()
        ):
            raise ValueError("Split indices must be valid, unique and disjoint")
        seen[indices] = True
    counts = tuple(np.bincount(labels[fit], minlength=2))
    if counts != (case["n_majority"], case["n_minority"]) or len(fit) != case["n_fit"]:
        raise ValueError(
            f"Training counts disagree with cases.json for {case['subset']}"
        )
    frame = dataset["metadata"]["frame_index"]
    fit_frames = np.unique(frame[fit])
    validation_frames = np.unique(frame[validation])
    test_frames = np.unique(frame[test])
    if (
        np.intersect1d(fit_frames, validation_frames).size
        or np.intersect1d(fit_frames, test_frames).size
        or np.intersect1d(validation_frames, test_frames).size
    ):
        raise ValueError("A source frame appears in more than one split")
    fit_raw = raw[fit]
    mean = fit_raw.mean(axis=0)
    scale = float(np.sqrt(np.mean((fit_raw - mean) ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training RMS")
    x = np.asarray((raw - mean) / scale, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature values")
    return SimpleNamespace(
        case=case,
        raw=raw,
        x=x,
        mean=mean,
        scale=scale,
        labels=labels,
        fit=fit,
        validation=validation,
        test=test,
    )


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False


def mlp(widths):
    layers = []
    for i, (left, right) in enumerate(zip(widths[:-1], widths[1:])):
        last = i == len(widths) - 2
        layer = nn.Linear(left, right)
        gain = 1.0 if last else nn.init.calculate_gain("tanh")
        nn.init.xavier_normal_(layer.weight, gain=gain)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if not last:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def full_batch_step(model, optimizer, batch_loss, n_rows, batch_size):
    """Accumulate the full-data mean gradient before one optimizer update."""
    optimizer.zero_grad(set_to_none=True)
    total = None
    for start in range(0, n_rows, batch_size):
        stop = min(start + batch_size, n_rows)
        loss = batch_loss(slice(start, stop)) * ((stop - start) / n_rows)
        loss.backward()
        total = loss.detach() if total is None else total + loss.detach()
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite training loss")
    nn.utils.clip_grad_norm_(model.parameters(), 4.0, error_if_nonfinite=True)
    optimizer.step()
    return float(total)


def predict(model, x, device, batch_size=4096):
    was_training = model.training
    model.eval()
    with torch.no_grad():
        result = np.concatenate(
            [
                model(torch.from_numpy(x[start : start + batch_size]).to(device))
                .cpu()
                .numpy()
                for start in range(0, len(x), batch_size)
            ]
        )
    model.train(was_training)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite encoder output")
    return result


class FeatureCV(nn.Module):
    def __init__(self, encoder, mean, scale):
        super().__init__()
        self.encoder = copy.deepcopy(encoder).cpu().double().eval()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float64))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float64))

    def forward(self, raw):
        return self.encoder((raw - self.mean) / self.scale)


def save_cv(out, encoder, data):
    model = FeatureCV(encoder, data.mean, data.scale).eval()
    example = torch.tensor(np.array(data.raw[:2]), dtype=torch.float64)
    torch.jit.trace(model, example).save(str(out / "feature_cv.pt"))


def scores(data, embedding):
    z = embedding[:, 0]
    validation_auc = float(
        roc_auc_score(data.labels[data.validation], z[data.validation])
    )
    sign = 1 if validation_auc >= 0.5 else -1
    return {
        "auc_sign_from_validation": sign,
        "validation_auroc": validation_auc if sign == 1 else 1 - validation_auc,
        "test_auroc": float(roc_auc_score(data.labels[data.test], sign * z[data.test])),
    }
