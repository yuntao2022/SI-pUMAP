"""One-component PCA and four tanh autoencoder candidates."""

import copy
import math

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from torch import nn

from common import full_batch_step, mlp, predict, save_cv, seed_everything


class Autoencoder(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        widths = [width, *hidden, 1]
        self.encoder = mlp(widths)
        self.decoder = mlp(widths[::-1])

    def forward(self, x):
        return self.decoder(self.encoder(x))


def fit_pca(data, out):
    model = PCA(n_components=1, svd_solver="full").fit(data.x[data.fit])
    embedding = model.transform(data.x)
    encoder = nn.Linear(data.x.shape[1], 1).double()
    with torch.no_grad():
        encoder.weight.copy_(torch.as_tensor(model.components_, dtype=torch.float64))
        encoder.bias.copy_(
            -torch.as_tensor(model.components_ @ model.mean_, dtype=torch.float64)
        )
    save_cv(out, encoder, data)
    return embedding, {
        "explained_variance_ratio": float(model.explained_variance_ratio_[0])
    }


def fit_autoencoder(data, out, config, device):
    fit = data.x[data.fit]
    validation = data.x[data.validation]
    x = torch.from_numpy(fit).to(device)
    positive = data.labels[data.validation] == 1
    p = data.case["actual_p"]
    pca = PCA(n_components=1, svd_solver="full").fit(fit)
    pc = pca.transform(fit)
    target_z = torch.from_numpy(pc / max(float(pc.std()), 1e-8)).to(device)
    target_x = torch.from_numpy(pca.inverse_transform(pc)).to(device)
    batch_size = config["gradient_batch_size"]
    winner = None
    selected = None
    histories, candidates = [], []

    for size_index, hidden in enumerate(config["ae_hidden_layers"]):
        for warm in (False, True):
            seed_everything(data.case["seed"] + 1009 * size_index + 10007 * int(warm))
            model = Autoencoder(x.shape[1], hidden).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
            name = f'{"-".join(map(str, hidden))}_{"PCA" if warm else "random"}'
            if warm:

                def warm_loss(s, model=model):
                    return nn.functional.mse_loss(
                        model.encoder(x[s]), target_z[s]
                    ) + nn.functional.mse_loss(model.decoder(target_z[s]), target_x[s])

                for _ in range(config["pca_warmup_epochs"]):
                    full_batch_step(model, optimizer, warm_loss, len(x), batch_size)
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=config["learning_rate"]
                )

            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, factor=0.5, patience=5, min_lr=1e-7
            )
            best, best_epoch, stale, weights = math.inf, 0, 0, None
            for epoch in range(1, config["ae_epochs"] + 1):
                loss = full_batch_step(
                    model,
                    optimizer,
                    lambda s, model=model: nn.functional.mse_loss(model(x[s]), x[s]),
                    len(x),
                    batch_size,
                )
                if epoch % 5 and epoch != config["ae_epochs"]:
                    continue
                error = np.mean(
                    (predict(model, validation, device) - validation) ** 2, axis=1
                )
                score = float(
                    (1 - p) * error[~positive].mean() + p * error[positive].mean()
                )
                scheduler.step(score)
                histories.append(
                    {
                        "candidate": name,
                        "epoch": epoch,
                        "train_MSE": loss,
                        "validation_MSE": score,
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                )
                significant = not math.isfinite(best) or best - score > 1e-6 * max(
                    1.0, best
                )
                stale = 0 if significant else stale + 5
                if score < best:
                    best, best_epoch = score, epoch
                    weights = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                if epoch >= config["ae_min_epochs"] and stale >= config["ae_patience"]:
                    break
            record = {
                "candidate": name,
                "hidden_layers": hidden,
                "validation_MSE": best,
                "best_epoch": best_epoch,
                "epochs": epoch,
            }
            candidates.append(record)
            print(f"{name}: validation MSE {best:.9g}", flush=True)
            if selected is None or best < selected["validation_MSE"]:
                model.load_state_dict(weights)
                winner = copy.deepcopy(model).cpu()
                selected = record
            del model, optimizer, scheduler

    save_cv(out, winner.encoder, data)
    pd.DataFrame(histories).to_csv(out / "history.csv", index=False)
    pd.DataFrame(candidates).to_csv(out / "candidates.csv", index=False)
    embedding = predict(winner.encoder.to(device), data.x, device)
    return embedding, {"selected": selected}
