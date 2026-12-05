"""PyTorch deep models: feed-forward ANN, LSTM and anomaly-detection autoencoder."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from src.utils.logging_utils import get_logger


def set_seed(seed: int) -> None:
    """Fix all RNGs for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


class ANN(nn.Module):
    """Feed-forward classifier with batch-norm and dropout."""

    def __init__(self, n_in: int, hidden: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # noqa: D102
        return self.net(x).squeeze(-1)


class LSTMClassifier(nn.Module):
    """LSTM over an order sequence -> churn logit."""

    def __init__(self, n_features: int, hidden: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    def forward(self, x):  # noqa: D102
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(-1)


class AutoEncoder(nn.Module):
    """Symmetric autoencoder for reconstruction-error anomaly detection."""

    def __init__(self, n_in: int, hidden: list[int], bottleneck: int):
        super().__init__()
        enc: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            enc += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        enc.append(nn.Linear(prev, bottleneck))
        dec: list[nn.Module] = []
        prev = bottleneck
        for h in reversed(hidden):
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec.append(nn.Linear(prev, n_in))
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):  # noqa: D102
        return self.decoder(self.encoder(x))


def _loader(X, y, batch, shuffle):
    ds = torch.utils.data.TensorDataset(
        torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    )
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle)


def fit_classifier(model: nn.Module, Xtr, ytr, Xva, yva, dcfg: dict, seed: int) -> dict:
    """Train with weighted BCE (class imbalance), L2 weight decay and early stopping on val loss.

    Update rule is gradient descent ``w <- w - lr * grad L`` (Adam variant); gradients come from
    backpropagation. Returns the best-weights model plus the loss history.
    """
    set_seed(seed)
    pos_weight = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=dcfg["lr"], weight_decay=dcfg["weight_decay"])
    train_dl = _loader(Xtr, ytr, dcfg["batch_size"], True)
    Xv, yv = torch.as_tensor(Xva, dtype=torch.float32), torch.as_tensor(yva, dtype=torch.float32)
    best, best_state, wait = float("inf"), None, 0
    hist = {"train": [], "val": []}
    t = time.time()
    for _ in range(dcfg["epochs"]):
        model.train()
        total = 0.0
        for xb, yb in train_dl:
            if len(xb) < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xv), yv).item()
        hist["train"].append(total / len(Xtr))
        hist["val"].append(vloss)
        if vloss < best - 1e-4:
            best, best_state, wait = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= dcfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "history": hist,
        "seconds": time.time() - t,
        "epochs_run": len(hist["train"]),
    }


def predict_proba_torch(model: nn.Module, X) -> np.ndarray:
    """Sigmoid probabilities from a trained torch classifier."""
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(X, dtype=torch.float32))).numpy()


def fit_autoencoder(Xtr, Xva, dcfg: dict, seed: int) -> dict:
    """Train the autoencoder; the anomaly threshold is a high percentile of validation error."""
    log = get_logger("models.deep")
    set_seed(seed)
    model = AutoEncoder(Xtr.shape[1], dcfg["ae_hidden"], dcfg["ae_bottleneck"])
    opt = torch.optim.Adam(model.parameters(), lr=dcfg["lr"], weight_decay=dcfg["weight_decay"])
    loss_fn = nn.MSELoss()
    dl = _loader(Xtr, np.zeros(len(Xtr)), dcfg["batch_size"], True)
    Xv = torch.as_tensor(Xva, dtype=torch.float32)
    best, best_state, wait, hist = float("inf"), None, 0, {"train": [], "val": []}
    for _ in range(dcfg["epochs"]):
        model.train()
        total = 0.0
        for xb, _y in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv), Xv).item()
        hist["train"].append(total / len(Xtr))
        hist["val"].append(v)
        if v < best - 1e-5:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= dcfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    err_val = reconstruction_error(model, Xva)
    thr = float(np.percentile(err_val, dcfg["ae_threshold_percentile"]))
    log.info("Autoencoder epochs=%d val_mse=%.4f threshold=%.4f", len(hist["train"]), best, thr)
    return {"model": model, "history": hist, "threshold": thr}


def reconstruction_error(model: nn.Module, X) -> np.ndarray:
    """Per-row mean squared reconstruction error."""
    model.eval()
    Xt = torch.as_tensor(X, dtype=torch.float32)
    with torch.no_grad():
        return ((model(Xt) - Xt) ** 2).mean(dim=1).numpy()
