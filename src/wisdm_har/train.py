"""Normalisation, augmentation and the training loop for DeepConvLSTM."""
from __future__ import annotations

import copy
import math
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import macro_f1
from .models import DeepConvLSTM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class GlobalNorm:
    """z-score per channel, fitted on training windows only."""
    def fit(self, X):
        self.mu = X.reshape(-1, X.shape[-1]).mean(0)
        self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


def window_norm(X, eps=1e-6):
    """Per-window z-score per channel: x~ = (x - mu_window) / (sd_window + eps)."""
    mu = X.mean(axis=-2, keepdims=True)
    sd = X.std(axis=-2, keepdims=True)
    return (X - mu) / (sd + eps)


def random_rotation(rng: np.random.Generator, max_deg=30.0) -> np.ndarray:
    """Rodrigues: R = I + sin(a)[u]x + (1-cos(a))[u]x^2 for a random unit axis u."""
    u = rng.normal(size=3); u /= np.linalg.norm(u)
    a = math.radians(rng.uniform(-max_deg, max_deg))
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def augment(Xb: np.ndarray, rng: np.random.Generator, ch_sd: np.ndarray, max_deg: float = 30.0) -> np.ndarray:
    """Training-only augmentation on raw units: rotation (same R for acc and gyro), scaling, jitter."""
    Xb = Xb.copy()
    for i in range(len(Xb)):
        if rng.random() < 0.5:
            R = random_rotation(rng, max_deg).astype(np.float32)
            Xb[i, :, 0:3] = Xb[i, :, 0:3] @ R.T
            Xb[i, :, 3:6] = Xb[i, :, 3:6] @ R.T
        if rng.random() < 0.5:
            Xb[i] *= rng.uniform(0.9, 1.1, size=(1, 6)).astype(np.float32)
        if rng.random() < 0.5:
            Xb[i] += (rng.normal(size=Xb[i].shape) * 0.01 * ch_sd).astype(np.float32)
    return Xb


def predict_proba(model, Xn, batch=1000):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xn), batch):
            out.append(F.softmax(model(torch.from_numpy(Xn[i:i + batch])), 1).numpy())
    return np.concatenate(out)


def fit(cfg: dict, Xtr, ytr, Xva=None, yva=None, seed=0, log=print):
    """Train one DeepConvLSTM. If validation data is given, keep the epoch with best val macro-F1.

    cfg keys: norm ('global'|'window'), augment (bool), lr, weight_decay, epochs, patience,
              batch_size, batch_first (bool)
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    ch_sd = Xtr.reshape(-1, 6).std(0).astype(np.float32)
    if cfg["norm"] == "global":
        gn = GlobalNorm().fit(Xtr)
        norm = gn
    else:
        norm = window_norm
    model = DeepConvLSTM(batch_first=cfg.get("batch_first", True))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-6))
    Xva_n = norm(Xva).astype(np.float32) if Xva is not None else None
    best, best_f1, best_ep, hist, bad = None, -1, 0, [], 0
    n = len(ytr)
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            xb = Xtr[idx]
            if cfg.get("augment"):
                xb = augment(xb, rng, ch_sd, cfg.get("rot_deg", 30.0))
            xb = torch.from_numpy(norm(xb).astype(np.float32))
            yb = torch.from_numpy(ytr[idx])
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        rec = {"epoch": ep, "train_loss": tot / n, "sec": time.time() - t0}
        if Xva is not None:
            pr = predict_proba(model, Xva_n)
            rec["val_loss"] = float(-np.mean(np.log(np.clip(pr[np.arange(len(yva)), yva], 1e-12, 1))))
            rec["val_macro_f1"] = macro_f1(yva, pr.argmax(1))
            if rec["val_macro_f1"] > best_f1:
                best_f1, best_ep, best, bad = rec["val_macro_f1"], ep, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
        hist.append(rec)
        log(rec)
        if Xva is not None and bad >= cfg.get("patience", 1000):
            break
    if best is not None:
        model.load_state_dict(best)
    return model, norm, {"best_epoch": best_ep, "best_val_f1": best_f1, "history": hist}
