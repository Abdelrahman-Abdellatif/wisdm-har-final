"""Statistical window features for the Random Forest reference solution.

Approximates the WISDM-lab style hand-crafted features (Weiss 2019 description: average, standard
deviation, absolute deviation, binned distribution, resultant) with simple per-channel statistics.
"""
import numpy as np


def window_features(X: np.ndarray) -> np.ndarray:
    acc_mag = np.linalg.norm(X[:, :, 0:3], axis=2, keepdims=True)
    gyr_mag = np.linalg.norm(X[:, :, 3:6], axis=2, keepdims=True)
    Z = np.concatenate([X, acc_mag, gyr_mag], axis=2)          # (n, T, 8)
    feats = [Z.mean(1), Z.std(1), Z.min(1), Z.max(1),
             np.percentile(Z, 10, axis=1), np.percentile(Z, 50, axis=1), np.percentile(Z, 90, axis=1),
             np.abs(Z - Z.mean(1, keepdims=True)).mean(1),
             np.abs(np.diff(Z, axis=1)).mean(1)]
    return np.concatenate(feats, axis=1).astype(np.float32)     # (n, 72)
