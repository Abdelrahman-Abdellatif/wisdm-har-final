"""Subject-wise splits and leakage assertions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ALL_SUBJECTS = list(range(1600, 1651))
SPLIT_SEED = 2026
N_TEST = 11
N_FOLDS = 5


def make_splits(seed: int = SPLIT_SEED) -> dict:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ALL_SUBJECTS).tolist()
    test = sorted(perm[:N_TEST])
    dev = perm[N_TEST:]
    folds = [sorted(dev[i::N_FOLDS]) for i in range(N_FOLDS)]
    return {"seed": seed, "test_subjects": test, "dev_folds": folds}


def save_splits(splits: dict, path: Path) -> str:
    txt = json.dumps(splits, indent=2, sort_keys=True)
    path.write_text(txt + "\n")
    return hashlib.sha256(txt.encode()).hexdigest()


def load_splits(path: Path) -> dict:
    return json.loads(path.read_text())


def assert_disjoint(*groups) -> None:
    """Raise if any subject appears in two partitions."""
    seen = {}
    for gi, g in enumerate(groups):
        for s in set(int(x) for x in g):
            if s in seen:
                raise AssertionError(f"subject {s} in partitions {seen[s]} and {gi}")
            seen[s] = gi


def assert_no_shared_windows(*keys) -> None:
    """Raise if an identical window (same content hash) appears in two partitions."""
    sets = [set(k.tolist()) for k in keys]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            inter = sets[i] & sets[j]
            if inter:
                raise AssertionError(f"{len(inter)} identical windows shared by partitions {i} and {j}")
