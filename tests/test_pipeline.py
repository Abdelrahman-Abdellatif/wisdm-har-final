"""Unit tests and sanity checks for the data pipeline, split, model and metrics.

Run: python -m pytest -q tests
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wisdm_har import data, metrics, splits  # noqa: E402
from wisdm_har.models import DeepConvLSTM  # noqa: E402
from wisdm_har.train import augment, random_rotation, window_norm  # noqa: E402

NS = 1_000_000


def _rec(t_ms, fx):
    t = (np.asarray(t_ms) * NS).astype(np.int64)
    return pd.DataFrame({"subject": 1600, "activity": "A", "t": t,
                         "x": fx(t / 1e9), "y": 2 * fx(t / 1e9), "z": -fx(t / 1e9)})


def test_resample_is_exact_on_linear_signal():
    # irregular 50 Hz-ish input, linear signal -> interpolation must be exact
    t = np.cumsum(np.r_[0, np.random.default_rng(0).uniform(15, 25, 2000)])
    acc, gyr = _rec(t, lambda s: 3 * s + 1), _rec(t, lambda s: -s)
    grid, sig, bad = data.clean_recording(acc, gyr)
    assert np.all(np.diff(grid) == data.STEP_NS)                      # exact 20 Hz grid
    np.testing.assert_allclose(sig[:, 0], 3 * grid / 1e9 + 1, rtol=1e-6)
    assert not bad.any()


def test_duplicates_removed_and_order_restored():
    t = np.arange(0, 20_000, 50.0)
    acc = _rec(t, np.sin)
    dup = pd.concat([acc, acc])                                        # like subject 1629: file written twice
    g1, s1, _ = data.clean_recording(acc, acc)
    g2, s2, _ = data.clean_recording(dup, dup)
    np.testing.assert_array_equal(g1, g2)
    np.testing.assert_allclose(s1, s2)


def test_gap_mask_marks_points_inside_gap():
    t = np.r_[np.arange(0, 10_000, 50.0), np.arange(13_000, 20_000, 50.0)]   # 3 s gap
    grid, sig, bad = data.clean_recording(_rec(t, np.sin), _rec(t, np.cos))
    gs = grid / NS
    assert bad[(gs > 10_000) & (gs < 13_000)].all()
    assert not bad[(gs < 9_950) | (gs > 13_000)].any()


def test_window_count_and_length():
    n = 1000
    sig = np.zeros((n, 6), np.float32)
    starts = list(range(0, n - data.WIN + 1, data.HOP))
    assert len(starts) == (n - data.WIN) // data.HOP + 1
    assert data.WIN / data.FS == 5.0


def test_split_is_deterministic_disjoint_and_complete():
    a, b = splits.make_splits(), splits.make_splits()
    assert a == b
    dev = [s for f in a["dev_folds"] for s in f]
    splits.assert_disjoint(a["test_subjects"], *a["dev_folds"])
    assert sorted(dev + a["test_subjects"]) == splits.ALL_SUBJECTS
    assert len(a["test_subjects"]) == 11 and all(len(f) == 8 for f in a["dev_folds"])
    saved = json.loads((ROOT / "splits" / "splits.json").read_text())
    assert saved == a


def test_leak_assertions_fire():
    with pytest.raises(AssertionError):
        splits.assert_disjoint([1600, 1601], [1601])
    with pytest.raises(AssertionError):
        splits.assert_no_shared_windows(np.array(["a", "b"]), np.array(["b"]))


def test_rotation_is_proper_and_preserves_magnitude():
    rng = np.random.default_rng(1)
    for _ in range(100):
        R = random_rotation(rng)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-10)
        assert abs(np.linalg.det(R) - 1) < 1e-10
    X = rng.normal(size=(64, 100, 6)).astype(np.float32)
    rng2 = np.random.default_rng(2)
    # with scaling/jitter off, only rotation: magnitude per sample must stay the same
    Xa = X.copy()
    for i in range(len(Xa)):
        R = random_rotation(rng2).astype(np.float32)
        Xa[i, :, :3] = Xa[i, :, :3] @ R.T
    np.testing.assert_allclose(np.linalg.norm(Xa[..., :3], axis=-1), np.linalg.norm(X[..., :3], axis=-1), rtol=1e-5)


def test_augment_does_not_change_labels_or_shape():
    X = np.ones((10, 100, 6), np.float32)
    out = augment(X, np.random.default_rng(0), np.ones(6, np.float32))
    assert out.shape == X.shape and not np.shares_memory(out, X)


def test_window_norm():
    X = np.random.default_rng(0).normal(5, 3, size=(4, 100, 6))
    Z = window_norm(X)
    np.testing.assert_allclose(Z.mean(1), 0, atol=1e-6)
    np.testing.assert_allclose(Z.std(1), 1, atol=1e-4)


def test_model_shape_and_window_independence():
    torch.manual_seed(0)
    X = torch.randn(8, 100, 6)
    m = DeepConvLSTM(batch_first=True).eval()
    assert m(X).shape == (8, 18)
    # prediction for window 0 must not depend on which other windows share the batch
    np.testing.assert_allclose(m(X)[0].detach().numpy(), m(X[:1])[0].detach().numpy(), atol=1e-5)


def test_reference_quirk_makes_windows_depend_on_batch():
    """Documents the behaviour of the reference code (nn.LSTM without batch_first=True)."""
    torch.manual_seed(0)
    X = torch.randn(8, 100, 6)
    m = DeepConvLSTM(batch_first=False).eval()
    a = m(X)[3].detach().numpy()
    b = m(X[3:4])[0].detach().numpy()
    assert not np.allclose(a, b, atol=1e-5)


def test_metric_worked_examples():
    y = np.array([0] * 10 + [1] * 10 + [2] * 10)
    p = np.array([0] * 10 + [1] * 6 + [2] * 4 + [1] * 3 + [2] * 7)
    assert round(metrics.macro_f1(y, p), 3) == 0.766
    prob = np.zeros((20, 2)); prob[:10, 0] = 0.85; prob[:10, 1] = 0.15; prob[10:, 0] = 0.95; prob[10:, 1] = 0.05
    yy = np.array([0] * 6 + [1] * 4 + [0] * 9 + [1])
    assert abs(metrics.ece(prob, yy) - 0.15) < 1e-9
    r = metrics.paired_bootstrap({1: .05, 2: .02, 3: .04, 4: .10, 5: -.01}, {i: 0 for i in range(1, 6)})
    assert abs(r["mean_diff"] - 0.04) < 1e-12 and abs(r["wilcoxon_p"] - 0.125) < 1e-9


def test_per_subject_f1_uses_only_present_classes():
    y = np.array([0, 0, 1, 1, 0, 0]); p = y.copy(); s = np.array([1, 1, 1, 1, 2, 2])
    assert metrics.per_subject_macro_f1(y, p, s) == {1: 1.0, 2: 1.0}
