"""Metrics used in the report. Every function here is described in the metric reference section."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def macro_f1(y, p, labels=None):
    return f1_score(y, p, average="macro", labels=labels, zero_division=0)


def per_subject_macro_f1(y, p, subject):
    """Macro-F1 per subject, averaged over the classes that subject actually has."""
    out = {}
    for s in np.unique(subject):
        m = subject == s
        out[int(s)] = macro_f1(y[m], p[m], labels=np.unique(y[m]))
    return out


def ece(prob, y, n_bins=15):
    """Expected calibration error with equal-width confidence bins."""
    conf = prob.max(1)
    pred = prob.argmax(1)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def summary(y, p, subject, prob=None):
    ps = per_subject_macro_f1(y, p, subject)
    vals = np.array(list(ps.values()))
    out = {
        "accuracy": accuracy_score(y, p),
        "macro_f1": macro_f1(y, p),
        "subj_f1_mean": vals.mean(),
        "subj_f1_sd": vals.std(ddof=1) if len(vals) > 1 else 0.0,
        "subj_f1_min": vals.min(),
    }
    if prob is not None:
        out["ece"] = ece(prob, y)
        out["nll"] = float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1))))
    return out


def paired_bootstrap(a: dict, b: dict, n_boot=10_000, seed=0):
    """Mean of d_s = a_s - b_s over subjects, with a 95 % CI from resampling subjects."""
    subj = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in subj])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    w = wilcoxon(d) if np.any(d != 0) else None
    return {"mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_subjects": len(d), "n_improved": int((d > 0).sum()),
            "wilcoxon_p": float(w.pvalue) if w is not None else 1.0, "d": d.tolist(), "subjects": subj}


def confusion(y, p, n_classes=18, normalize=True):
    cm = confusion_matrix(y, p, labels=list(range(n_classes))).astype(float)
    if normalize:
        cm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    return cm
