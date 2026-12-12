"""Focused test of the dataset challenge (subject dependence), on DEVELOPMENT subjects only.

Same model, same 40 development subjects, two protocols:
  A) random window split (80/20 of overlapping windows, people shared between train and eval)
  B) subject-wise split (dev fold k as evaluation people)
Run for the Random Forest (5 folds) and once for the improved DeepConvLSTM (fold 0 vs random).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wisdm_har import data, metrics, splits  # noqa: E402
from wisdm_har.features import window_features  # noqa: E402
from wisdm_har.train import fit, predict_proba  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["rf", "dcl"], default="rf")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)
sp = splits.load_splits(Path("splits/splits.json"))
dev = [s for f in sp["dev_folds"] for s in f]
# RF: 60 % overlapping windows; DeepConvLSTM: non-overlapping windows (CPU budget)
ev = data.load_windows(Path("cache/windows_clean_h40.npz" if a.model == "rf" else "cache/windows_clean_h100.npz"))
m = np.isin(ev.subject, dev)
X, y, subj = ev.X[m], ev.y[m], ev.subject[m]
rng = np.random.default_rng(0)
out = Path("results/challenge"); out.mkdir(parents=True, exist_ok=True)
frozen = json.load(open("configs/frozen.json"))


def run(tr, va):
    if a.model == "rf":
        F = window_features(X)
        rf = RandomForestClassifier(random_state=0, n_jobs=a.threads, **frozen["rf"]["params"]).fit(F[tr], y[tr])
        prob = rf.predict_proba(F[va])
    else:
        cfg = dict(frozen["improved"]["cfg"])
        model, norm, _ = fit(cfg, X[tr], y[tr], seed=0, log=lambda r: print(json.dumps(r), flush=True))
        prob = predict_proba(model, norm(X[va]).astype(np.float32))
    return metrics.summary(y[va], prob.argmax(1), subj[va], prob)


res = []
folds = range(5) if a.model == "rf" else [0]
for k in folds:
    va_s = sp["dev_folds"][k]
    vb = np.isin(subj, va_s)
    rb = run(~vb, vb)
    perm = rng.permutation(len(y))
    va = np.zeros(len(y), bool); va[perm[: vb.sum()]] = True       # same eval size, random windows
    ra = run(~va, va)
    shared = len(set(subj[~va]) & set(subj[va]))
    res.append({"fold": k, "random_split": ra, "subject_split": rb, "people_shared_random": shared})
    print(k, "random", round(ra["macro_f1"], 3), "subject", round(rb["macro_f1"], 3), flush=True)
(out / f"challenge_{a.model}.json").write_text(json.dumps(res, indent=1, default=float))
