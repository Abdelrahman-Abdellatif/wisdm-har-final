"""Label-shuffle sanity check (Random Forest, development folds only).

Labels are permuted within each training person, so the model can learn nothing real about activities.
Validation macro-F1 must then be near chance (1/18 = 0.056). A clearly higher value would reveal leakage
between training and validation windows or a bug in target construction.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wisdm_har import data, metrics, splits  # noqa: E402
from wisdm_har.features import window_features  # noqa: E402

sp = splits.load_splits(Path("splits/splits.json"))
tr = data.load_windows(Path("cache/windows_clean_h100.npz"))
ev = data.load_windows(Path("cache/windows_clean_h40.npz"))
Ftr, Fev = window_features(tr.X), window_features(ev.X)
params = json.load(open("configs/frozen.json"))["rf"]["params"]
res = []
for k in range(5):
    va = sp["dev_folds"][k]; trs = [s for i, f in enumerate(sp["dev_folds"]) if i != k for s in f]
    mtr, mva = np.isin(tr.subject, trs), np.isin(ev.subject, va)
    y = tr.y[mtr].copy(); rng = np.random.default_rng(k)
    for s in np.unique(tr.subject[mtr]):
        ii = np.flatnonzero(tr.subject[mtr] == s); y[ii] = y[rng.permutation(ii)]
    rf = RandomForestClassifier(random_state=0, n_jobs=1, **params).fit(Ftr[mtr], y)
    f1 = metrics.macro_f1(ev.y[mva], rf.predict(Fev[mva]))
    res.append({"fold": k, "macro_f1_shuffled": f1}); print(k, round(f1, 4), flush=True)
Path("results/sanity").mkdir(parents=True, exist_ok=True)
Path("results/sanity/shuffle_rf.json").write_text(json.dumps(res, indent=1))
