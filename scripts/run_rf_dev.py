"""Random Forest reference: grid search on development folds (never touches test)."""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wisdm_har import data, metrics, splits  # noqa: E402
from wisdm_har.features import window_features  # noqa: E402

sp = splits.load_splits(Path("splits/splits.json"))
tr_all = data.load_windows(Path("cache/windows_clean_h100.npz"))
ev_all = data.load_windows(Path("cache/windows_clean_h40.npz"))
Ftr, Fev = window_features(tr_all.X), window_features(ev_all.X)
GRID = {"max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 5]}
out = Path("results/dev"); out.mkdir(parents=True, exist_ok=True)
for mf, msl in itertools.product(GRID["max_features"], GRID["min_samples_leaf"]):
    for k in range(5):
        val_subj = sp["dev_folds"][k]
        tr_subj = [s for i, f in enumerate(sp["dev_folds"]) if i != k for s in f]
        splits.assert_disjoint(tr_subj, val_subj, sp["test_subjects"])
        mtr, mva = np.isin(tr_all.subject, tr_subj), np.isin(ev_all.subject, val_subj)
        t = time.time()
        rf = RandomForestClassifier(n_estimators=300, max_features=mf, min_samples_leaf=msl, n_jobs=2, random_state=0)
        rf.fit(Ftr[mtr], tr_all.y[mtr])
        prob = rf.predict_proba(Fev[mva]); pred = prob.argmax(1)
        summ = metrics.summary(ev_all.y[mva], pred, ev_all.subject[mva], prob)
        tag = f"rf_mf{mf}_msl{msl}_fold{k}_seed0"
        rec = {"tag": tag, "config": f"rf_mf{mf}_msl{msl}", "fold": k, "seed": 0, "minutes": (time.time() - t) / 60,
               **summ, "per_subject": metrics.per_subject_macro_f1(ev_all.y[mva], pred, ev_all.subject[mva]),
               "params": {"n_estimators": 300, "max_features": mf, "min_samples_leaf": msl}}
        (out / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=float))
        print("DONE", tag, {k2: round(v, 4) for k2, v in summ.items()}, flush=True)
