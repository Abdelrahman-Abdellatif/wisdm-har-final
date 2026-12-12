"""Development experiments: train on dev folds, validate on the held-out dev fold. Never touches test.

Usage: python scripts/run_dev.py --config improved --folds 0 1 2 --seed 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wisdm_har import data, metrics, splits  # noqa: E402
from wisdm_har.train import fit, predict_proba  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--epochs", type=int, default=None, help="override max epochs (sanity runs only)")
ap.add_argument("--batch_first", type=int, default=None, help="override (quirk check only)")
ap.add_argument("--shuffle_labels", action="store_true", help="sanity check: permute labels within subject")
a = ap.parse_args()
torch.set_num_threads(a.threads)

cfg = json.load(open("configs/configs.json"))[a.config]
if a.epochs: cfg["epochs"] = a.epochs
if a.batch_first is not None: cfg["batch_first"] = bool(a.batch_first)
sp = splits.load_splits(Path("splits/splits.json"))
tr_all = data.load_windows(Path(f"cache/windows_{cfg['pipeline']}_h100.npz"))
ev_all = data.load_windows(Path("cache/windows_clean_h40.npz"))   # same evaluation windows for every config
test = set(sp["test_subjects"])
assert not (set(tr_all.subject.tolist()) - set(splits.ALL_SUBJECTS))

out = Path("results/dev"); out.mkdir(parents=True, exist_ok=True)
for k in a.folds:
    val_subj = sp["dev_folds"][k]
    tr_subj = [s for i, f in enumerate(sp["dev_folds"]) if i != k for s in f]
    splits.assert_disjoint(tr_subj, val_subj, sorted(test))
    mtr = np.isin(tr_all.subject, tr_subj)
    mva = np.isin(ev_all.subject, val_subj)
    assert not np.isin(tr_all.subject[mtr], list(test)).any() and not np.isin(ev_all.subject[mva], list(test)).any()
    splits.assert_no_shared_windows(tr_all.key[mtr], ev_all.key[mva])
    ytr = tr_all.y[mtr].copy()
    if a.shuffle_labels:
        rng = np.random.default_rng(a.seed)
        for s in np.unique(tr_all.subject[mtr]):
            ii = np.flatnonzero(tr_all.subject[mtr] == s)
            ytr[ii] = ytr[rng.permutation(ii)]
    tag = f"{a.config}{'_SHUFFLED' if a.shuffle_labels else ''}{'_BF' + str(int(cfg['batch_first'])) if a.batch_first is not None else ''}_fold{k}_seed{a.seed}"
    if (out / f"{tag}.json").exists():
        print("SKIP (done)", tag); continue
    t0 = time.time()
    model, norm, info = fit(cfg, tr_all.X[mtr], ytr, ev_all.X[mva], ev_all.y[mva], seed=a.seed,
                            log=lambda r: print(tag, json.dumps(r), flush=True))
    prob = predict_proba(model, norm(ev_all.X[mva]).astype(np.float32))
    pred = prob.argmax(1)
    order_check = None
    if a.batch_first is not None:   # quirk check: does a window's prediction depend on its batch neighbours?
        Xn = norm(ev_all.X[mva]).astype(np.float32)
        perm = np.random.default_rng(1).permutation(len(Xn))
        prob_p = np.empty_like(prob); prob_p[perm] = predict_proba(model, Xn[perm])
        order_check = {"pred_agreement_after_shuffle": float((prob_p.argmax(1) == pred).mean()),
                       "macro_f1_shuffled_order": metrics.macro_f1(ev_all.y[mva], prob_p.argmax(1)),
                       "max_abs_prob_diff": float(np.abs(prob_p - prob).max())}
        print("ORDER_CHECK", tag, order_check, flush=True)
    summ = metrics.summary(ev_all.y[mva], pred, ev_all.subject[mva], prob)
    rec = {"tag": tag, "config": a.config, "fold": k, "seed": a.seed, "shuffled": a.shuffle_labels,
           "best_epoch": info["best_epoch"], "minutes": (time.time() - t0) / 60, **summ,
           "per_subject": metrics.per_subject_macro_f1(ev_all.y[mva], pred, ev_all.subject[mva]),
           "history": info["history"], "cfg": cfg, "order_check": order_check}
    (out / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=float))
    print("DONE", tag, {k2: round(v, 4) for k2, v in summ.items()}, flush=True)
