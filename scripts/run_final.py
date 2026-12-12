"""FINAL locked-test run. Trains every selected solution on all 40 development subjects with 5 seeds
and evaluates once on the 11 locked test subjects. Refuses to run unless FINAL_RUN=1.

Usage: FINAL_RUN=1 python scripts/run_final.py --solution improved --seeds 0 1 2 3 4
"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wisdm_har import data, metrics, splits  # noqa: E402
from wisdm_har.features import window_features  # noqa: E402
from wisdm_har.train import fit, predict_proba  # noqa: E402

if os.environ.get("FINAL_RUN") != "1":
    sys.exit("Refusing to touch the locked test set: set FINAL_RUN=1 after all choices are frozen.")

ap = argparse.ArgumentParser()
ap.add_argument("--solution", required=True, choices=["rf", "baseline", "improved", "planned", "clean_only", "window_norm_only"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)

frozen = json.load(open("configs/frozen.json"))[a.solution]     # written after the dev phase
sp = splits.load_splits(Path("splits/splits.json"))
dev = [s for f in sp["dev_folds"] for s in f]
test = sp["test_subjects"]
splits.assert_disjoint(dev, test)
ev = data.load_windows(Path("cache/windows_clean_h40.npz"))
mte = np.isin(ev.subject, test)
out = Path("results/final"); out.mkdir(parents=True, exist_ok=True)
import subprocess
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "configs", "src", "scripts"], capture_output=True, text=True).stdout.strip()
assert not dirty, "commit code and frozen.json before touching the test set:\n" + dirty
with open(out / "test_access_log.txt", "a") as f:
    f.write(f"{datetime.datetime.utcnow().isoformat()}Z commit={commit} solution={a.solution} seeds={a.seeds}\n")

for seed in a.seeds:
    t0 = time.time()
    if a.solution == "rf":
        from sklearn.ensemble import RandomForestClassifier
        tr = data.load_windows(Path("cache/windows_clean_h100.npz"))
        mtr = np.isin(tr.subject, dev)
        splits.assert_no_shared_windows(tr.key[mtr], ev.key[mte])
        rf = RandomForestClassifier(random_state=seed, n_jobs=a.threads, **frozen["params"])
        rf.fit(window_features(tr.X[mtr]), tr.y[mtr])
        prob = rf.predict_proba(window_features(ev.X[mte]))
        info = {}
    else:
        cfg = dict(frozen["cfg"])
        tr = data.load_windows(Path(f"cache/windows_{cfg['pipeline']}_h100.npz"))
        mtr = np.isin(tr.subject, dev)
        splits.assert_no_shared_windows(tr.key[mtr], ev.key[mte])
        model, norm, info = fit(cfg, tr.X[mtr], tr.y[mtr], seed=seed,
                                log=lambda r: print(a.solution, seed, json.dumps(r), flush=True))
        prob = predict_proba(model, norm(ev.X[mte]).astype(np.float32))
        torch.save(model.state_dict(), out / f"{a.solution}_seed{seed}.pt")
    pred = prob.argmax(1)
    np.savez_compressed(out / f"{a.solution}_seed{seed}.npz", prob=prob.astype(np.float32), pred=pred,
                        y=ev.y[mte], subject=ev.subject[mte], start_ns=ev.start_ns[mte])
    summ = metrics.summary(ev.y[mte], pred, ev.subject[mte], prob)
    rec = {"solution": a.solution, "seed": seed, "minutes": (time.time() - t0) / 60, **summ,
           "per_subject": metrics.per_subject_macro_f1(ev.y[mte], pred, ev.subject[mte]),
           "history": info.get("history", []), "frozen": frozen}
    (out / f"{a.solution}_seed{seed}.json").write_text(json.dumps(rec, indent=1, default=float))
    print("DONE", a.solution, seed, {k: round(v, 4) for k, v in summ.items()}, flush=True)
