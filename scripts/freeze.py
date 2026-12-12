"""Freeze every choice from DEVELOPMENT results only, before the locked test is opened.

Rule: for each solution, pick the configuration with the highest mean validation macro-F1 over the
development folds. The number of training epochs for the final model = median best epoch (rounded up).
"""
import glob
import json
import math
from pathlib import Path

import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="configs/frozen.json")
OUT = ap.parse_args().out

runs = [json.load(open(f)) for f in glob.glob("results/dev/*.json")]
runs = [r for r in runs if not r.get("shuffled") and "_BF" not in r["tag"]]
cfgs = json.load(open("configs/configs.json"))


DL_FOLDS = {0, 1, 2}   # every network candidate is compared on the same three folds


def score(name):
    """Mean dev macro-F1 over folds 0-2. A candidate that was stopped after fold 0 by the successive
    halving rule (it lost on fold 0) is not eligible, so all eligible candidates share the same folds."""
    rs = [r for r in runs if r["config"] == name]
    if {r["fold"] for r in rs} != DL_FOLDS:
        return (-1, rs)
    return (np.mean([r["macro_f1"] for r in rs]), rs)


frozen, log = {}, {}
for sol, cands in {"baseline": ["baseline", "baseline_lr1e-3"], "improved": ["improved", "improved_lr1e-3", "clean_augment", "clean_augment_rot180"],
                   "planned": ["improved", "improved_lr1e-3"],
                   "clean_only": ["clean_only"], "window_norm_only": ["window_norm_only"]}.items():
    scored = {c: score(c) for c in cands}
    log[sol] = {c: {"mean_f0-2": round(s, 4) if s >= 0 else "not eligible (halved out)",
                    "per_fold": {r["fold"]: round(r["macro_f1"], 4) for r in rs}} for c, (s, rs) in scored.items()}
    best = max(scored, key=lambda c: scored[c][0])
    s, rs = scored[best]
    if s < 0:
        continue
    cfg = dict(cfgs[best])
    cfg["epochs"] = int(math.ceil(np.median([r["best_epoch"] for r in rs])))
    cfg.pop("patience", None)
    frozen[sol] = {"from_config": best, "dev_mean_macro_f1": s, "n_folds": len(rs), "cfg": cfg}

rf = {}
for r in runs:
    if r["config"].startswith("rf_"):
        rf.setdefault(r["config"], []).append(r)
if rf:
    best = max(rf, key=lambda c: np.mean([r["macro_f1"] for r in rf[c]]))
    log["rf"] = {c: round(float(np.mean([r["macro_f1"] for r in v])), 4) for c, v in rf.items()}
    frozen["rf"] = {"from_config": best, "dev_mean_macro_f1": float(np.mean([r["macro_f1"] for r in rf[best]])),
                    "n_folds": len(rf[best]), "params": rf[best][0]["params"]}
Path(OUT).write_text(json.dumps(frozen, indent=2))
print(json.dumps(log, indent=1)); print(json.dumps(frozen, indent=1))
